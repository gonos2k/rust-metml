//! Eager Reverse-Mode Automatic Differentiation Tape (`Tape`, `VarId`) with analytical VJP rules.

use axiom_core::{AxiomError, AxiomResult};
use axiom_hal::{matmul_f32, rmsnorm_f32, silu_f32, softmax_row_f32};
use axiom_tensor::{Finite, Tensor};

/// Handle to a differentiable tensor recorded on a `Tape`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarId(pub usize);

#[derive(Debug, Clone)]
enum TapeOp {
    Leaf,
    Add { a: VarId, b: VarId },
    Mul { a: VarId, b: VarId },
    Scale { a: VarId, s: f32 },
    MatMul { a: VarId, b: VarId, m: usize, k: usize, n: usize },
    RmsNorm { x: VarId, w: VarId, eps: f32, cols: usize },
    SiLU { x: VarId },
    SwiGLU { gate: VarId, up: VarId },
    Embedding { table: VarId, indices: Vec<usize>, dim: usize },
    CausalAttn {
        q: VarId,
        k: VarId,
        v: VarId,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        probs: Vec<f32>, // [n_heads, seq_len, seq_len]
    },
    CrossEntropy {
        logits: VarId,
        targets: Vec<usize>,
        probs: Vec<f32>,
        vocab: usize,
    },
    Mean { x: VarId },
}

#[derive(Debug, Clone)]
struct TapeNode {
    data: Vec<f32>,
    shape: Vec<usize>,
    op: TapeOp,
}

/// Dynamic reverse-mode autodiff tape supporting full Transformer / LLM forward + backward passes.
#[derive(Debug, Default)]
pub struct Tape {
    nodes: Vec<TapeNode>,
}

impl Tape {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn leaf(&mut self, tensor: &Tensor<Finite>) -> VarId {
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: tensor.to_vec_f32(),
            shape: tensor.shape().to_vec(),
            op: TapeOp::Leaf,
        });
        id
    }

    pub fn leaf_vec(&mut self, data: Vec<f32>, shape: Vec<usize>) -> VarId {
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data,
            shape,
            op: TapeOp::Leaf,
        });
        id
    }

    pub fn value(&self, id: VarId) -> &[f32] {
        &self.nodes[id.0].data
    }

    pub fn shape(&self, id: VarId) -> &[usize] {
        &self.nodes[id.0].shape
    }

    pub fn tensor(&self, id: VarId) -> AxiomResult<Tensor<Finite>> {
        Tensor::<Finite>::from_vec(self.nodes[id.0].data.clone(), self.nodes[id.0].shape.clone())
    }

    pub fn add(&mut self, a: VarId, b: VarId) -> AxiomResult<VarId> {
        let sa = self.nodes[a.0].shape.clone();
        let sb = self.nodes[b.0].shape.clone();
        let out = if sa == sb {
            self.nodes[a.0]
                .data
                .iter()
                .zip(self.nodes[b.0].data.iter())
                .map(|(&x, &y)| x + y)
                .collect()
        } else if sa.len() == 2 && sb.len() == 1 && sa[1] == sb[0] {
            let cols = sa[1];
            let mut v = Vec::with_capacity(self.nodes[a.0].data.len());
            for row in self.nodes[a.0].data.chunks(cols) {
                for (&x, &y) in row.iter().zip(self.nodes[b.0].data.iter()) {
                    v.push(x + y);
                }
            }
            v
        } else {
            return Err(AxiomError::ShapeMismatch {
                expected: sa,
                actual: sb,
            });
        };
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: sa,
            op: TapeOp::Add { a, b },
        });
        Ok(id)
    }

    pub fn mul(&mut self, a: VarId, b: VarId) -> AxiomResult<VarId> {
        let sa = self.nodes[a.0].shape.clone();
        let sb = self.nodes[b.0].shape.clone();
        if sa != sb {
            return Err(AxiomError::ShapeMismatch {
                expected: sa,
                actual: sb,
            });
        }
        let out: Vec<f32> = self.nodes[a.0]
            .data
            .iter()
            .zip(self.nodes[b.0].data.iter())
            .map(|(&x, &y)| x * y)
            .collect();
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: sa,
            op: TapeOp::Mul { a, b },
        });
        Ok(id)
    }

    pub fn scale(&mut self, a: VarId, s: f32) -> VarId {
        let shape = self.nodes[a.0].shape.clone();
        let out: Vec<f32> = self.nodes[a.0].data.iter().map(|&x| x * s).collect();
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape,
            op: TapeOp::Scale { a, s },
        });
        id
    }

    /// 2D Matrix multiplication `C[m, n] = A[m, k] @ B[k, n]` via `axiom-hal` AVX2+FMA GEMM.
    pub fn matmul(&mut self, a: VarId, b: VarId) -> AxiomResult<VarId> {
        let sa = &self.nodes[a.0].shape;
        let sb = &self.nodes[b.0].shape;
        if sa.len() != 2 || sb.len() != 2 || sa[1] != sb[0] {
            return Err(AxiomError::ShapeMismatch {
                expected: sa.clone(),
                actual: sb.clone(),
            });
        }
        let (m, k, n) = (sa[0], sa[1], sb[1]);
        let mut out = vec![0.0f32; m * n];
        matmul_f32(&self.nodes[a.0].data, &self.nodes[b.0].data, &mut out, m, k, n);
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: vec![m, n],
            op: TapeOp::MatMul { a, b, m, k, n },
        });
        Ok(id)
    }

    /// RMSNorm over last dimension.
    pub fn rmsnorm(&mut self, x: VarId, w: VarId, eps: f32) -> AxiomResult<VarId> {
        let sx = self.nodes[x.0].shape.clone();
        let cols = self.nodes[w.0].shape[0];
        if *sx.last().unwrap_or(&0) != cols {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![cols],
                actual: sx,
            });
        }
        let mut out = vec![0.0f32; self.nodes[x.0].data.len()];
        for (xr, or) in self.nodes[x.0].data.chunks(cols).zip(out.chunks_mut(cols)) {
            rmsnorm_f32(xr, &self.nodes[w.0].data, or, eps);
        }
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: sx,
            op: TapeOp::RmsNorm { x, w, eps, cols },
        });
        Ok(id)
    }

    pub fn silu(&mut self, x: VarId) -> VarId {
        let shape = self.nodes[x.0].shape.clone();
        let mut out = vec![0.0f32; self.nodes[x.0].data.len()];
        silu_f32(&self.nodes[x.0].data, &mut out);
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape,
            op: TapeOp::SiLU { x },
        });
        id
    }

    pub fn swiglu(&mut self, gate: VarId, up: VarId) -> AxiomResult<VarId> {
        let sg = self.nodes[gate.0].shape.clone();
        if sg != self.nodes[up.0].shape {
            return Err(AxiomError::ShapeMismatch {
                expected: sg,
                actual: self.nodes[up.0].shape.clone(),
            });
        }
        let out: Vec<f32> = self.nodes[gate.0]
            .data
            .iter()
            .zip(self.nodes[up.0].data.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: sg,
            op: TapeOp::SwiGLU { gate, up },
        });
        Ok(id)
    }

    /// Token embedding lookup `[vocab, dim]` -> `[seq_len, dim]`.
    pub fn embedding(&mut self, table: VarId, indices: &[usize]) -> AxiomResult<VarId> {
        let st = &self.nodes[table.0].shape;
        if st.len() != 2 {
            return Err(AxiomError::InvalidRank {
                expected: 2,
                actual: st.len(),
            });
        }
        let (vocab, dim) = (st[0], st[1]);
        let mut out = Vec::with_capacity(indices.len() * dim);
        for &tok in indices {
            if tok >= vocab {
                return Err(AxiomError::InvalidArgument(format!(
                    "token id {tok} >= vocab {vocab}"
                )));
            }
            out.extend_from_slice(&self.nodes[table.0].data[tok * dim..(tok + 1) * dim]);
        }
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: vec![indices.len(), dim],
            op: TapeOp::Embedding {
                table,
                indices: indices.to_vec(),
                dim,
            },
        });
        Ok(id)
    }

    /// Differentiable Grouped-Query Causal Self-Attention:
    /// `q`: `[T, n_heads * head_dim]`, `k, v`: `[T, n_kv_heads * head_dim]`.
    pub fn causal_gqa_attention(
        &mut self,
        q: VarId,
        k: VarId,
        v: VarId,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> AxiomResult<VarId> {
        let seq_len = self.nodes[q.0].shape[0];
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let group_size = n_heads / n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let qd = &self.nodes[q.0].data;
        let kd = &self.nodes[k.0].data;
        let vd = &self.nodes[v.0].data;

        let mut probs = vec![0.0f32; n_heads * seq_len * seq_len];
        let mut out = vec![0.0f32; seq_len * q_dim];

        for h in 0..n_heads {
            let kvh = h / group_size;
            let mut row_scores = vec![f32::NEG_INFINITY; seq_len];
            for i in 0..seq_len {
                row_scores.fill(f32::NEG_INFINITY);
                let q_off = i * q_dim + h * head_dim;
                for (j, score_slot) in row_scores.iter_mut().enumerate().take(i + 1) {
                    let k_off = j * kv_dim + kvh * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot = qd[q_off + d].mul_add(kd[k_off + d], dot);
                    }
                    *score_slot = dot * scale;
                }
                let p_off = (h * seq_len + i) * seq_len;
                softmax_row_f32(&row_scores, &mut probs[p_off..p_off + seq_len]);

                let o_off = i * q_dim + h * head_dim;
                for j in 0..=i {
                    let p = probs[p_off + j];
                    let v_off = j * kv_dim + kvh * head_dim;
                    for d in 0..head_dim {
                        out[o_off + d] = p.mul_add(vd[v_off + d], out[o_off + d]);
                    }
                }
            }
        }

        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: vec![seq_len, q_dim],
            op: TapeOp::CausalAttn {
                q,
                k,
                v,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                probs,
            },
        });
        Ok(id)
    }

    /// Numerically stable mean Cross-Entropy loss over `[T, vocab]` logits and `targets[T]`.
    pub fn cross_entropy(&mut self, logits: VarId, targets: &[usize]) -> AxiomResult<VarId> {
        let sl = &self.nodes[logits.0].shape;
        if sl.len() != 2 || sl[0] != targets.len() {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![targets.len(), *sl.get(1).unwrap_or(&0)],
                actual: sl.clone(),
            });
        }
        let (t, vocab) = (sl[0], sl[1]);
        let mut probs = vec![0.0f32; t * vocab];
        let mut loss_sum = 0.0f64;
        for i in 0..t {
            let row = &self.nodes[logits.0].data[i * vocab..(i + 1) * vocab];
            let p_row = &mut probs[i * vocab..(i + 1) * vocab];
            softmax_row_f32(row, p_row);
            let tgt = targets[i];
            if tgt >= vocab {
                return Err(AxiomError::InvalidArgument(format!(
                    "target {tgt} >= vocab {vocab}"
                )));
            }
            loss_sum -= (p_row[tgt].max(1e-12) as f64).ln();
        }
        let mean_loss = (loss_sum / t.max(1) as f64) as f32;
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: vec![mean_loss],
            shape: vec![1],
            op: TapeOp::CrossEntropy {
                logits,
                targets: targets.to_vec(),
                probs,
                vocab,
            },
        });
        Ok(id)
    }

    pub fn mean(&mut self, x: VarId) -> VarId {
        let d = &self.nodes[x.0].data;
        let m = (d.iter().map(|&v| v as f64).sum::<f64>() / d.len().max(1) as f64) as f32;
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: vec![m],
            shape: vec![1],
            op: TapeOp::Mean { x },
        });
        id
    }

    /// Run reverse-mode backpropagation from scalar `loss` (`dloss/dloss = 1.0`).
    pub fn backward(&self, loss: VarId) -> Vec<Vec<f32>> {
        let mut grads: Vec<Vec<f32>> = self
            .nodes
            .iter()
            .map(|n| vec![0.0f32; n.data.len()])
            .collect();
        grads[loss.0].fill(1.0);

        for idx in (0..=loss.0).rev() {
            let g_out = grads[idx].clone();
            if g_out.iter().all(|&v| v == 0.0) {
                continue;
            }
            match &self.nodes[idx].op {
                TapeOp::Leaf => {}
                TapeOp::Add { a, b } => {
                    for (ga, &go) in grads[a.0].iter_mut().zip(g_out.iter()) {
                        *ga += go;
                    }
                    if grads[b.0].len() == g_out.len() {
                        for (gb, &go) in grads[b.0].iter_mut().zip(g_out.iter()) {
                            *gb += go;
                        }
                    } else {
                        // Row-broadcast bias reduction `[M, N] -> [N]`
                        let cols = grads[b.0].len();
                        for row in g_out.chunks(cols) {
                            for (gb, &go) in grads[b.0].iter_mut().zip(row.iter()) {
                                *gb += go;
                            }
                        }
                    }
                }
                TapeOp::Mul { a, b } => {
                    let ad = &self.nodes[a.0].data;
                    let bd = &self.nodes[b.0].data;
                    for i in 0..g_out.len() {
                        grads[a.0][i] += g_out[i] * bd[i];
                        grads[b.0][i] += g_out[i] * ad[i];
                    }
                }
                TapeOp::Scale { a, s } => {
                    for (ga, &go) in grads[a.0].iter_mut().zip(g_out.iter()) {
                        *ga += go * *s;
                    }
                }
                TapeOp::MatMul { a, b, m, k, n } => {
                    let (m, k, n) = (*m, *k, *n);
                    let ad = &self.nodes[a.0].data;
                    let bd = &self.nodes[b.0].data;
                    // dA[m, k] += dC[m, n] @ B^T[n, k]
                    let mut bt = vec![0.0f32; n * k];
                    for p in 0..k {
                        for j in 0..n {
                            bt[j * k + p] = bd[p * n + j];
                        }
                    }
                    let mut da = vec![0.0f32; m * k];
                    matmul_f32(&g_out, &bt, &mut da, m, n, k);
                    for (dst, &v) in grads[a.0].iter_mut().zip(da.iter()) {
                        *dst += v;
                    }
                    // dB[k, n] += A^T[k, m] @ dC[m, n]
                    let mut at = vec![0.0f32; k * m];
                    for i in 0..m {
                        for p in 0..k {
                            at[p * m + i] = ad[i * k + p];
                        }
                    }
                    let mut db = vec![0.0f32; k * n];
                    matmul_f32(&at, &g_out, &mut db, k, m, n);
                    for (dst, &v) in grads[b.0].iter_mut().zip(db.iter()) {
                        *dst += v;
                    }
                }
                TapeOp::RmsNorm { x, w, eps, cols } => {
                    let cols = *cols;
                    let xd = &self.nodes[x.0].data;
                    let wd = &self.nodes[w.0].data;
                    let rows = xd.len() / cols;
                    for r in 0..rows {
                        let xr = &xd[r * cols..(r + 1) * cols];
                        let gor = &g_out[r * cols..(r + 1) * cols];
                        let sq: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
                        let mean_sq = sq / cols as f64 + (*eps as f64);
                        let inv_rms = 1.0 / mean_sq.sqrt();
                        let mut dot_gw_x = 0.0f64;
                        for j in 0..cols {
                            let gw = (gor[j] as f64) * (wd[j] as f64);
                            dot_gw_x += gw * (xr[j] as f64);
                            grads[w.0][j] += ((gor[j] as f64) * (xr[j] as f64) * inv_rms) as f32;
                        }
                        let coeff = dot_gw_x / (cols as f64 * mean_sq);
                        for j in 0..cols {
                            let dx = inv_rms * ((gor[j] as f64) * (wd[j] as f64) - (xr[j] as f64) * coeff);
                            grads[x.0][r * cols + j] += dx as f32;
                        }
                    }
                }
                TapeOp::SiLU { x } => {
                    let xd = &self.nodes[x.0].data;
                    for i in 0..xd.len() {
                        let v = xd[i];
                        let sig = 1.0 / (1.0 + (-v).exp());
                        let deriv = sig * (1.0 + v * (1.0 - sig));
                        grads[x.0][i] += g_out[i] * deriv;
                    }
                }
                TapeOp::SwiGLU { gate, up } => {
                    let gd = &self.nodes[gate.0].data;
                    let ud = &self.nodes[up.0].data;
                    for i in 0..gd.len() {
                        let g = gd[i];
                        let sig = 1.0 / (1.0 + (-g).exp());
                        let silu_g = g * sig;
                        let dsilu_g = sig * (1.0 + g * (1.0 - sig));
                        grads[gate.0][i] += g_out[i] * ud[i] * dsilu_g;
                        grads[up.0][i] += g_out[i] * silu_g;
                    }
                }
                TapeOp::Embedding {
                    table,
                    indices,
                    dim,
                } => {
                    let dim = *dim;
                    for (pos, &tok) in indices.iter().enumerate() {
                        let g_row = &g_out[pos * dim..(pos + 1) * dim];
                        let dst = &mut grads[table.0][tok * dim..(tok + 1) * dim];
                        for (d, &gv) in dst.iter_mut().zip(g_row.iter()) {
                            *d += gv;
                        }
                    }
                }
                TapeOp::CausalAttn {
                    q,
                    k,
                    v,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    probs,
                } => {
                    let (t, nh, nkvh, hd) = (*seq_len, *n_heads, *n_kv_heads, *head_dim);
                    let q_dim = nh * hd;
                    let kv_dim = nkvh * hd;
                    let group_size = nh / nkvh;
                    let scale = 1.0 / (hd as f32).sqrt();
                    let qd = &self.nodes[q.0].data;
                    let kd = &self.nodes[k.0].data;
                    let vd = &self.nodes[v.0].data;

                    for h in 0..nh {
                        let kvh = h / group_size;
                        for i in 0..t {
                            let p_off = (h * t + i) * t;
                            let o_off = i * q_dim + h * hd;
                            let mut dp = vec![0.0f32; i + 1];
                            let mut dot_dp_p = 0.0f32;
                            for j in 0..=i {
                                let p = probs[p_off + j];
                                let v_off = j * kv_dim + kvh * hd;
                                let mut s = 0.0f32;
                                for d in 0..hd {
                                    let go = g_out[o_off + d];
                                    grads[v.0][v_off + d] += p * go;
                                    s += go * vd[v_off + d];
                                }
                                dp[j] = s;
                                dot_dp_p += p * s;
                            }
                            let q_off = i * q_dim + h * hd;
                            for j in 0..=i {
                                let p = probs[p_off + j];
                                let ds = p * (dp[j] - dot_dp_p) * scale;
                                let k_off = j * kv_dim + kvh * hd;
                                for d in 0..hd {
                                    grads[q.0][q_off + d] += ds * kd[k_off + d];
                                    grads[k.0][k_off + d] += ds * qd[q_off + d];
                                }
                            }
                        }
                    }
                }
                TapeOp::CrossEntropy {
                    logits,
                    targets,
                    probs,
                    vocab,
                } => {
                    let t = targets.len();
                    let scale = g_out[0] / (t.max(1) as f32);
                    for i in 0..t {
                        let tgt = targets[i];
                        for c in 0..*vocab {
                            let p = probs[i * vocab + c];
                            let y = if c == tgt { 1.0 } else { 0.0 };
                            grads[logits.0][i * vocab + c] += (p - y) * scale;
                        }
                    }
                }
                TapeOp::Mean { x } => {
                    let s = g_out[0] / (grads[x.0].len().max(1) as f32);
                    for gx in &mut grads[x.0] {
                        *gx += s;
                    }
                }
            }
        }
        grads
    }
}
