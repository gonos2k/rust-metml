//! Eager Reverse-Mode Automatic Differentiation Tape (`Tape`, `VarId`) with analytical VJP rules.

use metml_core::{AxiomError, AxiomResult, OnlineSoftmaxAcc};
use metml_hal::{matmul_f32, rmsnorm_f32, silu_f32, softmax_row_f32};
use metml_tensor::{checked_numel, Finite, Tensor};

/// Handle to a differentiable tensor recorded on a `Tape`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarId(pub usize);

#[derive(Debug, Clone)]
enum TapeOp {
    Leaf,
    Add {
        a: VarId,
        b: VarId,
    },
    Sub {
        a: VarId,
        b: VarId,
    },
    Mul {
        a: VarId,
        b: VarId,
    },
    Scale {
        a: VarId,
        s: f32,
    },
    MatMul {
        a: VarId,
        b: VarId,
        m: usize,
        k: usize,
        n: usize,
    },
    RmsNorm {
        x: VarId,
        w: VarId,
        eps: f32,
        cols: usize,
    },
    SiLU {
        x: VarId,
    },
    SwiGLU {
        gate: VarId,
        up: VarId,
    },
    Embedding {
        table: VarId,
        indices: Vec<usize>,
        dim: usize,
    },
    RoPE {
        x: VarId,
        cos: Vec<f32>,
        sin: Vec<f32>,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    },
    SliceCols {
        x: VarId,
        rows: usize,
        in_cols: usize,
        col_start: usize,
        col_end: usize,
    },
    ConcatCols {
        a: VarId,
        b: VarId,
        rows: usize,
        cols_a: usize,
        cols_b: usize,
    },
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
    MseLoss {
        pred: VarId,
        diff: Vec<f32>,
    },
    Mean {
        x: VarId,
    },
}

#[derive(Debug, Clone)]
struct TapeNode {
    data: Vec<f32>,
    shape: Vec<usize>,
    op: TapeOp,
}

/// Dynamic reverse-mode autodiff tape supporting full Transformer / LLM / Frontier DL forward + backward passes.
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

    /// Fallible leaf constructor validating `data.len() == prod(shape)` and finiteness.
    pub fn try_leaf_vec(&mut self, data: Vec<f32>, shape: Vec<usize>) -> AxiomResult<VarId> {
        let numel = checked_numel(&shape)?;
        if data.len() != numel {
            return Err(AxiomError::ShapeMismatch {
                expected: vec![numel],
                actual: vec![data.len()],
            });
        }
        for (idx, &v) in data.iter().enumerate() {
            if !v.is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: idx,
                    detail: format!("non-finite leaf value {v} on Tape"),
                });
            }
        }
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data,
            shape,
            op: TapeOp::Leaf,
        });
        Ok(id)
    }

    /// Construct a leaf variable from `data` and `shape` (panics if `data.len() != prod(shape)`).
    pub fn leaf_vec(&mut self, data: Vec<f32>, shape: Vec<usize>) -> VarId {
        let numel = checked_numel(&shape).expect("Tape::leaf_vec shape overflow");
        assert_eq!(
            data.len(),
            numel,
            "Tape::leaf_vec length {} != shape {shape:?} product {numel}",
            data.len()
        );
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data,
            shape,
            op: TapeOp::Leaf,
        });
        id
    }

    #[inline]
    fn get_node(&self, id: VarId) -> AxiomResult<&TapeNode> {
        self.nodes.get(id.0).ok_or_else(|| {
            AxiomError::InvalidArgument(format!(
                "Tape VarId({}) out of bounds for tape with {} nodes",
                id.0,
                self.nodes.len()
            ))
        })
    }

    pub fn value(&self, id: VarId) -> &[f32] {
        &self.nodes[id.0].data
    }

    pub fn shape(&self, id: VarId) -> &[usize] {
        &self.nodes[id.0].shape
    }

    pub fn tensor(&self, id: VarId) -> AxiomResult<Tensor<Finite>> {
        let node = self.get_node(id)?;
        Tensor::<Finite>::from_vec(node.data.clone(), node.shape.clone())
    }

    pub fn add(&mut self, a: VarId, b: VarId) -> AxiomResult<VarId> {
        let (sa, out) = {
            let na = self.get_node(a)?;
            let nb = self.get_node(b)?;
            let sa = na.shape.clone();
            let sb = &nb.shape;
            let out = if &sa == sb {
                na.data
                    .iter()
                    .zip(nb.data.iter())
                    .map(|(&x, &y)| x + y)
                    .collect()
            } else if sa.len() == 2 && sb.len() == 1 && sa[1] == sb[0] {
                let cols = sa[1];
                if cols == 0 {
                    Vec::new()
                } else {
                    let mut v = Vec::with_capacity(na.data.len());
                    for row in na.data.chunks(cols) {
                        for (&x, &y) in row.iter().zip(nb.data.iter()) {
                            v.push(x + y);
                        }
                    }
                    v
                }
            } else {
                return Err(AxiomError::ShapeMismatch {
                    expected: sa,
                    actual: sb.clone(),
                });
            };
            (sa, out)
        };
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: sa,
            op: TapeOp::Add { a, b },
        });
        Ok(id)
    }

    pub fn sub(&mut self, a: VarId, b: VarId) -> AxiomResult<VarId> {
        let (sa, out) = {
            let na = self.get_node(a)?;
            let nb = self.get_node(b)?;
            let sa = na.shape.clone();
            let sb = &nb.shape;
            let out = if &sa == sb {
                na.data
                    .iter()
                    .zip(nb.data.iter())
                    .map(|(&x, &y)| x - y)
                    .collect()
            } else if sa.len() == 2 && sb.len() == 1 && sa[1] == sb[0] {
                let cols = sa[1];
                if cols == 0 {
                    Vec::new()
                } else {
                    let mut v = Vec::with_capacity(na.data.len());
                    for row in na.data.chunks(cols) {
                        for (&x, &y) in row.iter().zip(nb.data.iter()) {
                            v.push(x - y);
                        }
                    }
                    v
                }
            } else {
                return Err(AxiomError::ShapeMismatch {
                    expected: sa,
                    actual: sb.clone(),
                });
            };
            (sa, out)
        };
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: sa,
            op: TapeOp::Sub { a, b },
        });
        Ok(id)
    }

    pub fn mul(&mut self, a: VarId, b: VarId) -> AxiomResult<VarId> {
        let (sa, out) = {
            let na = self.get_node(a)?;
            let nb = self.get_node(b)?;
            let sa = na.shape.clone();
            if sa != nb.shape {
                return Err(AxiomError::ShapeMismatch {
                    expected: sa,
                    actual: nb.shape.clone(),
                });
            }
            let out: Vec<f32> = na
                .data
                .iter()
                .zip(nb.data.iter())
                .map(|(&x, &y)| x * y)
                .collect();
            (sa, out)
        };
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

    /// 2D Matrix multiplication `C[m, n] = A[m, k] @ B[k, n]` via `metml-hal` AVX-512F / AVX2+FMA GEMM.
    pub fn matmul(&mut self, a: VarId, b: VarId) -> AxiomResult<VarId> {
        let (m, k, n, out) = {
            let na = self.get_node(a)?;
            let nb = self.get_node(b)?;
            let sa = &na.shape;
            let sb = &nb.shape;
            if sa.len() != 2 || sb.len() != 2 || sa[1] != sb[0] {
                return Err(AxiomError::ShapeMismatch {
                    expected: sa.clone(),
                    actual: sb.clone(),
                });
            }
            let (m, k, n) = (sa[0], sa[1], sb[1]);
            let mn = checked_numel(&[m, n])?;
            let mut out = vec![0.0f32; mn];
            matmul_f32(&na.data, &nb.data, &mut out, m, k, n);
            (m, k, n, out)
        };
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
        let (sx, cols, out) = {
            let nx = self.get_node(x)?;
            let nw = self.get_node(w)?;
            let sx = nx.shape.clone();
            let sw = &nw.shape;
            if sx.is_empty() || sw.len() != 1 || sw[0] == 0 || sx.last() != Some(&sw[0]) {
                return Err(AxiomError::ShapeMismatch {
                    expected: vec![*sx.last().unwrap_or(&0)],
                    actual: sw.clone(),
                });
            }
            if !eps.is_finite() || eps <= 0.0 {
                return Err(AxiomError::InvalidArgument(format!(
                    "Tape::rmsnorm eps must be finite and > 0, got {eps}"
                )));
            }
            let cols = sw[0];
            let mut out = vec![0.0f32; nx.data.len()];
            for (xr, or) in nx.data.chunks(cols).zip(out.chunks_mut(cols)) {
                rmsnorm_f32(xr, &nw.data, or, eps);
            }
            (sx, cols, out)
        };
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
        let (sg, out) = {
            let ng = self.get_node(gate)?;
            let nu = self.get_node(up)?;
            let sg = ng.shape.clone();
            if sg != nu.shape {
                return Err(AxiomError::ShapeMismatch {
                    expected: sg,
                    actual: nu.shape.clone(),
                });
            }
            let out: Vec<f32> = ng
                .data
                .iter()
                .zip(nu.data.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            (sg, out)
        };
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
        let (dim, out) = {
            let nt = self.get_node(table)?;
            let st = &nt.shape;
            if st.len() != 2 {
                return Err(AxiomError::InvalidRank {
                    expected: 2,
                    actual: st.len(),
                });
            }
            let (vocab, dim) = (st[0], st[1]);
            let total = checked_numel(&[indices.len(), dim])?;
            let mut out = Vec::with_capacity(total);
            for &tok in indices {
                if tok >= vocab {
                    return Err(AxiomError::InvalidArgument(format!(
                        "token id {tok} >= vocab {vocab}"
                    )));
                }
                out.extend_from_slice(&nt.data[tok * dim..(tok + 1) * dim]);
            }
            (dim, out)
        };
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

    /// Differentiable Rotary Position Embedding (RoPE) on 2D `[seq_len, n_heads * head_dim]`
    /// using precomputed `(cos_table, sin_table)` slices with `[max_pos, head_dim / 2]` layout.
    pub fn rope(
        &mut self,
        x: VarId,
        cos_table: &[f32],
        sin_table: &[f32],
        n_heads: usize,
        head_dim: usize,
        start_pos: usize,
    ) -> AxiomResult<VarId> {
        let (seq_len, total_dim, cos_slice, sin_slice, out) = {
            let nx = self.get_node(x)?;
            let sx = &nx.shape;
            if sx.len() != 2 {
                return Err(AxiomError::InvalidRank {
                    expected: 2,
                    actual: sx.len(),
                });
            }
            if n_heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
                return Err(AxiomError::InvalidArgument(format!(
                    "Tape::rope requires n_heads > 0 and non-zero even head_dim (got n_heads={n_heads}, head_dim={head_dim})"
                )));
            }
            let total_dim = n_heads
                .checked_mul(head_dim)
                .ok_or_else(|| AxiomError::InvalidArgument("rope dim overflow".to_string()))?;
            if sx[1] != total_dim {
                return Err(AxiomError::ShapeMismatch {
                    expected: vec![sx[0], total_dim],
                    actual: sx.clone(),
                });
            }
            let seq_len = sx[0];
            let half = head_dim / 2;
            let end_pos = start_pos
                .checked_add(seq_len)
                .ok_or_else(|| AxiomError::InvalidArgument("rope pos overflow".to_string()))?;
            let needed = end_pos
                .checked_mul(half)
                .ok_or_else(|| AxiomError::InvalidArgument("rope table overflow".to_string()))?;
            if cos_table.len() < needed || sin_table.len() < needed {
                return Err(AxiomError::InvalidArgument(format!(
                    "Tape::rope cos/sin table length ({}/{}) < required {needed} for end_pos={end_pos}, half={half}",
                    cos_table.len(),
                    sin_table.len()
                )));
            }

            let start_off = start_pos * half;
            let cos_slice = cos_table[start_off..needed].to_vec();
            let sin_slice = sin_table[start_off..needed].to_vec();

            let xd = &nx.data;
            let mut out = vec![0.0f32; xd.len()];
            for t in 0..seq_len {
                let cs_off = t * half;
                for h in 0..n_heads {
                    let base = t * total_dim + h * head_dim;
                    for i in 0..half {
                        let x0 = xd[base + 2 * i];
                        let x1 = xd[base + 2 * i + 1];
                        let c = cos_slice[cs_off + i];
                        let s = sin_slice[cs_off + i];
                        out[base + 2 * i] = x0 * c - x1 * s;
                        out[base + 2 * i + 1] = x0 * s + x1 * c;
                    }
                }
            }
            (seq_len, total_dim, cos_slice, sin_slice, out)
        };

        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: vec![seq_len, total_dim],
            op: TapeOp::RoPE {
                x,
                cos: cos_slice,
                sin: sin_slice,
                seq_len,
                n_heads,
                head_dim,
            },
        });
        Ok(id)
    }

    /// Differentiable column slice `x[:, col_start..col_end]` on a 2D `[rows, cols]` variable.
    pub fn slice_cols(&mut self, x: VarId, col_start: usize, col_end: usize) -> AxiomResult<VarId> {
        let (rows, in_cols, out_cols, out) = {
            let nx = self.get_node(x)?;
            let sx = &nx.shape;
            if sx.len() != 2 {
                return Err(AxiomError::InvalidRank {
                    expected: 2,
                    actual: sx.len(),
                });
            }
            let (rows, in_cols) = (sx[0], sx[1]);
            if col_start > col_end || col_end > in_cols {
                return Err(AxiomError::InvalidArgument(format!(
                    "Tape::slice_cols [{col_start}..{col_end}) out of bounds for cols={in_cols}"
                )));
            }
            let out_cols = col_end - col_start;
            let mut out = Vec::with_capacity(rows * out_cols);
            for r in 0..rows {
                let base = r * in_cols;
                out.extend_from_slice(&nx.data[base + col_start..base + col_end]);
            }
            (rows, in_cols, out_cols, out)
        };
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: vec![rows, out_cols],
            op: TapeOp::SliceCols {
                x,
                rows,
                in_cols,
                col_start,
                col_end,
            },
        });
        Ok(id)
    }

    /// Differentiable column concatenation `[a | b]` on two 2D `[rows, cols_a]` and `[rows, cols_b]` variables.
    pub fn concat_cols(&mut self, a: VarId, b: VarId) -> AxiomResult<VarId> {
        let (rows, cols_a, cols_b, out_cols, out) = {
            let na = self.get_node(a)?;
            let nb = self.get_node(b)?;
            let sa = &na.shape;
            let sb = &nb.shape;
            if sa.len() != 2 || sb.len() != 2 || sa[0] != sb[0] {
                return Err(AxiomError::ShapeMismatch {
                    expected: sa.clone(),
                    actual: sb.clone(),
                });
            }
            let (rows, cols_a, cols_b) = (sa[0], sa[1], sb[1]);
            let out_cols = cols_a
                .checked_add(cols_b)
                .ok_or_else(|| AxiomError::InvalidArgument("concat_cols overflow".to_string()))?;
            let total = checked_numel(&[rows, out_cols])?;
            let mut out = Vec::with_capacity(total);
            for r in 0..rows {
                out.extend_from_slice(&na.data[r * cols_a..(r + 1) * cols_a]);
                out.extend_from_slice(&nb.data[r * cols_b..(r + 1) * cols_b]);
            }
            (rows, cols_a, cols_b, out_cols, out)
        };
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: out,
            shape: vec![rows, out_cols],
            op: TapeOp::ConcatCols {
                a,
                b,
                rows,
                cols_a,
                cols_b,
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
        let (seq_len, q_dim, probs, out) = {
            let nq = self.get_node(q)?;
            let nk = self.get_node(k)?;
            let nv = self.get_node(v)?;
            if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || !n_heads.is_multiple_of(n_kv_heads) {
                return Err(AxiomError::InvalidArgument(format!(
                    "invalid GQA head geometry: n_heads={n_heads}, n_kv_heads={n_kv_heads}, head_dim={head_dim}"
                )));
            }
            let sq = &nq.shape;
            let sk = &nk.shape;
            let sv = &nv.shape;
            if sq.len() != 2 || sk.len() != 2 || sv.len() != 2 {
                return Err(AxiomError::InvalidRank {
                    expected: 2,
                    actual: sq.len(),
                });
            }
            let seq_len = sq[0];
            let q_dim = n_heads
                .checked_mul(head_dim)
                .ok_or_else(|| AxiomError::InvalidArgument("q_dim overflow".to_string()))?;
            let kv_dim = n_kv_heads
                .checked_mul(head_dim)
                .ok_or_else(|| AxiomError::InvalidArgument("kv_dim overflow".to_string()))?;
            if sq[1] != q_dim {
                return Err(AxiomError::ShapeMismatch {
                    expected: vec![seq_len, q_dim],
                    actual: sq.clone(),
                });
            }
            if sk.as_slice() != [seq_len, kv_dim] {
                return Err(AxiomError::ShapeMismatch {
                    expected: vec![seq_len, kv_dim],
                    actual: sk.clone(),
                });
            }
            if sv.as_slice() != [seq_len, kv_dim] {
                return Err(AxiomError::ShapeMismatch {
                    expected: vec![seq_len, kv_dim],
                    actual: sv.clone(),
                });
            }

            let group_size = n_heads / n_kv_heads;
            let scale = 1.0 / (head_dim as f32).sqrt();

            let qd = &nq.data;
            let kd = &nk.data;
            let vd = &nv.data;

            let prob_len = checked_numel(&[n_heads, seq_len, seq_len])?;
            let out_len = checked_numel(&[seq_len, q_dim])?;
            let mut probs = vec![0.0f32; prob_len];
            let mut out = vec![0.0f32; out_len];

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
            (seq_len, q_dim, probs, out)
        };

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

    /// Numerically exact LogSumExp Cross-Entropy loss over `[T, vocab]` logits and `targets[T]`
    /// (zero forward-backward derivative clamping mismatch).
    pub fn cross_entropy(&mut self, logits: VarId, targets: &[usize]) -> AxiomResult<VarId> {
        let (vocab, probs, mean_loss) = {
            let nl = self.get_node(logits)?;
            let sl = &nl.shape;
            if sl.len() != 2 || sl[0] != targets.len() {
                return Err(AxiomError::ShapeMismatch {
                    expected: vec![targets.len(), *sl.get(1).unwrap_or(&0)],
                    actual: sl.clone(),
                });
            }
            let (t, vocab) = (sl[0], sl[1]);
            if t == 0 || vocab == 0 {
                return Err(AxiomError::InvalidArgument(
                    "Tape::cross_entropy requires non-empty batch/sequence and vocab > 0".to_string(),
                ));
            }
            let mut probs = vec![0.0f32; t * vocab];
            let mut loss_sum = 0.0f64;
            for (i, &tgt) in targets.iter().enumerate() {
                if tgt >= vocab {
                    return Err(AxiomError::InvalidArgument(format!(
                        "target {tgt} >= vocab {vocab}"
                    )));
                }
                let row = &nl.data[i * vocab..(i + 1) * vocab];
                let p_row = &mut probs[i * vocab..(i + 1) * vocab];
                softmax_row_f32(row, p_row);
                let mut acc = OnlineSoftmaxAcc::new();
                for &v in row {
                    acc.update(v);
                }
                let lse = acc.log_sum_exp() as f64;
                loss_sum += lse - (row[tgt] as f64);
            }
            let mean_loss = (loss_sum / (t as f64)) as f32;
            (vocab, probs, mean_loss)
        };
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

    /// Mean Squared Error loss `mean((pred - target)^2)` against a target slice.
    pub fn mse_loss(&mut self, pred: VarId, target: &[f32]) -> AxiomResult<VarId> {
        let (diff, loss) = {
            let np = self.get_node(pred)?;
            let pd = &np.data;
            if pd.len() != target.len() || pd.is_empty() {
                return Err(AxiomError::ShapeMismatch {
                    expected: vec![pd.len()],
                    actual: vec![target.len()],
                });
            }
            let mut diff = Vec::with_capacity(pd.len());
            let mut sq_sum = 0.0f64;
            for (&p, &t) in pd.iter().zip(target.iter()) {
                let d = p - t;
                diff.push(d);
                sq_sum += (d as f64) * (d as f64);
            }
            let loss = (sq_sum / (pd.len() as f64)) as f32;
            (diff, loss)
        };
        let id = VarId(self.nodes.len());
        self.nodes.push(TapeNode {
            data: vec![loss],
            shape: vec![1],
            op: TapeOp::MseLoss { pred, diff },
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
        assert_eq!(
            self.nodes[loss.0].data.len(),
            1,
            "Tape::backward requires a 1-element scalar loss node (got shape {:?})",
            self.nodes[loss.0].shape
        );
        let mut grads: Vec<Vec<f32>> = self
            .nodes
            .iter()
            .map(|n| vec![0.0f32; n.data.len()])
            .collect();
        grads[loss.0][0] = 1.0;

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
                    } else if !grads[b.0].is_empty() {
                        let cols = grads[b.0].len();
                        for row in g_out.chunks(cols) {
                            for (gb, &go) in grads[b.0].iter_mut().zip(row.iter()) {
                                *gb += go;
                            }
                        }
                    }
                }
                TapeOp::Sub { a, b } => {
                    for (ga, &go) in grads[a.0].iter_mut().zip(g_out.iter()) {
                        *ga += go;
                    }
                    if grads[b.0].len() == g_out.len() {
                        for (gb, &go) in grads[b.0].iter_mut().zip(g_out.iter()) {
                            *gb -= go;
                        }
                    } else if !grads[b.0].is_empty() {
                        let cols = grads[b.0].len();
                        for row in g_out.chunks(cols) {
                            for (gb, &go) in grads[b.0].iter_mut().zip(row.iter()) {
                                *gb -= go;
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
                            let dx = inv_rms
                                * ((gor[j] as f64) * (wd[j] as f64) - (xr[j] as f64) * coeff);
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
                TapeOp::RoPE {
                    x,
                    cos,
                    sin,
                    seq_len,
                    n_heads,
                    head_dim,
                } => {
                    // Exact orthogonal transpose VJP: R(theta)^T = R(-theta)
                    let (t_len, nh, hd) = (*seq_len, *n_heads, *head_dim);
                    let total_dim = nh * hd;
                    let half = hd / 2;
                    let gx = &mut grads[x.0];
                    for t in 0..t_len {
                        let cs_off = t * half;
                        for h in 0..nh {
                            let base = t * total_dim + h * hd;
                            for i in 0..half {
                                let dy0 = g_out[base + 2 * i];
                                let dy1 = g_out[base + 2 * i + 1];
                                let c = cos[cs_off + i];
                                let s = sin[cs_off + i];
                                gx[base + 2 * i] += dy0 * c + dy1 * s;
                                gx[base + 2 * i + 1] += -dy0 * s + dy1 * c;
                            }
                        }
                    }
                }
                TapeOp::SliceCols {
                    x,
                    rows,
                    in_cols,
                    col_start,
                    col_end,
                } => {
                    let out_cols = *col_end - *col_start;
                    let gx = &mut grads[x.0];
                    for r in 0..*rows {
                        let dst = &mut gx[r * in_cols + col_start..r * in_cols + col_end];
                        let src = &g_out[r * out_cols..(r + 1) * out_cols];
                        for (d, &sv) in dst.iter_mut().zip(src.iter()) {
                            *d += sv;
                        }
                    }
                }
                TapeOp::ConcatCols {
                    a,
                    b,
                    rows,
                    cols_a,
                    cols_b,
                } => {
                    let out_cols = *cols_a + *cols_b;
                    for r in 0..*rows {
                        let src_a = &g_out[r * out_cols..r * out_cols + cols_a];
                        let src_b = &g_out[r * out_cols + cols_a..(r + 1) * out_cols];
                        for (da, &sv) in grads[a.0][r * cols_a..(r + 1) * cols_a]
                            .iter_mut()
                            .zip(src_a.iter())
                        {
                            *da += sv;
                        }
                        for (db, &sv) in grads[b.0][r * cols_b..(r + 1) * cols_b]
                            .iter_mut()
                            .zip(src_b.iter())
                        {
                            *db += sv;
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
                            for (j, dp_slot) in dp.iter_mut().enumerate() {
                                let p = probs[p_off + j];
                                let v_off = j * kv_dim + kvh * hd;
                                let mut s = 0.0f32;
                                for d in 0..hd {
                                    let go = g_out[o_off + d];
                                    grads[v.0][v_off + d] += p * go;
                                    s += go * vd[v_off + d];
                                }
                                *dp_slot = s;
                                dot_dp_p += p * s;
                            }
                            let q_off = i * q_dim + h * hd;
                            for (j, &dp_j) in dp.iter().enumerate() {
                                let p = probs[p_off + j];
                                let ds = p * (dp_j - dot_dp_p) * scale;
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
                    for (i, &tgt) in targets.iter().enumerate() {
                        for c in 0..*vocab {
                            let p = probs[i * vocab + c];
                            let y = if c == tgt { 1.0 } else { 0.0 };
                            grads[logits.0][i * vocab + c] += (p - y) * scale;
                        }
                    }
                }
                TapeOp::MseLoss { pred, diff } => {
                    let scale = 2.0 * g_out[0] / (diff.len().max(1) as f32);
                    for (gp, &d) in grads[pred.0].iter_mut().zip(diff.iter()) {
                        *gp += d * scale;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::GradientChecker;

    #[test]
    fn cross_entropy_extreme_logits_and_gqa_validation_work() {
        // H-NUM-04a: extreme negative target logit (`-60.0` vs `+20.0`) must match numerical derivative without `1e-12` clamp freeze!
        let logits_init = vec![20.0f32, -60.0, 5.0];
        let eval = |lv: &[f32]| -> (f64, Vec<f32>) {
            let mut tape = Tape::new();
            let l = tape.leaf_vec(lv.to_vec(), vec![1, 3]);
            let loss = tape.cross_entropy(l, &[1]).unwrap();
            let grads = tape.backward(loss);
            (tape.value(loss)[0] as f64, grads[l.0].clone())
        };
        let (_, ana) = eval(&logits_init);
        let rep = GradientChecker {
            eps: 1e-2,
            tol: 1e-3,
        }
        .check(&logits_init, &ana, |p| eval(p).0);
        assert!(
            rep.passed,
            "extreme cross_entropy VJP mismatch: abs={}, rel={}",
            rep.max_abs_err, rep.max_rel_err
        );

        // H-NUM-04b: invalid GQA head geometry (`n_kv_heads = 0` or `n_heads % n_kv_heads != 0`) must return clean `Err`!
        let mut tape = Tape::new();
        let q = tape.leaf_vec(vec![0.1; 8], vec![2, 4]);
        assert!(tape.causal_gqa_attention(q, q, q, 2, 0, 2).is_err());
        assert!(tape.causal_gqa_attention(q, q, q, 3, 2, 2).is_err());
    }

    #[test]
    fn adversarial_out_of_bounds_var_id_and_zero_eps_rmsnorm_return_err() {
        let mut tape = Tape::new();
        let x = tape.leaf_vec(vec![0.0; 4], vec![1, 4]);
        let w = tape.leaf_vec(vec![1.0; 4], vec![4]);
        let oob = VarId(999);

        assert!(matches!(
            tape.tensor(oob),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.add(x, oob),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.sub(oob, x),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.mul(x, oob),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.matmul(x, oob),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.rmsnorm(oob, w, 1e-5),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.swiglu(x, oob),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.embedding(oob, &[0]),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.rope(oob, &[1.0, 1.0], &[0.0, 0.0], 1, 4, 0),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.slice_cols(oob, 0, 2),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.concat_cols(x, oob),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.causal_gqa_attention(oob, x, x, 1, 1, 4),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.cross_entropy(oob, &[0]),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.mse_loss(oob, &[0.0; 4]),
            Err(AxiomError::InvalidArgument(_))
        ));

        // [II-M12] eps == 0.0, negative eps, and NaN/Inf eps must be rejected in Tape::rmsnorm
        assert!(matches!(
            tape.rmsnorm(x, w, 0.0),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.rmsnorm(x, w, -1e-5),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.rmsnorm(x, w, f32::NAN),
            Err(AxiomError::InvalidArgument(_))
        ));
        assert!(matches!(
            tape.rmsnorm(x, w, f32::INFINITY),
            Err(AxiomError::InvalidArgument(_))
        ));
    }
}
