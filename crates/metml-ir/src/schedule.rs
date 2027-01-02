//! Unified `TileSchedule` lowering: execute fused SSA graphs on CPU or emit topological multi-stage,
//! 2D register-tiled `(TM, TN)` CUDA, WGSL, Metal, and HIP kernels covering 100% of every `BM x BN` tile.

use crate::graph::{IrGraph, IrNode, OpKind};
use metml_core::{AxiomError, AxiomResult};
use metml_hal::DeviceCapabilities;
use metml_tensor::{Finite, Tensor};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Target backend for `TileSchedule` code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodegenTarget {
    Cuda,
    Wgsl,
    Metal,
    Hip,
}

/// Hardware-agnostic hierarchical tile & shared-memory swizzle schedule (CuTe/Triton inspired).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileSchedule {
    pub block_m: usize,
    pub block_n: usize,
    pub block_k: usize,
    pub threads_per_block: usize,
    pub swizzle_xor_bits: usize,
    pub double_buffer_stages: usize,
}

impl TileSchedule {
    /// Auto-derive a bank-conflict-free tile schedule from `DeviceCapabilities`.
    pub fn from_capabilities(caps: &DeviceCapabilities) -> Self {
        if caps.shared_mem_bytes >= 96 * 1024 && caps.supports_tensor_cores {
            Self {
                block_m: 128,
                block_n: 128,
                block_k: 32,
                threads_per_block: 256,
                swizzle_xor_bits: 3,
                double_buffer_stages: 3,
            }
        } else if caps.shared_mem_bytes >= 32 * 1024 {
            Self {
                block_m: 64,
                block_n: 64,
                block_k: 32,
                threads_per_block: 128,
                swizzle_xor_bits: 3,
                double_buffer_stages: 2,
            }
        } else {
            Self {
                block_m: 32,
                block_n: 32,
                block_k: 16,
                threads_per_block: 64,
                swizzle_xor_bits: 2,
                double_buffer_stages: 1,
            }
        }
    }

    /// Factor `threads_per_block` into `(tx_dim, ty_dim)` and per-thread register tile `(tm, tn)`
    /// such that `tx_dim * ty_dim == threads` and `(ty_dim * tm >= block_m, tx_dim * tn >= block_n)`.
    pub fn thread_and_register_tiling(&self) -> (usize, usize, usize, usize) {
        let bm = self.block_m.max(1);
        let bn = self.block_n.max(1);
        let threads = self.threads_per_block.max(1);

        let mut best_tx = 1usize;
        let mut best_score = usize::MAX;
        let mut d = 1usize;
        while d * d <= threads {
            if threads.is_multiple_of(d) {
                for cand_tx in [d, threads / d] {
                    let cand_ty = threads / cand_tx;
                    let pad_x = cand_tx * bn.div_ceil(cand_tx) - bn;
                    let pad_y = cand_ty * bm.div_ceil(cand_ty) - bm;
                    let aspect_diff = cand_tx.abs_diff(cand_ty);
                    let score = (pad_x + pad_y) * 1024 + aspect_diff;
                    if score < best_score {
                        best_score = score;
                        best_tx = cand_tx;
                    }
                }
            }
            d += 1;
        }
        let tx_dim = best_tx;
        let ty_dim = threads / tx_dim;
        let tm = bm.div_ceil(ty_dim);
        let tn = bn.div_ceil(tx_dim);
        (tx_dim, ty_dim, tm, tn)
    }
}

/// Generated kernel source bundle from a single SSA `IrGraph` + `TileSchedule`.
#[derive(Debug, Clone)]
pub struct CompiledKernel {
    pub target: CodegenTarget,
    pub entry_point: String,
    pub schedule: TileSchedule,
    pub source: String,
}

/// Execute any SSA `IrGraph` (unfused or fused) directly on the AxiomDL CPU HAL.
pub fn execute_cpu(
    graph: &IrGraph,
    inputs: &BTreeMap<String, Tensor<Finite>>,
) -> AxiomResult<Vec<Tensor<Finite>>> {
    let mut values: Vec<Option<Tensor<Finite>>> = vec![None; graph.nodes.len()];
    fn get_val(vals: &[Option<Tensor<Finite>>], id: usize) -> AxiomResult<&Tensor<Finite>> {
        vals.get(id).and_then(|slot| slot.as_ref()).ok_or_else(|| {
            AxiomError::IrError(format!("invalid or unevaluated SSA NodeId({id})"))
        })
    }

    for node in &graph.nodes {
        let val = match &node.op {
            OpKind::Input { name } => {
                let t = inputs
                    .get(name)
                    .cloned()
                    .ok_or_else(|| AxiomError::IrError(format!("missing IR input '{name}'")))?;
                if t.shape() != node.shape.as_slice() {
                    return Err(AxiomError::ShapeMismatch {
                        expected: node.shape.clone(),
                        actual: t.shape().to_vec(),
                    });
                }
                t
            }
            OpKind::MatMul { lhs, rhs } => {
                let a = get_val(&values, lhs.0)?;
                let b = get_val(&values, rhs.0)?;
                a.matmul(b)?
            }
            OpKind::Add { lhs, rhs } => {
                let a = get_val(&values, lhs.0)?;
                let b = get_val(&values, rhs.0)?;
                a.add(b)?
            }
            OpKind::Mul { lhs, rhs } => {
                let a = get_val(&values, lhs.0)?;
                let b = get_val(&values, rhs.0)?;
                a.mul(b)?
            }
            OpKind::SiLU { input } => get_val(&values, input.0)?.silu()?,
            OpKind::RmsNorm {
                input,
                weight,
                eps_bits,
            } => {
                let x = get_val(&values, input.0)?;
                let w = get_val(&values, weight.0)?;
                x.rmsnorm(w, f32::from_bits(*eps_bits))?
            }
            OpKind::Softmax { input } => get_val(&values, input.0)?
                .softmax_last_dim()?
                .into_finite(),
            OpKind::FusedMatMulAddSiLU { lhs, rhs, bias } => {
                let a = get_val(&values, lhs.0)?;
                let b = get_val(&values, rhs.0)?;
                let bias_t = get_val(&values, bias.0)?;
                let mm = a.matmul(b)?;
                if mm.shape().len() != 2 {
                    return Err(AxiomError::IrError(
                        "FusedMatMulAddSiLU expects 2D MatMul result".to_string(),
                    ));
                }
                let m_data = mm.to_vec_f32();
                let b_data = bias_t.to_vec_f32();
                let rows = mm.shape()[0];
                let cols = mm.shape()[1];
                let is_2d_bias = bias_t.shape() == [rows, cols];
                let is_1d_bias = bias_t.shape() == [cols];
                if !is_2d_bias && !is_1d_bias {
                    return Err(AxiomError::ShapeMismatch {
                        expected: mm.shape().to_vec(),
                        actual: bias_t.shape().to_vec(),
                    });
                }
                let mut out = vec![0.0f32; m_data.len()];
                if cols > 0 {
                    for (r_idx, (mr, or)) in
                        m_data.chunks(cols).zip(out.chunks_mut(cols)).enumerate()
                    {
                        for j in 0..cols {
                            let bv = if is_2d_bias {
                                b_data[r_idx * cols + j]
                            } else {
                                b_data[j]
                            };
                            let v = mr[j] + bv;
                            or[j] = v / (1.0 + (-v).exp());
                        }
                    }
                }
                Tensor::<Finite>::from_vec(out, mm.shape().to_vec())?
            }
            OpKind::FusedResidualRmsNorm {
                x,
                residual,
                weight,
                eps_bits,
            } => {
                let xv = get_val(&values, x.0)?;
                let rv = get_val(&values, residual.0)?;
                let wv = get_val(&values, weight.0)?;
                if xv.shape() != rv.shape() {
                    return Err(AxiomError::ShapeMismatch {
                        expected: xv.shape().to_vec(),
                        actual: rv.shape().to_vec(),
                    });
                }
                let cols = wv.shape().first().copied().unwrap_or(0);
                if cols == 0 || wv.rank() != 1 || xv.shape().last() != Some(&cols) {
                    return Err(AxiomError::ShapeMismatch {
                        expected: vec![xv.shape().last().copied().unwrap_or(0)],
                        actual: wv.shape().to_vec(),
                    });
                }
                let eps = f32::from_bits(*eps_bits);
                let xd = xv.to_vec_f32();
                let rd = rv.to_vec_f32();
                let wd = wv.to_vec_f32();
                let mut out = vec![0.0f32; xd.len()];
                for ((xr, rr), or) in xd
                    .chunks(cols)
                    .zip(rd.chunks(cols))
                    .zip(out.chunks_mut(cols))
                {
                    let mut sq = 0.0f64;
                    for j in 0..cols {
                        let sum = xr[j] + rr[j];
                        or[j] = sum;
                        sq += (sum as f64) * (sum as f64);
                    }
                    let inv_rms = (1.0 / (sq / cols as f64 + eps.max(0.0) as f64).sqrt()) as f32;
                    for j in 0..cols {
                        or[j] *= inv_rms * wd[j];
                    }
                }
                Tensor::<Finite>::from_vec(out, xv.shape().to_vec())?
            }
            OpKind::FusedSwiGLU { gate, up } => {
                let gt = get_val(&values, gate.0)?;
                let ut = get_val(&values, up.0)?;
                if gt.shape() != ut.shape() {
                    return Err(AxiomError::ShapeMismatch {
                        expected: gt.shape().to_vec(),
                        actual: ut.shape().to_vec(),
                    });
                }
                let gd = gt.to_vec_f32();
                let ud = ut.to_vec_f32();
                let out: Vec<f32> = gd
                    .iter()
                    .zip(ud.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                Tensor::<Finite>::from_vec(out, node.shape.clone())?
            }
        };
        let Some(slot) = values.get_mut(node.id.0) else {
            return Err(AxiomError::IrError(format!(
                "SSA NodeId({}) out of bounds for graph of {} nodes",
                node.id.0,
                graph.nodes.len()
            )));
        };
        if slot.is_some() {
            return Err(AxiomError::IrError(format!(
                "duplicate SSA definition for NodeId({})",
                node.id.0
            )));
        }
        *slot = Some(val);
    }

    graph
        .outputs
        .iter()
        .map(|o| get_val(&values, o.0).cloned())
        .collect()
}

fn sanitize_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len().max(1));
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}

fn node_var_name(graph: &IrGraph, id: usize) -> String {
    match graph.nodes.get(id).map(|n| &n.op) {
        Some(OpKind::Input { name }) => format!("in_{}", sanitize_ident(name)),
        _ => format!("v{id}"),
    }
}

fn node_rank(graph: &IrGraph, id: usize) -> usize {
    graph.nodes.get(id).map_or(0, |n| n.shape.len())
}

fn op_tag_name(op: &OpKind) -> &'static str {
    match op {
        OpKind::Input { .. } => "Input",
        OpKind::MatMul { .. } => "MatMul",
        OpKind::Add { .. } => "Add",
        OpKind::Mul { .. } => "Mul",
        OpKind::SiLU { .. } => "SiLU",
        OpKind::RmsNorm { .. } => "RmsNorm",
        OpKind::Softmax { .. } => "Softmax",
        OpKind::FusedMatMulAddSiLU { .. } => "FusedMatMulAddSiLU",
        OpKind::FusedResidualRmsNorm { .. } => "FusedResidualRmsNorm",
        OpKind::FusedSwiGLU { .. } => "FusedSwiGLU",
    }
}

/// Lower a fused SSA `IrGraph` + `TileSchedule` into target-native kernel source code
/// (CUDA NVRTC, WGSL Vulkan/WebGPU, Metal MSL, or ROCm HIP).
///
/// Every non-input SSA node in `graph.nodes` is lowered in topological order into a valid kernel stage,
/// and all GEMM stages (`MatMul`, `FusedMatMulAddSiLU`) use cooperative strided shared-memory loading
/// plus 2D `(TM, TN)` register micro-tiling so `threads_per_block` covers 100% of the `BM x BN` tile.
pub fn lower_to_target(
    graph: &IrGraph,
    schedule: TileSchedule,
    target: CodegenTarget,
) -> CompiledKernel {
    let entry_point = "axiom_fused_tile_kernel".to_string();
    let compute_nodes: Vec<&IrNode> = graph
        .nodes
        .iter()
        .filter(|n| !matches!(n.op, OpKind::Input { .. }))
        .collect();

    let source = match target {
        CodegenTarget::Cuda | CodegenTarget::Hip => {
            lower_cuda_or_hip(graph, &compute_nodes, schedule, target, &entry_point)
        }
        CodegenTarget::Wgsl => lower_wgsl(graph, &compute_nodes, schedule, &entry_point),
        CodegenTarget::Metal => lower_metal(graph, &compute_nodes, schedule, &entry_point),
    };

    CompiledKernel {
        target,
        entry_point,
        schedule,
        source,
    }
}

fn lower_cuda_or_hip(
    graph: &IrGraph,
    compute_nodes: &[&IrNode],
    schedule: TileSchedule,
    target: CodegenTarget,
    entry_point: &str,
) -> String {
    let (tx_dim, ty_dim, tm, tn) = schedule.thread_and_register_tiling();
    let bm = schedule.block_m.max(1);
    let bn = schedule.block_n.max(1);
    let bk = schedule.block_k.max(1);
    let threads = tx_dim * ty_dim;
    let red_start = threads.next_power_of_two() / 2;
    let swz = schedule
        .swizzle_xor_bits
        .min(5)
        .min(bk.trailing_zeros() as usize);

    let mut s = String::new();
    if target == CodegenTarget::Hip {
        let _ = writeln!(s, "#include <hip/hip_runtime.h>");
    } else {
        let _ = writeln!(
            s,
            "// Target: CUDA NVRTC (PTX) — Topological Multi-Stage 2D Register-Tiled Lowering"
        );
    }
    let _ = writeln!(
        s,
        "// TileSchedule: BM={bm}, BN={bn}, BK={bk}, threads={threads} ({tx_dim}x{ty_dim}), reg_tile=({tm}x{tn}), swizzle_xor={swz}, stages={}",
        schedule.double_buffer_stages
    );

    if compute_nodes.is_empty() {
        let _ = writeln!(
            s,
            "extern \"C\" __global__ void {entry_point}(float* __restrict__ out, int N) {{ int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < N) out[i] = out[i]; }}"
        );
        return s;
    }

    for (stage_idx, node) in compute_nodes.iter().enumerate() {
        let is_primary = stage_idx + 1 == compute_nodes.len();
        let fn_name = if is_primary {
            entry_point.to_string()
        } else {
            format!("{entry_point}_stage_{}", node.id.0)
        };
        let out_name = format!("v{}", node.id.0);
        let _ = writeln!(
            s,
            "// Stage {stage_idx} (%{id}): {tag} -> shape={:?} dtype={}",
            node.shape,
            node.dtype,
            id = node.id.0,
            tag = op_tag_name(&node.op)
        );

        match &node.op {
            OpKind::MatMul { lhs, rhs } => {
                let a = node_var_name(graph, lhs.0);
                let b = node_var_name(graph, rhs.0);
                emit_cuda_gemm_stage(
                    &mut s, &fn_name, &a, &b, None, false, &out_name, bm, bn, bk, tx_dim, ty_dim,
                    tm, tn, swz,
                );
            }
            OpKind::FusedMatMulAddSiLU { lhs, rhs, bias } => {
                let a = node_var_name(graph, lhs.0);
                let b = node_var_name(graph, rhs.0);
                let bias_var = node_var_name(graph, bias.0);
                let is_2d = node_rank(graph, bias.0) == 2;
                emit_cuda_gemm_stage(
                    &mut s,
                    &fn_name,
                    &a,
                    &b,
                    Some((&bias_var, is_2d)),
                    true,
                    &out_name,
                    bm,
                    bn,
                    bk,
                    tx_dim,
                    ty_dim,
                    tm,
                    tn,
                    swz,
                );
            }
            OpKind::RmsNorm {
                input,
                weight,
                eps_bits,
            } => {
                let x = node_var_name(graph, input.0);
                let w = node_var_name(graph, weight.0);
                let eps = f32::from_bits(*eps_bits);
                emit_cuda_rmsnorm_stage(&mut s, &fn_name, &x, None, &w, &out_name, eps, threads);
            }
            OpKind::FusedResidualRmsNorm {
                x,
                residual,
                weight,
                eps_bits,
            } => {
                let xv = node_var_name(graph, x.0);
                let rv = node_var_name(graph, residual.0);
                let wv = node_var_name(graph, weight.0);
                let eps = f32::from_bits(*eps_bits);
                emit_cuda_rmsnorm_stage(
                    &mut s,
                    &fn_name,
                    &xv,
                    Some(&rv),
                    &wv,
                    &out_name,
                    eps,
                    threads,
                );
            }
            OpKind::Softmax { input } => {
                let x = node_var_name(graph, input.0);
                let _ = writeln!(
                    s,
                    r#"extern "C" __global__ void {fn_name}(
    const float* __restrict__ {x},
    float* __restrict__ {out_name},
    int rows, int cols
) {{
    __shared__ float s_max[{threads}];
    __shared__ float s_sum[{threads}];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows || cols <= 0) return;
    float local_max = -3.402823466e+38f;
    for (int j = tid; j < cols; j += {threads}) {{
        float v = {x}[row * cols + j];
        local_max = fmaxf(local_max, v);
    }}
    s_max[tid] = local_max;
    __syncthreads();
    for (int stride = {red_start}; stride > 0; stride >>= 1) {{
        if (tid < stride && tid + stride < {threads}) s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
        __syncthreads();
    }}
    float row_max = s_max[0];
    float local_sum = 0.0f;
    for (int j = tid; j < cols; j += {threads}) {{
        local_sum += expf({x}[row * cols + j] - row_max);
    }}
    s_sum[tid] = local_sum;
    __syncthreads();
    for (int stride = {red_start}; stride > 0; stride >>= 1) {{
        if (tid < stride && tid + stride < {threads}) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }}
    float inv_sum = (s_sum[0] > 0.0f) ? (1.0f / s_sum[0]) : 0.0f;
    for (int j = tid; j < cols; j += {threads}) {{
        {out_name}[row * cols + j] = expf({x}[row * cols + j] - row_max) * inv_sum;
    }}
}}"#
                );
            }
            OpKind::Add { lhs, rhs } => {
                let a = node_var_name(graph, lhs.0);
                let b = node_var_name(graph, rhs.0);
                let is_1d = node_rank(graph, lhs.0) == 2 && node_rank(graph, rhs.0) == 1;
                let rhs_idx = if is_1d { "i % cols" } else { "i" };
                let _ = writeln!(
                    s,
                    r#"extern "C" __global__ void {fn_name}(
    const float* __restrict__ {a},
    const float* __restrict__ {b},
    float* __restrict__ {out_name},
    int total, int cols
) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {{ {out_name}[i] = {a}[i] + {b}[{rhs_idx}]; }}
}}"#
                );
            }
            OpKind::Mul { lhs, rhs } => {
                let a = node_var_name(graph, lhs.0);
                let b = node_var_name(graph, rhs.0);
                let is_1d = node_rank(graph, lhs.0) == 2 && node_rank(graph, rhs.0) == 1;
                let rhs_idx = if is_1d { "i % cols" } else { "i" };
                let _ = writeln!(
                    s,
                    r#"extern "C" __global__ void {fn_name}(
    const float* __restrict__ {a},
    const float* __restrict__ {b},
    float* __restrict__ {out_name},
    int total, int cols
) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {{ {out_name}[i] = {a}[i] * {b}[{rhs_idx}]; }}
}}"#
                );
            }
            OpKind::SiLU { input } => {
                let x = node_var_name(graph, input.0);
                let _ = writeln!(
                    s,
                    r#"extern "C" __global__ void {fn_name}(
    const float* __restrict__ {x},
    float* __restrict__ {out_name},
    int total
) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {{ float v = {x}[i]; {out_name}[i] = v / (1.0f + expf(-v)); }}
}}"#
                );
            }
            OpKind::FusedSwiGLU { gate, up } => {
                let g = node_var_name(graph, gate.0);
                let u = node_var_name(graph, up.0);
                let _ = writeln!(
                    s,
                    r#"extern "C" __global__ void {fn_name}(
    const float* __restrict__ {g},
    const float* __restrict__ {u},
    float* __restrict__ {out_name},
    int total
) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {{ float gv = {g}[i]; {out_name}[i] = (gv / (1.0f + expf(-gv))) * {u}[i]; }}
}}"#
                );
            }
            OpKind::Input { .. } => {}
        }
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn emit_cuda_gemm_stage(
    s: &mut String,
    fn_name: &str,
    a_name: &str,
    b_name: &str,
    bias: Option<(&str, bool)>,
    apply_silu: bool,
    out_name: &str,
    bm: usize,
    bn: usize,
    bk: usize,
    tx_dim: usize,
    ty_dim: usize,
    tm: usize,
    tn: usize,
    swz: usize,
) {
    let threads = tx_dim * ty_dim;
    let bias_param = match bias {
        Some((bvar, _)) => format!("    const float* __restrict__ {bvar},\n"),
        None => String::new(),
    };
    let epilogue_expr = match (bias, apply_silu) {
        (Some((bvar, true)), true) => {
            format!("float v = acc[im][jn] + {bvar}[row * N + col]; v = v / (1.0f + expf(-v));")
        }
        (Some((bvar, false)), true) => {
            format!("float v = acc[im][jn] + {bvar}[col]; v = v / (1.0f + expf(-v));")
        }
        (Some((bvar, true)), false) => format!("float v = acc[im][jn] + {bvar}[row * N + col];"),
        (Some((bvar, false)), false) => format!("float v = acc[im][jn] + {bvar}[col];"),
        (None, true) => "float v = acc[im][jn]; v = v / (1.0f + expf(-v));".to_string(),
        (None, false) => "float v = acc[im][jn];".to_string(),
    };

    let _ = writeln!(
        s,
        r#"extern "C" __global__ void {fn_name}(
    const float* __restrict__ {a_name},
    const float* __restrict__ {b_name},
{bias_param}    float* __restrict__ {out_name},
    int M, int N, int K
) {{
    __shared__ float smem_a[{bm}][{bk} + 1];
    __shared__ float smem_b[{bk}][{bn} + 1];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * {tx_dim} + tx;
    const int block_row = blockIdx.y * {bm};
    const int block_col = blockIdx.x * {bn};

    float acc[{tm}][{tn}];
    #pragma unroll
    for (int im = 0; im < {tm}; ++im) {{
        #pragma unroll
        for (int jn = 0; jn < {tn}; ++jn) {{
            acc[im][jn] = 0.0f;
        }}
    }}

    for (int k0 = 0; k0 < K; k0 += {bk}) {{
        for (int idx = tid; idx < {bm} * {bk}; idx += {threads}) {{
            int ar = idx / {bk};
            int ac = idx % {bk};
            int swz_ac = (ac ^ (ar & ((1 << {swz}) - 1))) % {bk};
            int gr = block_row + ar;
            int gc = k0 + ac;
            smem_a[ar][swz_ac] = (gr < M && gc < K) ? {a_name}[gr * K + gc] : 0.0f;
        }}
        for (int idx = tid; idx < {bk} * {bn}; idx += {threads}) {{
            int br = idx / {bn};
            int bc = idx % {bn};
            int gr = k0 + br;
            int gc = block_col + bc;
            smem_b[br][bc] = (gr < K && gc < N) ? {b_name}[gr * N + gc] : 0.0f;
        }}
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < {bk}; ++p) {{
            float a_reg[{tm}];
            float b_reg[{tn}];
            #pragma unroll
            for (int im = 0; im < {tm}; ++im) {{
                int ar = ty * {tm} + im;
                int swz_p = (p ^ (ar & ((1 << {swz}) - 1))) % {bk};
                a_reg[im] = (ar < {bm}) ? smem_a[ar][swz_p] : 0.0f;
            }}
            #pragma unroll
            for (int jn = 0; jn < {tn}; ++jn) {{
                int bc = tx * {tn} + jn;
                b_reg[jn] = (bc < {bn}) ? smem_b[p][bc] : 0.0f;
            }}
            #pragma unroll
            for (int im = 0; im < {tm}; ++im) {{
                #pragma unroll
                for (int jn = 0; jn < {tn}; ++jn) {{
                    acc[im][jn] = fmaf(a_reg[im], b_reg[jn], acc[im][jn]);
                }}
            }}
        }}
        __syncthreads();
    }}

    #pragma unroll
    for (int im = 0; im < {tm}; ++im) {{
        int lr = ty * {tm} + im;
        int row = block_row + lr;
        if (lr < {bm} && row < M) {{
            #pragma unroll
            for (int jn = 0; jn < {tn}; ++jn) {{
                int lc = tx * {tn} + jn;
                int col = block_col + lc;
                if (lc < {bn} && col < N) {{
                    {epilogue_expr}
                    {out_name}[row * N + col] = v;
                }}
            }}
        }}
    }}
}}"#
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_cuda_rmsnorm_stage(
    s: &mut String,
    fn_name: &str,
    x_name: &str,
    residual: Option<&str>,
    w_name: &str,
    out_name: &str,
    eps: f32,
    threads: usize,
) {
    let red_start = threads.next_power_of_two() / 2;
    let (res_param, val_expr) = match residual {
        Some(rv) => (
            format!("    const float* __restrict__ {rv},\n"),
            format!("{x_name}[row * cols + j] + {rv}[row * cols + j]"),
        ),
        None => (String::new(), format!("{x_name}[row * cols + j]")),
    };
    let _ = writeln!(
        s,
        r#"extern "C" __global__ void {fn_name}(
    const float* __restrict__ {x_name},
{res_param}    const float* __restrict__ {w_name},
    float* __restrict__ {out_name},
    int rows, int cols
) {{
    __shared__ float s_sq[{threads}];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows || cols <= 0) return;
    float local_sq = 0.0f;
    for (int j = tid; j < cols; j += {threads}) {{
        float v = {val_expr};
        local_sq = fmaf(v, v, local_sq);
    }}
    s_sq[tid] = local_sq;
    __syncthreads();
    for (int stride = {red_start}; stride > 0; stride >>= 1) {{
        if (tid < stride && tid + stride < {threads}) s_sq[tid] += s_sq[tid + stride];
        __syncthreads();
    }}
    float inv_rms = rsqrtf(s_sq[0] / (float)cols + {eps:.9e}f);
    for (int j = tid; j < cols; j += {threads}) {{
        float v = {val_expr};
        {out_name}[row * cols + j] = v * inv_rms * {w_name}[j];
    }}
}}"#
    );
}

fn lower_wgsl(
    graph: &IrGraph,
    compute_nodes: &[&IrNode],
    schedule: TileSchedule,
    entry_point: &str,
) -> String {
    let (tx_dim, ty_dim, tm, tn) = schedule.thread_and_register_tiling();
    let bm = schedule.block_m.max(1);
    let bn = schedule.block_n.max(1);
    let bk = schedule.block_k.max(1);
    let threads = tx_dim * ty_dim;
    let red_start = threads.next_power_of_two() / 2;
    let swz = schedule
        .swizzle_xor_bits
        .min(5)
        .min(bk.trailing_zeros() as usize);

    let mut s = String::new();
    let _ = writeln!(
        s,
        "// Target: WGSL (Vulkan / WebGPU) — Topological Multi-Stage 2D Register-Tiled Lowering"
    );
    let _ = writeln!(
        s,
        "// TileSchedule: BM={bm}, BN={bn}, BK={bk}, workgroup=({tx_dim}x{ty_dim}), reg_tile=({tm}x{tn}), swizzle_xor={swz}"
    );
    let _ = writeln!(s, "struct Dims {{ M: u32, N: u32, K: u32, total: u32 }};");

    // Emit explicit storage bindings for all graph inputs & stage values
    let mut binding_idx = 0usize;
    for node in &graph.nodes {
        let vname = node_var_name(graph, node.id.0);
        let access = if matches!(node.op, OpKind::Input { .. }) {
            "read"
        } else {
            "read_write"
        };
        let _ = writeln!(
            s,
            "@group(0) @binding({binding_idx}) var<storage, {access}> {vname}: array<f32>;"
        );
        binding_idx += 1;
    }
    let _ = writeln!(
        s,
        "@group(0) @binding({binding_idx}) var<uniform> dims: Dims;\n"
    );

    if compute_nodes.is_empty() {
        let _ = writeln!(
            s,
            "@compute @workgroup_size({threads}, 1, 1)\nfn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{}}"
        );
        return s;
    }

    let _ = writeln!(s, "var<workgroup> tile_a: array<f32, {}>;", bm * bk);
    let _ = writeln!(s, "var<workgroup> tile_b: array<f32, {}>;", bk * bn);
    let _ = writeln!(s, "var<workgroup> wg_reduce: array<f32, {threads}>;\n");

    for (stage_idx, node) in compute_nodes.iter().enumerate() {
        let is_primary = stage_idx + 1 == compute_nodes.len();
        let fn_name = if is_primary {
            entry_point.to_string()
        } else {
            format!("{entry_point}_stage_{}", node.id.0)
        };
        let out_name = format!("v{}", node.id.0);
        let _ = writeln!(
            s,
            "// Stage {stage_idx} (%{id}): {tag} -> shape={:?}",
            node.shape,
            id = node.id.0,
            tag = op_tag_name(&node.op)
        );

        match &node.op {
            OpKind::MatMul { lhs, rhs } | OpKind::FusedMatMulAddSiLU { lhs, rhs, .. } => {
                let a = node_var_name(graph, lhs.0);
                let b = node_var_name(graph, rhs.0);
                let epilogue = match &node.op {
                    OpKind::FusedMatMulAddSiLU { bias, .. } => {
                        let bvar = node_var_name(graph, bias.0);
                        if node_rank(graph, bias.0) == 2 {
                            format!(
                                "var v = acc[im * {tn}u + jn] + {bvar}[row * dims.N + col]; v = v / (1.0 + exp(-v));"
                            )
                        } else {
                            format!(
                                "var v = acc[im * {tn}u + jn] + {bvar}[col]; v = v / (1.0 + exp(-v));"
                            )
                        }
                    }
                    _ => format!("let v = acc[im * {tn}u + jn];"),
                };
                let _ = writeln!(
                    s,
                    r#"@compute @workgroup_size({tx_dim}, {ty_dim}, 1)
fn {fn_name}(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {{
    let tid = lid.y * {tx_dim}u + lid.x;
    let block_row = wgid.y * {bm}u;
    let block_col = wgid.x * {bn}u;
    var acc: array<f32, {reg_elems}>;
    for (var k0: u32 = 0u; k0 < dims.K; k0 += {bk}u) {{
        for (var idx: u32 = tid; idx < {bm_bk}u; idx += {threads}u) {{
            let ar = idx / {bk}u;
            let ac = idx % {bk}u;
            let swz_ac = (ac ^ (ar & ((1u << {swz}u) - 1u))) % {bk}u;
            let gr = block_row + ar;
            let gc = k0 + ac;
            tile_a[ar * {bk}u + swz_ac] = select(0.0, {a}[gr * dims.K + gc], gr < dims.M && gc < dims.K);
        }}
        for (var idx: u32 = tid; idx < {bk_bn}u; idx += {threads}u) {{
            let br = idx / {bn}u;
            let bc = idx % {bn}u;
            let gr = k0 + br;
            let gc = block_col + bc;
            tile_b[br * {bn}u + bc] = select(0.0, {b}[gr * dims.N + gc], gr < dims.K && gc < dims.N);
        }}
        workgroupBarrier();
        for (var p: u32 = 0u; p < {bk}u; p += 1u) {{
            for (var im: u32 = 0u; im < {tm}u; im += 1u) {{
                let ar = lid.y * {tm}u + im;
                let swz_p = (p ^ (ar & ((1u << {swz}u) - 1u))) % {bk}u;
                let av = select(0.0, tile_a[ar * {bk}u + swz_p], ar < {bm}u);
                for (var jn: u32 = 0u; jn < {tn}u; jn += 1u) {{
                    let bc = lid.x * {tn}u + jn;
                    let bv = select(0.0, tile_b[p * {bn}u + bc], bc < {bn}u);
                    acc[im * {tn}u + jn] = fma(av, bv, acc[im * {tn}u + jn]);
                }}
            }}
        }}
        workgroupBarrier();
    }}
    for (var im: u32 = 0u; im < {tm}u; im += 1u) {{
        let lr = lid.y * {tm}u + im;
        let row = block_row + lr;
        if (lr < {bm}u && row < dims.M) {{
            for (var jn: u32 = 0u; jn < {tn}u; jn += 1u) {{
                let lc = lid.x * {tn}u + jn;
                let col = block_col + lc;
                if (lc < {bn}u && col < dims.N) {{
                    {epilogue}
                    {out_name}[row * dims.N + col] = v;
                }}
            }}
        }}
    }}
}}"#,
                    reg_elems = tm * tn,
                    bm_bk = bm * bk,
                    bk_bn = bk * bn
                );
            }
            OpKind::RmsNorm {
                input,
                weight,
                eps_bits,
            } => {
                let x = node_var_name(graph, input.0);
                let w = node_var_name(graph, weight.0);
                let eps = f32::from_bits(*eps_bits);
                emit_wgsl_rmsnorm_stage(&mut s, &fn_name, &x, None, &w, &out_name, eps, threads);
            }
            OpKind::FusedResidualRmsNorm {
                x,
                residual,
                weight,
                eps_bits,
            } => {
                let xv = node_var_name(graph, x.0);
                let rv = node_var_name(graph, residual.0);
                let wv = node_var_name(graph, weight.0);
                let eps = f32::from_bits(*eps_bits);
                emit_wgsl_rmsnorm_stage(
                    &mut s,
                    &fn_name,
                    &xv,
                    Some(&rv),
                    &wv,
                    &out_name,
                    eps,
                    threads,
                );
            }
            OpKind::SiLU { input } => {
                let x = node_var_name(graph, input.0);
                let _ = writeln!(
                    s,
                    "@compute @workgroup_size({threads}, 1, 1)\nfn {fn_name}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n    let i = gid.x;\n    if (i < dims.total) {{ let v = {x}[i]; {out_name}[i] = v / (1.0 + exp(-v)); }}\n}}"
                );
            }
            OpKind::FusedSwiGLU { gate, up } => {
                let g = node_var_name(graph, gate.0);
                let u = node_var_name(graph, up.0);
                let _ = writeln!(
                    s,
                    "@compute @workgroup_size({threads}, 1, 1)\nfn {fn_name}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n    let i = gid.x;\n    if (i < dims.total) {{ let gv = {g}[i]; {out_name}[i] = (gv / (1.0 + exp(-gv))) * {u}[i]; }}\n}}"
                );
            }
            OpKind::Add { lhs, rhs } => {
                let a = node_var_name(graph, lhs.0);
                let b = node_var_name(graph, rhs.0);
                let rhs_idx = if node_rank(graph, lhs.0) == 2 && node_rank(graph, rhs.0) == 1 {
                    "i % dims.N"
                } else {
                    "i"
                };
                let _ = writeln!(
                    s,
                    "@compute @workgroup_size({threads}, 1, 1)\nfn {fn_name}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n    let i = gid.x;\n    if (i < dims.total) {{ {out_name}[i] = {a}[i] + {b}[{rhs_idx}]; }}\n}}"
                );
            }
            OpKind::Mul { lhs, rhs } => {
                let a = node_var_name(graph, lhs.0);
                let b = node_var_name(graph, rhs.0);
                let rhs_idx = if node_rank(graph, lhs.0) == 2 && node_rank(graph, rhs.0) == 1 {
                    "i % dims.N"
                } else {
                    "i"
                };
                let _ = writeln!(
                    s,
                    "@compute @workgroup_size({threads}, 1, 1)\nfn {fn_name}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n    let i = gid.x;\n    if (i < dims.total) {{ {out_name}[i] = {a}[i] * {b}[{rhs_idx}]; }}\n}}"
                );
            }
            OpKind::Softmax { input } => {
                let x = node_var_name(graph, input.0);
                let _ = writeln!(
                    s,
                    r#"@compute @workgroup_size({threads}, 1, 1)
fn {fn_name}(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let row = wgid.x;
    let tid = lid.x;
    if (row >= dims.M || dims.N == 0u) {{ return; }}
    var m: f32 = -3.402823466e+38;
    for (var j: u32 = tid; j < dims.N; j += {threads}u) {{ m = max(m, {x}[row * dims.N + j]); }}
    wg_reduce[tid] = m;
    workgroupBarrier();
    for (var stride: u32 = {red_start}u; stride > 0u; stride >>= 1u) {{
        if (tid < stride && tid + stride < {threads}u) {{ wg_reduce[tid] = max(wg_reduce[tid], wg_reduce[tid + stride]); }}
        workgroupBarrier();
    }}
    let row_max = wg_reduce[0];
    var sm: f32 = 0.0;
    for (var j: u32 = tid; j < dims.N; j += {threads}u) {{ sm += exp({x}[row * dims.N + j] - row_max); }}
    wg_reduce[tid] = sm;
    workgroupBarrier();
    for (var stride: u32 = {red_start}u; stride > 0u; stride >>= 1u) {{
        if (tid < stride && tid + stride < {threads}u) {{ wg_reduce[tid] += wg_reduce[tid + stride]; }}
        workgroupBarrier();
    }}
    let inv_s = select(0.0, 1.0 / wg_reduce[0], wg_reduce[0] > 0.0);
    for (var j: u32 = tid; j < dims.N; j += {threads}u) {{
        {out_name}[row * dims.N + j] = exp({x}[row * dims.N + j] - row_max) * inv_s;
    }}
}}"#
                );
            }
            OpKind::Input { .. } => {}
        }
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn emit_wgsl_rmsnorm_stage(
    s: &mut String,
    fn_name: &str,
    x_name: &str,
    residual: Option<&str>,
    w_name: &str,
    out_name: &str,
    eps: f32,
    threads: usize,
) {
    let red_start = threads.next_power_of_two() / 2;
    let val_expr = match residual {
        Some(rv) => format!("{x_name}[row * dims.N + j] + {rv}[row * dims.N + j]"),
        None => format!("{x_name}[row * dims.N + j]"),
    };
    let _ = writeln!(
        s,
        r#"@compute @workgroup_size({threads}, 1, 1)
fn {fn_name}(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let row = wgid.x;
    let tid = lid.x;
    if (row >= dims.M || dims.N == 0u) {{ return; }}
    var sq: f32 = 0.0;
    for (var j: u32 = tid; j < dims.N; j += {threads}u) {{
        let v = {val_expr};
        sq = fma(v, v, sq);
    }}
    wg_reduce[tid] = sq;
    workgroupBarrier();
    for (var stride: u32 = {red_start}u; stride > 0u; stride >>= 1u) {{
        if (tid < stride && tid + stride < {threads}u) {{ wg_reduce[tid] += wg_reduce[tid + stride]; }}
        workgroupBarrier();
    }}
    let inv_rms = inverseSqrt(wg_reduce[0] / f32(dims.N) + {eps:.9e});
    for (var j: u32 = tid; j < dims.N; j += {threads}u) {{
        let v = {val_expr};
        {out_name}[row * dims.N + j] = v * inv_rms * {w_name}[j];
    }}
}}"#
    );
}

fn lower_metal(
    graph: &IrGraph,
    compute_nodes: &[&IrNode],
    schedule: TileSchedule,
    entry_point: &str,
) -> String {
    let (tx_dim, ty_dim, tm, tn) = schedule.thread_and_register_tiling();
    let bm = schedule.block_m.max(1);
    let bn = schedule.block_n.max(1);
    let bk = schedule.block_k.max(1);
    let threads = tx_dim * ty_dim;
    let red_start = threads.next_power_of_two() / 2;
    let swz = schedule
        .swizzle_xor_bits
        .min(5)
        .min(bk.trailing_zeros() as usize);

    let mut s = String::new();
    let _ = writeln!(
        s,
        "// Target: Apple Metal Shading Language (MSL) — Topological Multi-Stage 2D Register-Tiled Lowering"
    );
    let _ = writeln!(
        s,
        "// TileSchedule: BM={bm}, BN={bn}, BK={bk}, threadgroup=({tx_dim}x{ty_dim}), reg_tile=({tm}x{tn}), swizzle_xor={swz}"
    );
    let _ = writeln!(s, "#include <metal_stdlib>\nusing namespace metal;\n");

    if compute_nodes.is_empty() {
        let _ = writeln!(
            s,
            "kernel void {entry_point}(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {{}}"
        );
        return s;
    }

    for (stage_idx, node) in compute_nodes.iter().enumerate() {
        let is_primary = stage_idx + 1 == compute_nodes.len();
        let fn_name = if is_primary {
            entry_point.to_string()
        } else {
            format!("{entry_point}_stage_{}", node.id.0)
        };
        let out_name = format!("v{}", node.id.0);
        let _ = writeln!(
            s,
            "// Stage {stage_idx} (%{id}): {tag} -> shape={:?}",
            node.shape,
            id = node.id.0,
            tag = op_tag_name(&node.op)
        );

        match &node.op {
            OpKind::MatMul { lhs, rhs } | OpKind::FusedMatMulAddSiLU { lhs, rhs, .. } => {
                let a = node_var_name(graph, lhs.0);
                let b = node_var_name(graph, rhs.0);
                let (bias_buf, dims_buf_idx, epilogue) = match &node.op {
                    OpKind::FusedMatMulAddSiLU { bias, .. } => {
                        let bvar = node_var_name(graph, bias.0);
                        let ep = if node_rank(graph, bias.0) == 2 {
                            format!(
                                "float v = acc[im][jn] + {bvar}[row * dims.y + col]; v = v / (1.0f + exp(-v));"
                            )
                        } else {
                            format!(
                                "float v = acc[im][jn] + {bvar}[col]; v = v / (1.0f + exp(-v));"
                            )
                        };
                        (
                            format!("    device const float* {bvar} [[buffer(2)]],\n    device float* {out_name} [[buffer(3)]],\n"),
                            4,
                            ep,
                        )
                    }
                    _ => (
                        format!("    device float* {out_name} [[buffer(2)]],\n"),
                        3,
                        "float v = acc[im][jn];".to_string(),
                    ),
                };
                let _ = writeln!(
                    s,
                    r#"kernel void {fn_name}(
    device const float* {a} [[buffer(0)]],
    device const float* {b} [[buffer(1)]],
{bias_buf}    constant uint3& dims [[buffer({dims_buf_idx})]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {{
    threadgroup float tile_a[{bm}][{bk} + 1];
    threadgroup float tile_b[{bk}][{bn} + 1];
    const uint tid = lid.y * {tx_dim}u + lid.x;
    const uint block_row = tgid.y * {bm}u;
    const uint block_col = tgid.x * {bn}u;
    float acc[{tm}][{tn}];
    for (uint im = 0; im < {tm}u; ++im) {{
        for (uint jn = 0; jn < {tn}u; ++jn) {{ acc[im][jn] = 0.0f; }}
    }}
    for (uint k0 = 0; k0 < dims.z; k0 += {bk}u) {{
        for (uint idx = tid; idx < {bm_bk}u; idx += {threads}u) {{
            uint ar = idx / {bk}u;
            uint ac = idx % {bk}u;
            uint swz_ac = (ac ^ (ar & ((1u << {swz}u) - 1u))) % {bk}u;
            uint gr = block_row + ar, gc = k0 + ac;
            tile_a[ar][swz_ac] = (gr < dims.x && gc < dims.z) ? {a}[gr * dims.z + gc] : 0.0f;
        }}
        for (uint idx = tid; idx < {bk_bn}u; idx += {threads}u) {{
            uint br = idx / {bn}u;
            uint bc = idx % {bn}u;
            uint gr = k0 + br, gc = block_col + bc;
            tile_b[br][bc] = (gr < dims.z && gc < dims.y) ? {b}[gr * dims.y + gc] : 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = 0; p < {bk}u; ++p) {{
            for (uint im = 0; im < {tm}u; ++im) {{
                uint ar = lid.y * {tm}u + im;
                uint swz_p = (p ^ (ar & ((1u << {swz}u) - 1u))) % {bk}u;
                float av = (ar < {bm}u) ? tile_a[ar][swz_p] : 0.0f;
                for (uint jn = 0; jn < {tn}u; ++jn) {{
                    uint bc = lid.x * {tn}u + jn;
                    float bv = (bc < {bn}u) ? tile_b[p][bc] : 0.0f;
                    acc[im][jn] = fma(av, bv, acc[im][jn]);
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    for (uint im = 0; im < {tm}u; ++im) {{
        uint lr = lid.y * {tm}u + im;
        uint row = block_row + lr;
        if (lr < {bm}u && row < dims.x) {{
            for (uint jn = 0; jn < {tn}u; ++jn) {{
                uint lc = lid.x * {tn}u + jn;
                uint col = block_col + lc;
                if (lc < {bn}u && col < dims.y) {{
                    {epilogue}
                    {out_name}[row * dims.y + col] = v;
                }}
            }}
        }}
    }}
}}"#,
                    bm_bk = bm * bk,
                    bk_bn = bk * bn
                );
            }
            OpKind::RmsNorm {
                input,
                weight,
                eps_bits,
            } => {
                let x = node_var_name(graph, input.0);
                let w = node_var_name(graph, weight.0);
                let eps = f32::from_bits(*eps_bits);
                let _ = writeln!(
                    s,
                    r#"kernel void {fn_name}(
    device const float* {x} [[buffer(0)]],
    device const float* {w} [[buffer(1)]],
    device float* {out_name} [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {{
    threadgroup float s_sq[{threads}];
    if (row >= dims.x || dims.y == 0u) return;
    float sq = 0.0f;
    for (uint j = tid; j < dims.y; j += {threads}u) {{ float v = {x}[row * dims.y + j]; sq = fma(v, v, sq); }}
    s_sq[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = {red_start}u; stride > 0u; stride >>= 1u) {{
        if (tid < stride && tid + stride < {threads}u) s_sq[tid] += s_sq[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float inv_rms = rsqrt(s_sq[0] / float(dims.y) + {eps:.9e}f);
    for (uint j = tid; j < dims.y; j += {threads}u) {{
        {out_name}[row * dims.y + j] = {x}[row * dims.y + j] * inv_rms * {w}[j];
    }}
}}"#
                );
            }
            OpKind::FusedResidualRmsNorm {
                x,
                residual,
                weight,
                eps_bits,
            } => {
                let xv = node_var_name(graph, x.0);
                let rv = node_var_name(graph, residual.0);
                let wv = node_var_name(graph, weight.0);
                let eps = f32::from_bits(*eps_bits);
                let _ = writeln!(
                    s,
                    r#"kernel void {fn_name}(
    device const float* {xv} [[buffer(0)]],
    device const float* {rv} [[buffer(1)]],
    device const float* {wv} [[buffer(2)]],
    device float* {out_name} [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {{
    threadgroup float s_sq[{threads}];
    if (row >= dims.x || dims.y == 0u) return;
    float sq = 0.0f;
    for (uint j = tid; j < dims.y; j += {threads}u) {{
        float v = {xv}[row * dims.y + j] + {rv}[row * dims.y + j];
        sq = fma(v, v, sq);
    }}
    s_sq[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = {red_start}u; stride > 0u; stride >>= 1u) {{
        if (tid < stride && tid + stride < {threads}u) s_sq[tid] += s_sq[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float inv_rms = rsqrt(s_sq[0] / float(dims.y) + {eps:.9e}f);
    for (uint j = tid; j < dims.y; j += {threads}u) {{
        float v = {xv}[row * dims.y + j] + {rv}[row * dims.y + j];
        {out_name}[row * dims.y + j] = v * inv_rms * {wv}[j];
    }}
}}"#
                );
            }
            OpKind::SiLU { input } => {
                let x = node_var_name(graph, input.0);
                let _ = writeln!(
                    s,
                    "kernel void {fn_name}(device const float* {x} [[buffer(0)]], device float* {out_name} [[buffer(1)]], constant uint& total [[buffer(2)]], uint i [[thread_position_in_grid]]) {{\n    if (i < total) {{ float v = {x}[i]; {out_name}[i] = v / (1.0f + exp(-v)); }}\n}}"
                );
            }
            OpKind::FusedSwiGLU { gate, up } => {
                let g = node_var_name(graph, gate.0);
                let u = node_var_name(graph, up.0);
                let _ = writeln!(
                    s,
                    "kernel void {fn_name}(device const float* {g} [[buffer(0)]], device const float* {u} [[buffer(1)]], device float* {out_name} [[buffer(2)]], constant uint& total [[buffer(3)]], uint i [[thread_position_in_grid]]) {{\n    if (i < total) {{ float gv = {g}[i]; {out_name}[i] = (gv / (1.0f + exp(-gv))) * {u}[i]; }}\n}}"
                );
            }
            OpKind::Add { lhs, rhs } | OpKind::Mul { lhs, rhs } => {
                let a = node_var_name(graph, lhs.0);
                let b = node_var_name(graph, rhs.0);
                let sym = if matches!(node.op, OpKind::Add { .. }) {
                    "+"
                } else {
                    "*"
                };
                let rhs_idx = if node_rank(graph, lhs.0) == 2 && node_rank(graph, rhs.0) == 1 {
                    "i % dims.y"
                } else {
                    "i"
                };
                let _ = writeln!(
                    s,
                    "kernel void {fn_name}(device const float* {a} [[buffer(0)]], device const float* {b} [[buffer(1)]], device float* {out_name} [[buffer(2)]], constant uint2& dims [[buffer(3)]], uint i [[thread_position_in_grid]]) {{\n    if (i < dims.x) {{ {out_name}[i] = {a}[i] {sym} {b}[{rhs_idx}]; }}\n}}"
                );
            }
            OpKind::Softmax { input } => {
                let x = node_var_name(graph, input.0);
                let _ = writeln!(
                    s,
                    r#"kernel void {fn_name}(
    device const float* {x} [[buffer(0)]],
    device float* {out_name} [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {{
    threadgroup float s_red[{threads}];
    if (row >= dims.x || dims.y == 0u) return;
    float m = -3.402823466e+38f;
    for (uint j = tid; j < dims.y; j += {threads}u) {{ m = max(m, {x}[row * dims.y + j]); }}
    s_red[tid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = {red_start}u; stride > 0u; stride >>= 1u) {{
        if (tid < stride && tid + stride < {threads}u) s_red[tid] = max(s_red[tid], s_red[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float row_max = s_red[0];
    float sm = 0.0f;
    for (uint j = tid; j < dims.y; j += {threads}u) {{ sm += exp({x}[row * dims.y + j] - row_max); }}
    s_red[tid] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = {red_start}u; stride > 0u; stride >>= 1u) {{
        if (tid < stride && tid + stride < {threads}u) s_red[tid] += s_red[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float inv_s = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
    for (uint j = tid; j < dims.y; j += {threads}u) {{
        {out_name}[row * dims.y + j] = exp({x}[row * dims.y + j] - row_max) * inv_s;
    }}
}}"#
                );
            }
            OpKind::Input { .. } => {}
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autotune::choose_sparse_vs_dense_heuristic;
    use crate::graph::NodeId;
    use crate::passes::{optimize_graph, plan_memory_lifetimes};
    use metml_core::{DType, Philox4x32};
    use metml_hal::DeviceRegistry;

    #[test]
    fn fused_ssa_graph_matches_unfused_and_emits_register_tiled_all_targets() {
        let mut g = IrGraph::new();
        let x = g.add_input("x", vec![4, 8], DType::F32);
        let w = g.add_input("w", vec![8, 6], DType::F32);
        let b = g.add_input("b", vec![6], DType::F32);
        let mm = g.matmul(x, w).unwrap();
        let biased = g.add(mm, b).unwrap();
        let act = g.silu(biased);
        let _dup = g.matmul(x, w).unwrap();
        g.set_outputs(vec![act]);

        let (opt, report) = optimize_graph(&g);
        assert_eq!(report.cse_eliminated, 1);
        assert_eq!(report.fusions_applied, 1);
        assert!(report.dce_eliminated >= 2);

        let plan = plan_memory_lifetimes(&opt);
        assert!(plan.planned_peak_bytes <= plan.naive_total_bytes);

        let rng = Philox4x32::new(7, 0);
        let mut inputs = BTreeMap::new();
        inputs.insert("x".to_string(), Tensor::randn(vec![4, 8], 0.0, 0.5, &rng));
        inputs.insert(
            "w".to_string(),
            Tensor::randn(vec![8, 6], 0.0, 0.5, &rng.split(1)),
        );
        inputs.insert(
            "b".to_string(),
            Tensor::randn(vec![6], 0.0, 0.2, &rng.split(2)),
        );

        let y_unfused = execute_cpu(&g, &inputs).unwrap();
        let y_fused = execute_cpu(&opt, &inputs).unwrap();
        for (a, b) in y_unfused[0]
            .to_vec_f32()
            .iter()
            .zip(y_fused[0].to_vec_f32().iter())
        {
            assert!((a - b).abs() < 1e-5, "fused vs unfused drift: {a} vs {b}");
        }

        let reg = DeviceRegistry::discover();
        let sched = TileSchedule::from_capabilities(&reg.cpu().capabilities);
        let (tx, ty, tm, tn) = sched.thread_and_register_tiling();
        assert_eq!(tx * ty, sched.threads_per_block);
        assert!(ty * tm >= sched.block_m && tx * tn >= sched.block_n);

        for target in [
            CodegenTarget::Cuda,
            CodegenTarget::Wgsl,
            CodegenTarget::Metal,
            CodegenTarget::Hip,
        ] {
            let k = lower_to_target(&opt, sched, target);
            assert!(k.source.contains("axiom_fused_tile_kernel"));
            assert!(k.source.contains("FusedMatMulAddSiLU"));
        }
    }

    #[test]
    fn adversarial_2d_residual_add_and_1d_bias_rmsnorm_never_miscompile() {
        let rng = Philox4x32::new(99, 0);

        // Case 1 (C-IR-02a): `SiLU(Add(MatMul(X, W), R_2d))` with 2D `[4, 6]` matrix `R_2d`
        let mut g1 = IrGraph::new();
        let x = g1.add_input("x", vec![4, 8], DType::F32);
        let w = g1.add_input("w", vec![8, 6], DType::F32);
        let r2d = g1.add_input("r2d", vec![4, 6], DType::F32);
        let mm = g1.matmul(x, w).unwrap();
        let add2d = g1.add(mm, r2d).unwrap();
        let y1 = g1.silu(add2d);
        g1.set_outputs(vec![y1]);
        let (opt1, _) = optimize_graph(&g1);

        let mut in1 = BTreeMap::new();
        in1.insert("x".into(), Tensor::randn(vec![4, 8], 0.0, 0.5, &rng));
        in1.insert(
            "w".into(),
            Tensor::randn(vec![8, 6], 0.0, 0.5, &rng.split(1)),
        );
        in1.insert(
            "r2d".into(),
            Tensor::randn(vec![4, 6], 0.0, 1.0, &rng.split(2)),
        );
        let ref1 = execute_cpu(&g1, &in1).unwrap()[0].to_vec_f32();
        let fus1 = execute_cpu(&opt1, &in1).unwrap()[0].to_vec_f32();
        for (a, b) in ref1.iter().zip(fus1.iter()) {
            assert!((a - b).abs() < 1e-5, "2D residual SiLU miscompiled: {a} vs {b}");
        }

        // Case 2 (C-IR-02b): `RmsNorm(Add(X_2d, bias_1d), gamma)` MUST NOT mis-fuse as 2D residual!
        let mut g2 = IrGraph::new();
        let x2 = g2.add_input("x", vec![4, 6], DType::F32);
        let b1d = g2.add_input("b1d", vec![6], DType::F32);
        let gam = g2.add_input("gamma", vec![6], DType::F32);
        let biased = g2.add(x2, b1d).unwrap();
        let y2 = g2.rmsnorm(biased, gam, 1e-5);
        g2.set_outputs(vec![y2]);
        let (opt2, rep2) = optimize_graph(&g2);
        assert_eq!(rep2.fusions_applied, 0);

        let mut in2 = BTreeMap::new();
        in2.insert("x".into(), Tensor::randn(vec![4, 6], 0.0, 0.5, &rng));
        in2.insert(
            "b1d".into(),
            Tensor::randn(vec![6], 0.5, 0.3, &rng.split(3)),
        );
        in2.insert("gamma".into(), Tensor::ones(vec![6]));
        let ref2 = execute_cpu(&g2, &in2).unwrap()[0].to_vec_f32();
        let fus2 = execute_cpu(&opt2, &in2).unwrap()[0].to_vec_f32();
        for (a, b) in ref2.iter().zip(fus2.iter()) {
            assert!((a - b).abs() < 1e-5, "1D bias + RmsNorm miscompiled: {a} vs {b}");
        }
    }

    #[test]
    fn adversarial_execute_cpu_invalid_node_id_and_swizzle_clamp() {
        // [II-C05] execute_cpu must return Err(IrError) rather than panicking on invalid NodeId(99)
        let mut g_bad_out = IrGraph::new();
        let _x = g_bad_out.add_input("x", vec![2, 2], DType::F32);
        g_bad_out.set_outputs(vec![NodeId(99)]);

        let mut inputs = BTreeMap::new();
        inputs.insert("x".into(), Tensor::ones(vec![2, 2]));
        assert!(matches!(
            execute_cpu(&g_bad_out, &inputs),
            Err(AxiomError::IrError(_))
        ));

        let mut g_bad_op = IrGraph::new();
        let x0 = g_bad_op.add_input("x", vec![2, 2], DType::F32);
        let bad_silu = g_bad_op.push_node(
            OpKind::SiLU { input: NodeId(99) },
            vec![2, 2],
            DType::F32,
        );
        g_bad_op.set_outputs(vec![x0, bad_silu]);
        assert!(matches!(
            execute_cpu(&g_bad_op, &inputs),
            Err(AxiomError::IrError(_))
        ));

        // [II-C05 & II-H11] GPU kernel emitters must clamp swizzle_xor_bits <= min(5, bk.trailing_zeros())
        let mut g_mm = IrGraph::new();
        let a = g_mm.add_input("a", vec![4, 4], DType::F32);
        let b = g_mm.add_input("b", vec![4, 4], DType::F32);
        let c = g_mm.matmul(a, b).unwrap();
        g_mm.set_outputs(vec![c]);
        let sched_bk16 = TileSchedule {
            block_m: 32,
            block_n: 32,
            block_k: 16,
            threads_per_block: 64,
            swizzle_xor_bits: 64,
            double_buffer_stages: 1,
        };
        let sched_bk64 = TileSchedule {
            block_k: 64,
            ..sched_bk16
        };
        let sched_bk12 = TileSchedule {
            block_k: 12,
            swizzle_xor_bits: 5,
            ..sched_bk16
        };
        for target in [
            CodegenTarget::Cuda,
            CodegenTarget::Wgsl,
            CodegenTarget::Metal,
            CodegenTarget::Hip,
        ] {
            let k16 = lower_to_target(&g_mm, sched_bk16, target);
            assert!(k16.source.contains("swizzle_xor=4"));
            assert!(!k16.source.contains("<< 64"));

            let k64 = lower_to_target(&g_mm, sched_bk64, target);
            assert!(k64.source.contains("swizzle_xor=5"));

            // bk=12 has trailing_zeros=2 -> swz=2 guarantees XOR is a bijection on 0..12
            let k12 = lower_to_target(&g_mm, sched_bk12, target);
            assert!(k12.source.contains("swizzle_xor=2"));
        }

        // Verify bijectivity of `(ac ^ (ar & ((1 << swz) - 1))) % bk` for every non-power-of-two bk
        for bk in 1..=40usize {
            let swz = 5usize.min(bk.trailing_zeros() as usize);
            let mask = (1usize << swz) - 1;
            for ar in 0..64usize {
                let mut seen = vec![false; bk];
                for ac in 0..bk {
                    let mapped = (ac ^ (ar & mask)) % bk;
                    assert!(!seen[mapped], "swizzle collision at bk={bk}, ar={ar}, ac={ac}");
                    seen[mapped] = true;
                }
            }
        }

        // [II-L02] Sparse vs dense heuristic handles 10^10 x 10^10 without usize multiplication overflow
        let kind = choose_sparse_vs_dense_heuristic(10_000_000_000, 10_000_000_000, &[8, 8, 8, 8]);
        assert_eq!(kind, "ELLPACK_SIMD");
    }

    #[test]
    fn adversarial_non_power_of_two_gpu_reductions_cover_all_threads() {
        let mut g = IrGraph::new();
        let x = g.add_input("x", vec![4, 8], DType::F32);
        let r = g.add_input("r", vec![4, 8], DType::F32);
        let w = g.add_input("w", vec![8], DType::F32);
        let add_node = g.add(x, r).unwrap();
        let rn_fused = g.rmsnorm(add_node, w, 1e-5);
        let rn_plain = g.rmsnorm(x, w, 1e-5);
        let sm = g.softmax(rn_plain);
        let out = g.add(rn_fused, sm).unwrap();
        g.set_outputs(vec![out]);
        let (opt, _) = optimize_graph(&g);

        // Non-power-of-two threads_per_block = 48 -> next_power_of_two()/2 = 32
        let sched48 = TileSchedule {
            block_m: 24,
            block_n: 32,
            block_k: 16,
            threads_per_block: 48,
            swizzle_xor_bits: 3,
            double_buffer_stages: 1,
        };
        for (target, expected_init, expected_guard) in [
            (
                CodegenTarget::Cuda,
                "for (int stride = 32; stride > 0; stride >>= 1)",
                "if (tid < stride && tid + stride < 48)",
            ),
            (
                CodegenTarget::Hip,
                "for (int stride = 32; stride > 0; stride >>= 1)",
                "if (tid < stride && tid + stride < 48)",
            ),
            (
                CodegenTarget::Wgsl,
                "for (var stride: u32 = 32u; stride > 0u; stride >>= 1u)",
                "if (tid < stride && tid + stride < 48u)",
            ),
            (
                CodegenTarget::Metal,
                "for (uint stride = 32u; stride > 0u; stride >>= 1u)",
                "if (tid < stride && tid + stride < 48u)",
            ),
        ] {
            let k = lower_to_target(&opt, sched48, target);
            assert!(
                k.source.contains(expected_init),
                "{target:?} missing {expected_init} in:\n{}",
                k.source
            );
            assert!(
                k.source.contains(expected_guard),
                "{target:?} missing {expected_guard} in:\n{}",
                k.source
            );
        }

        // Simulate tree reduction with threads = 48 to verify exact sum across all 48 lanes
        let threads = 48usize;
        let mut s_buf: Vec<u32> = (1..=threads as u32).collect();
        let expected_sum: u32 = s_buf.iter().sum();
        let mut stride = threads.next_power_of_two() / 2;
        while stride > 0 {
            for tid in 0..threads {
                if tid < stride && tid + stride < threads {
                    s_buf[tid] += s_buf[tid + stride];
                }
            }
            stride >>= 1;
        }
        assert_eq!(s_buf[0], expected_sum);
    }

    #[test]
    #[should_panic(expected = "IrGraph::rmsnorm requires finite eps > 0")]
    fn adversarial_ir_rmsnorm_rejects_zero_eps() {
        let mut g = IrGraph::new();
        let x = g.add_input("x", vec![2, 4], DType::F32);
        let w = g.add_input("w", vec![4], DType::F32);
        let _ = g.rmsnorm(x, w, 0.0);
    }
}
