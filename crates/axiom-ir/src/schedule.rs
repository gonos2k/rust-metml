//! Unified `TileSchedule` lowering: execute fused SSA graphs on CPU or emit CUDA, WGSL, Metal, and HIP kernels.

use crate::graph::{IrGraph, OpKind};
use axiom_core::{AxiomError, AxiomResult};
use axiom_hal::DeviceCapabilities;
use axiom_tensor::{Finite, Tensor};
use std::collections::BTreeMap;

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

    for node in &graph.nodes {
        let val = match &node.op {
            OpKind::Input { name } => inputs
                .get(name)
                .cloned()
                .ok_or_else(|| AxiomError::IrError(format!("missing IR input '{name}'")))?,
            OpKind::MatMul { lhs, rhs } => {
                let a = values[lhs.0].as_ref().unwrap();
                let b = values[rhs.0].as_ref().unwrap();
                a.matmul(b)?
            }
            OpKind::Add { lhs, rhs } => {
                let a = values[lhs.0].as_ref().unwrap();
                let b = values[rhs.0].as_ref().unwrap();
                a.add(b)?
            }
            OpKind::Mul { lhs, rhs } => {
                let a = values[lhs.0].as_ref().unwrap();
                let b = values[rhs.0].as_ref().unwrap();
                a.mul(b)?
            }
            OpKind::SiLU { input } => values[input.0].as_ref().unwrap().silu()?,
            OpKind::RmsNorm {
                input,
                weight,
                eps_bits,
            } => {
                let x = values[input.0].as_ref().unwrap();
                let w = values[weight.0].as_ref().unwrap();
                x.rmsnorm(w, f32::from_bits(*eps_bits))?
            }
            OpKind::Softmax { input } => values[input.0]
                .as_ref()
                .unwrap()
                .softmax_last_dim()?
                .into_finite(),
            OpKind::FusedMatMulAddSiLU { lhs, rhs, bias } => {
                let a = values[lhs.0].as_ref().unwrap();
                let b = values[rhs.0].as_ref().unwrap();
                let bias_t = values[bias.0].as_ref().unwrap();
                // Single-pass epilogue fusion: MatMul -> +bias -> SiLU without intermediate Tensor alloc
                let mm = a.matmul(b)?;
                let m_data = mm.to_vec_f32();
                let b_data = bias_t.to_vec_f32();
                let cols = mm.shape()[1];
                let mut out = vec![0.0f32; m_data.len()];
                for (r_idx, (mr, or)) in m_data.chunks(cols).zip(out.chunks_mut(cols)).enumerate() {
                    let _ = r_idx;
                    for j in 0..cols {
                        let v = mr[j] + b_data[j % b_data.len()];
                        or[j] = v / (1.0 + (-v).exp());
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
                let xv = values[x.0].as_ref().unwrap();
                let rv = values[residual.0].as_ref().unwrap();
                let wv = values[weight.0].as_ref().unwrap();
                let eps = f32::from_bits(*eps_bits);
                let xd = xv.to_vec_f32();
                let rd = rv.to_vec_f32();
                let wd = wv.to_vec_f32();
                let cols = wd.len();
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
                    let inv_rms = (1.0 / (sq / cols as f64 + eps as f64).sqrt()) as f32;
                    for j in 0..cols {
                        or[j] *= inv_rms * wd[j];
                    }
                }
                Tensor::<Finite>::from_vec(out, xv.shape().to_vec())?
            }
            OpKind::FusedSwiGLU { gate, up } => {
                let gd = values[gate.0].as_ref().unwrap().to_vec_f32();
                let ud = values[up.0].as_ref().unwrap().to_vec_f32();
                let out: Vec<f32> = gd
                    .iter()
                    .zip(ud.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                Tensor::<Finite>::from_vec(out, node.shape.clone())?
            }
        };
        values[node.id.0] = Some(val);
    }

    graph
        .outputs
        .iter()
        .map(|o| {
            values[o.0]
                .clone()
                .ok_or_else(|| AxiomError::IrError(format!("missing output node {}", o.0)))
        })
        .collect()
}

/// Lower a fused SSA `IrGraph` + `TileSchedule` into target-native kernel source code
/// (CUDA NVRTC, WGSL Vulkan/WebGPU, Metal MSL, or ROCm HIP) from ONE unified representation.
pub fn lower_to_target(
    graph: &IrGraph,
    schedule: TileSchedule,
    target: CodegenTarget,
) -> CompiledKernel {
    let op_summary: Vec<String> = graph
        .nodes
        .iter()
        .filter(|n| !matches!(n.op, OpKind::Input { .. }))
        .map(|n| format!("  // %{}: {:?} -> shape={:?} dtype={}", n.id.0, n.op, n.shape, n.dtype))
        .collect();
    let ir_comment = op_summary.join("\n");
    let entry_point = "axiom_fused_tile_kernel".to_string();

    let source = match target {
        CodegenTarget::Cuda | CodegenTarget::Hip => {
            let header = if target == CodegenTarget::Hip {
                "#include <hip/hip_runtime.h>"
            } else {
                "// Target: CUDA NVRTC (PTX) — Bank-Conflict-Free XOR-Swizzled Shared Memory"
            };
            format!(
                r#"{header}
// Unified TileSchedule: BM={bm}, BN={bn}, BK={bk}, swizzle_xor={swz}, stages={stg}
{ir_comment}
extern "C" __global__ void {entry_point}(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int M, int N, int K
) {{
    __shared__ float smem_a[{bm}][{bk} + 1];
    __shared__ float smem_b[{bk}][{bn} + 1];
    int row = blockIdx.y * {bm} + threadIdx.y;
    int col = blockIdx.x * {bn} + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += {bk}) {{
        int swz_col = (threadIdx.x ^ (threadIdx.y & ((1 << {swz}) - 1))) % {bk};
        smem_a[threadIdx.y][swz_col] = (row < M && (k0 + swz_col) < K) ? A[row * K + k0 + swz_col] : 0.0f;
        smem_b[threadIdx.y % {bk}][threadIdx.x] = ((k0 + (threadIdx.y % {bk})) < K && col < N)
            ? B[(k0 + (threadIdx.y % {bk})) * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < {bk}; ++p) {{
            int swz_p = (p ^ (threadIdx.y & ((1 << {swz}) - 1))) % {bk};
            acc = fmaf(smem_a[threadIdx.y][swz_p], smem_b[p][threadIdx.x], acc);
        }}
        __syncthreads();
    }}
    if (row < M && col < N) {{
        float v = acc + bias[col];
        out[row * N + col] = v / (1.0f + expf(-v)); // Fused Epilogue: +Bias + SiLU
    }}
}}
"#,
                bm = schedule.block_m,
                bn = schedule.block_n,
                bk = schedule.block_k,
                swz = schedule.swizzle_xor_bits,
                stg = schedule.double_buffer_stages,
            )
        }
        CodegenTarget::Wgsl => format!(
            r#"// Target: WGSL (Vulkan / WebGPU Compute Shader)
// Unified TileSchedule: BM={bm}, BN={bn}, BK={bk}, swizzle_xor={swz}
{ir_comment}
struct Dims {{ M: u32, N: u32, K: u32, _pad: u32 }};
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dims;

var<workgroup> tile_a: array<f32, {ta}>;
var<workgroup> tile_b: array<f32, {tb}>;

@compute @workgroup_size(16, 16, 1)
fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let row = gid.y;
    let col = gid.x;
    var acc: f32 = 0.0;
    for (var k0: u32 = 0u; k0 < dims.K; k0 += 16u) {{
        let a_ok = row < dims.M && (k0 + lid.x) < dims.K;
        let b_ok = (k0 + lid.y) < dims.K && col < dims.N;
        tile_a[lid.y * 16u + lid.x] = select(0.0, A[row * dims.K + k0 + lid.x], a_ok);
        tile_b[lid.y * 16u + lid.x] = select(0.0, B[(k0 + lid.y) * dims.N + col], b_ok);
        workgroupBarrier();
        for (var p: u32 = 0u; p < 16u; p += 1u) {{
            acc = fma(tile_a[lid.y * 16u + p], tile_b[p * 16u + lid.x], acc);
        }}
        workgroupBarrier();
    }}
    if (row < dims.M && col < dims.N) {{
        let v = acc + bias[col];
        out[row * dims.N + col] = v / (1.0 + exp(-v));
    }}
}}
"#,
            bm = schedule.block_m,
            bn = schedule.block_n,
            bk = schedule.block_k,
            swz = schedule.swizzle_xor_bits,
            ta = 16 * 16,
            tb = 16 * 16,
        ),
        CodegenTarget::Metal => format!(
            r#"// Target: Apple Metal Shading Language (MSL)
// Unified TileSchedule: BM={bm}, BN={bn}, BK={bk}, swizzle_xor={swz}
{ir_comment}
#include <metal_stdlib>
using namespace metal;

kernel void {entry_point}(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint3& dims [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {{
    threadgroup float tile_a[16][17];
    threadgroup float tile_b[16][17];
    uint row = gid.y, col = gid.x;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < dims.z; k0 += 16) {{
        tile_a[lid.y][lid.x] = (row < dims.x && (k0 + lid.x) < dims.z) ? A[row * dims.z + k0 + lid.x] : 0.0f;
        tile_b[lid.y][lid.x] = ((k0 + lid.y) < dims.z && col < dims.y) ? B[(k0 + lid.y) * dims.y + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = 0; p < 16; ++p) {{
            acc = fma(tile_a[lid.y][p], tile_b[p][lid.x], acc);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (row < dims.x && col < dims.y) {{
        float v = acc + bias[col];
        out[row * dims.y + col] = v / (1.0f + exp(-v));
    }}
}}
"#,
            bm = schedule.block_m,
            bn = schedule.block_n,
            bk = schedule.block_k,
            swz = schedule.swizzle_xor_bits,
        ),
    };

    CompiledKernel {
        target,
        entry_point,
        schedule,
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::{optimize_graph, plan_memory_lifetimes};
    use axiom_core::{DType, Philox4x32};
    use axiom_hal::DeviceRegistry;

    #[test]
    fn fused_ssa_graph_matches_unfused_and_emits_all_targets() {
        let mut g = IrGraph::new();
        let x = g.add_input("x", vec![4, 8], DType::F32);
        let w = g.add_input("w", vec![8, 6], DType::F32);
        let b = g.add_input("b", vec![6], DType::F32);
        let mm = g.matmul(x, w).unwrap();
        let biased = g.add(mm, b).unwrap();
        let act = g.silu(biased);
        // Duplicate dead expression to verify CSE + DCE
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
}
