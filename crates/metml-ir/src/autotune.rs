//! AxiomDL Layer 3 (`metml-ir`):
//! Compiler Auto-Tuning, Roofline Tile Selection, Peak-Memory Topological Scheduling,
//! $\mathcal{O}(\sqrt{L})$ Activation Checkpointing, and Dynamic Bucketing Heuristics.

use crate::graph::{IrGraph, NodeId, OpKind};
use crate::schedule::TileSchedule;
use metml_hal::DeviceCapabilities;

/// Matrix multiplication workload descriptor for Roofline & occupancy tile autotuning.
#[derive(Debug, Clone, Copy)]
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub elem_bytes: usize,
}

/// Heuristic evaluation result for a candidate `TileSchedule`.
#[derive(Debug, Clone, Copy)]
pub struct AutotuneScore {
    pub schedule: TileSchedule,
    pub arithmetic_intensity: f64,
    pub estimated_occupancy: f64,
    pub bank_conflict_free: bool,
    pub split_k: usize,
    pub heuristic_score: f64,
}

/// Compute bank-conflict-free shared-memory XOR swizzle bit-width heuristic
/// for tile inner stride `stride_elems` of `elem_bytes` across 32x4B banks (128B line).
pub fn optimal_swizzle_xor_bits(stride_elems: usize, elem_bytes: usize) -> usize {
    let row_bytes = stride_elems.saturating_mul(elem_bytes.max(1));
    if row_bytes >= 128 {
        3 // 8-way XOR swizzle eliminates 32-bank 128B tensor-core / vector conflicts
    } else if row_bytes >= 64 {
        2
    } else if row_bytes >= 32 {
        1
    } else {
        0
    }
}

/// Roofline + shared-memory occupancy + Split-K aspect-ratio heuristic auto-tuner for GEMM/Attention tiles.
pub fn autotune_gemm_tile_heuristic(
    shape: GemmShape,
    caps: &DeviceCapabilities,
) -> AutotuneScore {
    let eb = shape.elem_bytes.max(2);
    let smem_limit = caps.shared_mem_bytes.max(16 * 1024);
    let candidates: [(usize, usize, usize, usize); 6] = [
        (128, 128, 32, 256),
        (128, 64, 32, 128),
        (64, 128, 32, 128),
        (64, 64, 32, 128),
        (32, 64, 16, 64),
        (32, 32, 16, 64),
    ];

    let target_parallel_blocks = caps.max_parallel_units.max(4).saturating_mul(4);
    let mut best: Option<AutotuneScore> = None;

    for &(bm, bn, bk, threads) in &candidates {
        let tile_elems = bm * bk + bk * bn;
        let smem_1 = tile_elems.saturating_mul(eb);
        let stages = if caps.supports_tensor_cores && smem_1.saturating_mul(3) <= smem_limit {
            3
        } else if smem_1.saturating_mul(2) <= smem_limit {
            2
        } else {
            1
        };
        let smem_bytes = smem_1.saturating_mul(stages);
        if smem_bytes > smem_limit {
            continue;
        }

        let tiles_m = shape.m.div_ceil(bm).max(1);
        let tiles_n = shape.n.div_ceil(bn).max(1);
        let spatial_blocks = tiles_m.saturating_mul(tiles_n);

        // Split-K heuristic only when spatial blocks fail to fill 1 full wave of parallel units and K is deep
        let mut split_k = 1usize;
        let one_wave_units = caps.max_parallel_units.max(4);
        if spatial_blocks < one_wave_units && shape.k >= bk * 8 {
            let needed = (one_wave_units.saturating_mul(2) / spatial_blocks.max(1)).clamp(2, 8);
            split_k = needed.min(shape.k / (bk * 4)).max(1);
        }

        let total_blocks = spatial_blocks.saturating_mul(split_k);
        let wave_utilization = (total_blocks as f64 / target_parallel_blocks as f64).min(1.0);
        // Padding waste penalty when tile is much bigger than M or N
        let valid_area_ratio = ((shape.m as f64) / ((tiles_m as f64) * (bm as f64)))
            * ((shape.n as f64) / ((tiles_n as f64) * (bn as f64)));
        // Tile operational intensity: 2*BM*BN*BK FLOPs per (BM*BK + BK*BN)*eb bytes
        let ai = (2.0 * (bm * bn * bk) as f64) / ((tile_elems as f64) * (eb as f64));
        let active_blocks_per_cu = (smem_limit / smem_bytes.max(1)).clamp(1, 4);
        let occupancy = (active_blocks_per_cu as f64 / 4.0).min(1.0);
        let swizzle = optimal_swizzle_xor_bits(bn.max(bk), eb);
        let stage_bonus = 1.0 + 0.08 * ((stages - 1) as f64);
        let split_k_overhead = 1.0 - 0.03 * ((split_k - 1) as f64);

        let score = ai * wave_utilization * valid_area_ratio * (0.65 + 0.35 * occupancy)
            * stage_bonus
            * split_k_overhead;

        let cand_score = AutotuneScore {
            schedule: TileSchedule {
                block_m: bm,
                block_n: bn,
                block_k: bk,
                threads_per_block: threads,
                swizzle_xor_bits: swizzle,
                double_buffer_stages: stages,
            },
            arithmetic_intensity: ai,
            estimated_occupancy: occupancy,
            bank_conflict_free: swizzle > 0,
            split_k,
            heuristic_score: score,
        };

        if best.is_none_or(|b| cand_score.heuristic_score > b.heuristic_score) {
            best = Some(cand_score);
        }
    }

    best.unwrap_or(AutotuneScore {
        schedule: TileSchedule::from_capabilities(caps),
        arithmetic_intensity: 8.0,
        estimated_occupancy: 0.5,
        bank_conflict_free: true,
        split_k: 1,
        heuristic_score: 1.0,
    })
}

/// Sparse vs Dense kernel dispatch heuristic based on density and row-length coefficient of variation.
pub fn choose_sparse_vs_dense_heuristic(
    rows: usize,
    cols: usize,
    row_nnz: &[usize],
) -> &'static str {
    if rows == 0 || cols == 0 || row_nnz.is_empty() {
        return "Dense_GEMM";
    }
    let total_nnz: usize = row_nnz
        .iter()
        .fold(0usize, |acc, &x| acc.saturating_add(x));
    let density = (total_nnz as f64) / ((rows as f64) * (cols as f64));
    if density > 0.25 {
        return "Dense_GEMM";
    }
    let mean = (total_nnz as f64) / (row_nnz.len() as f64);
    let var = row_nnz
        .iter()
        .map(|&c| {
            let d = (c as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (row_nnz.len() as f64);
    let cv = if mean > 1e-9 { var.sqrt() / mean } else { 0.0 };
    if cv < 0.30 && mean >= 4.0 {
        "ELLPACK_SIMD"
    } else {
        "CSR_SpMV"
    }
}

fn simulate_peak_live_bytes(graph: &IrGraph, order: &[NodeId]) -> usize {
    let n = graph.nodes.len();
    let mut rem_uses = vec![0usize; n];
    for node in &graph.nodes {
        for inp in node.op.inputs() {
            rem_uses[inp.0] += 1;
        }
    }
    for &out in &graph.outputs {
        rem_uses[out.0] += 1;
    }

    let mut live_bytes = 0usize;
    let mut peak_bytes = 0usize;
    for &nid in order {
        let node = &graph.nodes[nid.0];
        if !matches!(node.op, OpKind::Input { .. }) {
            live_bytes = live_bytes.saturating_add(node.byte_size());
        }
        peak_bytes = peak_bytes.max(live_bytes);
        for inp in node.op.inputs() {
            rem_uses[inp.0] -= 1;
            if rem_uses[inp.0] == 0 && !matches!(graph.nodes[inp.0].op, OpKind::Input { .. }) {
                live_bytes = live_bytes.saturating_sub(graph.nodes[inp.0].byte_size());
            }
        }
    }
    peak_bytes
}

/// Greedy topological operator-reordering heuristic minimizing peak live activation buffer footprint.
/// At each step, picks the ready SSA node with minimal net memory delta `(alloc_bytes - freed_dying_inputs)`.
/// Returns `(scheduled_order, default_order_peak_bytes, greedy_scheduled_peak_bytes)`.
pub fn greedy_schedule_min_peak_memory(graph: &IrGraph) -> (Vec<NodeId>, usize, usize) {
    let n = graph.nodes.len();
    let default_order: Vec<NodeId> = (0..n).map(NodeId).collect();
    let baseline_peak = simulate_peak_live_bytes(graph, &default_order);

    let mut in_deg = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut rem_uses = vec![0usize; n];

    for node in &graph.nodes {
        let uniq = node.op.unique_input_counts();
        in_deg[node.id.0] = uniq.len();
        for (inp, cnt) in uniq {
            dependents[inp.0].push(node.id.0);
            rem_uses[inp.0] += cnt;
        }
    }
    for &out in &graph.outputs {
        rem_uses[out.0] += 1;
    }

    let mut ready: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
    let mut scheduled = Vec::with_capacity(n);

    while !ready.is_empty() {
        // Choose ready node minimizing (alloc - immediately_freed_after_op), prioritizing inputs first
        let mut best_pos = 0usize;
        let mut best_delta = i128::MAX;
        for (pos, &cand) in ready.iter().enumerate() {
            let node = &graph.nodes[cand];
            if matches!(node.op, OpKind::Input { .. }) {
                best_pos = pos;
                break;
            }
            let alloc = node.byte_size() as i128;
            let mut freed = 0i128;
            for (inp, cnt_in_op) in node.op.unique_input_counts() {
                if rem_uses[inp.0] == cnt_in_op
                    && !matches!(graph.nodes[inp.0].op, OpKind::Input { .. })
                {
                    freed += graph.nodes[inp.0].byte_size() as i128;
                }
            }
            let delta = alloc - freed;
            if delta < best_delta {
                best_delta = delta;
                best_pos = pos;
            }
        }

        let chosen = ready.swap_remove(best_pos);
        scheduled.push(NodeId(chosen));
        for (inp, cnt_in_op) in graph.nodes[chosen].op.unique_input_counts() {
            rem_uses[inp.0] = rem_uses[inp.0].saturating_sub(cnt_in_op);
        }
        for &dep in &dependents[chosen] {
            in_deg[dep] -= 1;
            if in_deg[dep] == 0 {
                ready.push(dep);
            }
        }
    }

    let scheduled_peak = simulate_peak_live_bytes(graph, &scheduled);
    (scheduled, baseline_peak, scheduled_peak)
}

/// $\mathcal{O}(\sqrt{L})$ Griewank/Chen segment activation checkpointing (rematerialization) heuristic.
/// Given per-layer activation sizes `layer_bytes` and a target `vram_budget_bytes`, selects checkpoint
/// boundary indices so `checkpoints_stored + max_segment_recompute <= budget` (or $\lceil\sqrt{L}\rceil$-stride
/// optimal $\mathcal{O}(\sqrt{L})$ schedule when `vram_budget_bytes == usize::MAX` / unconstrained).
/// Returns `(checkpoint_indices, peak_activation_bytes, recompute_overhead_ratio)`.
pub fn plan_activation_checkpointing_sqrt(
    layer_bytes: &[usize],
    vram_budget_bytes: usize,
) -> (Vec<usize>, usize, f64) {
    let l = layer_bytes.len();
    if l == 0 {
        return (Vec::new(), 0, 0.0);
    }
    let sqrt_stride = (l as f64).sqrt().ceil() as usize;
    let eval_stride = |stride: usize| -> (Vec<usize>, usize, f64) {
        let ckpts: Vec<usize> = (0..l).step_by(stride).collect();
        let ckpt_bytes: usize = ckpts
            .iter()
            .fold(0usize, |acc, &idx| acc.saturating_add(layer_bytes[idx]));
        let mut max_seg_internal = 0usize;
        for start in (0..l).step_by(stride) {
            let end = (start + stride).min(l);
            let internal: usize = if end > start + 1 {
                layer_bytes[(start + 1)..end]
                    .iter()
                    .fold(0usize, |acc, &b| acc.saturating_add(b))
            } else {
                0
            };
            max_seg_internal = max_seg_internal.max(internal);
        }
        let peak = ckpt_bytes.saturating_add(max_seg_internal);
        let recomputed_layers = l.saturating_sub(ckpts.len());
        let overhead = (recomputed_layers as f64) / (l as f64);
        (ckpts, peak, overhead)
    };

    if vram_budget_bytes == usize::MAX {
        return eval_stride(sqrt_stride.max(1));
    }

    let mut best_ckpts = Vec::new();
    let mut best_peak = usize::MAX;
    let mut best_overhead = 1.0;

    for stride in 1..=l {
        let (ckpts, peak, overhead) = eval_stride(stride);
        let fits = peak <= vram_budget_bytes;
        let best_fits = best_peak <= vram_budget_bytes;
        let prefer = if fits && !best_fits {
            true
        } else if fits && best_fits {
            overhead < best_overhead - 1e-9
        } else if !fits && !best_fits {
            peak < best_peak || (stride == sqrt_stride && peak == best_peak)
        } else {
            false
        };
        if prefer {
            best_ckpts = ckpts;
            best_peak = peak;
            best_overhead = overhead;
        }
    }
    (best_ckpts, best_peak, best_overhead)
}

/// Estimate HBM/DRAM read+write roundtrip bytes saved by SSA operator fusion & CSE.
pub fn estimate_fusion_memory_savings_bytes(unfused: &IrGraph, fused: &IrGraph) -> usize {
    let traffic = |g: &IrGraph| -> usize {
        let mut bytes = 0usize;
        for node in &g.nodes {
            if matches!(node.op, OpKind::Input { .. }) {
                continue;
            }
            let write_b = node.byte_size();
            let read_b: usize = node
                .op
                .inputs()
                .into_iter()
                .fold(0usize, |acc, id| acc.saturating_add(g.nodes[id.0].byte_size()));
            bytes = bytes.saturating_add(write_b.saturating_add(read_b));
        }
        bytes
    };
    traffic(unfused).saturating_sub(traffic(fused))
}

/// Sequence-length bucketing heuristic minimizing dynamic-batch padding waste.
/// Groups sequences into up to `max_buckets` length buckets aligned to `align_to` (e.g. 8 or 16).
/// Returns `(naive_single_batch_padded_tokens, bucketed_padded_tokens)`.
pub fn bucket_sequence_lengths_heuristic(
    lengths: &[usize],
    max_buckets: usize,
    align_to: usize,
) -> (usize, usize) {
    if lengths.is_empty() {
        return (0, 0);
    }
    let align = align_to.max(1);
    let align_up = |x: usize| x.div_ceil(align).saturating_mul(align);

    let mut sorted = lengths.to_vec();
    sorted.sort_unstable();
    let max_len = align_up(*sorted.last().unwrap());
    let naive_padded = max_len.saturating_mul(sorted.len());

    let b = max_buckets.max(1).min(sorted.len());
    let chunk = sorted.len().div_ceil(b);
    let mut bucketed_padded = 0usize;
    for group in sorted.chunks(chunk) {
        let g_max = align_up(*group.last().unwrap());
        bucketed_padded = bucketed_padded.saturating_add(g_max.saturating_mul(group.len()));
    }
    (naive_padded, bucketed_padded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use metml_core::DType;

    #[test]
    fn autotuner_and_memory_heuristics_improve_efficiency() {
        let caps = DeviceCapabilities {
            supports_fp64: true,
            supports_bf16: true,
            supports_fp8: true,
            supports_tensor_cores: true,
            simd_or_warp_width: 32,
            shared_mem_bytes: 64 * 1024,
            max_parallel_units: 32,
        };
        // Small batch (M=16, N=64) with huge K=4096 triggers Split-K > 1
        let small = autotune_gemm_tile_heuristic(
            GemmShape {
                m: 16,
                n: 64,
                k: 4096,
                elem_bytes: 2,
            },
            &caps,
        );
        assert!(small.split_k > 1 && small.bank_conflict_free);

        // Activation checkpointing reduces 16-layer peak memory from 16MB to <= 8MB
        let layers = vec![1024 * 1024; 16];
        let (ckpts, peak, overhead) = plan_activation_checkpointing_sqrt(&layers, 8 * 1024 * 1024);
        assert!(!ckpts.is_empty() && peak <= 8 * 1024 * 1024 && overhead < 0.85);

        // Greedy operator ordering cuts peak memory on wide multi-branch graph
        let mut g = IrGraph::new();
        let x0 = g.add_input("x0", vec![64, 64], DType::F32);
        let a1 = g.silu(x0);
        let b1 = g.silu(x0);
        let a2 = g.silu(a1);
        let b2 = g.silu(b1);
        let out = g.add(a2, b2).unwrap();
        g.set_outputs(vec![out]);
        let (_, base_peak, sched_peak) = greedy_schedule_min_peak_memory(&g);
        assert!(sched_peak <= base_peak);
    }
}
