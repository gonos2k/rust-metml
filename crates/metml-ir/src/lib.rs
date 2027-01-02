#![forbid(unsafe_code)]
//! AxiomDL Layer 3 (`metml-ir`):
//! Single SSA computation graph with CSE, algebraic fusion, DCE, interval-coloring
//! static memory planning, live CPU execution, and unified `TileSchedule` lowering
//! to CUDA NVRTC, WGSL (Vulkan/WebGPU), Metal MSL, and ROCm HIP.

pub mod autotune;
pub mod graph;
pub mod passes;
pub mod schedule;

pub use autotune::{
    autotune_gemm_tile_heuristic, bucket_sequence_lengths_heuristic,
    choose_sparse_vs_dense_heuristic, estimate_fusion_memory_savings_bytes,
    greedy_schedule_min_peak_memory, optimal_swizzle_xor_bits,
    plan_activation_checkpointing_sqrt, AutotuneScore, GemmShape,
};
pub use graph::{IrGraph, IrNode, NodeId, OpKind};
pub use passes::{
    optimize_graph, plan_memory_lifetimes, BufferLifetime, MemoryPlan, OptimizationReport,
};
pub use schedule::{execute_cpu, lower_to_target, CodegenTarget, CompiledKernel, TileSchedule};
