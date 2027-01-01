#![forbid(unsafe_code)]
//! AxiomDL Layer 3 (`axiom-ir`):
//! Single SSA computation graph with CSE, algebraic fusion, DCE, interval-coloring
//! static memory planning, live CPU execution, and unified `TileSchedule` lowering
//! to CUDA NVRTC, WGSL (Vulkan/WebGPU), Metal MSL, and ROCm HIP.

pub mod graph;
pub mod passes;
pub mod schedule;

pub use graph::{IrGraph, IrNode, NodeId, OpKind};
pub use passes::{
    optimize_graph, plan_memory_lifetimes, BufferLifetime, MemoryPlan, OptimizationReport,
};
pub use schedule::{execute_cpu, lower_to_target, CodegenTarget, CompiledKernel, TileSchedule};
