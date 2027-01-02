//! SSA optimization passes: CSE, shape-sound automatic operator fusion, DCE, and best-fit interval memory planner.

use crate::graph::{broadcast_compatible, IrGraph, IrNode, NodeId, OpKind};
use std::collections::{HashMap, HashSet};

/// Summary of optimization passes applied to an `IrGraph`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptimizationReport {
    pub initial_nodes: usize,
    pub final_nodes: usize,
    pub cse_eliminated: usize,
    pub fusions_applied: usize,
    pub dce_eliminated: usize,
}

/// Run the full SSA optimization pipeline: CSE -> Shape-Checked Operator Fusion -> DCE.
pub fn optimize_graph(graph: &IrGraph) -> (IrGraph, OptimizationReport) {
    let initial_nodes = graph.nodes.len();
    let (after_cse, cse_eliminated) = pass_cse(graph);
    let (after_fuse, fusions_applied) = pass_fuse(&after_cse);
    let (final_graph, dce_eliminated) = pass_dce(&after_fuse);
    let report = OptimizationReport {
        initial_nodes,
        final_nodes: final_graph.nodes.len(),
        cse_eliminated,
        fusions_applied,
        dce_eliminated,
    };
    (final_graph, report)
}

/// Common Subexpression Elimination (CSE): deduplicate identical pure SSA operations.
fn pass_cse(graph: &IrGraph) -> (IrGraph, usize) {
    let mut out = IrGraph::new();
    let mut remap: Vec<Option<NodeId>> = vec![None; graph.nodes.len()];
    let mut seen: HashMap<OpKind, NodeId> = HashMap::new();
    let mut eliminated = 0usize;

    for node in &graph.nodes {
        let remapped_op = node.op.remap_inputs(&remap);
        if !matches!(remapped_op, OpKind::Input { .. }) {
            if let Some(&existing) = seen.get(&remapped_op) {
                remap[node.id.0] = Some(existing);
                eliminated += 1;
                continue;
            }
        }
        let new_id = out.push_node(remapped_op.clone(), node.shape.clone(), node.dtype);
        remap[node.id.0] = Some(new_id);
        if !matches!(remapped_op, OpKind::Input { .. }) {
            seen.insert(remapped_op, new_id);
        }
    }

    out.outputs = graph
        .outputs
        .iter()
        .map(|o| remap[o.0].unwrap_or(*o))
        .collect();
    (out, eliminated)
}

/// Shape-verified algebraic operator fusion pass:
/// 1. `SiLU(Add(MatMul(a, b), bias))` -> `FusedMatMulAddSiLU(a, b, bias)` (supports 1D `[N]` or 2D `[M, N]` bias)
/// 2. `RmsNorm(Add(x, residual), w)` -> `FusedResidualRmsNorm(x, residual, w)` ONLY when `x.shape == residual.shape`!
/// 3. `Mul(SiLU(gate), up)` or `Mul(up, SiLU(gate))` -> `FusedSwiGLU(gate, up)` ONLY when `gate.shape == up.shape`!
fn pass_fuse(graph: &IrGraph) -> (IrGraph, usize) {
    let mut use_count = vec![0usize; graph.nodes.len()];
    for node in &graph.nodes {
        for inp in node.op.inputs() {
            use_count[inp.0] += 1;
        }
    }
    for &out in &graph.outputs {
        use_count[out.0] += 1;
    }

    let mut nodes: Vec<IrNode> = graph.nodes.clone();
    let mut fusions = 0usize;

    for i in 0..nodes.len() {
        let op = nodes[i].op.clone();
        match op {
            OpKind::SiLU { input } => {
                if use_count[input.0] == 1 {
                    if let OpKind::Add { lhs, rhs } = nodes[input.0].op {
                        if use_count[lhs.0] == 1 {
                            if let OpKind::MatMul { lhs: a, rhs: b } = nodes[lhs.0].op {
                                if broadcast_compatible(&nodes[lhs.0].shape, &nodes[rhs.0].shape) {
                                    nodes[i].op = OpKind::FusedMatMulAddSiLU {
                                        lhs: a,
                                        rhs: b,
                                        bias: rhs,
                                    };
                                    fusions += 1;
                                }
                            }
                        }
                    }
                }
            }
            OpKind::RmsNorm {
                input,
                weight,
                eps_bits,
            } => {
                if use_count[input.0] == 1 {
                    if let OpKind::Add { lhs, rhs } = nodes[input.0].op {
                        // Guard C-IR-02: `FusedResidualRmsNorm` requires exact residual shape match (`[M, N] == [M, N]`),
                        // NOT a 1D bias broadcast `[M, N] + [N]`!
                        let w_ok = nodes[weight.0].shape.len() == 1
                            && nodes[lhs.0].shape.last() == Some(&nodes[weight.0].shape[0]);
                        if nodes[lhs.0].shape == nodes[rhs.0].shape && w_ok {
                            nodes[i].op = OpKind::FusedResidualRmsNorm {
                                x: lhs,
                                residual: rhs,
                                weight,
                                eps_bits,
                            };
                            fusions += 1;
                        }
                    }
                }
            }
            OpKind::Mul { lhs, rhs } if nodes[lhs.0].shape == nodes[rhs.0].shape => {
                if use_count[lhs.0] == 1 {
                    if let OpKind::SiLU { input: gate } = nodes[lhs.0].op {
                        nodes[i].op = OpKind::FusedSwiGLU { gate, up: rhs };
                        fusions += 1;
                        continue;
                    }
                }
                if use_count[rhs.0] == 1 {
                    if let OpKind::SiLU { input: gate } = nodes[rhs.0].op {
                        nodes[i].op = OpKind::FusedSwiGLU { gate, up: lhs };
                        fusions += 1;
                    }
                }
            }
            _ => {}
        }
    }

    (
        IrGraph {
            nodes,
            outputs: graph.outputs.clone(),
        },
        fusions,
    )
}

/// Dead Code Elimination (DCE): remove nodes unreachable from `graph.outputs` (preserving inputs).
fn pass_dce(graph: &IrGraph) -> (IrGraph, usize) {
    let mut live: HashSet<usize> = HashSet::new();
    let mut stack: Vec<NodeId> = graph.outputs.clone();
    while let Some(id) = stack.pop() {
        if live.insert(id.0) {
            for inp in graph.nodes[id.0].op.inputs() {
                stack.push(inp);
            }
        }
    }
    // Keep Input nodes so named bindings remain deterministic
    for node in &graph.nodes {
        if matches!(node.op, OpKind::Input { .. }) {
            live.insert(node.id.0);
        }
    }

    let mut out = IrGraph::new();
    let mut remap: Vec<Option<NodeId>> = vec![None; graph.nodes.len()];
    let mut eliminated = 0usize;

    for node in &graph.nodes {
        if !live.contains(&node.id.0) {
            eliminated += 1;
            continue;
        }
        let remapped_op = node.op.remap_inputs(&remap);
        let new_id = out.push_node(remapped_op, node.shape.clone(), node.dtype);
        remap[node.id.0] = Some(new_id);
    }
    out.outputs = graph
        .outputs
        .iter()
        .map(|o| remap[o.0].unwrap_or(*o))
        .collect();
    (out, eliminated)
}

/// Liveness span and assigned physical buffer slot for an intermediate SSA tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferLifetime {
    pub node: NodeId,
    pub birth_step: usize,
    pub death_step: usize,
    pub bytes: usize,
    pub slot_id: usize,
}

/// Static memory lifetime plan comparing naive allocation vs. interval-colored buffer reuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryPlan {
    pub lifetimes: Vec<BufferLifetime>,
    pub slot_sizes: Vec<usize>,
    pub naive_total_bytes: usize,
    pub planned_peak_bytes: usize,
}

impl MemoryPlan {
    pub fn savings_percent(&self) -> f64 {
        if self.naive_total_bytes == 0 {
            0.0
        } else {
            100.0 * (1.0 - (self.planned_peak_bytes as f64 / self.naive_total_bytes as f64))
        }
    }
}

/// Compute exact liveness intervals and select true Best-Fit physical buffer slots across non-overlapping intermediates.
pub fn plan_memory_lifetimes(graph: &IrGraph) -> MemoryPlan {
    let n = graph.nodes.len();
    let mut last_use = vec![0usize; n];
    for (step, node) in graph.nodes.iter().enumerate() {
        last_use[node.id.0] = step;
        for inp in node.op.inputs() {
            last_use[inp.0] = last_use[inp.0].max(step);
        }
    }
    for &out in &graph.outputs {
        last_use[out.0] = n;
    }

    let mut slot_end_step: Vec<usize> = Vec::new();
    let mut slot_sizes: Vec<usize> = Vec::new();
    let mut lifetimes = Vec::new();
    let mut naive_total_bytes = 0usize;

    for (step, node) in graph.nodes.iter().enumerate() {
        if matches!(node.op, OpKind::Input { .. }) {
            continue;
        }
        let bytes = node.byte_size();
        naive_total_bytes = naive_total_bytes.saturating_add(bytes);
        let death = last_use[node.id.0];

        // True Best-Fit:
        // 1. Prefer the smallest free slot (`end_s < step`) with `slot_size >= bytes` (zero growth).
        // 2. Otherwise pick the largest free slot (`slot_size < bytes`) to minimize incremental growth.
        let mut best_ge: Option<(usize, usize)> = None;
        let mut best_lt: Option<(usize, usize)> = None;
        for (slot_idx, &end_s) in slot_end_step.iter().enumerate() {
            if end_s < step {
                let sz = slot_sizes[slot_idx];
                if sz >= bytes {
                    if best_ge.is_none_or(|(_, best_sz)| sz < best_sz) {
                        best_ge = Some((slot_idx, sz));
                    }
                } else if best_lt.is_none_or(|(_, best_sz)| sz > best_sz) {
                    best_lt = Some((slot_idx, sz));
                }
            }
        }
        let chosen = best_ge.or(best_lt).map(|(idx, _)| idx);

        let slot_id = if let Some(s) = chosen {
            slot_end_step[s] = death;
            slot_sizes[s] = slot_sizes[s].max(bytes);
            s
        } else {
            let s = slot_sizes.len();
            slot_end_step.push(death);
            slot_sizes.push(bytes);
            s
        };

        lifetimes.push(BufferLifetime {
            node: node.id,
            birth_step: step,
            death_step: death,
            bytes,
            slot_id,
        });
    }

    let planned_peak_bytes = slot_sizes
        .iter()
        .fold(0usize, |acc, &sz| acc.saturating_add(sz));
    MemoryPlan {
        lifetimes,
        slot_sizes,
        naive_total_bytes,
        planned_peak_bytes,
    }
}
