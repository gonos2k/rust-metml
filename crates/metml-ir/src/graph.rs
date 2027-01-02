//! Static Single Assignment (SSA) computation graph IR.

use metml_core::{AxiomError, AxiomResult, DType};

/// Index of an SSA value/node inside an `IrGraph`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub usize);

/// Canonical & fused SSA operations.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OpKind {
    Input {
        name: String,
    },
    MatMul {
        lhs: NodeId,
        rhs: NodeId,
    },
    Add {
        lhs: NodeId,
        rhs: NodeId,
    },
    Mul {
        lhs: NodeId,
        rhs: NodeId,
    },
    SiLU {
        input: NodeId,
    },
    RmsNorm {
        input: NodeId,
        weight: NodeId,
        eps_bits: u32,
    },
    Softmax {
        input: NodeId,
    },
    /// Fused `SiLU(MatMul(lhs, rhs) + bias)` — supports 1D row bias `[N]` or 2D addend `[M, N]`.
    FusedMatMulAddSiLU {
        lhs: NodeId,
        rhs: NodeId,
        bias: NodeId,
    },
    /// Fused `RmsNorm(x + residual, weight)` — single-pass residual norm (`x.shape == residual.shape`).
    FusedResidualRmsNorm {
        x: NodeId,
        residual: NodeId,
        weight: NodeId,
        eps_bits: u32,
    },
    /// Fused `SiLU(gate) * up` — single-pass SwiGLU elementwise core (`gate.shape == up.shape`).
    FusedSwiGLU {
        gate: NodeId,
        up: NodeId,
    },
}

impl OpKind {
    pub fn inputs(&self) -> Vec<NodeId> {
        match *self {
            Self::Input { .. } => Vec::new(),
            Self::MatMul { lhs, rhs } | Self::Add { lhs, rhs } | Self::Mul { lhs, rhs } => {
                vec![lhs, rhs]
            }
            Self::SiLU { input } | Self::Softmax { input } => vec![input],
            Self::RmsNorm { input, weight, .. } => vec![input, weight],
            Self::FusedMatMulAddSiLU { lhs, rhs, bias } => vec![lhs, rhs, bias],
            Self::FusedResidualRmsNorm {
                x,
                residual,
                weight,
                ..
            } => vec![x, residual, weight],
            Self::FusedSwiGLU { gate, up } => vec![gate, up],
        }
    }

    /// Unique input `NodeId`s paired with how many times each is referenced by this single SSA op.
    pub fn unique_input_counts(&self) -> Vec<(NodeId, usize)> {
        let mut out: Vec<(NodeId, usize)> = Vec::new();
        for id in self.inputs() {
            if let Some(entry) = out.iter_mut().find(|(existing, _)| *existing == id) {
                entry.1 += 1;
            } else {
                out.push((id, 1));
            }
        }
        out
    }

    pub fn remap_inputs(&self, map: &[Option<NodeId>]) -> Self {
        let r = |id: NodeId| map[id.0].unwrap_or(id);
        match self {
            Self::Input { name } => Self::Input { name: name.clone() },
            Self::MatMul { lhs, rhs } => Self::MatMul {
                lhs: r(*lhs),
                rhs: r(*rhs),
            },
            Self::Add { lhs, rhs } => Self::Add {
                lhs: r(*lhs),
                rhs: r(*rhs),
            },
            Self::Mul { lhs, rhs } => Self::Mul {
                lhs: r(*lhs),
                rhs: r(*rhs),
            },
            Self::SiLU { input } => Self::SiLU { input: r(*input) },
            Self::RmsNorm {
                input,
                weight,
                eps_bits,
            } => Self::RmsNorm {
                input: r(*input),
                weight: r(*weight),
                eps_bits: *eps_bits,
            },
            Self::Softmax { input } => Self::Softmax { input: r(*input) },
            Self::FusedMatMulAddSiLU { lhs, rhs, bias } => Self::FusedMatMulAddSiLU {
                lhs: r(*lhs),
                rhs: r(*rhs),
                bias: r(*bias),
            },
            Self::FusedResidualRmsNorm {
                x,
                residual,
                weight,
                eps_bits,
            } => Self::FusedResidualRmsNorm {
                x: r(*x),
                residual: r(*residual),
                weight: r(*weight),
                eps_bits: *eps_bits,
            },
            Self::FusedSwiGLU { gate, up } => Self::FusedSwiGLU {
                gate: r(*gate),
                up: r(*up),
            },
        }
    }
}

/// Single SSA node carrying inferred shape and dtype metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrNode {
    pub id: NodeId,
    pub op: OpKind,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl IrNode {
    pub fn byte_size(&self) -> usize {
        let numel = self
            .shape
            .iter()
            .fold(1usize, |acc, &d| acc.saturating_mul(d));
        numel.saturating_mul(self.dtype.byte_size().unwrap_or(4))
    }
}

#[inline]
pub(crate) fn broadcast_compatible(ls: &[usize], rs: &[usize]) -> bool {
    ls == rs || (ls.len() == 2 && rs.len() == 1 && ls[1] == rs[0])
}

/// Acyclic SSA computation graph with explicit outputs.
#[derive(Debug, Clone, Default)]
pub struct IrGraph {
    pub nodes: Vec<IrNode>,
    pub outputs: Vec<NodeId>,
}

impl IrGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_input(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        dtype: DType,
    ) -> NodeId {
        self.push_node(OpKind::Input { name: name.into() }, shape, dtype)
    }

    pub fn matmul(&mut self, lhs: NodeId, rhs: NodeId) -> AxiomResult<NodeId> {
        let ls = &self.nodes[lhs.0].shape;
        let rs = &self.nodes[rhs.0].shape;
        if ls.len() != 2 || rs.len() != 2 || ls[1] != rs[0] {
            return Err(AxiomError::IrError(format!(
                "invalid IR matmul shapes {ls:?} x {rs:?}"
            )));
        }
        let shape = vec![ls[0], rs[1]];
        let dt = self.nodes[lhs.0].dtype;
        Ok(self.push_node(OpKind::MatMul { lhs, rhs }, shape, dt))
    }

    pub fn add(&mut self, lhs: NodeId, rhs: NodeId) -> AxiomResult<NodeId> {
        let ls = &self.nodes[lhs.0].shape;
        let rs = &self.nodes[rhs.0].shape;
        if !broadcast_compatible(ls, rs) {
            return Err(AxiomError::IrError(format!(
                "incompatible IR add shapes {ls:?} + {rs:?}"
            )));
        }
        let shape = ls.clone();
        let dt = self.nodes[lhs.0].dtype;
        Ok(self.push_node(OpKind::Add { lhs, rhs }, shape, dt))
    }

    pub fn mul(&mut self, lhs: NodeId, rhs: NodeId) -> AxiomResult<NodeId> {
        let ls = &self.nodes[lhs.0].shape;
        let rs = &self.nodes[rhs.0].shape;
        if !broadcast_compatible(ls, rs) {
            return Err(AxiomError::IrError(format!(
                "incompatible IR mul shapes {ls:?} * {rs:?}"
            )));
        }
        let shape = ls.clone();
        let dt = self.nodes[lhs.0].dtype;
        Ok(self.push_node(OpKind::Mul { lhs, rhs }, shape, dt))
    }

    pub fn silu(&mut self, input: NodeId) -> NodeId {
        let shape = self.nodes[input.0].shape.clone();
        let dt = self.nodes[input.0].dtype;
        self.push_node(OpKind::SiLU { input }, shape, dt)
    }

    pub fn rmsnorm(&mut self, input: NodeId, weight: NodeId, eps: f32) -> NodeId {
        assert!(
            eps.is_finite() && eps > 0.0,
            "IrGraph::rmsnorm requires finite eps > 0"
        );
        let shape = self.nodes[input.0].shape.clone();
        let w_shape = &self.nodes[weight.0].shape;
        assert!(
            !shape.is_empty() && w_shape.len() == 1 && shape.last() == Some(&w_shape[0]),
            "IR rmsnorm shape mismatch: input {shape:?} vs weight {w_shape:?}"
        );
        let dt = self.nodes[input.0].dtype;
        self.push_node(
            OpKind::RmsNorm {
                input,
                weight,
                eps_bits: eps.to_bits(),
            },
            shape,
            dt,
        )
    }

    pub fn softmax(&mut self, input: NodeId) -> NodeId {
        let shape = self.nodes[input.0].shape.clone();
        let dt = self.nodes[input.0].dtype;
        self.push_node(OpKind::Softmax { input }, shape, dt)
    }

    pub fn set_outputs(&mut self, outputs: Vec<NodeId>) {
        self.outputs = outputs;
    }

    /// Materialize a topologically reordered copy of this `IrGraph` (e.g. from `greedy_schedule_min_peak_memory`).
    pub fn reorder(&self, order: &[NodeId]) -> AxiomResult<Self> {
        let n = self.nodes.len();
        if order.len() != n {
            return Err(AxiomError::IrError(format!(
                "reorder permutation length {} != node count {n}",
                order.len()
            )));
        }
        let mut remap: Vec<Option<NodeId>> = vec![None; n];
        let mut out = IrGraph::new();
        for &old_id in order {
            if old_id.0 >= n || remap[old_id.0].is_some() {
                return Err(AxiomError::IrError(format!(
                    "invalid or duplicate NodeId({}) in reorder schedule",
                    old_id.0
                )));
            }
            let node = &self.nodes[old_id.0];
            for dep in node.op.inputs() {
                if remap[dep.0].is_none() {
                    return Err(AxiomError::IrError(format!(
                        "topological violation in reorder: node {} scheduled before dependency {}",
                        old_id.0, dep.0
                    )));
                }
            }
            let remapped_op = node.op.remap_inputs(&remap);
            let new_id = out.push_node(remapped_op, node.shape.clone(), node.dtype);
            remap[old_id.0] = Some(new_id);
        }
        out.outputs = self
            .outputs
            .iter()
            .map(|o| {
                remap
                    .get(o.0)
                    .and_then(|x| *x)
                    .ok_or_else(|| AxiomError::IrError(format!("unmapped output {}", o.0)))
            })
            .collect::<AxiomResult<Vec<_>>>()?;
        Ok(out)
    }

    pub(crate) fn push_node(&mut self, op: OpKind, shape: Vec<usize>, dtype: DType) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(IrNode {
            id,
            op,
            shape,
            dtype,
        });
        id
    }
}
