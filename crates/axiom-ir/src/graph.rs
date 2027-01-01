//! Static Single Assignment (SSA) computation graph IR.

use axiom_core::{AxiomError, AxiomResult, DType};

/// Index of an SSA value/node inside an `IrGraph`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub usize);

/// Canonical & fused SSA operations.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OpKind {
    Input { name: String },
    MatMul { lhs: NodeId, rhs: NodeId },
    Add { lhs: NodeId, rhs: NodeId },
    Mul { lhs: NodeId, rhs: NodeId },
    SiLU { input: NodeId },
    RmsNorm { input: NodeId, weight: NodeId, eps_bits: u32 },
    Softmax { input: NodeId },
    /// Fused `SiLU(MatMul(lhs, rhs) + bias)` — eliminates 2 intermediate HBM round-trips.
    FusedMatMulAddSiLU { lhs: NodeId, rhs: NodeId, bias: NodeId },
    /// Fused `RmsNorm(x + residual, weight)` — single-pass residual norm.
    FusedResidualRmsNorm { x: NodeId, residual: NodeId, weight: NodeId, eps_bits: u32 },
    /// Fused `SiLU(gate) * up` — single-pass SwiGLU elementwise core.
    FusedSwiGLU { gate: NodeId, up: NodeId },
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
        let numel: usize = self.shape.iter().product();
        numel * self.dtype.byte_size().unwrap_or(4)
    }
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

    pub fn add_input(&mut self, name: impl Into<String>, shape: Vec<usize>, dtype: DType) -> NodeId {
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
        let shape = self.nodes[lhs.0].shape.clone();
        let dt = self.nodes[lhs.0].dtype;
        Ok(self.push_node(OpKind::Add { lhs, rhs }, shape, dt))
    }

    pub fn mul(&mut self, lhs: NodeId, rhs: NodeId) -> AxiomResult<NodeId> {
        let shape = self.nodes[lhs.0].shape.clone();
        let dt = self.nodes[lhs.0].dtype;
        Ok(self.push_node(OpKind::Mul { lhs, rhs }, shape, dt))
    }

    pub fn silu(&mut self, input: NodeId) -> NodeId {
        let shape = self.nodes[input.0].shape.clone();
        let dt = self.nodes[input.0].dtype;
        self.push_node(OpKind::SiLU { input }, shape, dt)
    }

    pub fn rmsnorm(&mut self, input: NodeId, weight: NodeId, eps: f32) -> NodeId {
        let shape = self.nodes[input.0].shape.clone();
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
