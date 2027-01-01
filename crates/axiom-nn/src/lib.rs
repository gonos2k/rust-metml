#![forbid(unsafe_code)]
//! AxiomDL Layer 4.5 (`axiom-nn`):
//! Production local-LLM building blocks:
//! - RoPE with YaRN NTK-by-parts long-context scaling
//! - QuantizedLinear (`FP8 E4M3`, `MXFP4`, `NF4`)
//! - `PagedKvCache` + `RadixPrefixCache` for zero-fragmentation serving
//! - `AdamW` & `Muon` (Newton-Schulz orthogonalized momentum) optimizers
//! - `LoRAAdapter` & `GrpoStep` post-training alignment
//! - Complete trainable/inferable `AxiomLm` decoder-only Transformer

pub mod kv_cache;
pub mod llm;
pub mod optim;
pub mod quant;
pub mod rope;
pub mod tokenizer;

pub use kv_cache::{KvBlockId, PagedKvCache, RadixPrefixCache};
pub use llm::{AxiomLm, AxiomLmConfig};
pub use optim::{
    clip_grad_norm, cosine_lr, grpo_step, AdamW, GrpoConfig, GrpoOutcome, LoRAAdapter, Muon,
};
pub use quant::{QuantScheme, QuantizedLinear};
pub use rope::{RopeConfig, RopeTable};
pub use tokenizer::BpeTokenizer;
