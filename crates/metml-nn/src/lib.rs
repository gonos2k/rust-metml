#![forbid(unsafe_code)]
//! AxiomDL Layer 4.5 (`metml-nn`):
//! Production local-LLM & Frontier 2025-2027 Deep Learning building blocks:
//! - Byte-Level UTF-8 `BpeTokenizer` & RoPE with YaRN NTK-by-parts long-context scaling
//! - `QuantizedLinear` (`FP8 E4M3`, `MXFP4`, `NF4`)
//! - `PagedKvCache` + `RadixPrefixCache` for zero-fragmentation serving
//! - `AdamW` & `Muon` (Newton-Schulz orthogonalized momentum) optimizers
//! - `LoRAAdapter`, `GRPO`, `DPO`, & `SimPO` post-training alignment
//! - Frontier architectures: `MlaAttention` (DeepSeek MLA), `AuxFreeMoE`, `SelectiveSsm` (Mamba-2),
//!   `GatedDeltaNet`, `differential_attention`, `TitansNeuralMemory`, `RectifiedFlowMatcher`,
//!   `DiTBlockAdaLnZero`, `KanSplineLayer`, `GraphMeshLayer`, `PatchEmbed2D`, `speculative_verify_step`
//! - Complete trainable/inferable `MetLm` decoder-only Transformer

pub mod classical_ml;
pub mod frontier;
pub mod frontier_v7;
pub mod frontier_v8;
pub mod frontier_v9;
pub mod heuristics_dl;
pub mod kv_cache;
pub mod llm;
pub mod optim;
pub mod probabilistic_causal;
pub mod quant;
pub mod rope;
pub mod tda_timeseries_bayes;
pub mod tokenizer;

pub use classical_ml::{
    conformal_prediction_quantile, dbscan_cluster, gbdt_fit_predict_1d, gmm_em_1d,
    hmm_forward_and_viterbi, kernel_ridge_regression_rbf, kmeans_plusplus,
    pagerank_power_iteration, particle_filter_smc_1d, rts_kalman_smoother_1d,
    spectral_clustering_2way, svm_rbf_smo_train, hmc_sample_1d, Gmm1DOutcome, HmmOutcome,
    KMeansOutcome, KrrRbfConfig, LinearSsm1D, SvmRbfModel,
};
pub use frontier::{
    differential_attention, dpo_loss_and_grad, simpo_loss, speculative_verify_step, AuxFreeMoE,
    DiTBlockAdaLnZero, GatedDeltaNet, GraphMeshLayer, KanSplineLayer, MlaAttention, PatchEmbed2D,
    RectifiedFlowMatcher, SelectiveSsm, TitansNeuralMemory,
};
pub use frontier_v7::{
    dp_sgd_clipped_noisy_step, exact_shapley_values, flash_attention_tiled_forward,
    gae_advantages_and_returns, infonce_symmetric_loss_and_grad, integrated_gradients,
    neural_ode_rk4_integrate, ppo_clipped_surrogate_loss, sinkhorn_optimal_transport,
    slstm_stabilized_scan, tabular_q_learning_grid, DpSgdConfig, FlashAttnConfig, QGridConfig,
    QGridOutcome, SinkhornOutcome,
};
pub use frontier_v8::*;
pub use frontier_v9::*;
pub use heuristics_dl::{
    adaptive_speculative_draft_len_heuristic, early_exit_entropy_decision,
    filter_and_sample_logits, h2o_kv_cache_evict, hawq_mixed_precision_bit_allocation,
    length_normalized_beam_decode, lr_range_finder_steepest_heuristic, mcts_puct_plan,
    mixture_of_depths_router, moe_capacity_factor_route, pcgrad_project_conflicting_gradients,
    prune_2_to_4_structured, prune_2_to_4_structured_matrix, reciprocal_rank_fusion_rrf,
    wanda_prune_unstructured, EarlyStoppingMonitor, MctsOutcome, SamplingConfig,
};
pub use kv_cache::{KvBlockId, PagedKvCache, RadixPrefixCache};
pub use llm::{AxiomLm, AxiomLmConfig, MetLm, MetLmConfig};
pub use optim::{
    clip_grad_norm, cosine_lr, grpo_step, AdamW, GrpoConfig, GrpoOutcome, LoRAAdapter, Muon,
};
pub use probabilistic_causal::*;
pub use quant::{QuantScheme, QuantizedLinear};
pub use rope::{RopeConfig, RopeTable};
pub use tda_timeseries_bayes::*;
pub use tokenizer::BpeTokenizer;
