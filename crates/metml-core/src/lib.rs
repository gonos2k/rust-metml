#![forbid(unsafe_code)]
//! AxiomDL Layer 0 (`metml-core`):
//! Zero-dependency, `#![forbid(unsafe_code)]` numerical substrate.
//!
//! Provides:
//! - Rich floating-point & sub-byte quantization codecs (`F64`, `F32`, `F16`, `BF16`,
//!   `FP8 E4M3FN`, `FP8 E5M2`, `MXFP4`, `NF4`, `BitPacked1`)
//! - Counter-based parallel `Philox4x32-10` PRNG for thread/accelerator-invariant streams
//! - Deterministic 0-ULP / Double-Double & Neumaier compensated numerics
//! - Mutability & Mixed-Precision policy guards

pub mod algorithms;
pub mod combinatorics_algebra;
pub mod dtype;
pub mod geom_crypto;
pub mod heuristics;
pub mod philox;
pub mod policy;
pub mod repro;

pub use algorithms::{
    bellman_ford_shortest_paths, dijkstra_shortest_path, dinic_max_flow_min_cut, dwt_db4_1d,
    dwt_haar_1d, dynamic_time_warping_dtw, fft_radix2_inplace, floyd_warshall_apsp,
    huffman_encode_decode, hungarian_min_cost_assignment, idwt_db4_1d, idwt_haar_1d, kmp_search,
    knapsack_01_dp, kruskal_mst, levenshtein_edit_distance, reservoir_sample_vitter, tarjan_scc,
    topological_sort_kahn, welch_psd_f64, CountMinSketch, DisjointSet, HuffmanOutcome, MstOutcome,
};
pub use combinatorics_algebra::*;
pub use dtype::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3, f32_to_fp8_e5m2,
    fp8_e4m3_to_f32, fp8_e5m2_to_f32, BitPackedTernary, DType, MxFp4Block, Nf4Block,
};
pub use geom_crypto::*;
pub use heuristics::{
    ant_colony_tsp, astar_grid_8dir, bayesian_optimize_1d_ei, beam_search_tree,
    differential_evolution, nelder_mead_simplex, nsga2_rank_and_crowding, pso_optimize,
    real_coded_ga, sep_cma_es, simulated_annealing, submodular_greedy_maximize,
    tabu_search_k_subset, tsp_2opt_improve, tsp_nearest_neighbor, tsp_tour_length, AStarOutcome,
    BeamCandidate, DeConfig, GaussianProcess1D, MetaOptOutcome, Nsga2FrontItem, PsoConfig,
    SaConfig, Ucb1Bandit,
};
pub use philox::Philox4x32;
pub use policy::{AxiomError, AxiomResult, MutabilityState, PrecisionPolicy};
pub use repro::{
    repro_dot_f32, repro_sum_f32, repro_sum_f64, DoubleDouble, NeumaierSum, OnlineSoftmaxAcc,
};
