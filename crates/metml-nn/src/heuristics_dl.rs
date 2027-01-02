//! Frontier Deep Learning, Test-Time Compute Search, Compression, KV-Eviction & Training Heuristics
//! (`metml-nn::heuristics_dl`, `#![forbid(unsafe_code)]`):
//! - PUCT Monte Carlo Tree Search (`mcts_puct_plan`, `MctsOutcome`) for test-time reasoning & decision planning
//! - Combined `Top-K` + `Top-P` (Nucleus) + `Min-P` + Repetition-Penalty sampling & Length-Normalized Beam Decoding
//! - Wanda ($|W| \cdot \|X\|_2$) unstructured pruning, 2:4 Tensor-Core structured sparsity, and HAWQ sensitivity bit allocation
//! - H2O (Heavy-Hitter Oracle) KV-cache eviction, Shannon-entropy Early-Exit gate, Mixture-of-Depths (MoD), and MoE Capacity Factor routing
//! - LR Range Finder steepest-descent heuristic, Patience Early-Stopping/Plateau decay, PCGrad gradient conflict projection,
//!   Adaptive Speculative Draft-Length $\gamma$ heuristic, and Reciprocal Rank Fusion (RRF) hybrid RAG retrieval.

use std::collections::BTreeMap;

/// Outcome of a PUCT Monte Carlo Tree Search planning run.
#[derive(Debug, Clone)]
pub struct MctsOutcome {
    pub best_root_action: usize,
    pub root_action_visits: Vec<usize>,
    pub root_action_q_values: Vec<f64>,
    pub root_value_estimate: f64,
}

#[derive(Debug, Clone)]
struct MctsNode<S> {
    state: S,
    parent: Option<(usize, usize)>, // (parent_node_idx, action_idx)
    priors: Vec<f64>,
    child_nodes: Vec<Option<usize>>,
    edge_visits: Vec<usize>,
    edge_value_sums: Vec<f64>,
    edge_rewards: Vec<f64>,
    total_visits: usize,
    is_terminal: bool,
}

/// AlphaZero / Reasoning-LLM PUCT Monte Carlo Tree Search heuristic:
/// selects actions maximizing $Q(s, a) + c_{\text{puct}} P(s, a) \frac{\sqrt{N(s) + 1}}{1 + N(s, a)}$.
///
/// - `evaluate(&state)` returns `(action_priors, leaf_value_estimate, is_terminal)`.
/// - `transition(&state, action_idx)` returns `(next_state, immediate_step_reward)`.
pub fn mcts_puct_plan<S, EvalFn, TransFn>(
    root_state: S,
    simulations: usize,
    c_puct: f64,
    discount_gamma: f64,
    mut evaluate: EvalFn,
    mut transition: TransFn,
) -> MctsOutcome
where
    S: Clone,
    EvalFn: FnMut(&S) -> (Vec<f64>, f64, bool),
    TransFn: FnMut(&S, usize) -> (S, f64),
{
    let (root_priors, root_v, root_term) = evaluate(&root_state);
    let n_actions = root_priors.len();
    let mut arena = Vec::with_capacity(simulations + 1);
    arena.push(MctsNode {
        state: root_state,
        parent: None,
        priors: root_priors,
        child_nodes: vec![None; n_actions],
        edge_visits: vec![0; n_actions],
        edge_value_sums: vec![0.0; n_actions],
        edge_rewards: vec![0.0; n_actions],
        total_visits: 1,
        is_terminal: root_term,
    });

    if root_term || n_actions == 0 {
        return MctsOutcome {
            best_root_action: 0,
            root_action_visits: vec![0; n_actions],
            root_action_q_values: vec![0.0; n_actions],
            root_value_estimate: root_v,
        };
    }

    for _ in 0..simulations {
        let mut curr = 0usize;
        let leaf_value: f64;

        loop {
            if arena[curr].is_terminal || arena[curr].priors.is_empty() {
                let (_, v, _) = evaluate(&arena[curr].state);
                leaf_value = v;
                break;
            }
            let sqrt_n = ((arena[curr].total_visits + 1) as f64).sqrt();
            let mut best_a = 0usize;
            let mut best_puct = f64::NEG_INFINITY;
            for a in 0..arena[curr].priors.len() {
                let visits = arena[curr].edge_visits[a];
                let q = if visits > 0 {
                    arena[curr].edge_value_sums[a] / (visits as f64)
                } else {
                    0.0
                };
                let u = c_puct * arena[curr].priors[a] * sqrt_n / (1.0 + visits as f64);
                if q + u > best_puct {
                    best_puct = q + u;
                    best_a = a;
                }
            }

            if let Some(child_idx) = arena[curr].child_nodes[best_a] {
                curr = child_idx;
            } else {
                let (next_state, reward) = transition(&arena[curr].state, best_a);
                let (priors, v_est, is_term) = evaluate(&next_state);
                let na = priors.len();
                let new_idx = arena.len();
                arena[curr].child_nodes[best_a] = Some(new_idx);
                arena[curr].edge_rewards[best_a] = reward;
                arena.push(MctsNode {
                    state: next_state,
                    parent: Some((curr, best_a)),
                    priors,
                    child_nodes: vec![None; na],
                    edge_visits: vec![0; na],
                    edge_value_sums: vec![0.0; na],
                    edge_rewards: vec![0.0; na],
                    total_visits: 1,
                    is_terminal: is_term,
                });
                curr = new_idx;
                leaf_value = v_est;
                break;
            }
        }

        // Backpropagate discounted returns up to root
        let mut ret = leaf_value;
        let mut walk = curr;
        while let Some((p_idx, act)) = arena[walk].parent {
            ret = arena[p_idx].edge_rewards[act] + discount_gamma * ret;
            arena[p_idx].edge_visits[act] += 1;
            arena[p_idx].edge_value_sums[act] += ret;
            arena[p_idx].total_visits += 1;
            walk = p_idx;
        }
    }

    let root = &arena[0];
    let q_vals: Vec<f64> = (0..n_actions)
        .map(|a| {
            if root.edge_visits[a] > 0 {
                root.edge_value_sums[a] / (root.edge_visits[a] as f64)
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let best_root_action = (0..n_actions)
        .max_by(|&a, &b| {
            root.edge_visits[a]
                .cmp(&root.edge_visits[b])
                .then_with(|| q_vals[a].total_cmp(&q_vals[b]))
        })
        .unwrap_or(0);
    let total_v: f64 = root.edge_value_sums.iter().sum();
    let total_n: usize = root.edge_visits.iter().sum();

    MctsOutcome {
        best_root_action,
        root_action_visits: root.edge_visits.clone(),
        root_action_q_values: q_vals,
        root_value_estimate: if total_n > 0 {
            total_v / (total_n as f64)
        } else {
            root_v
        },
    }
}

/// Heuristic LLM decoding configuration (`Top-K`, `Top-P` Nucleus, `Min-P`, Temperature, Repetition Penalty).
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.15,
        }
    }
}

/// Apply repetition penalty, temperature, `top-k`, `min-p`, and `top-p` (Nucleus) truncation heuristics
/// to raw `logits`, returning `(sampled_token_id, filtered_probabilities)`.
pub fn filter_and_sample_logits(
    logits: &[f32],
    history_tokens: &[usize],
    cfg: SamplingConfig,
    uniform_u01: f32,
) -> (usize, Vec<f32>) {
    assert!(!logits.is_empty());
    let mut adj: Vec<f32> = logits
        .iter()
        .map(|&v| if v.is_nan() { f32::NEG_INFINITY } else { v })
        .collect();
    if adj.iter().all(|&v| v == f32::NEG_INFINITY) {
        adj.fill(0.0);
    }

    let rep = if cfg.repetition_penalty.is_finite() {
        cfg.repetition_penalty.max(1.0)
    } else {
        1.0
    };
    if rep > 1.0 {
        // Keskar et al. (CTRL): penalize each distinct token in history at most ONCE
        let mut seen = vec![false; adj.len()];
        for &tok in history_tokens {
            if tok < adj.len() && !seen[tok] {
                seen[tok] = true;
                if adj[tok].is_finite() {
                    if adj[tok] > 0.0 {
                        adj[tok] /= rep;
                    } else if adj[tok] < 0.0 {
                        adj[tok] *= rep;
                    }
                }
            }
        }
    }

    let temp = if cfg.temperature.is_finite() {
        cfg.temperature.max(1e-4)
    } else {
        1.0
    };
    let inf_count = adj.iter().filter(|&&v| v == f32::INFINITY).count();
    let mut probs: Vec<f32> = if inf_count > 0 {
        // +Inf logits strictly dominate all finite and -Inf logits
        let share = 1.0 / (inf_count as f32);
        adj.iter()
            .map(|&v| if v == f32::INFINITY { share } else { 0.0 })
            .collect()
    } else {
        let max_l = adj
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if max_l == f32::NEG_INFINITY {
            vec![1.0 / (adj.len() as f32); adj.len()]
        } else {
            adj.iter()
                .map(|&l| {
                    if l.is_finite() {
                        ((l - max_l) / temp).exp()
                    } else {
                        0.0
                    }
                })
                .collect()
        }
    };
    let sum_p: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum_p.max(1e-12);
    }

    let mut ranked: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    let p_max = ranked[0].1;
    let k_limit = if cfg.top_k == 0 {
        ranked.len()
    } else {
        cfg.top_k.min(ranked.len())
    };
    let min_p = if cfg.min_p.is_finite() {
        cfg.min_p.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let min_p_thresh = min_p * p_max;
    let top_p_thresh = if cfg.top_p.is_finite() {
        cfg.top_p.clamp(1e-4, 1.0)
    } else {
        1.0
    };

    let mut keep = vec![false; probs.len()];
    let mut cum_p = 0.0f32;
    for (rank, &(idx, p)) in ranked.iter().enumerate() {
        if rank == 0 {
            keep[idx] = true;
            cum_p += p;
            continue;
        }
        if rank >= k_limit || p < min_p_thresh || cum_p >= top_p_thresh {
            break;
        }
        keep[idx] = true;
        cum_p += p;
    }

    let mut filtered = vec![0.0f32; probs.len()];
    let mut kept_sum = 0.0f32;
    for i in 0..probs.len() {
        if keep[i] {
            filtered[i] = probs[i];
            kept_sum += probs[i];
        }
    }
    for p in &mut filtered {
        *p /= kept_sum.max(1e-12);
    }

    let target = if uniform_u01.is_finite() {
        uniform_u01.clamp(0.0, 0.999_999)
    } else {
        0.0
    };
    let mut cdf = 0.0f32;
    let mut chosen = ranked[0].0;
    for &(idx, _) in &ranked {
        if filtered[idx] > 0.0 {
            cdf += filtered[idx];
            if cdf >= target {
                chosen = idx;
                break;
            }
        }
    }
    (chosen, filtered)
}

/// Length-normalized sequence Beam Search decoding heuristic ($\text{score} / ((5 + L)/6)^\alpha$).
/// `next_log_probs(&seq)` returns log-probabilities over the vocabulary for the next step.
/// Returns `(best_token_sequence, raw_log_prob_sum)`.
pub fn length_normalized_beam_decode<F>(
    prompt: &[usize],
    steps: usize,
    beam_width: usize,
    length_penalty_alpha: f64,
    eos_token: Option<usize>,
    mut next_log_probs: F,
) -> (Vec<usize>, f64)
where
    F: FnMut(&[usize]) -> Vec<f64>,
{
    let k = beam_width.max(1);
    let alpha = if length_penalty_alpha.is_finite() {
        length_penalty_alpha
    } else {
        0.0
    };
    let mut beams: Vec<(Vec<usize>, f64, bool)> = vec![(prompt.to_vec(), 0.0, false)];

    let norm_score = |logp: f64, gen_len: usize| -> f64 {
        let lp = ((5.0 + gen_len as f64) / 6.0).powf(alpha);
        logp / lp.max(1e-30)
    };

    for _ in 0..steps {
        let mut pool: Vec<(Vec<usize>, f64, bool)> = Vec::new();
        for (seq, logp, done) in &beams {
            if *done {
                pool.push((seq.clone(), *logp, true));
                continue;
            }
            let lps = next_log_probs(seq);
            if lps.is_empty() {
                pool.push((seq.clone(), *logp, true));
                continue;
            }
            let mut top_toks: Vec<(usize, f64)> = lps.into_iter().enumerate().collect();
            top_toks.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(tok, lp) in top_toks.iter().take(k) {
                let mut ns = seq.clone();
                ns.push(tok);
                let is_eos = eos_token == Some(tok);
                pool.push((ns, *logp + lp, is_eos));
            }
        }
        if pool.is_empty() {
            break;
        }
        pool.sort_by(|a, b| {
            let sa = norm_score(a.1, a.0.len().saturating_sub(prompt.len()));
            let sb = norm_score(b.1, b.0.len().saturating_sub(prompt.len()));
            sb.total_cmp(&sa)
        });
        pool.truncate(k);
        beams = pool;
    }
    (beams[0].0.clone(), beams[0].1)
}

/// Wanda (Sun et al., Pruning by Weights AND Activations) training-free unstructured sparsity heuristic:
/// per output row $i$, scores $S_{ij} = |W_{ij}| \cdot \|X_j\|_2$ and prunes the lowest `sparsity_ratio` fraction.
pub fn wanda_prune_unstructured(
    weights: &[f32],
    out_dim: usize,
    in_dim: usize,
    input_col_l2_norms: &[f32],
    sparsity_ratio: f32,
) -> Vec<f32> {
    assert_eq!(weights.len(), out_dim * in_dim);
    assert_eq!(input_col_l2_norms.len(), in_dim);
    let prune_k = ((in_dim as f32) * sparsity_ratio.clamp(0.0, 0.99)).round() as usize;
    let mut out = weights.to_vec();

    for r in 0..out_dim {
        let row_off = r * in_dim;
        let mut scores: Vec<(usize, f32)> = (0..in_dim)
            .map(|c| (c, weights[row_off + c].abs() * input_col_l2_norms[c]))
            .collect();
        scores.sort_by(|a, b| a.1.total_cmp(&b.1));
        for &(c, _) in scores.iter().take(prune_k) {
            out[row_off + c] = 0.0;
        }
    }
    out
}

/// Hardware Tensor-Core **2:4 Structured Semi-Sparse** pruning heuristic:
/// in every contiguous 4-element block, preserves exactly the top 2 entries by $|W| \cdot \|X\|_2$.
pub fn prune_2_to_4_structured(weights: &[f32], col_norms: Option<&[f32]>) -> Vec<f32> {
    assert!(weights.len().is_multiple_of(4));
    let mut out = vec![0.0f32; weights.len()];
    let n_cols = col_norms.map_or(weights.len(), <[f32]>::len).max(1);

    for (blk_idx, chunk) in weights.as_chunks::<4>().0.iter().enumerate() {
        let base = blk_idx * 4;
        let mut idx_score: [(usize, f32); 4] = std::array::from_fn(|k| {
            let norm = col_norms.map_or(1.0, |cn| cn[(base + k) % n_cols]);
            let score = chunk[k].abs() * norm;
            (k, if score.is_finite() { score } else { f32::NEG_INFINITY })
        });
        idx_score.sort_by(|a, b| b.1.total_cmp(&a.1));
        out[base + idx_score[0].0] = chunk[idx_score[0].0];
        out[base + idx_score[1].0] = chunk[idx_score[1].0];
    }
    out
}

/// Row-aligned 2:4 Tensor-Core structured pruning on a 2D `[rows, cols]` matrix (`cols % 4 == 0`).
pub fn prune_2_to_4_structured_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_norms: Option<&[f32]>,
) -> metml_core::AxiomResult<Vec<f32>> {
    if cols == 0 || !cols.is_multiple_of(4) {
        return Err(metml_core::AxiomError::InvalidArgument(format!(
            "2:4 structured matrix pruning requires non-zero cols divisible by 4 (got cols={cols})"
        )));
    }
    if weights.len() != rows.saturating_mul(cols) {
        return Err(metml_core::AxiomError::ShapeMismatch {
            expected: vec![rows, cols],
            actual: vec![weights.len()],
        });
    }
    if let Some(cn) = col_norms {
        if cn.len() != cols {
            return Err(metml_core::AxiomError::ShapeMismatch {
                expected: vec![cols],
                actual: vec![cn.len()],
            });
        }
    }
    Ok(prune_2_to_4_structured(weights, col_norms))
}

/// HAWQ-inspired sensitivity-weighted Mixed-Precision Bit Allocation knapsack heuristic:
/// assigns `4` (`NF4`), `8` (`FP8`), or `16` (`BF16`) bits to each layer to minimize quantization
/// perturbation $\sum_l \text{trace}(H_l) \cdot N_l \cdot 4^{-b_l / 2}$ under `max_vram_bytes`.
/// Returns `(bits_per_layer, total_allocated_bytes, weighted_distortion)`.
pub fn hawq_mixed_precision_bit_allocation(
    layer_params: &[usize],
    layer_hessian_traces: &[f64],
    max_vram_bytes: usize,
) -> (Vec<u8>, usize, f64) {
    let l = layer_params.len().min(layer_hessian_traces.len());
    let mut bits = vec![4u8; l];
    let bytes_of =
        |n_params: usize, b: u8| -> usize { n_params.saturating_mul(b as usize).div_ceil(8) };
    let distortion_of = |idx: usize, b: u8| -> f64 {
        let noise_scale = match b {
            4 => 1.0 / 16.0,
            8 => 1.0 / 256.0,
            _ => 1.0 / 65536.0,
        };
        layer_hessian_traces[idx].max(1e-9) * (layer_params[idx] as f64) * noise_scale
    };

    let mut used_bytes: usize =
        (0..l).fold(0usize, |acc, i| acc.saturating_add(bytes_of(layer_params[i], 4)));

    // Greedy marginal distortion-reduction per extra byte upgrade (4 -> 8 -> 16)
    loop {
        let mut best_upgrade: Option<(usize, u8, usize, f64)> = None;
        for i in 0..l {
            let next_b = match bits[i] {
                4 => 8,
                8 => 16,
                _ => continue,
            };
            let extra_bytes =
                bytes_of(layer_params[i], next_b).saturating_sub(bytes_of(layer_params[i], bits[i]));
            if used_bytes.saturating_add(extra_bytes) > max_vram_bytes {
                continue;
            }
            let gain = distortion_of(i, bits[i]) - distortion_of(i, next_b);
            let efficiency = gain / (extra_bytes.max(1) as f64);
            if best_upgrade.is_none_or(|(_, _, _, best_eff)| efficiency > best_eff) {
                best_upgrade = Some((i, next_b, extra_bytes, efficiency));
            }
        }
        if let Some((idx, nb, eb, _)) = best_upgrade {
            bits[idx] = nb;
            used_bytes = used_bytes.saturating_add(eb);
        } else {
            break;
        }
    }

    let total_dist: f64 = (0..l).map(|i| distortion_of(i, bits[i])).sum();
    (bits, used_bytes, total_dist)
}

/// H2O (Heavy-Hitter Oracle) KV-Cache eviction heuristic:
/// retains the `recent_window` most recent tokens plus top `(budget - recent_window)` historical
/// Heavy-Hitter tokens ranked by cumulative attention score, returned in sorted position order.
pub fn h2o_kv_cache_evict(
    cumulative_attn_scores: &[f32],
    budget_tokens: usize,
    recent_window: usize,
) -> Vec<usize> {
    let n = cumulative_attn_scores.len();
    if budget_tokens >= n {
        return (0..n).collect();
    }
    let rec = recent_window.min(budget_tokens);
    let hh_budget = budget_tokens - rec;
    let hist_end = n.saturating_sub(rec);

    let mut hist: Vec<(usize, f32)> = cumulative_attn_scores[..hist_end]
        .iter()
        .copied()
        .enumerate()
        .collect();
    hist.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut kept: Vec<usize> = hist.into_iter().take(hh_budget).map(|p| p.0).collect();
    kept.extend(hist_end..n);
    kept.sort_unstable();
    kept
}

/// Dynamic Layer Early-Exit confidence heuristic based on output Shannon entropy $H(p) \le \tau$.
/// Returns `(should_exit_early, shannon_entropy_nats, predicted_token)`.
pub fn early_exit_entropy_decision(
    logits: &[f32],
    max_entropy_nats: f32,
) -> (bool, f32, usize) {
    assert!(!logits.is_empty());
    let has_nan = logits.iter().any(|v| v.is_nan());
    if has_nan {
        let best_tok = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nan())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
        return (false, (logits.len() as f32).ln(), best_tok);
    }

    let inf_count = logits.iter().filter(|&&v| v == f32::INFINITY).count();
    if inf_count > 0 {
        let best_tok = logits
            .iter()
            .position(|&v| v == f32::INFINITY)
            .unwrap_or(0);
        let entropy = (inf_count as f32).ln();
        let exit = max_entropy_nats.is_finite() && entropy <= max_entropy_nats;
        return (exit, entropy, best_tok);
    }

    let max_l = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if max_l == f32::NEG_INFINITY {
        let entropy = (logits.len() as f32).ln();
        let exit = max_entropy_nats.is_finite() && entropy <= max_entropy_nats;
        return (exit, entropy, 0);
    }

    let exps: Vec<f32> = logits
        .iter()
        .map(|&v| if v.is_finite() { (v - max_l).exp() } else { 0.0 })
        .collect();
    let sum_e: f32 = exps.iter().sum();
    let mut entropy = 0.0f32;
    let mut best_tok = 0usize;
    let mut best_p = -1.0f32;
    for (i, &e) in exps.iter().enumerate() {
        let p = e / sum_e.max(1e-12);
        if p > 1e-12 {
            entropy -= p * p.ln();
        }
        if p > best_p {
            best_p = p;
            best_tok = i;
        }
    }
    let entropy = entropy.max(0.0);
    let should_exit = max_entropy_nats.is_finite() && entropy <= max_entropy_nats;
    (should_exit, entropy, best_tok)
}

/// Mixture-of-Depths (MoD, Raposo et al.) dynamic token-routing heuristic:
/// selects top `ceil(capacity_ratio * seq_len)` tokens by router importance score for full block compute,
/// routing remaining tokens through zero-FLOP residual bypass.
pub fn mixture_of_depths_router(token_scores: &[f32], capacity_ratio: f32) -> Vec<bool> {
    let n = token_scores.len();
    let cr = if capacity_ratio.is_finite() {
        capacity_ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let k = ((n as f32) * cr).ceil() as usize;
    let mut order: Vec<(usize, f32)> = token_scores.iter().copied().enumerate().collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut active = vec![false; n];
    for &(idx, _) in order.iter().take(k.min(n)) {
        active[idx] = true;
    }
    active
}

/// Capacity-factor MoE expert routing heuristic (`cap = ceil(capacity_factor * n_tokens / n_experts)`):
/// assigns highest-probability tokens per expert up to capacity and drops overflow tokens (`None` -> residual bypass).
/// Returns `(assigned_expert_or_dropped, dropped_count)`.
pub fn moe_capacity_factor_route(
    top1_experts: &[usize],
    router_probs: &[f32],
    n_experts: usize,
    capacity_factor: f32,
) -> (Vec<Option<usize>>, usize) {
    let n_tok = top1_experts.len().min(router_probs.len());
    if n_experts == 0 {
        return (vec![None; n_tok], n_tok);
    }
    if n_tok == 0 {
        return (Vec::new(), 0);
    }
    let cf = if capacity_factor.is_finite() {
        capacity_factor.max(0.0)
    } else {
        0.0
    };
    let cap = (((n_tok as f32) / (n_experts as f32)) * cf).ceil() as usize;

    let mut order: Vec<usize> = (0..n_tok).collect();
    order.sort_by(|&a, &b| router_probs[b].total_cmp(&router_probs[a]));

    let mut load = vec![0usize; n_experts];
    let mut assignment = vec![None; n_tok];
    let mut dropped = 0usize;

    for idx in order {
        let e = top1_experts[idx] % n_experts;
        if load[e] < cap {
            load[e] += 1;
            assignment[idx] = Some(e);
        } else {
            dropped += 1;
        }
    }
    (assignment, dropped)
}

/// Leslie Smith Exponential LR Range-Test heuristic:
/// finds the learning rate exhibiting the steepest negative loss slope $\mathrm{d}L / \mathrm{d}(\log_{10} \text{LR})$
/// strictly prior to divergence ($L > 1.5 \cdot L_{\min}$).
pub fn lr_range_finder_steepest_heuristic(lrs: &[f64], losses: &[f64]) -> (f64, usize) {
    let n = lrs.len().min(losses.len());
    assert!(n >= 3);
    let mut running_min = if losses[0].is_finite() {
        losses[0]
    } else {
        f64::INFINITY
    };
    let mut best_idx = 1usize;
    let mut steepest_slope = f64::INFINITY;

    for i in 1..(n - 1) {
        if !losses[i].is_finite() || !losses[i + 1].is_finite() {
            break;
        }
        if !losses[i - 1].is_finite() {
            running_min = running_min.min(losses[i]);
            continue;
        }
        running_min = running_min.min(losses[i]);
        if losses[i] > 1.35 * running_min && i > 2 {
            break;
        }
        let d_log_lr = (lrs[i + 1].max(1e-15).log10() - lrs[i - 1].max(1e-15).log10()).max(1e-9);
        let slope = (losses[i + 1] - losses[i - 1]) / d_log_lr;
        if slope.is_finite() && slope < steepest_slope {
            steepest_slope = slope;
            best_idx = i;
        }
    }
    (lrs[best_idx], best_idx)
}

/// Validation plateau LR decay & Patience Early-Stopping heuristic monitor.
#[derive(Debug, Clone)]
pub struct EarlyStoppingMonitor {
    pub best_loss: f64,
    pub min_delta: f64,
    pub lr_patience: usize,
    pub stop_patience: usize,
    pub stale_epochs: usize,
    pub lr_scale: f64,
}

impl EarlyStoppingMonitor {
    pub fn new(min_delta: f64, lr_patience: usize, stop_patience: usize) -> Self {
        Self {
            best_loss: f64::INFINITY,
            min_delta,
            lr_patience: lr_patience.max(1),
            stop_patience: stop_patience.max(2),
            stale_epochs: 0,
            lr_scale: 1.0,
        }
    }

    /// Observe `val_loss` and return `(should_stop, updated_lr_scale)`.
    pub fn step(&mut self, val_loss: f64) -> (bool, f64) {
        if val_loss + self.min_delta < self.best_loss {
            self.best_loss = val_loss;
            self.stale_epochs = 0;
        } else {
            self.stale_epochs += 1;
            if self.stale_epochs.is_multiple_of(self.lr_patience) {
                self.lr_scale *= 0.5;
            }
        }
        (self.stale_epochs >= self.stop_patience, self.lr_scale)
    }
}

/// PCGrad (Yu et al., Projecting Conflicting Gradients) multi-objective / physics-informed DL heuristic:
/// if $\langle g_1, g_2 \rangle < 0$, projects each task gradient onto the normal plane of the other
/// before summing, eliminating destructive interference. Returns `(combined_grad, initial_cosine_sim)`.
pub fn pcgrad_project_conflicting_gradients(g1: &[f32], g2: &[f32]) -> (Vec<f32>, f32) {
    let n = g1.len().min(g2.len());
    let dot: f32 = (0..n).map(|i| g1[i] * g2[i]).sum();
    let n1_sq: f32 = (0..n).map(|i| g1[i] * g1[i]).sum();
    let n2_sq: f32 = (0..n).map(|i| g2[i] * g2[i]).sum();
    let cos = dot / (n1_sq.sqrt() * n2_sq.sqrt()).max(1e-12);

    let mut out = vec![0.0f32; n];
    if dot < 0.0 {
        let c1 = dot / n2_sq.max(1e-12);
        let c2 = dot / n1_sq.max(1e-12);
        for i in 0..n {
            let p1 = g1[i] - c1 * g2[i];
            let p2 = g2[i] - c2 * g1[i];
            out[i] = p1 + p2;
        }
    } else {
        for i in 0..n {
            out[i] = g1[i] + g2[i];
        }
    }
    (out, cos)
}

/// Adaptive Speculative Decoding lookahead heuristic choosing optimal draft length $\gamma \in [1, \gamma_{\max}]$
/// maximizing net speedup $\frac{\mathbb{E}[\text{accepted}] + 1}{1 + \gamma \cdot c_{\text{draft}}}$ from EMA acceptance rate $\alpha$.
pub fn adaptive_speculative_draft_len_heuristic(
    ema_accept_rate: f64,
    draft_to_target_cost_ratio: f64,
    max_gamma: usize,
) -> usize {
    let alpha = ema_accept_rate.clamp(0.0, 0.999);
    let c_d = draft_to_target_cost_ratio.clamp(0.01, 1.0);
    let mut best_g = 1usize;
    let mut best_speedup = 0.0;

    for g in 1..=max_gamma.max(1) {
        let expected_tokens = if (1.0 - alpha).abs() < 1e-6 {
            (g + 1) as f64
        } else {
            (1.0 - alpha.powi((g + 1) as i32)) / (1.0 - alpha)
        };
        let wall_cost = 1.0 + (g as f64) * c_d;
        let speedup = expected_tokens / wall_cost;
        if speedup > best_speedup {
            best_speedup = speedup;
            best_g = g;
        }
    }
    best_g
}

/// Reciprocal Rank Fusion (RRF, Cormack et al.) hybrid dense + lexical RAG ranking heuristic:
/// $\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)}$.
pub fn reciprocal_rank_fusion_rrf(
    dense_doc_ids: &[usize],
    lexical_doc_ids: &[usize],
    rrf_k: f64,
) -> Vec<(usize, f64)> {
    let mut scores: BTreeMap<usize, f64> = BTreeMap::new();
    let k = rrf_k.max(1.0);
    for (rank, &doc) in dense_doc_ids.iter().enumerate() {
        *scores.entry(doc).or_insert(0.0) += 1.0 / (k + (rank + 1) as f64);
    }
    for (rank, &doc) in lexical_doc_ids.iter().enumerate() {
        *scores.entry(doc).or_insert(0.0) += 1.0 / (k + (rank + 1) as f64);
    }
    let mut ranked: Vec<(usize, f64)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn puct_mcts_and_wanda_and_h2o_heuristics_work() {
        // 2-step tree where greedy action 0 gives +2 then -5 (net -3), while action 1 gives +0 then +6 (net +6)
        let mcts = mcts_puct_plan(
            0usize,
            64,
            1.4,
            1.0,
            |&state| match state {
                0 => (vec![0.6, 0.4], 0.0, false),
                1 => (vec![1.0], -2.0, false),
                2 => (vec![1.0], 3.0, false),
                _ => (Vec::new(), 0.0, true),
            },
            |&state, act| match (state, act) {
                (0, 0) => (1, 2.0),
                (0, 1) => (2, 0.0),
                (1, _) => (3, -5.0),
                (2, _) => (4, 6.0),
                _ => (state, 0.0),
            },
        );
        assert_eq!(mcts.best_root_action, 1);

        // 2:4 structured pruning leaves exact 50% sparsity
        let w = [0.1f32, -0.9, 0.5, 0.2, -0.8, 0.7, 0.05, -0.1];
        let p = prune_2_to_4_structured(&w, None);
        assert_eq!(p.iter().filter(|&&v| v != 0.0).count(), 4);

        // H2O preserves heavy hitter at pos 1 plus recent window [6, 7]
        let scores = [0.1f32, 9.5, 0.2, 0.1, 8.2, 0.05, 0.3, 0.4];
        let kept = h2o_kv_cache_evict(&scores, 4, 2);
        assert_eq!(kept, vec![1, 4, 6, 7]);
    }

    #[test]
    fn adversarial_sampling_beam_early_exit_and_moe_guards() {
        let (tok, probs) = filter_and_sample_logits(
            &[0.0, f32::INFINITY, f32::NAN, 3.0],
            &[0, 1, 2],
            SamplingConfig {
                temperature: f32::NAN,
                top_k: 2,
                top_p: f32::NAN,
                min_p: f32::NAN,
                repetition_penalty: f32::INFINITY,
            },
            0.5,
        );
        assert_eq!(tok, 1);
        assert!(probs.iter().all(|p| p.is_finite()));

        let (seq, score) = length_normalized_beam_decode(&[42], 3, 2, 0.6, None, |_| Vec::new());
        assert_eq!(seq, vec![42]);
        assert_eq!(score, 0.0);

        let (exit_nan, ent_nan, _) = early_exit_entropy_decision(&[1.0, f32::NAN, 2.0], 0.5);
        assert!(!exit_nan && ent_nan.is_finite());
        let (exit_inf, ent_inf, best_inf) =
            early_exit_entropy_decision(&[1.0, f32::INFINITY, 2.0], 0.1);
        assert!(exit_inf && ent_inf == 0.0 && best_inf == 1);

        let (routed, dropped) = moe_capacity_factor_route(&[0, 1, 2], &[0.8, 0.7, 0.6], 0, 1.25);
        assert_eq!(routed, vec![None, None, None]);
        assert_eq!(dropped, 3);

        let lrs = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0];
        let losses_nan = [3.0, 2.8, 1.6, 1.3, f64::NAN, f64::INFINITY];
        let (best_lr, best_i) = lr_range_finder_steepest_heuristic(&lrs, &losses_nan);
        assert_eq!(best_i, 2);
        assert!((best_lr - 1e-3).abs() < 1e-12);

        let losses_neg_inf = [3.0, 2.8, 1.6, 1.3, f64::NEG_INFINITY, 0.0];
        let (_, best_i2) = lr_range_finder_steepest_heuristic(&lrs, &losses_neg_inf);
        assert_eq!(best_i2, 2);
    }
}
