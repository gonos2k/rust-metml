//! Pure-Rust, zero-dependency Heuristics, Metaheuristics, Graph Search & Combinatorial Optimization
//! engine (`metml-core::heuristics`, `#![forbid(unsafe_code)]`).
//!
//! Includes:
//! - Informed spatial search: 8-directional Grid A* (`astar_grid_8dir`) & K-Beam tree search (`beam_search_tree`)
//! - Continuous metaheuristics: Simulated Annealing (`simulated_annealing`), Particle Swarm (`pso_optimize`),
//!   Differential Evolution (`differential_evolution`), Separable CMA-ES (`sep_cma_es`),
//!   Nelder-Mead Simplex (`nelder_mead_simplex`), and Real-Coded Genetic Algorithm (`real_coded_ga`)
//! - Combinatorial routing & subset heuristics: Nearest-Neighbor + 2-Opt TSP (`tsp_nearest_neighbor`,
//!   `tsp_2opt_improve`), Ant Colony Optimization (`ant_colony_tsp`), Tabu Search (`tabu_search_k_subset`),
//!   and $(1 - 1/e)$ Submodular Greedy maximization (`submodular_greedy_maximize`)
//! - Multi-objective & Sequential Decision Heuristics: NSGA-II Pareto sorting & crowding distance
//!   (`nsga2_rank_and_crowding`), 1D RBF Gaussian Process + Expected Improvement (`GaussianProcess1D`,
//!   `bayesian_optimize_1d_ei`), and `Ucb1Bandit`.

use crate::philox::Philox4x32;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::{PI, SQRT_2};

/// Result of an 8-directional weighted grid A* (or Dijkstra when `heuristic_weight == 0.0`) search.
#[derive(Debug, Clone)]
pub struct AStarOutcome {
    pub path: Vec<(usize, usize)>,
    pub total_cost: f64,
    pub nodes_expanded: usize,
}

#[inline]
fn sanitize_cost(c: f64) -> f64 {
    if c.is_nan() {
        f64::INFINITY
    } else {
        c
    }
}

#[inline]
fn sanitize_score(s: f64) -> f64 {
    if s.is_nan() {
        f64::NEG_INFINITY
    } else {
        s
    }
}

#[inline]
fn norm_bound(b: (f64, f64)) -> (f64, f64) {
    let a = if b.0.is_finite() { b.0 } else { 0.0 };
    let c = if b.1.is_finite() { b.1 } else { a };
    (a.min(c), a.max(c))
}

#[derive(Debug, Clone, Copy)]
struct HeapNode {
    f_score: f64,
    g_score: f64,
    idx: usize,
}

impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for HeapNode {}

impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on f_score, tie-breaking toward larger g_score (closer to goal) and smaller idx
        other
            .f_score
            .total_cmp(&self.f_score)
            .then_with(|| self.g_score.total_cmp(&other.g_score))
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// 8-directional A* shortest-path search over a weighted cost grid `cell_cost` (`rows * cols`).
/// Cells with `!cost.is_finite()` or `cost <= 0.0` are treated as impassable obstacles.
/// Moving to `(nr, nc)` incurs `step_len * 0.5 * (cell_cost[curr] + cell_cost[next])`.
/// Setting `heuristic_weight = 1.0` uses an admissible Octile heuristic scaled by minimum grid cost;
/// setting `heuristic_weight = 0.0` reduces to exact Dijkstra search.
pub fn astar_grid_8dir(
    rows: usize,
    cols: usize,
    cell_cost: &[f64],
    start: (usize, usize),
    goal: (usize, usize),
    heuristic_weight: f64,
) -> Option<AStarOutcome> {
    let n = rows.checked_mul(cols)?;
    if rows == 0
        || cols == 0
        || cell_cost.len() != n
        || start.0 >= rows
        || start.1 >= cols
        || goal.0 >= rows
        || goal.1 >= cols
    {
        return None;
    }
    let hw = if heuristic_weight.is_finite() && heuristic_weight > 0.0 {
        heuristic_weight
    } else {
        0.0
    };
    let s_idx = start.0 * cols + start.1;
    let g_idx = goal.0 * cols + goal.1;
    if !cell_cost[s_idx].is_finite()
        || cell_cost[s_idx] <= 0.0
        || !cell_cost[g_idx].is_finite()
        || cell_cost[g_idx] <= 0.0
    {
        return None;
    }

    let min_positive_cost = cell_cost
        .iter()
        .copied()
        .filter(|c| c.is_finite() && *c > 0.0)
        .fold(f64::INFINITY, f64::min);

    let octile_h = |r: usize, c: usize| -> f64 {
        let dr = r.abs_diff(goal.0) as f64;
        let dc = c.abs_diff(goal.1) as f64;
        let d_min = dr.min(dc);
        let d_max = dr.max(dc);
        hw * min_positive_cost * (SQRT_2 * d_min + (d_max - d_min))
    };

    let mut g_best = vec![f64::INFINITY; n];
    let mut parent = vec![usize::MAX; n];
    let mut closed = vec![false; n];
    let mut heap = BinaryHeap::new();

    g_best[s_idx] = 0.0;
    heap.push(HeapNode {
        f_score: octile_h(start.0, start.1),
        g_score: 0.0,
        idx: s_idx,
    });

    let dirs: [(isize, isize, f64); 8] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, SQRT_2),
        (-1, 1, SQRT_2),
        (1, -1, SQRT_2),
        (1, 1, SQRT_2),
    ];

    let mut expanded = 0usize;
    while let Some(node) = heap.pop() {
        if closed[node.idx] {
            continue;
        }
        closed[node.idx] = true;
        expanded += 1;

        if node.idx == g_idx {
            let mut path = Vec::new();
            let mut cur = g_idx;
            while cur != usize::MAX {
                path.push((cur / cols, cur % cols));
                if cur == s_idx {
                    break;
                }
                cur = parent[cur];
            }
            path.reverse();
            return Some(AStarOutcome {
                path,
                total_cost: g_best[g_idx],
                nodes_expanded: expanded,
            });
        }

        let r = (node.idx / cols) as isize;
        let c = (node.idx % cols) as isize;
        let c_here = cell_cost[node.idx];

        for &(dr, dc, step_len) in &dirs {
            let nr = r + dr;
            let nc = c + dc;
            if nr < 0 || nr >= rows as isize || nc < 0 || nc >= cols as isize {
                continue;
            }
            let n_idx = (nr as usize) * cols + (nc as usize);
            if closed[n_idx] {
                continue;
            }
            let c_next = cell_cost[n_idx];
            if !c_next.is_finite() || c_next <= 0.0 {
                continue;
            }
            let tentative_g = node.g_score + step_len * 0.5 * (c_here + c_next);
            if tentative_g + 1e-13 < g_best[n_idx] {
                g_best[n_idx] = tentative_g;
                parent[n_idx] = node.idx;
                let f = tentative_g + octile_h(nr as usize, nc as usize);
                heap.push(HeapNode {
                    f_score: f,
                    g_score: tentative_g,
                    idx: n_idx,
                });
            }
        }
    }
    None
}

/// Candidate trajectory maintained by `beam_search_tree`.
#[derive(Debug, Clone)]
pub struct BeamCandidate<S> {
    pub state: S,
    pub cumulative_score: f64,
    pub priority_score: f64,
}

/// Fixed-width $K$-Beam Search maximization heuristic over `depth` expansion steps.
/// `expand(&state, step)` returns `(next_state, step_reward, lookahead_heuristic)` tuples.
pub fn beam_search_tree<S, F>(
    initial: S,
    beam_width: usize,
    depth: usize,
    mut expand: F,
) -> Vec<BeamCandidate<S>>
where
    S: Clone,
    F: FnMut(&S, usize) -> Vec<(S, f64, f64)>,
{
    let k = beam_width.max(1);
    let mut beam = vec![BeamCandidate {
        state: initial,
        cumulative_score: 0.0,
        priority_score: 0.0,
    }];

    for step in 0..depth {
        let mut next_pool = Vec::new();
        for cand in &beam {
            for (ns, reward, h) in expand(&cand.state, step) {
                let cum = sanitize_score(cand.cumulative_score + reward);
                let pri = sanitize_score(cum + h);
                next_pool.push(BeamCandidate {
                    state: ns,
                    cumulative_score: cum,
                    priority_score: pri,
                });
            }
        }
        if next_pool.is_empty() {
            break;
        }
        next_pool.sort_by(|a, b| b.priority_score.total_cmp(&a.priority_score));
        next_pool.truncate(k);
        beam = next_pool;
    }
    beam.sort_by(|a, b| b.cumulative_score.total_cmp(&a.cumulative_score));
    beam
}

/// Result summary for continuous black-box metaheuristic optimizers.
#[derive(Debug, Clone)]
pub struct MetaOptOutcome {
    pub best_x: Vec<f64>,
    pub best_cost: f64,
    pub initial_cost: f64,
    pub evaluations: usize,
    pub accepted_uphill: usize,
}

/// Configuration for Metropolis-Hastings Simulated Annealing (`simulated_annealing`).
#[derive(Debug, Clone, Copy)]
pub struct SaConfig {
    pub steps: usize,
    pub t_init: f64,
    pub cooling_alpha: f64,
    pub step_scale: f64,
    pub seed: u64,
}

impl Default for SaConfig {
    fn default() -> Self {
        Self {
            steps: 2000,
            t_init: 5.0,
            cooling_alpha: 0.996,
            step_scale: 0.12,
            seed: 2027,
        }
    }
}

/// Simulated Annealing minimization over box bounds `bounds = [(lo, hi); D]`.
pub fn simulated_annealing<F>(
    init_x: &[f64],
    bounds: &[(f64, f64)],
    cfg: SaConfig,
    mut cost_fn: F,
) -> MetaOptOutcome
where
    F: FnMut(&[f64]) -> f64,
{
    let d = init_x.len();
    assert_eq!(d, bounds.len());
    let clean_bounds: Vec<(f64, f64)> = bounds.iter().copied().map(norm_bound).collect();
    if d == 0 {
        let c = sanitize_cost(cost_fn(&[]));
        return MetaOptOutcome {
            best_x: Vec::new(),
            best_cost: c,
            initial_cost: c,
            evaluations: 1,
            accepted_uphill: 0,
        };
    }
    let mut rng = Philox4x32::new(cfg.seed, 11);
    let mut curr_x: Vec<f64> = init_x
        .iter()
        .zip(clean_bounds.iter())
        .map(|(&v, &(lo, hi))| if v.is_finite() { v.clamp(lo, hi) } else { lo })
        .collect();
    let mut curr_cost = sanitize_cost(cost_fn(&curr_x));
    let initial_cost = curr_cost;
    let mut best_x = curr_x.clone();
    let mut best_cost = curr_cost;
    let t_init_safe = if cfg.t_init.is_finite() {
        cfg.t_init.max(1e-9)
    } else {
        5.0
    };
    let cooling_safe = if cfg.cooling_alpha.is_finite() {
        cfg.cooling_alpha.clamp(0.0, 1.0)
    } else {
        0.996
    };
    let step_scale_safe = if cfg.step_scale.is_finite() && cfg.step_scale >= 0.0 {
        cfg.step_scale
    } else {
        0.12
    };
    let mut temp = t_init_safe;
    let mut accepted_uphill = 0usize;
    let mut cand = vec![0.0; d];

    for _ in 0..cfg.steps {
        for j in 0..d {
            let z = rng.next_normal_f32x4()[0];
            let (lo, hi) = clean_bounds[j];
            let half_span = 0.5 * hi - 0.5 * lo;
            let half_sigma =
                half_span * step_scale_safe * (temp / t_init_safe).sqrt().max(0.08);
            let step_half = (z as f64) * half_sigma;
            let raw = curr_x[j] + step_half + step_half;
            cand[j] = if raw.is_nan() {
                curr_x[j]
            } else {
                raw.clamp(lo, hi)
            };
        }
        let c_cost = sanitize_cost(cost_fn(&cand));
        let delta = c_cost - curr_cost;
        let accept = if !c_cost.is_finite() {
            false
        } else if !curr_cost.is_finite() || delta <= 0.0 {
            true
        } else {
            let u = (rng.next_uniform_f32x4()[0] as f64).clamp(1e-12, 1.0);
            let ok = u < (-delta / temp).exp();
            if ok {
                accepted_uphill += 1;
            }
            ok
        };
        if accept {
            curr_x.copy_from_slice(&cand);
            curr_cost = c_cost;
            if curr_cost < best_cost {
                best_cost = curr_cost;
                best_x.copy_from_slice(&curr_x);
            }
        }
        temp = (temp * cooling_safe).max(1e-9);
    }

    MetaOptOutcome {
        best_x,
        best_cost,
        initial_cost,
        evaluations: cfg.steps + 1,
        accepted_uphill,
    }
}

/// Configuration for Inertia-Weighted Particle Swarm Optimization (`pso_optimize`).
#[derive(Debug, Clone, Copy)]
pub struct PsoConfig {
    pub n_particles: usize,
    pub iterations: usize,
    pub inertia_w: f64,
    pub c1_cognitive: f64,
    pub c2_social: f64,
    pub seed: u64,
}

impl Default for PsoConfig {
    fn default() -> Self {
        Self {
            n_particles: 28,
            iterations: 80,
            inertia_w: 0.72,
            c1_cognitive: 1.49,
            c2_social: 1.49,
            seed: 4242,
        }
    }
}

/// Particle Swarm Optimization (PSO) minimization over box bounds.
pub fn pso_optimize<F>(bounds: &[(f64, f64)], cfg: PsoConfig, mut cost_fn: F) -> MetaOptOutcome
where
    F: FnMut(&[f64]) -> f64,
{
    let d = bounds.len();
    if d == 0 {
        let c = sanitize_cost(cost_fn(&[]));
        return MetaOptOutcome {
            best_x: Vec::new(),
            best_cost: c,
            initial_cost: c,
            evaluations: 1,
            accepted_uphill: 0,
        };
    }
    let clean_bounds: Vec<(f64, f64)> = bounds.iter().copied().map(norm_bound).collect();
    let np = cfg.n_particles.max(4);
    let mut rng = Philox4x32::new(cfg.seed, 22);

    let mut pos = vec![vec![0.0; d]; np];
    let mut vel = vec![vec![0.0; d]; np];
    let mut pbest_x = vec![vec![0.0; d]; np];
    let mut pbest_c = vec![f64::INFINITY; np];
    let mut gbest_x = clean_bounds.iter().map(|&(lo, _)| lo).collect::<Vec<_>>();
    let mut gbest_c = f64::INFINITY;
    let mut initial_best = f64::INFINITY;

    for i in 0..np {
        for j in 0..d {
            let u = rng.next_uniform_f32x4();
            let (lo, hi) = clean_bounds[j];
            let t = u[0] as f64;
            pos[i][j] = ((1.0 - t) * lo + t * hi).clamp(lo, hi);
            let half_span = 0.5 * hi - 0.5 * lo;
            vel[i][j] = ((u[1] as f64) - 0.5) * 0.4 * half_span;
        }
        let c = sanitize_cost(cost_fn(&pos[i]));
        pbest_x[i].copy_from_slice(&pos[i]);
        pbest_c[i] = c;
        if c < gbest_c {
            gbest_c = c;
            gbest_x.copy_from_slice(&pos[i]);
        }
        if c < initial_best {
            initial_best = c;
        }
    }

    for _ in 0..cfg.iterations {
        for i in 0..np {
            for j in 0..d {
                let r = rng.next_uniform_f32x4();
                let (lo, hi) = clean_bounds[j];
                let vmax = 0.70 * (0.5 * hi - 0.5 * lo);
                let dp = 0.5 * pbest_x[i][j] - 0.5 * pos[i][j];
                let dg = 0.5 * gbest_x[j] - 0.5 * pos[i][j];
                let raw_v = cfg.inertia_w * vel[i][j]
                    + 2.0 * cfg.c1_cognitive * (r[0] as f64) * dp
                    + 2.0 * cfg.c2_social * (r[1] as f64) * dg;
                vel[i][j] = if raw_v.is_nan() {
                    0.0
                } else {
                    raw_v.clamp(-vmax, vmax)
                };
                let raw_p = pos[i][j] + vel[i][j];
                pos[i][j] = if raw_p.is_nan() {
                    pos[i][j]
                } else {
                    raw_p.clamp(lo, hi)
                };
            }
            let c = sanitize_cost(cost_fn(&pos[i]));
            if c < pbest_c[i] {
                pbest_c[i] = c;
                pbest_x[i].copy_from_slice(&pos[i]);
                if c < gbest_c {
                    gbest_c = c;
                    gbest_x.copy_from_slice(&pos[i]);
                }
            }
        }
    }

    MetaOptOutcome {
        best_x: gbest_x,
        best_cost: gbest_c,
        initial_cost: initial_best,
        evaluations: np * (cfg.iterations + 1),
        accepted_uphill: 0,
    }
}

/// Configuration for Differential Evolution (`DE/rand/1/bin`).
#[derive(Debug, Clone, Copy)]
pub struct DeConfig {
    pub pop_size: usize,
    pub generations: usize,
    pub f_weight: f64,
    pub cr_prob: f64,
    pub seed: u64,
}

impl Default for DeConfig {
    fn default() -> Self {
        Self {
            pop_size: 28,
            generations: 80,
            f_weight: 0.7,
            cr_prob: 0.85,
            seed: 7777,
        }
    }
}

/// Differential Evolution (`DE/rand/1/bin`) global minimization over box bounds.
pub fn differential_evolution<F>(
    bounds: &[(f64, f64)],
    cfg: DeConfig,
    mut cost_fn: F,
) -> MetaOptOutcome
where
    F: FnMut(&[f64]) -> f64,
{
    let d = bounds.len();
    if d == 0 {
        let c = sanitize_cost(cost_fn(&[]));
        return MetaOptOutcome {
            best_x: Vec::new(),
            best_cost: c,
            initial_cost: c,
            evaluations: 1,
            accepted_uphill: 0,
        };
    }
    let clean_bounds: Vec<(f64, f64)> = bounds.iter().copied().map(norm_bound).collect();
    let np = cfg.pop_size.max(6);
    let mut rng = Philox4x32::new(cfg.seed, 33);

    let mut pop = vec![vec![0.0; d]; np];
    let mut scores = vec![f64::INFINITY; np];
    let mut best_idx = 0usize;

    for i in 0..np {
        for j in 0..d {
            let t = rng.next_uniform_f32x4()[0] as f64;
            let (lo, hi) = clean_bounds[j];
            pop[i][j] = ((1.0 - t) * lo + t * hi).clamp(lo, hi);
        }
        scores[i] = sanitize_cost(cost_fn(&pop[i]));
        if scores[i] < scores[best_idx] {
            best_idx = i;
        }
    }
    let initial_cost = scores[best_idx];
    let mut trial = vec![0.0; d];

    for _ in 0..cfg.generations {
        for i in 0..np {
            let w = rng.next_u32x4();
            let mut a = (w[0] as usize) % (np - 1);
            if a >= i {
                a += 1;
            }
            let mut b = (w[1] as usize) % (np - 2);
            if b >= i.min(a) {
                b += 1;
            }
            if b >= i.max(a) {
                b += 1;
            }
            let mut c = (w[2] as usize) % np;
            while c == i || c == a || c == b {
                c = (c + 1) % np;
            }
            let j_rand = (w[3] as usize) % d;

            for j in 0..d {
                let u = rng.next_uniform_f32x4()[0] as f64;
                if j == j_rand || u < cfg.cr_prob {
                    let (lo, hi) = clean_bounds[j];
                    let step_half = cfg.f_weight * (0.5 * pop[b][j] - 0.5 * pop[c][j]);
                    let raw = pop[a][j] + step_half + step_half;
                    trial[j] = if raw.is_nan() {
                        pop[i][j]
                    } else {
                        raw.clamp(lo, hi)
                    };
                } else {
                    trial[j] = pop[i][j];
                }
            }
            let t_cost = sanitize_cost(cost_fn(&trial));
            if t_cost.is_finite() && t_cost <= scores[i] {
                pop[i].copy_from_slice(&trial);
                scores[i] = t_cost;
                if t_cost < scores[best_idx] {
                    best_idx = i;
                }
            }
        }
    }

    MetaOptOutcome {
        best_x: pop[best_idx].clone(),
        best_cost: scores[best_idx],
        initial_cost,
        evaluations: np * (cfg.generations + 1),
        accepted_uphill: 0,
    }
}

/// Separable $(\mu/\mu_W, \lambda)$-CMA-ES diagonal covariance & cumulative step-size adaptation optimizer.
pub fn sep_cma_es<F>(
    init_mean: &[f64],
    init_sigma: f64,
    generations: usize,
    seed: u64,
    mut cost_fn: F,
) -> MetaOptOutcome
where
    F: FnMut(&[f64]) -> f64,
{
    let n = init_mean.len();
    if n == 0 {
        let c = sanitize_cost(cost_fn(&[]));
        return MetaOptOutcome {
            best_x: Vec::new(),
            best_cost: c,
            initial_cost: c,
            evaluations: 1,
            accepted_uphill: 0,
        };
    }
    let lambda = 4 + (3.0 * (n as f64 + 1.0).ln()).floor() as usize;
    let mu = (lambda / 2).max(1);
    let mut weights: Vec<f64> = (0..mu)
        .map(|i| ((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).max(1e-6))
        .collect();
    let w_sum: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= w_sum;
    }
    let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();

    let c_sigma = (mu_eff + 2.0) / (n as f64 + mu_eff + 3.0);
    let d_sigma =
        1.0 + 2.0 * (((mu_eff - 1.0) / (n as f64 + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
    let c_c = 4.0 / (n as f64 + 4.0);
    let c_cov = (2.0 / ((n as f64 + SQRT_2).powi(2))).min(0.5);
    let chi_n =
        (n as f64).sqrt() * (1.0 - 1.0 / (4.0 * n as f64) + 1.0 / (21.0 * (n * n) as f64));

    let mut mean: Vec<f64> = init_mean
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let mut sigma = if init_sigma.is_finite() {
        init_sigma.abs().max(1e-8)
    } else {
        0.5
    };
    let mut diag_c = vec![1.0f64; n];
    let mut p_sigma = vec![0.0f64; n];
    let mut p_c = vec![0.0f64; n];
    let mut rng = Philox4x32::new(seed, 44);

    let initial_cost = sanitize_cost(cost_fn(&mean));
    let mut best_x = mean.clone();
    let mut best_cost = initial_cost;

    let mut z_pop = vec![vec![0.0f64; n]; lambda];
    let mut x_pop = vec![vec![0.0f64; n]; lambda];
    let mut order: Vec<(usize, f64)> = Vec::with_capacity(lambda);

    for _ in 0..generations {
        order.clear();
        for k in 0..lambda {
            for j in 0..n {
                let z = rng.next_normal_f32x4()[0];
                z_pop[k][j] = z as f64;
                x_pop[k][j] = mean[j] + sigma * diag_c[j].sqrt() * z_pop[k][j];
            }
            let c = sanitize_cost(cost_fn(&x_pop[k]));
            if c < best_cost {
                best_cost = c;
                best_x.copy_from_slice(&x_pop[k]);
            }
            order.push((k, c));
        }
        order.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut new_mean = vec![0.0f64; n];
        let mut z_mean = vec![0.0f64; n];
        for (rank, &w) in weights.iter().enumerate() {
            let idx = order[rank].0;
            for j in 0..n {
                new_mean[j] += w * x_pop[idx][j];
                z_mean[j] += w * z_pop[idx][j];
            }
        }

        let cs_scale = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let cc_scale = (c_c * (2.0 - c_c) * mu_eff).sqrt();
        let mut ps_norm_sq = 0.0;
        for j in 0..n {
            p_sigma[j] = (1.0 - c_sigma) * p_sigma[j] + cs_scale * z_mean[j];
            ps_norm_sq += p_sigma[j] * p_sigma[j];
            let step_j = (new_mean[j] - mean[j]) / sigma;
            p_c[j] = (1.0 - c_c) * p_c[j] + cc_scale * step_j;

            let mut rank_mu_var = 0.0;
            for (rank, &w) in weights.iter().enumerate() {
                let idx = order[rank].0;
                let diff = (x_pop[idx][j] - mean[j]) / sigma;
                rank_mu_var += w * diff * diff;
            }
            diag_c[j] = ((1.0 - c_cov) * diag_c[j]
                + c_cov * (0.3 * p_c[j] * p_c[j] + 0.7 * rank_mu_var))
                .clamp(1e-12, 1e6);
        }

        sigma = (sigma * ((c_sigma / d_sigma) * (ps_norm_sq.sqrt() / chi_n - 1.0)).exp())
            .clamp(1e-12, 1e3);
        mean = new_mean;
    }

    MetaOptOutcome {
        best_x,
        best_cost,
        initial_cost,
        evaluations: 1 + generations * lambda,
        accepted_uphill: 0,
    }
}

/// Derivative-free Nelder-Mead Simplex minimization for non-smooth or black-box functions.
pub fn nelder_mead_simplex<F>(
    init_x: &[f64],
    init_step: f64,
    max_iters: usize,
    mut cost_fn: F,
) -> MetaOptOutcome
where
    F: FnMut(&[f64]) -> f64,
{
    let n = init_x.len();
    if n == 0 {
        let c = sanitize_cost(cost_fn(&[]));
        return MetaOptOutcome {
            best_x: Vec::new(),
            best_cost: c,
            initial_cost: c,
            evaluations: 1,
            accepted_uphill: 0,
        };
    }
    let base_x: Vec<f64> = init_x
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let step = if init_step.is_finite() && init_step.abs() > 1e-15 {
        init_step
    } else {
        1e-3
    };
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n + 1);
    let c0 = sanitize_cost(cost_fn(&base_x));
    simplex.push((base_x.clone(), c0));
    let mut evals = 1usize;

    for j in 0..n {
        let mut v = base_x.clone();
        let mut delta = step;
        if v[j] + delta == v[j] {
            delta = 1e-4 * v[j].abs().max(1.0);
        }
        v[j] += delta;
        let cv = sanitize_cost(cost_fn(&v));
        evals += 1;
        simplex.push((v, cv));
    }

    for _ in 0..max_iters {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut centroid = vec![0.0; n];
        for (v, _) in simplex.iter().take(n) {
            for j in 0..n {
                centroid[j] += v[j] / (n as f64);
            }
        }
        let worst = simplex[n].0.clone();
        let f_best = simplex[0].1;
        let f_second_worst = simplex[n - 1].1;
        let f_worst = simplex[n].1;

        let reflected: Vec<f64> = (0..n).map(|j| centroid[j] + (centroid[j] - worst[j])).collect();
        let f_ref = sanitize_cost(cost_fn(&reflected));
        evals += 1;

        if f_ref >= f_best && f_ref < f_second_worst {
            simplex[n] = (reflected, f_ref);
            continue;
        }
        if f_ref < f_best {
            let expanded: Vec<f64> = (0..n)
                .map(|j| centroid[j] + 2.0 * (reflected[j] - centroid[j]))
                .collect();
            let f_exp = sanitize_cost(cost_fn(&expanded));
            evals += 1;
            simplex[n] = if f_exp < f_ref {
                (expanded, f_exp)
            } else {
                (reflected, f_ref)
            };
            continue;
        }

        let contracted: Vec<f64> = if f_ref < f_worst {
            (0..n)
                .map(|j| centroid[j] + 0.5 * (reflected[j] - centroid[j]))
                .collect()
        } else {
            (0..n)
                .map(|j| centroid[j] + 0.5 * (worst[j] - centroid[j]))
                .collect()
        };
        let f_con = sanitize_cost(cost_fn(&contracted));
        evals += 1;
        if f_con < f_worst.min(f_ref) {
            simplex[n] = (contracted, f_con);
            continue;
        }

        // Shrink toward best vertex
        let best_v = simplex[0].0.clone();
        for item in simplex.iter_mut().skip(1) {
            for j in 0..n {
                item.0[j] = best_v[j] + 0.5 * (item.0[j] - best_v[j]);
            }
            item.1 = sanitize_cost(cost_fn(&item.0));
            evals += 1;
        }
    }
    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    MetaOptOutcome {
        best_x: simplex[0].0.clone(),
        best_cost: simplex[0].1,
        initial_cost: c0,
        evaluations: evals,
        accepted_uphill: 0,
    }
}

/// Real-coded Genetic Algorithm (tournament $k=3$, BLX-$\alpha$ crossover, Gaussian mutation, elitism).
pub fn real_coded_ga<F>(
    bounds: &[(f64, f64)],
    pop_size: usize,
    generations: usize,
    seed: u64,
    mut cost_fn: F,
) -> MetaOptOutcome
where
    F: FnMut(&[f64]) -> f64,
{
    let d = bounds.len();
    if d == 0 {
        let c = sanitize_cost(cost_fn(&[]));
        return MetaOptOutcome {
            best_x: Vec::new(),
            best_cost: c,
            initial_cost: c,
            evaluations: 1,
            accepted_uphill: 0,
        };
    }
    let clean_bounds: Vec<(f64, f64)> = bounds.iter().copied().map(norm_bound).collect();
    let np = pop_size.max(8);
    let mut rng = Philox4x32::new(seed, 55);
    let mut pop: Vec<(Vec<f64>, f64)> = (0..np)
        .map(|_| {
            let x: Vec<f64> = clean_bounds
                .iter()
                .map(|&(lo, hi)| {
                    let t = rng.next_uniform_f32x4()[0] as f64;
                    ((1.0 - t) * lo + t * hi).clamp(lo, hi)
                })
                .collect();
            let c = sanitize_cost(cost_fn(&x));
            (x, c)
        })
        .collect();
    pop.sort_by(|a, b| a.1.total_cmp(&b.1));
    let initial_cost = pop[0].1;

    for _ in 0..generations {
        let mut next_pop = Vec::with_capacity(np);
        // Elitism: preserve top 2 individuals
        next_pop.push(pop[0].clone());
        next_pop.push(pop[1].clone());

        while next_pop.len() < np {
            let w1 = rng.next_u32x4();
            let p1 = [
                (w1[0] as usize) % np,
                (w1[1] as usize) % np,
                (w1[2] as usize) % np,
            ]
            .into_iter()
            .min_by(|&a, &b| pop[a].1.total_cmp(&pop[b].1))
            .unwrap();

            let w2 = rng.next_u32x4();
            let p2 = [
                (w2[0] as usize) % np,
                (w2[1] as usize) % np,
                (w2[2] as usize) % np,
            ]
            .into_iter()
            .min_by(|&a, &b| pop[a].1.total_cmp(&pop[b].1))
            .unwrap();

            let mut child = vec![0.0; d];
            for j in 0..d {
                let (lo, hi) = clean_bounds[j];
                let cmin = pop[p1].0[j].min(pop[p2].0[j]);
                let cmax = pop[p1].0[j].max(pop[p2].0[j]);
                let u = rng.next_uniform_f32x4();
                let t_blx = -0.3 + 1.6 * (u[0] as f64);
                let mut val = (1.0 - t_blx) * cmin + t_blx * cmax;
                if u[1] < 0.2 {
                    let z = rng.next_normal_f32x4()[0] as f64;
                    let half_span = 0.5 * hi - 0.5 * lo;
                    val += z * 0.10 * half_span;
                }
                child[j] = if val.is_nan() {
                    cmin
                } else {
                    val.clamp(lo, hi)
                };
            }
            let cc = sanitize_cost(cost_fn(&child));
            next_pop.push((child, cc));
        }
        next_pop.sort_by(|a, b| a.1.total_cmp(&b.1));
        pop = next_pop;
    }

    MetaOptOutcome {
        best_x: pop[0].0.clone(),
        best_cost: pop[0].1,
        initial_cost,
        evaluations: np + generations * (np - 2),
        accepted_uphill: 0,
    }
}

/// Compute closed TSP tour length for permutation `tour` over `n * n` distance matrix `dist`.
pub fn tsp_tour_length(tour: &[usize], dist: &[f64], n: usize) -> f64 {
    if tour.len() <= 1 || n == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..tour.len() {
        let u = tour[i];
        let v = tour[(i + 1) % tour.len()];
        sum += dist[u * n + v];
    }
    sum
}

/// Constructive Nearest-Neighbor TSP heuristic starting from `start_city`.
pub fn tsp_nearest_neighbor(dist: &[f64], n: usize, start_city: usize) -> (Vec<usize>, f64) {
    assert_eq!(dist.len(), n.checked_mul(n).expect("TSP n*n overflow"));
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    let mut visited = vec![false; n];
    let mut tour = Vec::with_capacity(n);
    let mut cur = start_city % n;
    visited[cur] = true;
    tour.push(cur);

    for _ in 1..n {
        let mut best_next = None;
        let mut best_d = f64::INFINITY;
        for (cand, &vis) in visited.iter().enumerate() {
            if !vis {
                let d = sanitize_cost(dist[cur * n + cand]);
                if d < best_d || best_next.is_none() {
                    best_d = d;
                    best_next = Some(cand);
                }
            }
        }
        let next = best_next.unwrap();
        visited[next] = true;
        tour.push(next);
        cur = next;
    }
    let len = tsp_tour_length(&tour, dist, n);
    (tour, len)
}

/// Iterative 2-Opt edge-swap local search heuristic improving an initial TSP `tour`
/// (exact for both symmetric and asymmetric distance matrices).
/// Returns `(improved_tour, improved_length, num_2opt_swaps)`.
pub fn tsp_2opt_improve(initial_tour: &[usize], dist: &[f64], n: usize) -> (Vec<usize>, f64, usize) {
    let mut tour = initial_tour.to_vec();
    let m = tour.len();
    if m <= 3 || n == 0 {
        let len = tsp_tour_length(&tour, dist, n);
        return (tour, len, 0);
    }
    let mut swaps = 0usize;
    let mut improved = true;

    while improved {
        improved = false;
        for i in 1..m.saturating_sub(1) {
            for k in (i + 1)..m {
                if i == 1 && k == m - 1 {
                    continue;
                }
                let a = tour[i - 1];
                let b = tour[i];
                let c = tour[k];
                let d = tour[(k + 1) % m];
                let mut before = dist[a * n + b] + dist[c * n + d];
                let mut after = dist[a * n + c] + dist[b * n + d];
                // Account for direction reversal along `tour[i..=k]` when `dist` is asymmetric.
                for p in i..k {
                    before += dist[tour[p] * n + tour[p + 1]];
                    after += dist[tour[p + 1] * n + tour[p]];
                }
                if after.is_finite() && after + 1e-11 < before {
                    tour[i..=k].reverse();
                    swaps += 1;
                    improved = true;
                }
            }
        }
    }
    let len = tsp_tour_length(&tour, dist, n);
    (tour, len, swaps)
}

/// Ant Colony Optimization (ACO) heuristic for TSP with pheromone evaporation and visibility $\eta = 1/d^\beta$.
pub fn ant_colony_tsp(
    dist: &[f64],
    n: usize,
    n_ants: usize,
    iterations: usize,
    evaporation: f64,
    seed: u64,
) -> (Vec<usize>, f64) {
    assert_eq!(dist.len(), n.checked_mul(n).expect("ACO n*n overflow"));
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    if n == 1 {
        return (vec![0], 0.0);
    }
    let ants = n_ants.max(1);
    let evap = evaporation.clamp(0.0, 0.999);
    let mut tau = vec![1.0f64; n * n];
    let mut rng = Philox4x32::new(seed, 66);
    let (mut best_tour, mut best_len) = tsp_nearest_neighbor(dist, n, 0);
    let alpha = 1.0f64;
    let beta = 2.5f64;

    for _ in 0..iterations {
        let mut ant_tours = Vec::with_capacity(ants);
        for ant in 0..ants {
            let mut visited = vec![false; n];
            let mut tour = Vec::with_capacity(n);
            let mut cur = ant % n;
            visited[cur] = true;
            tour.push(cur);

            for _ in 1..n {
                let mut weights = vec![0.0f64; n];
                let mut total_w = 0.0;
                for next in 0..n {
                    if !visited[next] {
                        let d = sanitize_cost(dist[cur * n + next]).max(1e-6);
                        let w = if d.is_finite() {
                            tau[cur * n + next].powf(alpha) * (1.0 / d).powf(beta)
                        } else {
                            0.0
                        };
                        weights[next] = w;
                        total_w += w;
                    }
                }
                let r = (rng.next_uniform_f32x4()[0] as f64) * total_w;
                let mut acc = 0.0;
                let mut chosen = visited.iter().position(|&v| !v).unwrap();
                if total_w > 0.0 {
                    for (next, &w) in weights.iter().enumerate() {
                        if !visited[next] {
                            acc += w;
                            if acc >= r {
                                chosen = next;
                                break;
                            }
                        }
                    }
                }
                visited[chosen] = true;
                tour.push(chosen);
                cur = chosen;
            }
            let len = tsp_tour_length(&tour, dist, n);
            if len < best_len {
                best_len = len;
                best_tour = tour.clone();
            }
            ant_tours.push((tour, len));
        }

        for t in &mut tau {
            *t = (*t * (1.0 - evap)).max(1e-4);
        }
        for (tour, len) in &ant_tours {
            if !len.is_finite() {
                continue;
            }
            let deposit = 1.0 / len.max(1e-6);
            for i in 0..n {
                let u = tour[i];
                let v = tour[(i + 1) % n];
                tau[u * n + v] += deposit;
                tau[v * n + u] += deposit;
            }
        }
    }
    (best_tour, best_len)
}

/// Short-term memory Tabu Search heuristic selecting $k$ items out of $n$ to minimize `cost_fn(&mask)`.
/// Includes an aspiration criterion overriding tabu status whenever a swap beats the global best.
pub fn tabu_search_k_subset<F>(
    n: usize,
    k: usize,
    iters: usize,
    tabu_tenure: usize,
    mut cost_fn: F,
) -> (Vec<bool>, f64, f64)
where
    F: FnMut(&[bool]) -> f64,
{
    if n == 0 {
        let c = sanitize_cost(cost_fn(&[]));
        return (Vec::new(), c, c);
    }
    let eff_k = k.min(n);
    let mut mask = vec![false; n];
    for m in mask.iter_mut().take(eff_k) {
        *m = true;
    }
    let initial_cost = sanitize_cost(cost_fn(&mask));
    if eff_k == 0 || eff_k == n {
        return (mask, initial_cost, initial_cost);
    }
    let mut best_mask = mask.clone();
    let mut best_cost = initial_cost;
    let mut tabu_until = vec![0usize; n];

    for step in 1..=iters {
        let mut best_move: Option<(usize, usize, f64)> = None;
        for out_idx in 0..n {
            if !mask[out_idx] {
                continue;
            }
            for in_idx in 0..n {
                if mask[in_idx] {
                    continue;
                }
                mask[out_idx] = false;
                mask[in_idx] = true;
                let c = sanitize_cost(cost_fn(&mask));
                mask[in_idx] = false;
                mask[out_idx] = true;

                let is_tabu = tabu_until[out_idx] >= step || tabu_until[in_idx] >= step;
                let aspiration = c + 1e-12 < best_cost;
                if (!is_tabu || aspiration) && best_move.is_none_or(|(_, _, bc)| c < bc) {
                    best_move = Some((out_idx, in_idx, c));
                }
            }
        }
        if let Some((out_idx, in_idx, c)) = best_move {
            mask[out_idx] = false;
            mask[in_idx] = true;
            tabu_until[out_idx] = step + tabu_tenure;
            tabu_until[in_idx] = step + tabu_tenure;
            if c < best_cost {
                best_cost = c;
                best_mask.copy_from_slice(&mask);
            }
        } else {
            break;
        }
    }
    (best_mask, initial_cost, best_cost)
}

/// Nemhauser-Wolsey $(1 - 1/e)$-approximate greedy submodular maximization heuristic.
/// Selects `k` elements from `0..n` maximizing monotone submodular set function `f(&selected)`.
/// Returns `(selected_indices_in_order, marginal_gains, final_value)`.
pub fn submodular_greedy_maximize<F>(
    n: usize,
    k: usize,
    mut f: F,
) -> (Vec<usize>, Vec<f64>, f64)
where
    F: FnMut(&[usize]) -> f64,
{
    let target_k = k.min(n);
    let mut selected = Vec::with_capacity(target_k);
    let mut chosen = vec![false; n];
    let mut gains = Vec::with_capacity(target_k);
    let mut curr_val = sanitize_score(f(&selected));

    for _ in 0..target_k {
        let mut best_elem = None;
        let mut best_val = f64::NEG_INFINITY;
        for (cand, &is_chosen) in chosen.iter().enumerate() {
            if is_chosen {
                continue;
            }
            selected.push(cand);
            let val = sanitize_score(f(&selected));
            selected.pop();
            if val > best_val || best_elem.is_none() {
                best_val = val;
                best_elem = Some(cand);
            }
        }
        if let Some(e) = best_elem {
            chosen[e] = true;
            selected.push(e);
            gains.push(best_val - curr_val);
            curr_val = best_val;
        }
    }
    (selected, gains, curr_val)
}

/// Pareto front rank (`0` = Pareto-optimal) and crowding distance computed by NSGA-II.
#[derive(Debug, Clone)]
pub struct Nsga2FrontItem {
    pub index: usize,
    pub front_rank: usize,
    pub crowding_distance: f64,
}

/// NSGA-II fast non-dominated sorting & crowding-distance multi-objective heuristic
/// (all objective dimensions are minimized under a strict cycle-free Pareto partial order).
pub fn nsga2_rank_and_crowding(objectives: &[Vec<f64>]) -> Vec<Nsga2FrontItem> {
    let n = objectives.len();
    if n == 0 {
        return Vec::new();
    }
    let m = objectives[0].len();
    assert!(
        objectives.iter().all(|v| v.len() == m),
        "all NSGA-II objective vectors must have identical length"
    );

    // Deb's constrained strict Pareto dominance:
    // Any vector containing `NaN` is infeasible and strictly dominated by every `NaN`-free vector;
    // among `NaN`-free vectors, exact `<` / `<=` forms an irreflexive, asymmetric, transitive partial order
    // (zero Condorcet dominance cycles!).
    let has_nan = |v: &[f64]| v.iter().any(|x| x.is_nan());
    let dominates = |a: &[f64], b: &[f64]| -> bool {
        let a_nan = has_nan(a);
        let b_nan = has_nan(b);
        if a_nan && b_nan {
            return false;
        }
        if a_nan != b_nan {
            return !a_nan;
        }
        let mut strictly_better = false;
        for j in 0..m {
            if a[j] > b[j] {
                return false;
            }
            if a[j] < b[j] {
                strictly_better = true;
            }
        }
        strictly_better
    };

    let mut dom_count = vec![0usize; n];
    let mut dominated_set = vec![Vec::new(); n];
    let mut fronts: Vec<Vec<usize>> = vec![Vec::new()];

    for p in 0..n {
        for q in 0..n {
            if p == q {
                continue;
            }
            if dominates(&objectives[p], &objectives[q]) {
                dominated_set[p].push(q);
            } else if dominates(&objectives[q], &objectives[p]) {
                dom_count[p] += 1;
            }
        }
        if dom_count[p] == 0 {
            fronts[0].push(p);
        }
    }

    let mut f_idx = 0;
    while f_idx < fronts.len() && !fronts[f_idx].is_empty() {
        let mut next_front = Vec::new();
        for &p in &fronts[f_idx] {
            for &q in &dominated_set[p] {
                dom_count[q] -= 1;
                if dom_count[q] == 0 {
                    next_front.push(q);
                }
            }
        }
        if !next_front.is_empty() {
            fronts.push(next_front);
        }
        f_idx += 1;
    }

    let mut out = vec![
        Nsga2FrontItem {
            index: 0,
            front_rank: 0,
            crowding_distance: 0.0,
        };
        n
    ];
    for (i, item) in out.iter_mut().enumerate() {
        item.index = i;
    }

    for (rank, front) in fronts.iter().enumerate() {
        for &idx in front {
            out[idx].front_rank = rank;
        }
        if front.len() <= 2 || m == 0 {
            for &idx in front {
                out[idx].crowding_distance = f64::INFINITY;
            }
            continue;
        }
        let mut sorted = front.clone();
        for obj_j in 0..m {
            sorted.sort_by(|&a, &b| {
                sanitize_cost(objectives[a][obj_j]).total_cmp(&sanitize_cost(objectives[b][obj_j]))
            });
            out[*sorted.first().unwrap()].crowding_distance = f64::INFINITY;
            out[*sorted.last().unwrap()].crowding_distance = f64::INFINITY;
            let lo_v = sanitize_cost(objectives[*sorted.first().unwrap()][obj_j]);
            let hi_v = sanitize_cost(objectives[*sorted.last().unwrap()][obj_j]);
            if !lo_v.is_finite() || !hi_v.is_finite() {
                continue;
            }
            let span = (hi_v - lo_v).max(1e-12);
            for w in 1..(sorted.len() - 1) {
                let idx = sorted[w];
                if out[idx].crowding_distance.is_finite() {
                    let next_v = sanitize_cost(objectives[sorted[w + 1]][obj_j]);
                    let prev_v = sanitize_cost(objectives[sorted[w - 1]][obj_j]);
                    if next_v.is_finite() && prev_v.is_finite() {
                        out[idx].crowding_distance += (next_v - prev_v) / span;
                    }
                }
            }
        }
    }
    out
}

/// Zero-dependency 1D RBF-kernel Gaussian Process surrogate solved via Cholesky factorization.
#[derive(Debug, Clone)]
pub struct GaussianProcess1D {
    pub length_scale: f64,
    pub signal_var: f64,
    pub noise_var: f64,
    xs: Vec<f64>,
    chol_l: Vec<f64>,
    alpha: Vec<f64>,
}

impl GaussianProcess1D {
    pub fn fit(xs: &[f64], ys: &[f64], length_scale: f64, signal_var: f64, noise_var: f64) -> Self {
        assert_eq!(xs.len(), ys.len());
        let ls = if length_scale.is_finite() {
            length_scale.abs().max(1e-6)
        } else {
            1.0
        };
        let sv = if signal_var.is_finite() && signal_var > 0.0 {
            signal_var.clamp(1e-12, 1e150)
        } else {
            1.0
        };
        let nv = if noise_var.is_finite() && noise_var >= 0.0 {
            noise_var.clamp(1e-9, 1e150)
        } else {
            1e-6
        };

        let mut clean_xs = Vec::with_capacity(xs.len());
        let mut clean_ys = Vec::with_capacity(ys.len());
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            if x.is_finite() && y.is_finite() {
                clean_xs.push(x);
                clean_ys.push(y);
            }
        }
        let n = clean_xs.len();
        let mut l = vec![0.0f64; n * n];
        let half_ls = 0.5 * ls;
        let k_fn = |a: f64, b: f64| -> f64 {
            let d = (0.5 * a - 0.5 * b) / half_ls;
            sv * (-0.5 * d * d).exp()
        };

        for i in 0..n {
            for j in 0..=i {
                let mut sum = k_fn(clean_xs[i], clean_xs[j]);
                if i == j {
                    sum += nv;
                }
                for p in 0..j {
                    sum -= l[i * n + p] * l[j * n + p];
                }
                if i == j {
                    let diag = if sum.is_finite() { sum.max(1e-12) } else { 1.0 };
                    l[i * n + j] = diag.sqrt();
                } else {
                    let off = sum / l[j * n + j];
                    l[i * n + j] = if off.is_finite() { off } else { 0.0 };
                }
            }
        }

        // Solve L * u = y, then L^T * alpha = u (scaled by y_scale for overflow resistance)
        let y_scale = clean_ys
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let mut u = vec![0.0f64; n];
        for i in 0..n {
            let mut s = clean_ys[i] / y_scale;
            for p in 0..i {
                s -= l[i * n + p] * u[p];
            }
            let ui = s / l[i * n + i];
            u[i] = if ui.is_finite() { ui } else { 0.0 };
        }
        let mut alpha = vec![0.0f64; n];
        for i in (0..n).rev() {
            let mut s = u[i];
            for p in (i + 1)..n {
                s -= l[p * n + i] * alpha[p];
            }
            let ai = s / l[i * n + i];
            alpha[i] = if ai.is_finite() { ai } else { 0.0 };
        }
        for a in &mut alpha {
            let scaled = *a * y_scale;
            *a = if scaled.is_finite() { scaled } else { 0.0 };
        }

        Self {
            length_scale: ls,
            signal_var: sv,
            noise_var: nv,
            xs: clean_xs,
            chol_l: l,
            alpha,
        }
    }

    /// Predict `(posterior_mean, posterior_std)` at query location `x`.
    pub fn predict(&self, x: f64) -> (f64, f64) {
        let sv = if self.signal_var.is_finite() && self.signal_var > 0.0 {
            self.signal_var
        } else {
            1.0
        };
        let n = self.xs.len();
        if n == 0 || !x.is_finite() {
            return (0.0, sv.sqrt());
        }
        let ls = if self.length_scale.is_finite() {
            self.length_scale.abs().max(1e-6)
        } else {
            1.0
        };
        let half_ls = 0.5 * ls;
        let k_star: Vec<f64> = self
            .xs
            .iter()
            .map(|&xi| {
                let d = (0.5 * x - 0.5 * xi) / half_ls;
                sv * (-0.5 * d * d).exp()
            })
            .collect();
        let raw_mean: f64 = k_star
            .iter()
            .zip(self.alpha.iter())
            .map(|(k, a)| k * a)
            .sum();
        let mean = if raw_mean.is_finite() { raw_mean } else { 0.0 };

        let mut v = vec![0.0f64; n];
        for i in 0..n {
            let mut s = k_star[i];
            for p in 0..i {
                s -= self.chol_l[i * n + p] * v[p];
            }
            let vi = s / self.chol_l[i * n + i];
            v[i] = if vi.is_finite() { vi } else { 0.0 };
        }
        let var = (sv - v.iter().map(|vi| vi * vi).sum::<f64>()).max(1e-12);
        (mean, var.sqrt())
    }
}

fn std_normal_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * PI).sqrt()
}

fn std_normal_cdf(z: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 rational approximation (error < 1.5e-7)
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let x = z.abs() / SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = sign * (1.0 - poly * (-x * x).exp());
    0.5 * (1.0 + erf)
}

/// 1D Bayesian Optimization minimizing `cost_fn` on `[lo, hi]` via GP + Expected Improvement (EI) heuristic
/// with standardized observation variance.
/// Returns `(best_x, best_cost, observed_xs, observed_ys)`.
pub fn bayesian_optimize_1d_ei<F>(
    bounds: (f64, f64),
    init_points: usize,
    bo_iterations: usize,
    length_scale: f64,
    mut cost_fn: F,
) -> (f64, f64, Vec<f64>, Vec<f64>)
where
    F: FnMut(f64) -> f64,
{
    let (lo, hi) = norm_bound(bounds);
    let m = init_points.max(3);
    let mut xs: Vec<f64> = (0..m)
        .map(|i| {
            let t = (i as f64) / ((m - 1) as f64);
            ((1.0 - t) * lo + t * hi).clamp(lo, hi)
        })
        .collect();
    let mut ys: Vec<f64> = xs.iter().map(|&x| sanitize_cost(cost_fn(x))).collect();

    for _ in 0..bo_iterations {
        let finite_ys: Vec<f64> = ys.iter().copied().filter(|y| y.is_finite()).collect();
        let y_scale = finite_ys
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let y_mean_scaled = if finite_ys.is_empty() {
            0.0
        } else {
            finite_ys.iter().map(|&y| y / y_scale).sum::<f64>() / (finite_ys.len() as f64)
        };
        let y_std_scaled = if finite_ys.len() >= 2 {
            let var = finite_ys
                .iter()
                .map(|&y| {
                    let ds = (y / y_scale) - y_mean_scaled;
                    ds * ds
                })
                .sum::<f64>()
                / (finite_ys.len() as f64);
            var.sqrt().max(1e-6 / y_scale)
        } else {
            1.0 / y_scale
        };
        let y_standardized: Vec<f64> = ys
            .iter()
            .map(|&y| {
                if y.is_finite() {
                    ((y / y_scale) - y_mean_scaled) / y_std_scaled
                } else {
                    10.0
                }
            })
            .collect();
        let gp = GaussianProcess1D::fit(&xs, &y_standardized, length_scale, 1.0, 1e-5);
        let f_best = y_standardized.iter().copied().fold(f64::INFINITY, f64::min);

        let mut best_cand = lo;
        let mut best_ei = -1.0;
        let grid_n = 200;
        for g in 0..=grid_n {
            let t = (g as f64) / (grid_n as f64);
            let cand = ((1.0 - t) * lo + t * hi).clamp(lo, hi);
            let (mu, sigma) = gp.predict(cand);
            let ei = if sigma > 1e-9 {
                let imp = f_best - mu - 0.01;
                let z = imp / sigma;
                imp * std_normal_cdf(z) + sigma * std_normal_pdf(z)
            } else {
                0.0
            };
            if ei > best_ei {
                best_ei = ei;
                best_cand = cand;
            }
        }
        let y_new = sanitize_cost(cost_fn(best_cand));
        xs.push(best_cand);
        ys.push(y_new);
    }

    let mut best_idx = 0;
    for i in 1..ys.len() {
        if ys[i] < ys[best_idx] {
            best_idx = i;
        }
    }
    (xs[best_idx], ys[best_idx], xs, ys)
}

/// Upper Confidence Bound (`UCB1`) Multi-Armed Bandit heuristic.
#[derive(Debug, Clone)]
pub struct Ucb1Bandit {
    pub counts: Vec<usize>,
    pub means: Vec<f64>,
    pub total_pulls: usize,
    pub exploration_c: f64,
}

impl Ucb1Bandit {
    pub fn new(n_arms: usize, exploration_c: f64) -> Self {
        Self {
            counts: vec![0; n_arms],
            means: vec![0.0; n_arms],
            total_pulls: 0,
            exploration_c,
        }
    }

    /// Select next arm index maximizing $\bar{r}_i + c \sqrt{\ln(T) / n_i}$ (pulls untried arms first).
    pub fn select_arm(&self) -> usize {
        if self.counts.is_empty() {
            return 0;
        }
        for (i, &c) in self.counts.iter().enumerate() {
            if c == 0 {
                return i;
            }
        }
        let ln_t = (self.total_pulls.max(1) as f64).ln();
        let mut best_arm = 0;
        let mut best_ucb = f64::NEG_INFINITY;
        for i in 0..self.counts.len() {
            let bonus = self.exploration_c * (ln_t / (self.counts[i] as f64)).sqrt();
            let ucb = sanitize_score(self.means[i] + bonus);
            if ucb > best_ucb {
                best_ucb = ucb;
                best_arm = i;
            }
        }
        best_arm
    }

    pub fn update(&mut self, arm: usize, reward: f64) {
        if arm >= self.counts.len() || !reward.is_finite() {
            return;
        }
        self.counts[arm] += 1;
        self.total_pulls += 1;
        let n = self.counts[arm] as f64;
        self.means[arm] += (reward - self.means[arm]) / n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn astar_matches_dijkstra_cost_with_fewer_expansions() {
        let mut grid = vec![1.0; 12 * 12];
        for r in 2..10 {
            grid[r * 12 + 6] = f64::INFINITY;
        }
        let dijkstra = astar_grid_8dir(12, 12, &grid, (5, 1), (5, 10), 0.0).unwrap();
        let astar = astar_grid_8dir(12, 12, &grid, (5, 1), (5, 10), 1.0).unwrap();
        assert!((dijkstra.total_cost - astar.total_cost).abs() < 1e-9);
        assert!(astar.nodes_expanded < dijkstra.nodes_expanded);
    }

    #[test]
    fn metaheuristics_and_2opt_and_gp_bo_converge() {
        let coords: [(f64, f64); 8] = [
            (0.0, 0.0),
            (4.0, 4.0),
            (0.0, 4.0),
            (4.0, 0.0),
            (2.0, 5.0),
            (2.0, -1.0),
            (5.0, 2.0),
            (-1.0, 2.0),
        ];
        let n = coords.len();
        let mut dist = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                dist[i * n + j] = ((coords[i].0 - coords[j].0).powi(2)
                    + (coords[i].1 - coords[j].1).powi(2))
                .sqrt();
            }
        }
        let (nn_tour, nn_len) = tsp_nearest_neighbor(&dist, n, 0);
        let (_, opt_len, _) = tsp_2opt_improve(&nn_tour, &dist, n);
        assert!(opt_len <= nn_len + 1e-9);

        let res = sep_cma_es(&[-1.2, 1.0, -0.8, 0.9], 0.5, 950, 99, |x| {
            let mut s = 0.0;
            for i in 0..(x.len() - 1) {
                s += 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2);
            }
            s
        });
        assert!(res.best_cost < 0.05, "best_cost={}", res.best_cost);

        let (bx, by, _, _) = bayesian_optimize_1d_ei((0.0, 1.0), 4, 10, 0.14, |x| {
            (6.0 * x - 2.0).powi(2) * (12.0 * x - 4.0).sin()
        });
        assert!(bx > 0.65 && bx < 0.85 && by < -5.0);
    }

    #[test]
    fn adversarial_neg_nan_nsga2_cycles_and_degenerate_inputs_are_safe() {
        let neg_nan = f64::from_bits(0xFFF8_0000_0000_0000);
        assert!(neg_nan.is_nan() && neg_nan.is_sign_negative());

        // `-NaN` sorts before `-Inf` under raw `f64::total_cmp`, so optimizers MUST reject it!
        let cma = sep_cma_es(&[1.0, -1.0], 0.5, 20, 7, |x| {
            if x[0] > 0.8 {
                neg_nan
            } else {
                x[0] * x[0] + x[1] * x[1]
            }
        });
        assert!(cma.best_cost.is_finite() && cma.best_cost < 1.0);

        let nm = nelder_mead_simplex(&[1.0, -1.0], 0.6, 40, |x| {
            if x[0] > 1.4 {
                neg_nan
            } else {
                x[0] * x[0] + x[1] * x[1]
            }
        });
        assert!(nm.best_cost.is_finite() && nm.best_cost < 0.1);
        let nm_zero_step = nelder_mead_simplex(&[0.5, -0.5], 0.0, 40, |x| x[0] * x[0] + x[1] * x[1]);
        assert!(nm_zero_step.best_cost.is_finite() && nm_zero_step.best_cost < 0.1);

        // NSGA-II near-tie staircase that previously caused a Condorcet dominance cycle under `+ 1e-12` slack:
        let pts = vec![
            vec![0.0, 2.0e-12, 1.0e-12],
            vec![1.0e-12, 0.0, 2.0e-12],
            vec![2.0e-12, 1.0e-12, 0.0],
            vec![1.0, 1.0, 1.0],
            vec![neg_nan, 0.0, 0.0],
        ];
        let fronts = nsga2_rank_and_crowding(&pts);
        assert_eq!(fronts[0].front_rank, 0);
        assert_eq!(fronts[1].front_rank, 0);
        assert_eq!(fronts[2].front_rank, 0);
        assert_eq!(fronts[3].front_rank, 1);
        assert_eq!(fronts[4].front_rank, 2); // `-NaN` point is strictly dominated!

        // Degenerate zero/full subset & empty city inputs must never panic
        assert_eq!(tsp_nearest_neighbor(&[], 0, 0), (Vec::new(), 0.0));
        assert_eq!(ant_colony_tsp(&[], 0, 4, 5, 0.2, 1), (Vec::new(), 0.0));
        assert_eq!(tabu_search_k_subset(4, 0, 5, 2, |_| 1.0).0, vec![false; 4]);
        assert_eq!(tabu_search_k_subset(4, 4, 5, 2, |_| 1.0).0, vec![true; 4]);
    }

    #[test]
    fn adversarial_extreme_box_bounds_and_gp_nonfinite_guards() {
        let huge_bounds = [(-1e308, 1e308), (-1e308, 1e308)];
        let sa = simulated_annealing(
            &[0.0, 0.0],
            &huge_bounds,
            SaConfig {
                steps: 20,
                ..SaConfig::default()
            },
            |x| (x[0] / 1e308).abs() + (x[1] / 1e308).abs(),
        );
        assert!(sa.best_x.iter().all(|v| v.is_finite()) && sa.best_cost.is_finite());

        let pso = pso_optimize(
            &huge_bounds,
            PsoConfig {
                n_particles: 8,
                iterations: 5,
                ..PsoConfig::default()
            },
            |x| (x[0] / 1e308).abs() + (x[1] / 1e308).abs(),
        );
        assert!(pso.best_x.iter().all(|v| v.is_finite()) && pso.best_cost.is_finite());

        let de = differential_evolution(
            &huge_bounds,
            DeConfig {
                pop_size: 8,
                generations: 5,
                ..DeConfig::default()
            },
            |x| (x[0] / 1e308).abs() + (x[1] / 1e308).abs(),
        );
        assert!(de.best_x.iter().all(|v| v.is_finite()) && de.best_cost.is_finite());

        let ga = real_coded_ga(&huge_bounds, 8, 5, 123, |x| {
            (x[0] / 1e308).abs() + (x[1] / 1e308).abs()
        });
        assert!(ga.best_x.iter().all(|v| v.is_finite()) && ga.best_cost.is_finite());

        let (bx, by, obs_x, _) =
            bayesian_optimize_1d_ei((-1e308, 1e308), 5, 4, 1e307, |x| (x / 1e308).powi(2));
        assert!(bx.is_finite() && by.is_finite() && obs_x.iter().all(|x| x.is_finite()));

        // GaussianProcess1D::fit with NaN / Inf observations and hyperparameters must remain finite
        let gp = GaussianProcess1D::fit(
            &[0.0, f64::NAN, 1.0, f64::INFINITY],
            &[2.0, 5.0, 4.0, -1.0],
            f64::INFINITY,
            f64::INFINITY,
            f64::NAN,
        );
        let (mu, std) = gp.predict(0.5);
        assert!(mu.is_finite() && std.is_finite() && std > 0.0);
        let (mu_nan, std_nan) = gp.predict(f64::NAN);
        assert!(mu_nan.is_finite() && std_nan.is_finite() && std_nan > 0.0);
    }
}
