//! Pure-Rust, zero-dependency Heuristics, Metaheuristics, Graph Search & Combinatorial Optimization
//! engine (`axiom-core::heuristics`, `#![forbid(unsafe_code)]`).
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

#[derive(Debug, Clone, Copy)]
struct HeapNode {
    f_score: f64,
    g_score: f64,
    idx: usize,
}

impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_score.to_bits() == other.f_score.to_bits() && self.idx == other.idx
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
    if rows == 0
        || cols == 0
        || cell_cost.len() != rows * cols
        || start.0 >= rows
        || start.1 >= cols
        || goal.0 >= rows
        || goal.1 >= cols
    {
        return None;
    }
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
        heuristic_weight * min_positive_cost * (SQRT_2 * d_min + (d_max - d_min))
    };

    let n = rows * cols;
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
                let cum = cand.cumulative_score + reward;
                next_pool.push(BeamCandidate {
                    state: ns,
                    cumulative_score: cum,
                    priority_score: cum + h,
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
    let mut rng = Philox4x32::new(cfg.seed, 11);
    let mut curr_x: Vec<f64> = init_x
        .iter()
        .zip(bounds.iter())
        .map(|(&v, &(lo, hi))| v.clamp(lo, hi))
        .collect();
    let mut curr_cost = cost_fn(&curr_x);
    let initial_cost = curr_cost;
    let mut best_x = curr_x.clone();
    let mut best_cost = curr_cost;
    let mut temp = cfg.t_init.max(1e-9);
    let mut accepted_uphill = 0usize;
    let mut cand = vec![0.0; d];

    for _ in 0..cfg.steps {
        for j in 0..d {
            let z = rng.next_normal_f32x4()[0];
            let (lo, hi) = bounds[j];
            let sigma = (hi - lo) * cfg.step_scale * (temp / cfg.t_init.max(1e-9)).sqrt().max(0.08);
            cand[j] = (curr_x[j] + (z as f64) * sigma).clamp(lo, hi);
        }
        let c_cost = cost_fn(&cand);
        let delta = c_cost - curr_cost;
        let accept = if delta <= 0.0 {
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
        temp = (temp * cfg.cooling_alpha).max(1e-9);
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
    let np = cfg.n_particles.max(4);
    let mut rng = Philox4x32::new(cfg.seed, 22);

    let mut pos = vec![vec![0.0; d]; np];
    let mut vel = vec![vec![0.0; d]; np];
    let mut pbest_x = vec![vec![0.0; d]; np];
    let mut pbest_c = vec![f64::INFINITY; np];
    let mut gbest_x = vec![0.0; d];
    let mut gbest_c = f64::INFINITY;
    let mut initial_best = f64::INFINITY;

    for i in 0..np {
        for j in 0..d {
            let u = rng.next_uniform_f32x4();
            let (lo, hi) = bounds[j];
            pos[i][j] = lo + (u[0] as f64) * (hi - lo);
            vel[i][j] = ((u[1] as f64) - 0.5) * 0.2 * (hi - lo);
        }
        let c = cost_fn(&pos[i]);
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
                let (lo, hi) = bounds[j];
                let vmax = 0.35 * (hi - lo);
                vel[i][j] = (cfg.inertia_w * vel[i][j]
                    + cfg.c1_cognitive * (r[0] as f64) * (pbest_x[i][j] - pos[i][j])
                    + cfg.c2_social * (r[1] as f64) * (gbest_x[j] - pos[i][j]))
                    .clamp(-vmax, vmax);
                pos[i][j] = (pos[i][j] + vel[i][j]).clamp(lo, hi);
            }
            let c = cost_fn(&pos[i]);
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
    let np = cfg.pop_size.max(6);
    let mut rng = Philox4x32::new(cfg.seed, 33);

    let mut pop = vec![vec![0.0; d]; np];
    let mut scores = vec![f64::INFINITY; np];
    let mut best_idx = 0usize;

    for i in 0..np {
        for j in 0..d {
            let u = rng.next_uniform_f32x4()[0] as f64;
            let (lo, hi) = bounds[j];
            pop[i][j] = lo + u * (hi - lo);
        }
        scores[i] = cost_fn(&pop[i]);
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
                    let (lo, hi) = bounds[j];
                    trial[j] = (pop[a][j] + cfg.f_weight * (pop[b][j] - pop[c][j])).clamp(lo, hi);
                } else {
                    trial[j] = pop[i][j];
                }
            }
            let t_cost = cost_fn(&trial);
            if t_cost <= scores[i] {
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
    assert!(n >= 1);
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
    let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (n as f64 + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
    let c_c = 4.0 / (n as f64 + 4.0);
    let c_cov = (2.0 / ((n as f64 + SQRT_2).powi(2))).min(0.5);
    let chi_n = (n as f64).sqrt() * (1.0 - 1.0 / (4.0 * n as f64) + 1.0 / (21.0 * (n * n) as f64));

    let mut mean = init_mean.to_vec();
    let mut sigma = init_sigma.max(1e-8);
    let mut diag_c = vec![1.0f64; n];
    let mut p_sigma = vec![0.0f64; n];
    let mut p_c = vec![0.0f64; n];
    let mut rng = Philox4x32::new(seed, 44);

    let initial_cost = cost_fn(&mean);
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
            let c = cost_fn(&x_pop[k]);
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
    assert!(n >= 1);
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n + 1);
    let c0 = cost_fn(init_x);
    simplex.push((init_x.to_vec(), c0));
    let mut evals = 1usize;

    for j in 0..n {
        let mut v = init_x.to_vec();
        v[j] += init_step;
        let cv = cost_fn(&v);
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
        let f_ref = cost_fn(&reflected);
        evals += 1;

        if f_ref >= f_best && f_ref < f_second_worst {
            simplex[n] = (reflected, f_ref);
            continue;
        }
        if f_ref < f_best {
            let expanded: Vec<f64> = (0..n)
                .map(|j| centroid[j] + 2.0 * (reflected[j] - centroid[j]))
                .collect();
            let f_exp = cost_fn(&expanded);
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
        let f_con = cost_fn(&contracted);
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
            item.1 = cost_fn(&item.0);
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
    let np = pop_size.max(8);
    let mut rng = Philox4x32::new(seed, 55);
    let mut pop: Vec<(Vec<f64>, f64)> = (0..np)
        .map(|_| {
            let x: Vec<f64> = bounds
                .iter()
                .map(|&(lo, hi)| lo + (rng.next_uniform_f32x4()[0] as f64) * (hi - lo))
                .collect();
            let c = cost_fn(&x);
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
                let (lo, hi) = bounds[j];
                let cmin = pop[p1].0[j].min(pop[p2].0[j]);
                let cmax = pop[p1].0[j].max(pop[p2].0[j]);
                let span = cmax - cmin;
                let u = rng.next_uniform_f32x4();
                let mut val = (cmin - 0.3 * span) + (u[0] as f64) * (1.6 * span);
                if u[1] < 0.2 {
                    let z = rng.next_normal_f32x4()[0];
                    val += (z as f64) * 0.05 * (hi - lo);
                }
                child[j] = val.clamp(lo, hi);
            }
            let cc = cost_fn(&child);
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
    if tour.is_empty() {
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
    assert_eq!(dist.len(), n * n);
    let mut visited = vec![false; n];
    let mut tour = Vec::with_capacity(n);
    let mut cur = start_city % n;
    visited[cur] = true;
    tour.push(cur);

    for _ in 1..n {
        let mut best_next = 0;
        let mut best_d = f64::INFINITY;
        for (cand, &vis) in visited.iter().enumerate() {
            if !vis {
                let d = dist[cur * n + cand];
                if d < best_d {
                    best_d = d;
                    best_next = cand;
                }
            }
        }
        visited[best_next] = true;
        tour.push(best_next);
        cur = best_next;
    }
    let len = tsp_tour_length(&tour, dist, n);
    (tour, len)
}

/// Iterative 2-Opt edge-swap local search heuristic improving an initial TSP `tour`.
/// Returns `(improved_tour, improved_length, num_2opt_swaps)`.
pub fn tsp_2opt_improve(initial_tour: &[usize], dist: &[f64], n: usize) -> (Vec<usize>, f64, usize) {
    let mut tour = initial_tour.to_vec();
    let m = tour.len();
    let mut swaps = 0usize;
    let mut improved = true;

    while improved {
        improved = false;
        for i in 1..m.saturating_sub(1) {
            for k in (i + 1)..m {
                let a = tour[i - 1];
                let b = tour[i];
                let c = tour[k];
                let d = tour[(k + 1) % m];
                let before = dist[a * n + b] + dist[c * n + d];
                let after = dist[a * n + c] + dist[b * n + d];
                if after + 1e-11 < before {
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
    assert_eq!(dist.len(), n * n);
    let mut tau = vec![1.0f64; n * n];
    let mut rng = Philox4x32::new(seed, 66);
    let mut best_tour = Vec::new();
    let mut best_len = f64::INFINITY;
    let alpha = 1.0f64;
    let beta = 2.5f64;

    for _ in 0..iterations {
        let mut ant_tours = Vec::with_capacity(n_ants);
        for ant in 0..n_ants {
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
                        let d = dist[cur * n + next].max(1e-6);
                        let w = tau[cur * n + next].powf(alpha) * (1.0 / d).powf(beta);
                        weights[next] = w;
                        total_w += w;
                    }
                }
                let r = (rng.next_uniform_f32x4()[0] as f64) * total_w;
                let mut acc = 0.0;
                let mut chosen = visited.iter().position(|&v| !v).unwrap();
                for (next, &w) in weights.iter().enumerate() {
                    if !visited[next] {
                        acc += w;
                        if acc >= r {
                            chosen = next;
                            break;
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
            *t = (*t * (1.0 - evaporation)).max(1e-4);
        }
        for (tour, len) in &ant_tours {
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
    assert!(k > 0 && k < n);
    let mut mask = vec![false; n];
    for m in mask.iter_mut().take(k) {
        *m = true;
    }
    let initial_cost = cost_fn(&mask);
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
                let c = cost_fn(&mask);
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
    let mut curr_val = f(&selected);

    for _ in 0..target_k {
        let mut best_elem = None;
        let mut best_val = f64::NEG_INFINITY;
        for (cand, &is_chosen) in chosen.iter().enumerate() {
            if is_chosen {
                continue;
            }
            selected.push(cand);
            let val = f(&selected);
            selected.pop();
            if val > best_val {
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
/// (all objective dimensions are minimized).
pub fn nsga2_rank_and_crowding(objectives: &[Vec<f64>]) -> Vec<Nsga2FrontItem> {
    let n = objectives.len();
    if n == 0 {
        return Vec::new();
    }
    let m = objectives[0].len();
    let dominates = |a: &[f64], b: &[f64]| -> bool {
        let mut strictly_better = false;
        for j in 0..m {
            if a[j] > b[j] + 1e-12 {
                return false;
            }
            if a[j] + 1e-12 < b[j] {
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
        if front.len() <= 2 {
            for &idx in front {
                out[idx].crowding_distance = f64::INFINITY;
            }
            continue;
        }
        let mut sorted = front.clone();
        for obj_j in 0..m {
            sorted.sort_by(|&a, &b| objectives[a][obj_j].total_cmp(&objectives[b][obj_j]));
            out[*sorted.first().unwrap()].crowding_distance = f64::INFINITY;
            out[*sorted.last().unwrap()].crowding_distance = f64::INFINITY;
            let span = (objectives[*sorted.last().unwrap()][obj_j]
                - objectives[*sorted.first().unwrap()][obj_j])
                .max(1e-12);
            for w in 1..(sorted.len() - 1) {
                let idx = sorted[w];
                if out[idx].crowding_distance.is_finite() {
                    out[idx].crowding_distance +=
                        (objectives[sorted[w + 1]][obj_j] - objectives[sorted[w - 1]][obj_j]) / span;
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
        let n = xs.len();
        assert_eq!(n, ys.len());
        let mut l = vec![0.0f64; n * n];
        let k_fn = |a: f64, b: f64| -> f64 {
            let d = (a - b) / length_scale.max(1e-6);
            signal_var * (-0.5 * d * d).exp()
        };

        for i in 0..n {
            for j in 0..=i {
                let mut sum = k_fn(xs[i], xs[j]);
                if i == j {
                    sum += noise_var.max(1e-9);
                }
                for p in 0..j {
                    sum -= l[i * n + p] * l[j * n + p];
                }
                if i == j {
                    l[i * n + j] = sum.max(1e-12).sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }

        // Solve L * u = y, then L^T * alpha = u
        let mut u = vec![0.0f64; n];
        for i in 0..n {
            let mut s = ys[i];
            for p in 0..i {
                s -= l[i * n + p] * u[p];
            }
            u[i] = s / l[i * n + i];
        }
        let mut alpha = vec![0.0f64; n];
        for i in (0..n).rev() {
            let mut s = u[i];
            for p in (i + 1)..n {
                s -= l[p * n + i] * alpha[p];
            }
            alpha[i] = s / l[i * n + i];
        }

        Self {
            length_scale,
            signal_var,
            noise_var,
            xs: xs.to_vec(),
            chol_l: l,
            alpha,
        }
    }

    /// Predict `(posterior_mean, posterior_std)` at query location `x`.
    pub fn predict(&self, x: f64) -> (f64, f64) {
        let n = self.xs.len();
        if n == 0 {
            return (0.0, self.signal_var.sqrt());
        }
        let k_star: Vec<f64> = self
            .xs
            .iter()
            .map(|&xi| {
                let d = (x - xi) / self.length_scale.max(1e-6);
                self.signal_var * (-0.5 * d * d).exp()
            })
            .collect();
        let mean: f64 = k_star.iter().zip(self.alpha.iter()).map(|(k, a)| k * a).sum();

        let mut v = vec![0.0f64; n];
        for i in 0..n {
            let mut s = k_star[i];
            for p in 0..i {
                s -= self.chol_l[i * n + p] * v[p];
            }
            v[i] = s / self.chol_l[i * n + i];
        }
        let var = (self.signal_var - v.iter().map(|vi| vi * vi).sum::<f64>()).max(1e-12);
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

/// 1D Bayesian Optimization minimizing `cost_fn` on `[lo, hi]` via GP + Expected Improvement (EI) heuristic.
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
    let (lo, hi) = bounds;
    let m = init_points.max(3);
    let mut xs: Vec<f64> = (0..m)
        .map(|i| lo + (i as f64) / ((m - 1) as f64) * (hi - lo))
        .collect();
    let mut ys: Vec<f64> = xs.iter().map(|&x| cost_fn(x)).collect();

    for _ in 0..bo_iterations {
        let y_mean = ys.iter().sum::<f64>() / (ys.len() as f64);
        let y_centered: Vec<f64> = ys.iter().map(|&y| y - y_mean).collect();
        let gp = GaussianProcess1D::fit(&xs, &y_centered, length_scale, 1.0, 1e-5);
        let f_best = y_centered.iter().copied().fold(f64::INFINITY, f64::min);

        let mut best_cand = lo;
        let mut best_ei = -1.0;
        let grid_n = 200;
        for g in 0..=grid_n {
            let cand = lo + (g as f64) / (grid_n as f64) * (hi - lo);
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
        let y_new = cost_fn(best_cand);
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
            let ucb = self.means[i] + bonus;
            if ucb > best_ucb {
                best_ucb = ucb;
                best_arm = i;
            }
        }
        best_arm
    }

    pub fn update(&mut self, arm: usize, reward: f64) {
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
        // 2-Opt improves Nearest-Neighbor on circular+interior cities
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
                dist[i * n + j] =
                    ((coords[i].0 - coords[j].0).powi(2) + (coords[i].1 - coords[j].1).powi(2)).sqrt();
            }
        }
        let (nn_tour, nn_len) = tsp_nearest_neighbor(&dist, n, 0);
        let (_, opt_len, _) = tsp_2opt_improve(&nn_tour, &dist, n);
        assert!(opt_len <= nn_len + 1e-9);

        // sep-CMA-ES minimizes 4D Rosenbrock from initial cost > 600 down to < 0.05
        let res = sep_cma_es(&[-1.2, 1.0, -0.8, 0.9], 0.5, 950, 99, |x| {
            let mut s = 0.0;
            for i in 0..(x.len() - 1) {
                s += 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2);
            }
            s
        });
        assert!(res.best_cost < 0.05, "best_cost={}", res.best_cost);

        // 1D GP + Expected Improvement finds multimodal Forrester minimum near x ~ 0.757, f ~ -6.02
        let (bx, by, _, _) = bayesian_optimize_1d_ei((0.0, 1.0), 4, 10, 0.14, |x| {
            (6.0 * x - 2.0).powi(2) * (12.0 * x - 4.0).sin()
        });
        assert!(bx > 0.65 && bx < 0.85 && by < -5.0);
    }
}
