//! Canonical Computer Science, Graph, Network-Flow, Dynamic Programming,
//! Signal/Spectral Processing, Entropy Coding, and Streaming Sketch Algorithms.
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]` (enforced at crate root).

use crate::philox::Philox4x32;
use crate::policy::{AxiomError, AxiomResult};
use core::cmp::Ordering;
use core::f64::consts::{PI, SQRT_2};
use std::collections::{BinaryHeap, VecDeque};

const MAX_DP_CELLS: usize = 64_000_000;

#[inline]
fn inv_arg(msg: &str) -> AxiomError {
    AxiomError::InvalidArgument(msg.to_string())
}

#[inline]
fn ensure_finite_slice(xs: &[f64], ctx: &str) -> AxiomResult<()> {
    if let Some((idx, _)) = xs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(AxiomError::NonFiniteDetected {
            index: idx,
            detail: ctx.to_string(),
        });
    }
    Ok(())
}

// ============================================================================
// 1. Cooley-Tukey Radix-2 FFT / IFFT & Welch Power Spectral Density
// ============================================================================

/// In-place Cooley-Tukey Radix-2 Decimation-in-Time Complex FFT / IFFT.
/// `buf` holds `(re, im)` pairs and must have a non-zero power-of-two length.
pub fn fft_radix2_inplace(buf: &mut [(f64, f64)], inverse: bool) -> AxiomResult<()> {
    let n = buf.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(inv_arg(
            "fft_radix2_inplace requires non-zero power-of-two length",
        ));
    }
    if let Some((idx, _)) = buf
        .iter()
        .enumerate()
        .find(|(_, &(re, im))| !re.is_finite() || !im.is_finite())
    {
        return Err(AxiomError::NonFiniteDetected {
            index: idx,
            detail: "non-finite value in FFT input".to_string(),
        });
    }
    if n == 1 {
        return Ok(());
    }

    let max_abs = buf
        .iter()
        .map(|&(re, im)| re.abs().max(im.abs()))
        .fold(0.0_f64, f64::max);
    let prescaled = inverse && max_abs > 1e300;
    if prescaled {
        let inv_n = 1.0 / (n as f64);
        for elem in buf.iter_mut() {
            elem.0 *= inv_n;
            elem.1 *= inv_n;
        }
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let step_angle = sign * 2.0 * PI / (len as f64);
        for k in 0..half {
            let (sin_a, cos_a) = (step_angle * (k as f64)).sin_cos();
            let mut base = 0usize;
            while base < n {
                let u = buf[base + k];
                let v = buf[base + k + half];
                let tw_re = v.0 * cos_a - v.1 * sin_a;
                let tw_im = v.0 * sin_a + v.1 * cos_a;
                buf[base + k] = (u.0 + tw_re, u.1 + tw_im);
                buf[base + k + half] = (u.0 - tw_re, u.1 - tw_im);
                base += len;
            }
        }
        len <<= 1;
    }

    if inverse && !prescaled {
        let inv_n = 1.0 / (n as f64);
        for elem in buf.iter_mut() {
            elem.0 *= inv_n;
            elem.1 *= inv_n;
        }
    }

    if let Some((idx, _)) = buf
        .iter()
        .enumerate()
        .find(|(_, &(re, im))| !re.is_finite() || !im.is_finite())
    {
        return Err(AxiomError::NonFiniteDetected {
            index: idx,
            detail: "non-finite value in FFT output".to_string(),
        });
    }
    Ok(())
}

/// Welch's Hann-windowed averaged one-sided Power Spectral Density (`0..=window_len/2`).
pub fn welch_psd_f64(signal: &[f64], window_len: usize, hop: usize) -> AxiomResult<Vec<f64>> {
    if window_len < 4 || !window_len.is_power_of_two() || hop == 0 || signal.len() < window_len {
        return Err(inv_arg(
            "welch_psd_f64 requires power-of-two window_len >= 4, hop > 0, and signal.len() >= window_len",
        ));
    }
    ensure_finite_slice(signal, "welch_psd_f64")?;

    let mut hann = vec![0.0; window_len];
    let mut win_energy = 0.0;
    for (k, w) in hann.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (2.0 * PI * (k as f64) / ((window_len - 1) as f64)).cos());
        win_energy += (*w) * (*w);
    }

    let n_bins = window_len / 2 + 1;
    let mut psd = vec![0.0; n_bins];
    let mut buf = vec![(0.0, 0.0); window_len];
    let mut n_seg = 0usize;
    let max_start = signal.len() - window_len;
    let mut start = 0usize;
    loop {
        for i in 0..window_len {
            buf[i] = (signal[start + i] * hann[i], 0.0);
        }
        fft_radix2_inplace(&mut buf, false)?;
        for (m, p_bin) in psd.iter_mut().enumerate().take(n_bins) {
            let mag2 = buf[m].0 * buf[m].0 + buf[m].1 * buf[m].1;
            let scale = if m == 0 || m == window_len / 2 { 1.0 } else { 2.0 };
            *p_bin += scale * mag2 / win_energy;
        }
        n_seg += 1;
        match start.checked_add(hop) {
            Some(next) if next <= max_start => start = next,
            _ => break,
        }
    }

    let inv_seg = 1.0 / (n_seg as f64);
    for p in &mut psd {
        *p *= inv_seg;
    }
    ensure_finite_slice(&psd, "welch_psd_f64 output overflow")?;
    Ok(psd)
}

// ============================================================================
// 2. Orthogonal Discrete Wavelet Transforms: Haar & Daubechies-4 (Db4)
// ============================================================================

/// Orthonormal 1D single-level Haar Discrete Wavelet Transform (`(approx, detail)`).
pub fn dwt_haar_1d(x: &[f64]) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    if x.len() < 2 || !x.len().is_multiple_of(2) {
        return Err(inv_arg("dwt_haar_1d requires even length >= 2"));
    }
    ensure_finite_slice(x, "dwt_haar_1d")?;
    let inv_sqrt2 = 1.0 / SQRT_2;
    let half = x.len() / 2;
    let mut approx = Vec::with_capacity(half);
    let mut detail = Vec::with_capacity(half);
    for i in 0..half {
        let a = x[2 * i];
        let b = x[2 * i + 1];
        approx.push((a + b) * inv_sqrt2);
        detail.push((a - b) * inv_sqrt2);
    }
    Ok((approx, detail))
}

/// Exact inverse of [`dwt_haar_1d`].
pub fn idwt_haar_1d(approx: &[f64], detail: &[f64]) -> AxiomResult<Vec<f64>> {
    if approx.is_empty() || approx.len() != detail.len() {
        return Err(inv_arg("idwt_haar_1d length mismatch"));
    }
    ensure_finite_slice(approx, "idwt_haar_1d approx")?;
    ensure_finite_slice(detail, "idwt_haar_1d detail")?;
    let inv_sqrt2 = 1.0 / SQRT_2;
    let mut out = Vec::with_capacity(approx.len() * 2);
    for (&a, &d) in approx.iter().zip(detail.iter()) {
        out.push((a + d) * inv_sqrt2);
        out.push((a - d) * inv_sqrt2);
    }
    Ok(out)
}

fn db4_coeffs() -> ([f64; 4], [f64; 4]) {
    let s3 = 3.0_f64.sqrt();
    let denom = 4.0 * SQRT_2;
    let h = [
        (1.0 + s3) / denom,
        (3.0 + s3) / denom,
        (3.0 - s3) / denom,
        (1.0 - s3) / denom,
    ];
    let g = [h[3], -h[2], h[1], -h[0]];
    (h, g)
}

/// Orthonormal periodic-boundary Daubechies-4 (D4) 1D Wavelet Transform.
pub fn dwt_db4_1d(x: &[f64]) -> AxiomResult<(Vec<f64>, Vec<f64>)> {
    let n = x.len();
    if n < 4 || !n.is_multiple_of(2) {
        return Err(inv_arg("dwt_db4_1d requires even length >= 4"));
    }
    ensure_finite_slice(x, "dwt_db4_1d")?;
    let (h, g) = db4_coeffs();
    let half = n / 2;
    let mut approx = vec![0.0; half];
    let mut detail = vec![0.0; half];
    for k in 0..half {
        let i0 = 2 * k;
        let i1 = (i0 + 1) % n;
        let i2 = (i0 + 2) % n;
        let i3 = (i0 + 3) % n;
        approx[k] = h[0] * x[i0] + h[1] * x[i1] + h[2] * x[i2] + h[3] * x[i3];
        detail[k] = g[0] * x[i0] + g[1] * x[i1] + g[2] * x[i2] + g[3] * x[i3];
    }
    Ok((approx, detail))
}

/// Exact transpose-orthonormal inverse of [`dwt_db4_1d`].
pub fn idwt_db4_1d(approx: &[f64], detail: &[f64]) -> AxiomResult<Vec<f64>> {
    let half = approx.len();
    if half < 2 || half != detail.len() {
        return Err(inv_arg("idwt_db4_1d length mismatch or < 2"));
    }
    ensure_finite_slice(approx, "idwt_db4_1d approx")?;
    ensure_finite_slice(detail, "idwt_db4_1d detail")?;
    let (h, g) = db4_coeffs();
    let n = half * 2;
    let mut x = vec![0.0; n];
    for k in 0..half {
        let km1 = (k + half - 1) % half;
        x[2 * k] = h[0] * approx[k] + g[0] * detail[k] + h[2] * approx[km1] + g[2] * detail[km1];
        x[2 * k + 1] =
            h[1] * approx[k] + g[1] * detail[k] + h[3] * approx[km1] + g[3] * detail[km1];
    }
    Ok(x)
}

// ============================================================================
// 3. Shortest-Path Graph Algorithms: Dijkstra, Bellman-Ford, Floyd-Warshall
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct DijkstraNode {
    cost: f64,
    vertex: usize,
}

impl PartialEq for DijkstraNode {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.vertex == other.vertex
    }
}
impl Eq for DijkstraNode {}

impl PartialOrd for DijkstraNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DijkstraNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| self.vertex.cmp(&other.vertex))
    }
}

/// Dijkstra single-source shortest path on non-negative weighted adjacency list.
pub fn dijkstra_shortest_path(
    n: usize,
    adj: &[Vec<(usize, f64)>],
    src: usize,
    dst: usize,
) -> AxiomResult<(f64, Vec<usize>)> {
    if n == 0 || adj.len() != n || src >= n || dst >= n {
        return Err(inv_arg("dijkstra_shortest_path invalid graph bounds"));
    }
    for row in adj {
        for &(v, w) in row {
            if v >= n || !w.is_finite() || w < 0.0 {
                return Err(inv_arg(
                    "dijkstra_shortest_path requires finite non-negative edge weights and valid vertices",
                ));
            }
        }
    }

    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![usize::MAX; n];
    let mut heap = BinaryHeap::new();
    dist[src] = 0.0;
    heap.push(DijkstraNode {
        cost: 0.0,
        vertex: src,
    });

    while let Some(DijkstraNode { cost, vertex: u }) = heap.pop() {
        if cost > dist[u] {
            continue;
        }
        if u == dst {
            break;
        }
        for &(v, w) in &adj[u] {
            let next = cost + w;
            if !next.is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: v,
                    detail: "dijkstra_shortest_path path cost overflow".to_string(),
                });
            }
            if next < dist[v] {
                dist[v] = next;
                prev[v] = u;
                heap.push(DijkstraNode {
                    cost: next,
                    vertex: v,
                });
            }
        }
    }

    if !dist[dst].is_finite() {
        return Ok((f64::INFINITY, Vec::new()));
    }
    let mut path = Vec::new();
    let mut cur = dst;
    path.push(cur);
    while cur != src {
        cur = prev[cur];
        path.push(cur);
    }
    path.reverse();
    Ok((dist[dst], path))
}

/// Bellman-Ford shortest paths with reachable negative-cycle detection.
/// Returns `(distances, has_negative_cycle)`.
pub fn bellman_ford_shortest_paths(
    n: usize,
    edges: &[(usize, usize, f64)],
    src: usize,
) -> AxiomResult<(Vec<f64>, bool)> {
    if n == 0 || src >= n {
        return Err(inv_arg("bellman_ford invalid graph bounds"));
    }
    for &(u, v, w) in edges {
        if u >= n || v >= n || !w.is_finite() {
            return Err(inv_arg("bellman_ford invalid edge"));
        }
    }

    let mut dist = vec![f64::INFINITY; n];
    dist[src] = 0.0;
    for _ in 0..n.saturating_sub(1) {
        let mut changed = false;
        for &(u, v, w) in edges {
            if dist[u] == f64::NEG_INFINITY {
                if dist[v] != f64::NEG_INFINITY {
                    dist[v] = f64::NEG_INFINITY;
                    changed = true;
                }
            } else if dist[u].is_finite() {
                let cand = dist[u] + w;
                if !cand.is_finite() {
                    if w < 0.0 && dist[v] != f64::NEG_INFINITY {
                        dist[v] = f64::NEG_INFINITY;
                        changed = true;
                    }
                } else {
                    let slack = 64.0 * f64::EPSILON * dist[u].abs().max(w.abs());
                    if dist[v] == f64::INFINITY || cand < dist[v] - slack {
                        dist[v] = cand;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut has_neg_cycle = false;
    for &(u, v, w) in edges {
        if dist[u] == f64::NEG_INFINITY
            || (dist[u].is_finite() && !(dist[u] + w).is_finite() && w < 0.0)
        {
            has_neg_cycle = true;
            break;
        }
        if dist[u].is_finite() {
            let cand = dist[u] + w;
            let slack = 64.0 * f64::EPSILON * dist[u].abs().max(w.abs());
            if cand.is_finite() && (dist[v] == f64::INFINITY || cand < dist[v] - slack) {
                has_neg_cycle = true;
                break;
            }
        }
    }
    Ok((dist, has_neg_cycle))
}

/// Floyd-Warshall $O(N^3)$ All-Pairs Shortest Paths (`n x n` row-major distance matrix).
pub fn floyd_warshall_apsp(n: usize, edges: &[(usize, usize, f64)]) -> AxiomResult<Vec<f64>> {
    if n == 0 {
        return Err(inv_arg("floyd_warshall_apsp requires n > 0"));
    }
    let Some(nn) = n.checked_mul(n).filter(|&cells| cells <= MAX_DP_CELLS) else {
        return Err(inv_arg("floyd_warshall_apsp matrix size exceeds limit"));
    };
    let mut dist = vec![f64::INFINITY; nn];
    for i in 0..n {
        dist[i * n + i] = 0.0;
    }
    for &(u, v, w) in edges {
        if u >= n || v >= n || !w.is_finite() {
            return Err(inv_arg("floyd_warshall_apsp invalid edge"));
        }
        if w < dist[u * n + v] {
            dist[u * n + v] = w;
        }
    }
    for k in 0..n {
        for i in 0..n {
            let dik = dist[i * n + k];
            if !dik.is_finite() {
                continue;
            }
            for j in 0..n {
                let dkj = dist[k * n + j];
                if dkj.is_finite() {
                    let cand = dik + dkj;
                    if cand == f64::INFINITY {
                        return Err(inv_arg(
                            "floyd_warshall_apsp negative cycle or overflow detected",
                        ));
                    }
                    if cand < dist[i * n + j] {
                        dist[i * n + j] = cand;
                    }
                }
            }
        }
    }

    let max_abs_w = edges.iter().map(|e| e.2.abs()).fold(0.0_f64, f64::max);
    let diag_tol = -64.0 * f64::EPSILON * max_abs_w;
    if (0..n).any(|i| !dist[i * n + i].is_finite() || dist[i * n + i] < diag_tol)
        || dist.iter().any(|&d| d == f64::NEG_INFINITY || d.is_nan())
    {
        return Err(inv_arg(
            "floyd_warshall_apsp negative cycle or overflow detected",
        ));
    }
    Ok(dist)
}

// ============================================================================
// 4. Disjoint-Set Union, Kruskal MST, Tarjan SCC, & Kahn Topological Sort
// ============================================================================

/// Disjoint-Set Union (Union-Find) with path compression and union by rank.
#[derive(Debug, Clone)]
pub struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
    components: usize,
}

impl DisjointSet {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
            components: n,
        }
    }

    pub fn find(&mut self, mut x: usize) -> usize {
        assert!(x < self.parent.len(), "DisjointSet vertex out of bounds");
        while self.parent[x] != x {
            let gp = self.parent[self.parent[x]];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }

    pub fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            Ordering::Less => self.parent[ra] = rb,
            Ordering::Greater => self.parent[rb] = ra,
            Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] += 1;
            }
        }
        self.components -= 1;
        true
    }

    pub fn num_components(&self) -> usize {
        self.components
    }
}

/// Output of [`kruskal_mst`].
#[derive(Debug, Clone)]
pub struct MstOutcome {
    pub total_weight: f64,
    pub edges: Vec<(usize, usize, f64)>,
}

/// Kruskal Minimum Spanning Tree (yields a Minimum Spanning Forest on disconnected graphs).
pub fn kruskal_mst(n: usize, edges: &[(usize, usize, f64)]) -> AxiomResult<MstOutcome> {
    if n == 0 {
        return Err(inv_arg("kruskal_mst requires n > 0"));
    }
    for &(u, v, w) in edges {
        if u >= n || v >= n || !w.is_finite() {
            return Err(inv_arg("kruskal_mst invalid edge"));
        }
    }
    let mut sorted = edges.to_vec();
    sorted.sort_by(|a, b| a.2.total_cmp(&b.2));
    let mut dsu = DisjointSet::new(n);
    let mut mst = Vec::with_capacity(n.saturating_sub(1));
    let mut total = 0.0;
    for (u, v, w) in sorted {
        if dsu.union(u, v) {
            total += w;
            mst.push((u, v, w));
            if mst.len() + 1 == n {
                break;
            }
        }
    }
    if !total.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "kruskal_mst total_weight overflow".to_string(),
        });
    }
    Ok(MstOutcome {
        total_weight: total,
        edges: mst,
    })
}

/// Tarjan's $O(V + E)$ Strongly Connected Components decomposition.
/// Returns SCCs in reverse topological order of the condensation DAG.
pub fn tarjan_scc(n: usize, adj: &[Vec<usize>]) -> AxiomResult<Vec<Vec<usize>>> {
    if adj.len() != n || adj.iter().any(|r| r.iter().any(|&v| v >= n)) {
        return Err(inv_arg("tarjan_scc invalid adjacency list"));
    }

    let mut index = 0usize;
    let mut indices = vec![usize::MAX; n];
    let mut lowlink = vec![usize::MAX; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::with_capacity(n);
    let mut frames: Vec<(usize, usize)> = Vec::new();
    let mut sccs = Vec::new();

    for start_v in 0..n {
        if indices[start_v] != usize::MAX {
            continue;
        }
        indices[start_v] = index;
        lowlink[start_v] = index;
        index += 1;
        stack.push(start_v);
        on_stack[start_v] = true;
        frames.push((start_v, 0));

        while let Some(&mut (v, ref mut edge_idx)) = frames.last_mut() {
            if *edge_idx < adj[v].len() {
                let w = adj[v][*edge_idx];
                *edge_idx += 1;
                if indices[w] == usize::MAX {
                    indices[w] = index;
                    lowlink[w] = index;
                    index += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    frames.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(indices[w]);
                }
            } else {
                frames.pop();
                if lowlink[v] == indices[v] {
                    let mut comp = Vec::new();
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    comp.sort_unstable();
                    sccs.push(comp);
                }
                if let Some(&(parent, _)) = frames.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
            }
        }
    }
    Ok(sccs)
}

/// Kahn's $O(V + E)$ BFS Topological Sort. Returns `None` if the directed graph has a cycle.
pub fn topological_sort_kahn(n: usize, adj: &[Vec<usize>]) -> AxiomResult<Option<Vec<usize>>> {
    if adj.len() != n || adj.iter().any(|r| r.iter().any(|&v| v >= n)) {
        return Err(inv_arg("topological_sort_kahn invalid graph"));
    }
    let mut indeg = vec![0usize; n];
    for row in adj {
        for &v in row {
            indeg[v] += 1;
        }
    }
    let mut q = VecDeque::new();
    for (u, &d) in indeg.iter().enumerate() {
        if d == 0 {
            q.push_back(u);
        }
    }
    let mut order = Vec::with_capacity(n);
    while let Some(u) = q.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    if order.len() == n {
        Ok(Some(order))
    } else {
        Ok(None)
    }
}

// ============================================================================
// 5. Dinic's Blocking-Flow Maximum Flow & Minimum s-t Cut
// ============================================================================

#[derive(Clone, Debug)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: f64,
}

/// Dinic's $O(V^2 E)$ Maximum Flow & Minimum $s$-$t$ Cut (`(max_flow, source_side_mask)`).
pub fn dinic_max_flow_min_cut(
    n: usize,
    directed_edges: &[(usize, usize, f64)],
    source: usize,
    sink: usize,
) -> AxiomResult<(f64, Vec<bool>)> {
    if n < 2 || source >= n || sink >= n || source == sink {
        return Err(inv_arg("dinic_max_flow_min_cut invalid bounds"));
    }
    let mut g: Vec<Vec<FlowEdge>> = vec![Vec::new(); n];
    let mut max_cap = 0.0_f64;
    for &(u, v, cap) in directed_edges {
        if u >= n || v >= n || !cap.is_finite() || cap < 0.0 {
            return Err(inv_arg("dinic_max_flow_min_cut invalid edge"));
        }
        if u == v {
            continue;
        }
        max_cap = max_cap.max(cap);
        let fwd_rev = g[v].len();
        let bwd_rev = g[u].len();
        g[u].push(FlowEdge {
            to: v,
            rev: fwd_rev,
            cap,
        });
        g[v].push(FlowEdge {
            to: u,
            rev: bwd_rev,
            cap: 0.0,
        });
    }

    if max_cap == 0.0 {
        let mut s_side = vec![false; n];
        s_side[source] = true;
        return Ok((0.0, s_side));
    }
    let eps = max_cap * 1e-15;

    fn bfs_level(g: &[Vec<FlowEdge>], s: usize, t: usize, level: &mut [i32], eps: f64) -> bool {
        level.fill(-1);
        let mut q = VecDeque::new();
        level[s] = 0;
        q.push_back(s);
        while let Some(u) = q.pop_front() {
            for e in &g[u] {
                if e.cap > eps && level[e.to] < 0 {
                    level[e.to] = level[u] + 1;
                    q.push_back(e.to);
                }
            }
        }
        level[t] >= 0
    }

    fn dfs_flow(
        u: usize,
        t: usize,
        pushed: f64,
        g: &mut [Vec<FlowEdge>],
        level: &[i32],
        it: &mut [usize],
        eps: f64,
    ) -> f64 {
        if pushed <= eps || u == t {
            return pushed;
        }
        while it[u] < g[u].len() {
            let idx = it[u];
            let to = g[u][idx].to;
            let rev = g[u][idx].rev;
            let cap = g[u][idx].cap;
            if level[u] + 1 == level[to] && cap > eps {
                let tr = dfs_flow(to, t, pushed.min(cap), g, level, it, eps);
                if tr > eps {
                    g[u][idx].cap = (g[u][idx].cap - tr).max(0.0);
                    g[to][rev].cap += tr;
                    return tr;
                }
            }
            it[u] += 1;
        }
        0.0
    }

    let mut total_flow = 0.0;
    let mut level = vec![-1i32; n];
    let mut it = vec![0usize; n];
    while bfs_level(&g, source, sink, &mut level, eps) {
        it.fill(0);
        loop {
            let pushed = dfs_flow(source, sink, f64::INFINITY, &mut g, &level, &mut it, eps);
            if pushed <= eps {
                break;
            }
            total_flow += pushed;
            if !total_flow.is_finite() {
                return Err(AxiomError::NonFiniteDetected {
                    index: 0,
                    detail: "dinic_max_flow_min_cut total_flow overflow".to_string(),
                });
            }
        }
    }

    if !total_flow.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "dinic_max_flow_min_cut total_flow overflow".to_string(),
        });
    }
    let s_side: Vec<bool> = level.iter().map(|&lv| lv >= 0).collect();
    Ok((total_flow, s_side))
}

// ============================================================================
// 6. Hungarian (Kuhn-Munkres) O(N^3) Exact Bipartite Assignment
// ============================================================================

/// Exact $O(N^3)$ Hungarian (Kuhn-Munkres) minimum-cost bipartite matching on an `n x n`
/// row-major cost matrix. Returns `(min_total_cost, col_for_row)`.
pub fn hungarian_min_cost_assignment(n: usize, cost: &[f64]) -> AxiomResult<(f64, Vec<usize>)> {
    let Some(nn) = n.checked_mul(n) else {
        return Err(inv_arg("hungarian_min_cost_assignment dimension overflow"));
    };
    let Some(np1) = n.checked_add(1) else {
        return Err(inv_arg("hungarian_min_cost_assignment dimension overflow"));
    };
    if n == 0 || cost.len() != nn {
        return Err(inv_arg(
            "hungarian_min_cost_assignment requires non-empty n x n cost matrix",
        ));
    }
    ensure_finite_slice(cost, "hungarian_min_cost_assignment")?;

    // 1-indexed potentials u[0..=n], v[0..=n], matched row p[0..=n], predecessor way[0..=n]
    let mut u = vec![0.0; np1];
    let mut v = vec![0.0; np1];
    let mut p = vec![0usize; np1];
    let mut way = vec![0usize; np1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; np1];
        let mut used = vec![false; np1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
                    if !cur.is_finite() {
                        return Err(AxiomError::NonFiniteDetected {
                            index: i - 1,
                            detail: "hungarian_min_cost_assignment potential overflow".to_string(),
                        });
                    }
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            if !delta.is_finite() || j1 == 0 {
                return Err(AxiomError::NonFiniteDetected {
                    index: i - 1,
                    detail: "hungarian_min_cost_assignment potential overflow".to_string(),
                });
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut col_for_row = vec![0usize; n];
    for j in 1..=n {
        if p[j] > 0 {
            col_for_row[p[j] - 1] = j - 1;
        }
    }
    let total_cost: f64 = col_for_row
        .iter()
        .enumerate()
        .map(|(r, &c)| cost[r * n + c])
        .sum();
    if !total_cost.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: 0,
            detail: "hungarian_min_cost_assignment total_cost overflow".to_string(),
        });
    }
    Ok((total_cost, col_for_row))
}

// ============================================================================
// 7. Dynamic Programming: 0/1 Knapsack, Dynamic Time Warping (DTW), Levenshtein
// ============================================================================

/// Exact 0/1 Knapsack Dynamic Programming with optimal item subset backtracking.
pub fn knapsack_01_dp(
    weights: &[usize],
    values: &[f64],
    capacity: usize,
) -> AxiomResult<(f64, Vec<usize>)> {
    let n = weights.len();
    if n == 0 || values.len() != n {
        return Err(inv_arg("knapsack_01_dp length mismatch"));
    }
    ensure_finite_slice(values, "knapsack_01_dp")?;
    if values.iter().any(|&v| v < 0.0) {
        return Err(inv_arg("knapsack_01_dp requires non-negative values"));
    }

    let Some(stride) = capacity.checked_add(1) else {
        return Err(inv_arg("knapsack_01_dp capacity overflow"));
    };
    let Some(total_cells) = n
        .checked_add(1)
        .and_then(|r| r.checked_mul(stride))
        .filter(|&cells| cells <= MAX_DP_CELLS)
    else {
        return Err(inv_arg("knapsack_01_dp table size exceeds limit"));
    };

    let mut dp = vec![0.0_f64; total_cells];
    let mut keep = vec![false; total_cells];
    for i in 1..=n {
        let wi = weights[i - 1];
        let vi = values[i - 1];
        for c in 0..=capacity {
            let idx = i * stride + c;
            let without = dp[(i - 1) * stride + c];
            if wi <= c {
                let cand = dp[(i - 1) * stride + (c - wi)] + vi;
                if cand > without {
                    dp[idx] = cand;
                    keep[idx] = true;
                } else {
                    dp[idx] = without;
                }
            } else {
                dp[idx] = without;
            }
        }
    }

    let best_val = dp[n * stride + capacity];
    if !best_val.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: n * stride + capacity,
            detail: "knapsack_01_dp total value overflow".to_string(),
        });
    }

    let mut selected = Vec::new();
    let mut c = capacity;
    for i in (1..=n).rev() {
        if keep[i * stride + c] {
            selected.push(i - 1);
            c -= weights[i - 1];
        }
    }
    selected.reverse();
    Ok((best_val, selected))
}

/// Sakoe-Chiba Banded Dynamic Time Warping (DTW) Euclidean alignment distance.
pub fn dynamic_time_warping_dtw(a: &[f64], b: &[f64], window: usize) -> AxiomResult<f64> {
    if a.is_empty() || b.is_empty() {
        return Err(inv_arg("dynamic_time_warping_dtw requires non-empty series"));
    }
    ensure_finite_slice(a, "dynamic_time_warping_dtw a")?;
    ensure_finite_slice(b, "dynamic_time_warping_dtw b")?;
    let n = a.len();
    let m = b.len();
    let Some(total_cells) = n
        .checked_add(1)
        .and_then(|r| m.checked_add(1).and_then(|c| r.checked_mul(c)))
        .filter(|&cells| cells <= MAX_DP_CELLS)
    else {
        return Err(inv_arg("dynamic_time_warping_dtw table size exceeds limit"));
    };
    let w = window.max(n.abs_diff(m));
    let stride = m + 1;
    let mut dp = vec![f64::INFINITY; total_cells];
    dp[0] = 0.0;

    for i in 1..=n {
        let j_min = i.saturating_sub(w).max(1);
        let j_max = i.saturating_add(w).min(m);
        for j in j_min..=j_max {
            let diff = a[i - 1] - b[j - 1];
            let cost = diff * diff;
            let prev = dp[(i - 1) * stride + j]
                .min(dp[i * stride + (j - 1)])
                .min(dp[(i - 1) * stride + (j - 1)]);
            dp[i * stride + j] = cost + prev;
        }
    }
    let final_cost = dp[n * stride + m];
    if !final_cost.is_finite() {
        return Err(AxiomError::NonFiniteDetected {
            index: n * stride + m,
            detail: "dynamic_time_warping_dtw cost overflow".to_string(),
        });
    }
    Ok(final_cost.sqrt())
}

/// Wagner-Fischer $O(N M)$ Levenshtein byte/token edit distance using $O(M)$ rolling memory.
pub fn levenshtein_edit_distance(a: &[u8], b: &[u8]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let sub_cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + sub_cost);
        }
        core::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

// ============================================================================
// 8. KMP String Search, Optimal Huffman Entropy Coding, & Streaming Sketches
// ============================================================================

/// Knuth-Morris-Pratt (KMP) $O(N + M)$ exact pattern search returning all match start offsets.
pub fn kmp_search(haystack: &[u8], needle: &[u8]) -> Vec<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return Vec::new();
    }
    let m = needle.len();
    let mut pi = vec![0usize; m];
    let mut k = 0usize;
    for q in 1..m {
        while k > 0 && needle[k] != needle[q] {
            k = pi[k - 1];
        }
        if needle[k] == needle[q] {
            k += 1;
        }
        pi[q] = k;
    }

    let mut matches = Vec::new();
    let mut q = 0usize;
    for (i, &ch) in haystack.iter().enumerate() {
        while q > 0 && needle[q] != ch {
            q = pi[q - 1];
        }
        if needle[q] == ch {
            q += 1;
        }
        if q == m {
            matches.push(i + 1 - m);
            q = pi[q - 1];
        }
    }
    matches
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct HuffHeapItem {
    freq: usize,
    tie_id: usize,
    node_idx: usize,
}

impl Ord for HuffHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .freq
            .cmp(&self.freq)
            .then_with(|| other.tie_id.cmp(&self.tie_id))
    }
}
impl PartialOrd for HuffHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug)]
enum HuffNode {
    Leaf(u8),
    Internal(usize, usize),
}

/// Output of [`huffman_encode_decode`].
#[derive(Debug, Clone)]
pub struct HuffmanOutcome {
    pub packed_bytes: Vec<u8>,
    pub bit_len: usize,
    pub decoded_bytes: Vec<u8>,
    pub shannon_entropy_bits: f64,
    pub avg_code_bits: f64,
}

/// Optimal prefix-free Huffman entropy coding + lossless bit-stream roundtrip.
pub fn huffman_encode_decode(data: &[u8]) -> AxiomResult<HuffmanOutcome> {
    if data.is_empty() {
        return Err(inv_arg("huffman_encode_decode requires non-empty data"));
    }
    let mut freq = [0usize; 256];
    for &b in data {
        freq[b as usize] += 1;
    }

    let n_tot = data.len() as f64;
    let mut entropy = 0.0;
    let mut nodes: Vec<HuffNode> = Vec::new();
    let mut heap = BinaryHeap::new();
    for (sym, &f) in freq.iter().enumerate() {
        if f > 0 {
            let p = (f as f64) / n_tot;
            entropy -= p * p.log2();
            let idx = nodes.len();
            nodes.push(HuffNode::Leaf(sym as u8));
            heap.push(HuffHeapItem {
                freq: f,
                tie_id: idx,
                node_idx: idx,
            });
        }
    }

    if heap.len() == 1 {
        let only = heap.pop().unwrap();
        let sym = match nodes[only.node_idx] {
            HuffNode::Leaf(s) => s,
            HuffNode::Internal(_, _) => unreachable!(),
        };
        let packed = vec![0u8; data.len().div_ceil(8)];
        let decoded = vec![sym; data.len()];
        return Ok(HuffmanOutcome {
            packed_bytes: packed,
            bit_len: data.len(),
            decoded_bytes: decoded,
            shannon_entropy_bits: 0.0,
            avg_code_bits: 1.0,
        });
    }

    let mut tie_counter = nodes.len();
    while heap.len() > 1 {
        let left = heap.pop().unwrap();
        let right = heap.pop().unwrap();
        let idx = nodes.len();
        nodes.push(HuffNode::Internal(left.node_idx, right.node_idx));
        heap.push(HuffHeapItem {
            freq: left.freq + right.freq,
            tie_id: tie_counter,
            node_idx: idx,
        });
        tie_counter += 1;
    }
    let root = heap.pop().unwrap().node_idx;

    let mut codes: Vec<Vec<u8>> = vec![Vec::new(); 256];
    fn build_codes(
        idx: usize,
        nodes: &[HuffNode],
        prefix: &mut Vec<u8>,
        codes: &mut [Vec<u8>],
    ) {
        match nodes[idx] {
            HuffNode::Leaf(sym) => {
                codes[sym as usize] = prefix.clone();
            }
            HuffNode::Internal(l, r) => {
                prefix.push(0);
                build_codes(l, nodes, prefix, codes);
                prefix.pop();
                prefix.push(1);
                build_codes(r, nodes, prefix, codes);
                prefix.pop();
            }
        }
    }
    let mut prefix = Vec::new();
    build_codes(root, &nodes, &mut prefix, &mut codes);

    let mut total_bits = 0usize;
    for &b in data {
        total_bits += codes[b as usize].len();
    }
    let mut packed = vec![0u8; total_bits.div_ceil(8)];
    let mut bit_pos = 0usize;
    for &b in data {
        for &bit in &codes[b as usize] {
            if bit != 0 {
                packed[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }

    let mut decoded = Vec::with_capacity(data.len());
    let mut cur = root;
    for pos in 0..total_bits {
        let bit = (packed[pos >> 3] >> (pos & 7)) & 1;
        cur = match nodes[cur] {
            HuffNode::Internal(l, r) => {
                if bit == 0 {
                    l
                } else {
                    r
                }
            }
            HuffNode::Leaf(_) => cur,
        };
        if let HuffNode::Leaf(sym) = nodes[cur] {
            decoded.push(sym);
            cur = root;
        }
    }
    let avg_bits = (total_bits as f64) / n_tot;
    Ok(HuffmanOutcome {
        packed_bytes: packed,
        bit_len: total_bits,
        decoded_bytes: decoded,
        shannon_entropy_bits: entropy,
        avg_code_bits: avg_bits,
    })
}

/// Sublinear streaming frequency sketch guaranteeing $\hat{f}(x) \ge f(x)$ and
/// $\Pr[\hat{f}(x) \le f(x) + \varepsilon \|f\|_1] \ge 1 - \delta$.
#[derive(Debug, Clone)]
pub struct CountMinSketch {
    depth: usize,
    width: usize,
    seeds_a0: Vec<u64>,
    seeds_a1: Vec<u64>,
    seeds_b: Vec<u64>,
    table: Vec<u64>,
}

impl CountMinSketch {
    const P61: u64 = (1u64 << 61) - 1;
    const MASK60: u64 = (1u64 << 60) - 1;

    fn sample_mod_p61(rng: &mut Philox4x32, non_zero: bool) -> u64 {
        loop {
            let r = rng.next_u32x4();
            let cand = (((r[0] as u64) << 32) | (r[1] as u64)) & Self::P61;
            if cand < Self::P61 && (!non_zero || cand > 0) {
                return cand;
            }
        }
    }

    pub fn new(depth: usize, width: usize) -> Self {
        let d = depth.max(1);
        let w = width.max(2);
        let len = d
            .checked_mul(w)
            .expect("CountMinSketch depth * width overflow");
        assert!(
            len <= MAX_DP_CELLS,
            "CountMinSketch table exceeds safety cap"
        );

        let mut rng = Philox4x32::new(0xC0DE_5EED, 1);
        let mut seeds_a0 = Vec::with_capacity(d);
        let mut seeds_a1 = Vec::with_capacity(d);
        let mut seeds_b = Vec::with_capacity(d);
        for _ in 0..d {
            seeds_a0.push(Self::sample_mod_p61(&mut rng, true));
            seeds_a1.push(Self::sample_mod_p61(&mut rng, true));
            seeds_b.push(Self::sample_mod_p61(&mut rng, false));
        }
        Self {
            depth: d,
            width: w,
            seeds_a0,
            seeds_a1,
            seeds_b,
            table: vec![0u64; len],
        }
    }

    fn hash_row(&self, row: usize, key: u64) -> usize {
        let lo = (key & Self::MASK60) as u128;
        let hi = (key >> 60) as u128;
        let a0 = self.seeds_a0[row] as u128;
        let a1 = self.seeds_a1[row] as u128;
        let b = self.seeds_b[row] as u128;
        let modded = ((a0 * lo + a1 * hi + b) % (Self::P61 as u128)) as usize;
        modded % self.width
    }

    pub fn add(&mut self, key: u64, count: u64) {
        for r in 0..self.depth {
            let c = self.hash_row(r, key);
            self.table[r * self.width + c] = self.table[r * self.width + c].saturating_add(count);
        }
    }

    pub fn estimate(&self, key: u64) -> u64 {
        let mut best = u64::MAX;
        for r in 0..self.depth {
            let c = self.hash_row(r, key);
            best = best.min(self.table[r * self.width + c]);
        }
        best
    }
}

/// Vitter's Algorithm R single-pass uniform reservoir sampling over an arbitrary stream.
pub fn reservoir_sample_vitter(stream: &[u64], k: usize, seed: u64) -> Vec<u64> {
    if k == 0 || stream.is_empty() {
        return Vec::new();
    }
    if stream.len() <= k {
        return stream.to_vec();
    }
    let mut reservoir = stream[..k].to_vec();
    let mut rng = Philox4x32::new(seed, 0xBEEF);
    for (i, &item) in stream.iter().enumerate().skip(k) {
        let r = rng.next_u32x4();
        let rand64 = ((r[0] as u64) << 32) | (r[1] as u64);
        let j = (rand64 as usize) % (i + 1);
        if j < k {
            reservoir[j] = item;
        }
    }
    reservoir
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_parseval_and_db4_wavelet_perfect_reconstruction() {
        let n = 64usize;
        let mut sig: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let t = i as f64 / n as f64;
                ((2.0 * PI * 5.0 * t).sin() + 0.5 * (2.0 * PI * 13.0 * t).cos(), 0.0)
            })
            .collect();
        let time_energy: f64 = sig.iter().map(|&(r, im)| r * r + im * im).sum();
        let orig = sig.clone();

        fft_radix2_inplace(&mut sig, false).unwrap();
        let freq_energy: f64 = sig.iter().map(|&(r, im)| r * r + im * im).sum::<f64>() / (n as f64);
        assert!((time_energy - freq_energy).abs() < 1e-11);

        fft_radix2_inplace(&mut sig, true).unwrap();
        let max_err = sig
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| (a.0 - b.0).hypot(a.1 - b.1))
            .fold(0.0, f64::max);
        assert!(max_err < 1e-13, "FFT->IFFT err={max_err}");

        let real_x: Vec<f64> = orig.iter().map(|v| v.0).collect();
        let (a4, d4) = dwt_db4_1d(&real_x).unwrap();
        let wav_energy: f64 = a4.iter().chain(d4.iter()).map(|v| v * v).sum();
        assert!((time_energy - wav_energy).abs() < 1e-12);
        let rec = idwt_db4_1d(&a4, &d4).unwrap();
        let db4_err = rec
            .iter()
            .zip(real_x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(db4_err < 1e-13, "Db4 reconstruction err={db4_err}");
    }

    #[test]
    fn graph_flow_hungarian_dp_and_huffman_are_exact() {
        let edges = vec![
            (0, 1, 16.0),
            (0, 2, 13.0),
            (1, 2, 10.0),
            (2, 1, 4.0),
            (1, 3, 12.0),
            (3, 2, 9.0),
            (2, 4, 14.0),
            (4, 3, 7.0),
            (3, 5, 20.0),
            (4, 5, 4.0),
        ];
        let (flow, s_side) = dinic_max_flow_min_cut(6, &edges, 0, 5).unwrap();
        let cut_cap: f64 = edges
            .iter()
            .filter(|&&(u, v, _)| s_side[u] && !s_side[v])
            .map(|&(_, _, c)| c)
            .sum();
        assert!((flow - 23.0).abs() < 1e-9 && (flow - cut_cap).abs() < 1e-9);

        let cost = vec![
            9.0, 2.0, 7.0, 8.0,
            6.0, 4.0, 3.0, 7.0,
            5.0, 8.0, 1.0, 8.0,
            7.0, 6.0, 9.0, 4.0,
        ];
        let (min_cost, assign) = hungarian_min_cost_assignment(4, &cost).unwrap();
        assert!((min_cost - 13.0).abs() < 1e-12);
        assert_eq!(assign, vec![1, 0, 2, 3]);

        let msg = b"METML_KMA_TYPHOON_WARNING_SEOUL_BUSAN_JEJU_500HPA_Z500_SFNO_WENO5";
        let huff = huffman_encode_decode(msg).unwrap();
        assert_eq!(huff.decoded_bytes.as_slice(), msg);
        assert!(
            huff.avg_code_bits + 1e-12 >= huff.shannon_entropy_bits
                && huff.avg_code_bits < huff.shannon_entropy_bits + 1.0
        );
    }

    #[test]
    fn adversarial_hungarian_overflow_and_dimension_guards() {
        assert!(hungarian_min_cost_assignment(usize::MAX, &[1.0]).is_err());
        assert!(hungarian_min_cost_assignment(1 << 32, &[1.0]).is_err());

        // Potential subtraction overflow (±1e308) must return Err instead of infinite loop
        let extreme = [1e308, -1e308, -1e308, 1e308];
        assert!(matches!(
            hungarian_min_cost_assignment(2, &extreme),
            Err(AxiomError::NonFiniteDetected { .. })
        ));

        // Total cost sum overflow
        let sum_ovf = [1e308, 1e308, 1e308, 1e308];
        assert!(matches!(
            hungarian_min_cost_assignment(2, &sum_ovf),
            Err(AxiomError::NonFiniteDetected { .. })
        ));
    }

    #[test]
    fn adversarial_tarjan_scc_deep_chain_no_stack_overflow() {
        let n = 50_000usize;
        let mut adj = vec![Vec::new(); n];
        for (u, row) in adj.iter_mut().enumerate().take(n - 1) {
            row.push(u + 1);
        }
        let sccs = tarjan_scc(n, &adj).unwrap();
        assert_eq!(sccs.len(), n);
        assert_eq!(sccs[0], vec![n - 1]);
        assert_eq!(sccs[n - 1], vec![0]);
    }

    #[test]
    fn adversarial_welch_dtw_knapsack_and_fft_extreme_inputs() {
        // Welch PSD with usize::MAX hop must not overflow start + hop
        let sig = [1.0, -1.0, 1.0, -1.0, 0.5, -0.5, 0.5, -0.5];
        let psd = welch_psd_f64(&sig, 4, usize::MAX).unwrap();
        assert_eq!(psd.len(), 3);
        assert!(psd.iter().all(|v| v.is_finite()));
        assert!(welch_psd_f64(&[1e200; 8], 4, 2).is_err());

        // DTW with usize::MAX window must not wrap i + w to 0
        let d = dynamic_time_warping_dtw(&[1.0, 2.0, 3.0], &[1.0, 2.5, 3.0], usize::MAX).unwrap();
        assert!((d - 0.5).abs() < 1e-12);
        assert!(dynamic_time_warping_dtw(&[1e200], &[-1e200], 1).is_err());

        // Knapsack with 1e-13 values must reconstruct selected items accurately via keep table
        let (best, sel) = knapsack_01_dp(&[1, 1, 3], &[1e-13, 2e-13, 2.5e-13], 2).unwrap();
        assert!((best - 3e-13).abs() < 1e-25);
        assert_eq!(sel, vec![0, 1]);
        assert!(knapsack_01_dp(&[1], &[1.0], usize::MAX).is_err());
        assert!(knapsack_01_dp(&[1, 1], &[1e308, 1e308], 2).is_err());

        // IFFT on [(1e308, 0.0), (1e308, 0.0)] pre-scales cleanly without butterfly overflow
        let mut buf = [(1e308, 0.0), (1e308, 0.0)];
        fft_radix2_inplace(&mut buf, true).unwrap();
        assert!((buf[0].0 - 1e308).abs() < 1e293 && buf[1].0.abs() < 1e293);
        let mut fwd_ovf = [(1e308, 0.0), (1e308, 0.0)];
        assert!(matches!(
            fft_radix2_inplace(&mut fwd_ovf, false),
            Err(AxiomError::NonFiniteDetected { .. })
        ));
    }

    #[test]
    fn adversarial_bellman_ford_floyd_warshall_dijkstra_kruskal_dinic_and_cms() {
        // Bellman-Ford: negative overflow cycle, sub-1e-12 negative self-loop, and large-offset exact zero cycle
        let (_, neg1) =
            bellman_ford_shortest_paths(2, &[(0, 1, -1e308), (1, 0, -1e308)], 0).unwrap();
        assert!(neg1);
        let (_, neg2) = bellman_ford_shortest_paths(1, &[(0, 0, -1e-13)], 0).unwrap();
        assert!(neg2);
        let zero_cycle = [
            (0, 1, 1_048_576.0),
            (1, 2, 0.2),
            (2, 3, 0.2),
            (3, 4, 0.2),
            (4, 5, 0.2),
            (5, 1, -0.8),
        ];
        let (_, neg_zero) = bellman_ford_shortest_paths(6, &zero_cycle, 0).unwrap();
        assert!(!neg_zero);

        // Floyd-Warshall negative cycle & dimension cap
        assert!(floyd_warshall_apsp(1, &[(0, 0, -1e-13)]).is_err());
        assert!(floyd_warshall_apsp(2, &[(0, 1, -1e308), (1, 0, -1e308)]).is_err());
        assert!(floyd_warshall_apsp(100_000, &[]).is_err());

        // Dijkstra & Kruskal overflow
        let adj = vec![vec![(1, 1e308)], vec![(2, 1e308)], vec![]];
        assert!(matches!(
            dijkstra_shortest_path(3, &adj, 0, 2),
            Err(AxiomError::NonFiniteDetected { .. })
        ));
        assert!(matches!(
            kruskal_mst(3, &[(0, 1, 1e308), (1, 2, 1e308)]),
            Err(AxiomError::NonFiniteDetected { .. })
        ));

        // Dinic self-loops, zero-capacity, and tiny scale 1e-15
        let (f_zero, s_zero) = dinic_max_flow_min_cut(3, &[(0, 0, 5.0), (0, 1, 0.0)], 0, 2).unwrap();
        assert_eq!(f_zero, 0.0);
        assert_eq!(s_zero, vec![true, false, false]);
        let (f_tiny, _) =
            dinic_max_flow_min_cut(2, &[(0, 0, 1e-15), (0, 1, 1e-15)], 0, 1).unwrap();
        assert!((f_tiny - 1e-15).abs() < 1e-28);

        // CountMinSketch: k and k + (2^61 - 1) must NOT collide across all rows
        let p61 = (1u64 << 61) - 1;
        let mut cms = CountMinSketch::new(8, 64);
        cms.add(42, 1000);
        cms.add(0, 777);
        assert_eq!(cms.estimate(42), 1000);
        assert_eq!(cms.estimate(42 + p61), 0);
        assert_eq!(cms.estimate(p61), 0);
    }

    #[test]
    #[should_panic(expected = "DisjointSet vertex out of bounds")]
    fn adversarial_dsu_out_of_bounds_panics_cleanly() {
        let mut dsu = DisjointSet::new(3);
        let _ = dsu.find(3);
    }
}
