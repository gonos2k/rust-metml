//! Algebraic Number Theory, Combinatorial Optimization, SAT/Constraint Solvers,
//! Multi-Pattern Strings, Erasure Coding, Quadtree Spatial Indexing, & Stream Cryptography
//! (`metml-core::combinatorics_algebra`, MetML v0.9.0).
//!
//! Pure Rust `std`, `#![forbid(unsafe_code)]`, zero external dependencies, hardened against
//! integer overflow, malformed inputs, zip-bomb expansion, and degenerate geometric recursion.

use crate::algorithms::tarjan_scc;
use crate::policy::{AxiomError, AxiomResult};
use std::collections::VecDeque;

/// NTT-friendly prime $p = 998\,244\,353 = 119 \times 2^{23} + 1$ with primitive root $g = 3$.
pub const NTT_PRIME_998244353: u64 = 998_244_353;
const NTT_PRIMITIVE_ROOT: u64 = 3;
const MAX_NTT_LEN: usize = 1 << 20;
const MAX_LZ77_DECOMPRESSED_BYTES: usize = 16 * 1024 * 1024;
const MAX_QUADTREE_DEPTH: usize = 32;

#[inline]
fn inv_arg(msg: &str) -> AxiomError {
    AxiomError::InvalidArgument(msg.to_string())
}

#[inline]
fn non_finite(detail: &str) -> AxiomError {
    AxiomError::NonFiniteDetected { index: 0, detail: detail.to_string() }
}

// ============================================================================
// 1. Number-Theoretic Transform (NTT) & Chinese Remainder Theorem (CRT)
// ============================================================================

/// Modular exponentiation $b^e \bmod m$ using `u128` intermediates to prevent 64-bit overflow.
pub fn mod_pow_u64(base: u64, mut exp: u64, modulus: u64) -> AxiomResult<u64> {
    if modulus == 0 {
        return Err(inv_arg(
            "mod_pow_u64: modulus must be >= 1",
        ));
    }
    if modulus == 1 {
        return Ok(0);
    }
    let m = modulus as u128;
    let mut b = (base as u128) % m;
    let mut acc = 1_u128;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = (acc * b) % m;
        }
        b = (b * b) % m;
        exp >>= 1;
    }
    Ok(acc as u64)
}

/// In-place Radix-2 Cooley-Tukey Number-Theoretic Transform over $\mathbb{F}_{998244353}$.
pub fn ntt_998244353_inplace(a: &mut [u64], inverse: bool) -> AxiomResult<()> {
    let n = a.len();
    if n == 0 || !n.is_power_of_two() || n > MAX_NTT_LEN {
        return Err(inv_arg(
            "ntt_998244353_inplace: length must be a power of two in 1..=2^20",
        ));
    }
    let p = NTT_PRIME_998244353;
    for v in a.iter_mut() {
        *v %= p;
    }
    if n == 1 {
        return Ok(());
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
            a.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let step_exp = (p - 1) / (len as u64);
        let mut wlen = mod_pow_u64(NTT_PRIMITIVE_ROOT, step_exp, p)?;
        if inverse {
            wlen = mod_pow_u64(wlen, p - 2, p)?;
        }
        let half = len >> 1;
        for start in (0..n).step_by(len) {
            let mut w = 1_u64;
            for k in 0..half {
                let u = a[start + k];
                let v = ((a[start + k + half] as u128 * w as u128) % (p as u128)) as u64;
                a[start + k] = if u + v >= p { u + v - p } else { u + v };
                a[start + k + half] = if u >= v { u - v } else { u + p - v };
                w = ((w as u128 * wlen as u128) % (p as u128)) as u64;
            }
        }
        len <<= 1;
    }

    if inverse {
        let n_inv = mod_pow_u64(n as u64, p - 2, p)?;
        for v in a.iter_mut() {
            *v = ((*v as u128 * n_inv as u128) % (p as u128)) as u64;
        }
    }
    Ok(())
}

/// Exact polynomial multiplication over $\mathbb{F}_{998244353}$ via NTT in $O(N \log N)$.
pub fn ntt_poly_multiply_mod(a: &[u64], b: &[u64]) -> AxiomResult<Vec<u64>> {
    if a.is_empty() || b.is_empty() {
        return Err(inv_arg(
            "ntt_poly_multiply_mod: input polynomials must be non-empty",
        ));
    }
    let out_len = a
        .len()
        .checked_add(b.len())
        .and_then(|s| s.checked_sub(1))
        .ok_or(inv_arg(
            "ntt_poly_multiply_mod: output length overflow",
        ))?;
    if out_len > MAX_NTT_LEN {
        return Err(inv_arg(
            "ntt_poly_multiply_mod: convolved degree exceeds NTT 2^20 limit",
        ));
    }
    let n = out_len.next_power_of_two();
    let p = NTT_PRIME_998244353;
    let mut fa = vec![0_u64; n];
    let mut fb = vec![0_u64; n];
    for (i, &x) in a.iter().enumerate() {
        fa[i] = x % p;
    }
    for (i, &y) in b.iter().enumerate() {
        fb[i] = y % p;
    }
    ntt_998244353_inplace(&mut fa, false)?;
    ntt_998244353_inplace(&mut fb, false)?;
    for i in 0..n {
        fa[i] = ((fa[i] as u128 * fb[i] as u128) % (p as u128)) as u64;
    }
    ntt_998244353_inplace(&mut fa, true)?;
    fa.truncate(out_len);
    Ok(fa)
}

fn ext_gcd_i128(a: i128, b: i128) -> (i128, i128, i128) {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (1_i128, 0_i128);
    let (mut old_t, mut t) = (0_i128, 1_i128);
    while r != 0 {
        let q = old_r / r;
        (old_r, r) = (r, old_r - q * r);
        (old_s, s) = (s, old_s - q * s);
        (old_t, t) = (t, old_t - q * t);
    }
    (old_r, old_s, old_t)
}

/// Solves $x \equiv r_1 \pmod{m_1}$, $x \equiv r_2 \pmod{m_2}$ for coprime $m_1, m_2 \ge 1$
/// via Garner's mixed-radix Chinese Remainder Theorem without intermediate `u128` overflow.
pub fn crt_pair_coprime_u128(r1: u64, m1: u64, r2: u64, m2: u64) -> AxiomResult<(u128, u128)> {
    if m1 == 0 || m2 == 0 {
        return Err(inv_arg(
            "crt_pair_coprime_u128: moduli must be >= 1",
        ));
    }
    let (g, inv_m1, _) = ext_gcd_i128(m1 as i128, m2 as i128);
    if g != 1 {
        return Err(inv_arg(
            "crt_pair_coprime_u128: moduli m1 and m2 must be coprime (gcd == 1)",
        ));
    }
    let m1_u = m1 as u128;
    let m2_u = m2 as u128;
    let prod = m1_u * m2_u;
    let a1 = (r1 % m1) as i128;
    let a2 = (r2 % m2) as i128;
    let m2_i = m2 as i128;
    let inv_pos = ((inv_m1 % m2_i) + m2_i) % m2_i;
    let diff = (((a2 - (a1 % m2_i)) % m2_i) + m2_i) % m2_i;
    // Garner step: k = ((r2 - r1) * m1^{-1}) mod m2, x = r1 + m1 * k < m1 * m2
    let k = ((diff as u128) * (inv_pos as u128)) % m2_u;
    let x = ((r1 % m1) as u128 + m1_u * k) % prod;
    Ok((x, prod))
}

// ============================================================================
// 2. Iterative DPLL SAT & Linear-Time 2-SAT (Tarjan Implication SCC)
// ============================================================================

fn eval_lit(lit: i32, assign: &[Option<bool>]) -> Option<bool> {
    let idx = lit.unsigned_abs() as usize - 1;
    assign[idx].map(|val| if lit > 0 { val } else { !val })
}

/// Iterative explicit-stack DPLL CNF-SAT solver with unit propagation and Jeroslow-Wang literal heuristic.
/// Literals are 1-indexed signed integers in `±1..=±num_vars`.
pub fn dpll_sat_solve(num_vars: usize, clauses: &[Vec<i32>]) -> AxiomResult<Option<Vec<bool>>> {
    if num_vars == 0 || num_vars > 4096 {
        return Err(inv_arg(
            "dpll_sat_solve: num_vars must be in 1..=4096",
        ));
    }
    for c in clauses {
        if c.is_empty() {
            return Ok(None);
        }
        for &lit in c {
            let v = lit.unsigned_abs() as usize;
            if lit == 0 || v > num_vars {
                return Err(inv_arg(
                    "dpll_sat_solve: literal must be non-zero with |lit| <= num_vars",
                ));
            }
        }
    }

    let mut stack: Vec<Vec<Option<bool>>> = vec![vec![None; num_vars]];
    while let Some(mut assign) = stack.pop() {
        // Unit propagation + pure literal elimination loop
        let mut conflict = false;
        loop {
            let mut changed = false;
            let mut all_sat = true;
            for c in clauses {
                let mut clause_sat = false;
                let mut unassigned_count = 0usize;
                let mut last_unassigned_lit = 0i32;
                for &lit in c {
                    match eval_lit(lit, &assign) {
                        Some(true) => {
                            clause_sat = true;
                            break;
                        }
                        Some(false) => {}
                        None => {
                            unassigned_count += 1;
                            last_unassigned_lit = lit;
                        }
                    }
                }
                if !clause_sat {
                    all_sat = false;
                    if unassigned_count == 0 {
                        conflict = true;
                        break;
                    }
                    if unassigned_count == 1 {
                        let var_idx = last_unassigned_lit.unsigned_abs() as usize - 1;
                        let val = last_unassigned_lit > 0;
                        assign[var_idx] = Some(val);
                        changed = true;
                    }
                }
            }
            if conflict {
                break;
            }
            if all_sat {
                let model = assign.into_iter().map(|v| v.unwrap_or(false)).collect();
                return Ok(Some(model));
            }
            if !changed {
                // Pure literal check across unsatisfied clauses
                let mut seen_pos = vec![false; num_vars];
                let mut seen_neg = vec![false; num_vars];
                for c in clauses {
                    if c.iter().any(|&lit| eval_lit(lit, &assign) == Some(true)) {
                        continue;
                    }
                    for &lit in c {
                        let idx = lit.unsigned_abs() as usize - 1;
                        if assign[idx].is_none() {
                            if lit > 0 {
                                seen_pos[idx] = true;
                            } else {
                                seen_neg[idx] = true;
                            }
                        }
                    }
                }
                let mut pure_applied = false;
                for i in 0..num_vars {
                    if assign[i].is_none() && (seen_pos[i] ^ seen_neg[i]) {
                        assign[i] = Some(seen_pos[i]);
                        pure_applied = true;
                    }
                }
                if !pure_applied {
                    break;
                }
            }
        }
        if conflict {
            continue;
        }

        // Jeroslow-Wang heuristic: pick unassigned literal appearing most heavily in short clauses
        let mut score_pos = vec![0.0_f64; num_vars];
        let mut score_neg = vec![0.0_f64; num_vars];
        for c in clauses {
            if c.iter().any(|&lit| eval_lit(lit, &assign) == Some(true)) {
                continue;
            }
            let open_len = c
                .iter()
                .filter(|&&lit| assign[lit.unsigned_abs() as usize - 1].is_none())
                .count();
            let w = 2.0_f64.powi(-(open_len.min(20) as i32));
            for &lit in c {
                let idx = lit.unsigned_abs() as usize - 1;
                if assign[idx].is_none() {
                    if lit > 0 {
                        score_pos[idx] += w;
                    } else {
                        score_neg[idx] += w;
                    }
                }
            }
        }
        let mut best_var = None;
        let mut best_score = -1.0_f64;
        for i in 0..num_vars {
            if assign[i].is_none() {
                let tot = score_pos[i] + score_neg[i];
                if tot > best_score {
                    best_score = tot;
                    best_var = Some(i);
                }
            }
        }
        let Some(v_idx) = best_var else {
            let model = assign.into_iter().map(|v| v.unwrap_or(false)).collect();
            return Ok(Some(model));
        };
        let prefer_true = score_pos[v_idx] >= score_neg[v_idx];
        let mut alt_branch = assign.clone();
        alt_branch[v_idx] = Some(!prefer_true);
        assign[v_idx] = Some(prefer_true);
        // Push secondary branch first so preferred branch is popped next (LIFO)
        stack.push(alt_branch);
        stack.push(assign);
    }
    Ok(None)
}

/// Linear-time $O(V + E)$ 2-SAT solver via implication graph and Tarjan Strongly Connected Components.
pub fn twosat_solve(num_vars: usize, clauses_2: &[(i32, i32)]) -> AxiomResult<Option<Vec<bool>>> {
    if num_vars == 0 || num_vars > 100_000 {
        return Err(inv_arg(
            "twosat_solve: num_vars must be in 1..=100_000",
        ));
    }
    let lit_to_node = |lit: i32| -> AxiomResult<usize> {
        let v = lit.unsigned_abs() as usize;
        if lit == 0 || v > num_vars {
            return Err(inv_arg(
                "twosat_solve: literal must be non-zero with |lit| <= num_vars",
            ));
        }
        let base = 2 * (v - 1);
        Ok(if lit > 0 { base } else { base + 1 })
    };

    let mut adj = vec![Vec::new(); 2 * num_vars];
    for &(a, b) in clauses_2 {
        let na = lit_to_node(-a)?;
        let pb = lit_to_node(b)?;
        let nb = lit_to_node(-b)?;
        let pa = lit_to_node(a)?;
        adj[na].push(pb);
        adj[nb].push(pa);
    }
    // `tarjan_scc` pops SCCs in reverse topological order:
    // if `u -> v`, then `comp_id[v] <= comp_id[u]`.
    let sccs = tarjan_scc(2 * num_vars, &adj)?;
    let mut comp_id = vec![0usize; 2 * num_vars];
    for (cid, comp) in sccs.iter().enumerate() {
        for &u in comp {
            comp_id[u] = cid;
        }
    }
    let mut assignment = vec![false; num_vars];
    for i in 0..num_vars {
        let pos_id = comp_id[2 * i];
        let neg_id = comp_id[2 * i + 1];
        if pos_id == neg_id {
            return Ok(None);
        }
        // Reverse topological order of Tarjan SCCs: sink component has smaller ID!
        assignment[i] = pos_id < neg_id;
    }
    Ok(Some(assignment))
}

// ============================================================================
// 3. Hopcroft-Karp Bipartite Matching, Stoer-Wagner Min-Cut & Gale-Shapley
// ============================================================================

/// $O(E \sqrt{V})$ Hopcroft-Karp maximum-cardinality bipartite matching.
/// Returns `(matching_size, left_to_right_match)`.
pub fn hopcroft_karp_bipartite_matching(
    n_left: usize,
    n_right: usize,
    edges: &[(usize, usize)],
) -> AxiomResult<(usize, Vec<Option<usize>>)> {
    if n_left == 0 || n_right == 0 {
        return Err(inv_arg(
            "hopcroft_karp_bipartite_matching: n_left and n_right must be >= 1",
        ));
    }
    let mut adj = vec![Vec::new(); n_left];
    for &(u, v) in edges {
        if u >= n_left || v >= n_right {
            return Err(inv_arg(
                "hopcroft_karp_bipartite_matching: edge endpoint out of bounds",
            ));
        }
        adj[u].push(v);
    }
    for row in &mut adj {
        row.sort_unstable();
        row.dedup();
    }

    let mut pair_u: Vec<Option<usize>> = vec![None; n_left];
    let mut pair_v: Vec<Option<usize>> = vec![None; n_right];
    let mut dist = vec![usize::MAX; n_left];
    let mut matched = 0usize;

    loop {
        // BFS phase building shortest augmenting path layers
        let mut queue = VecDeque::new();
        let mut shortest_aug = usize::MAX;
        for u in 0..n_left {
            if pair_u[u].is_none() {
                dist[u] = 0;
                queue.push_back(u);
            } else {
                dist[u] = usize::MAX;
            }
        }
        while let Some(u) = queue.pop_front() {
            if dist[u] >= shortest_aug {
                continue;
            }
            for &v in &adj[u] {
                match pair_v[v] {
                    None => {
                        shortest_aug = shortest_aug.min(dist[u] + 1);
                    }
                    Some(u_next) => {
                        if dist[u_next] == usize::MAX {
                            dist[u_next] = dist[u] + 1;
                            queue.push_back(u_next);
                        }
                    }
                }
            }
        }
        if shortest_aug == usize::MAX {
            break;
        }

        // Iterative/bounded DFS augmenting phase with current-edge pointer (`iter_ptr`)
        let mut iter_ptr = vec![0usize; n_left];
        for start_u in 0..n_left {
            if pair_u[start_u].is_some() {
                continue;
            }
            // Explicit path stack of `(u, v_chosen)`
            let mut path: Vec<(usize, usize)> = Vec::new();
            let mut cur_u = start_u;
            let mut augmented = false;
            loop {
                let mut advanced = false;
                while iter_ptr[cur_u] < adj[cur_u].len() {
                    let v = adj[cur_u][iter_ptr[cur_u]];
                    iter_ptr[cur_u] += 1;
                    match pair_v[v] {
                        None => {
                            if dist[cur_u] + 1 == shortest_aug {
                                path.push((cur_u, v));
                                augmented = true;
                                break;
                            }
                        }
                        Some(u_next) => {
                            if dist[u_next] == dist[cur_u] + 1 {
                                path.push((cur_u, v));
                                cur_u = u_next;
                                advanced = true;
                                break;
                            }
                        }
                    }
                }
                if augmented {
                    for &(pu, pv) in &path {
                        pair_u[pu] = Some(pv);
                        pair_v[pv] = Some(pu);
                    }
                    matched += 1;
                    break;
                }
                if !advanced {
                    dist[cur_u] = usize::MAX;
                    if let Some((prev_u, _)) = path.pop() {
                        cur_u = prev_u;
                    } else {
                        break;
                    }
                }
            }
        }
    }
    Ok((matched, pair_u))
}

/// Stoer-Wagner $O(V^3)$ global minimum cut of an undirected non-negative weighted graph (`n >= 2`).
/// Returns `(min_cut_weight, partition_mask)` where `partition_mask` has both `true` and `false` vertices.
pub fn stoer_wagner_global_min_cut(
    n: usize,
    undirected_edges: &[(usize, usize, f64)],
) -> AxiomResult<(f64, Vec<bool>)> {
    if !(2..=1024).contains(&n) {
        return Err(inv_arg(
            "stoer_wagner_global_min_cut: n must be in 2..=1024",
        ));
    }
    let nn = n
        .checked_mul(n)
        .ok_or(inv_arg("stoer_wagner n*n overflow"))?;
    let mut w = vec![0.0_f64; nn];
    for &(u, v, weight) in undirected_edges {
        if u >= n || v >= n || !weight.is_finite() || weight < 0.0 {
            return Err(inv_arg(
                "stoer_wagner_global_min_cut: invalid vertex or negative/non-finite weight",
            ));
        }
        if u != v {
            w[u * n + v] += weight;
            w[v * n + u] += weight;
        }
    }

    let mut alive = vec![true; n];
    let mut cluster: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut best_cut = f64::INFINITY;
    let mut best_group: Vec<usize> = vec![0];

    for phase in 0..(n - 1) {
        let rem = n - phase;
        let mut in_a = vec![false; n];
        let mut conn = vec![0.0_f64; n];
        let mut last = 0usize;
        for step in 0..rem {
            let mut sel = None;
            let mut best_c = -1.0_f64;
            for i in 0..n {
                if alive[i] && !in_a[i] && conn[i] > best_c {
                    best_c = conn[i];
                    sel = Some(i);
                }
            }
            let u = sel.ok_or_else(|| {
                non_finite("stoer_wagner_global_min_cut: failed to select vertex")
            })?;
            in_a[u] = true;
            let prev = last;
            last = u;
            if step + 1 == rem {
                if best_c < best_cut {
                    best_cut = best_c;
                    best_group = cluster[last].clone();
                }
                // Merge `last` into `prev`
                for i in 0..n {
                    if alive[i] && i != prev && i != last {
                        let add = w[last * n + i];
                        w[prev * n + i] += add;
                        w[i * n + prev] += add;
                    }
                }
                let moved = std::mem::take(&mut cluster[last]);
                cluster[prev].extend(moved);
                alive[last] = false;
            } else {
                for i in 0..n {
                    if alive[i] && !in_a[i] {
                        conn[i] += w[u * n + i];
                    }
                }
            }
        }
    }
    if !best_cut.is_finite() {
        return Err(non_finite(
            "stoer_wagner_global_min_cut: non-finite min cut",
        ));
    }
    let mut mask = vec![false; n];
    for idx in best_group {
        mask[idx] = true;
    }
    Ok((best_cut, mask))
}

/// Gale-Shapley deferred-acceptance stable matching (`O(N^2)`).
/// Validates that every preference row is a complete permutation of `0..n`, and returns `proposer_to_receiver`.
pub fn gale_shapley_stable_matching(
    n: usize,
    proposer_prefs: &[Vec<usize>],
    receiver_prefs: &[Vec<usize>],
) -> AxiomResult<Vec<usize>> {
    if n == 0 || proposer_prefs.len() != n || receiver_prefs.len() != n {
        return Err(inv_arg(
            "gale_shapley_stable_matching: preference tables must have length n >= 1",
        ));
    }
    let validate_perm = |row: &[usize]| -> bool {
        if row.len() != n {
            return false;
        }
        let mut seen = vec![false; n];
        for &v in row {
            if v >= n || seen[v] {
                return false;
            }
            seen[v] = true;
        }
        true
    };
    for p in proposer_prefs {
        if !validate_perm(p) {
            return Err(inv_arg(
                "gale_shapley_stable_matching: proposer preference row is not a permutation of 0..n",
            ));
        }
    }
    let nn = n
        .checked_mul(n)
        .ok_or(inv_arg("gale_shapley n*n overflow"))?;
    let mut recv_rank = vec![0usize; nn];
    for (r, row) in receiver_prefs.iter().enumerate() {
        if !validate_perm(row) {
            return Err(inv_arg(
                "gale_shapley_stable_matching: receiver preference row is not a permutation of 0..n",
            ));
        }
        for (rank, &p) in row.iter().enumerate() {
            recv_rank[r * n + p] = rank;
        }
    }

    let mut free_proposers: VecDeque<usize> = (0..n).collect();
    let mut next_choice = vec![0usize; n];
    let mut recv_partner: Vec<Option<usize>> = vec![None; n];
    let mut prop_partner = vec![0usize; n];

    while let Some(p) = free_proposers.pop_front() {
        let r = proposer_prefs[p][next_choice[p]];
        next_choice[p] += 1;
        match recv_partner[r] {
            None => {
                recv_partner[r] = Some(p);
                prop_partner[p] = r;
            }
            Some(p_cur) => {
                if recv_rank[r * n + p] < recv_rank[r * n + p_cur] {
                    recv_partner[r] = Some(p);
                    prop_partner[p] = r;
                    free_proposers.push_back(p_cur);
                } else {
                    free_proposers.push_back(p);
                }
            }
        }
    }
    Ok(prop_partner)
}

// ============================================================================
// 4. Multi-Pattern Aho-Corasick Automaton, Manacher Palindromes & LZ77
// ============================================================================

/// Aho-Corasick deterministic multi-pattern automaton search in $O(\sum |P_i| + |T| + \text{matches})$.
/// Returns `(pattern_idx, end_exclusive_pos)` for every occurrence in scan order.
pub fn aho_corasick_multi_search(
    patterns: &[&[u8]],
    text: &[u8],
) -> AxiomResult<Vec<(usize, usize)>> {
    if patterns.is_empty() || patterns.iter().any(|p| p.is_empty()) {
        return Err(inv_arg(
            "aho_corasick_multi_search: patterns must be non-empty with non-empty byte slices",
        ));
    }

    #[derive(Clone)]
    struct AcNode {
        edges: Vec<(u8, usize)>,
        fail: usize,
        dict_link: usize,
        outputs: Vec<usize>,
    }

    let mut nodes = vec![AcNode {
        edges: Vec::new(),
        fail: 0,
        dict_link: 0,
        outputs: Vec::new(),
    }];

    for (pid, pat) in patterns.iter().enumerate() {
        let mut cur = 0usize;
        for &b in *pat {
            if let Some(&(_, nxt)) = nodes[cur].edges.iter().find(|&&(ch, _)| ch == b) {
                cur = nxt;
            } else {
                let nxt = nodes.len();
                nodes[cur].edges.push((b, nxt));
                nodes.push(AcNode {
                    edges: Vec::new(),
                    fail: 0,
                    dict_link: 0,
                    outputs: Vec::new(),
                });
                cur = nxt;
            }
        }
        nodes[cur].outputs.push(pid);
    }

    let find_child = |nodes_ref: &[AcNode], state: usize, b: u8| -> Option<usize> {
        nodes_ref[state]
            .edges
            .iter()
            .find(|&&(ch, _)| ch == b)
            .map(|&(_, nxt)| nxt)
    };

    // BFS failure & dictionary suffix links
    let mut queue = VecDeque::new();
    let root_edges = nodes[0].edges.clone();
    for (_, child) in root_edges {
        nodes[child].fail = 0;
        nodes[child].dict_link = 0;
        queue.push_back(child);
    }
    while let Some(u) = queue.pop_front() {
        let u_edges = nodes[u].edges.clone();
        for (b, v) in u_edges {
            let mut f = nodes[u].fail;
            while f != 0 && find_child(&nodes, f, b).is_none() {
                f = nodes[f].fail;
            }
            let fail_target = find_child(&nodes, f, b).unwrap_or(0);
            let fail_target = if fail_target == v { 0 } else { fail_target };
            nodes[v].fail = fail_target;
            nodes[v].dict_link = if !nodes[fail_target].outputs.is_empty() {
                fail_target
            } else {
                nodes[fail_target].dict_link
            };
            queue.push_back(v);
        }
    }

    let mut matches = Vec::new();
    let mut state = 0usize;
    for (idx, &b) in text.iter().enumerate() {
        while state != 0 && find_child(&nodes, state, b).is_none() {
            state = nodes[state].fail;
        }
        state = find_child(&nodes, state, b).unwrap_or(0);
        let mut out_state = state;
        while out_state != 0 {
            for &pid in &nodes[out_state].outputs {
                matches.push((pid, idx + 1));
            }
            out_state = nodes[out_state].dict_link;
        }
    }
    Ok(matches)
}

/// Linear-time $O(N)$ Manacher's algorithm finding `(start_idx, len)` of the earliest longest palindromic substring.
pub fn manacher_longest_palindrome(data: &[u8]) -> AxiomResult<(usize, usize)> {
    if data.is_empty() {
        return Err(inv_arg(
            "manacher_longest_palindrome: input slice must be non-empty",
        ));
    }
    let n = data.len();
    // Odd-length palindromes: d1[i] = half-length + 1 centered at i
    let mut d1 = vec![0usize; n];
    let (mut l, mut r) = (0usize, 0usize);
    for i in 0..n {
        let mut k = if i > r { 1 } else { d1[l + r - i].min(r - i + 1) };
        while i >= k && i + k < n && data[i - k] == data[i + k] {
            k += 1;
        }
        d1[i] = k;
        if i + k - 1 > r {
            l = i + 1 - k;
            r = i + k - 1;
        }
    }

    // Even-length palindromes: d2[i] = half-length centered between i-1 and i
    let mut d2 = vec![0usize; n];
    let mut has_box = false;
    (l, r) = (0, 0);
    for i in 0..n {
        let mut k = if !has_box || i > r {
            0
        } else {
            d2[l + r - i + 1].min(r - i + 1)
        };
        while i > k && i + k < n && data[i - k - 1] == data[i + k] {
            k += 1;
        }
        d2[i] = k;
        if k > 0 && (!has_box || i + k - 1 > r) {
            l = i - k;
            r = i + k - 1;
            has_box = true;
        }
    }

    let mut best_start = 0usize;
    let mut best_len = 1usize;
    for i in 0..n {
        let odd_len = 2 * d1[i] - 1;
        let odd_start = i + 1 - d1[i];
        if odd_len > best_len || (odd_len == best_len && odd_start < best_start) {
            best_len = odd_len;
            best_start = odd_start;
        }
        let even_len = 2 * d2[i];
        if even_len > 0 {
            let even_start = i - d2[i];
            if even_len > best_len || (even_len == best_len && even_start < best_start) {
                best_len = even_len;
                best_start = even_start;
            }
        }
    }
    Ok((best_start, best_len))
}

/// Sliding-window LZ77 lossless compressor emitting `(distance_back, match_len, next_literal)` triples.
pub fn lz77_compress(data: &[u8], window: usize) -> AxiomResult<Vec<(u16, u16, Option<u8>)>> {
    if window == 0 || window > usize::from(u16::MAX) {
        return Err(inv_arg(
            "lz77_compress: window must be in 1..=65535",
        ));
    }
    let mut tokens = Vec::new();
    let mut pos = 0usize;
    let n = data.len();
    let max_match = 255usize;
    while pos < n {
        let win_start = pos.saturating_sub(window);
        let mut best_dist = 0usize;
        let mut best_len = 0usize;
        // Leave room for trailing literal or match up to n
        let limit = (n - pos).min(max_match);
        for cand in win_start..pos {
            let mut mlen = 0usize;
            while mlen < limit && data[cand + mlen] == data[pos + mlen] {
                mlen += 1;
            }
            if mlen >= 3 && mlen >= best_len {
                best_len = mlen;
                best_dist = pos - cand;
            }
        }
        if pos + best_len < n {
            tokens.push((best_dist as u16, best_len as u16, Some(data[pos + best_len])));
            pos += best_len + 1;
        } else {
            tokens.push((best_dist as u16, best_len as u16, None));
            pos += best_len;
        }
    }
    Ok(tokens)
}

/// Hardened LZ77 decompressor enforcing backref bounds and `16 MiB` anti-zip-bomb output cap.
pub fn lz77_decompress(tokens: &[(u16, u16, Option<u8>)]) -> AxiomResult<Vec<u8>> {
    let mut out = Vec::new();
    for &(dist_u16, len_u16, next_lit) in tokens {
        let dist = usize::from(dist_u16);
        let len = usize::from(len_u16);
        if (len > 0 && (dist == 0 || dist > out.len())) || (len == 0 && dist != 0) {
            return Err(inv_arg(
                "lz77_decompress: invalid back-reference distance/length pair",
            ));
        }
        let added = len + usize::from(next_lit.is_some());
        if out.len().saturating_add(added) > MAX_LZ77_DECOMPRESSED_BYTES {
            return Err(inv_arg(
                "lz77_decompress: decompressed payload exceeds 16 MiB safety limit",
            ));
        }
        for _ in 0..len {
            let b = out[out.len() - dist];
            out.push(b);
        }
        if let Some(ch) = next_lit {
            out.push(ch);
        }
    }
    Ok(out)
}

// ============================================================================
// 5. GF(2^8) Systematic Cauchy Reed-Solomon Erasure Coding
// ============================================================================

#[inline]
fn gf256_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1D; // primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D)
        }
        b >>= 1;
    }
    p
}

#[inline]
fn gf256_inv(a: u8) -> AxiomResult<u8> {
    if a == 0 {
        return Err(non_finite(
            "gf256_inv: division by zero in GF(2^8)",
        ));
    }
    // a^{254} in GF(2^8)
    let mut acc = 1u8;
    let mut base = a;
    let mut exp = 254u8;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = gf256_mul(acc, base);
        }
        base = gf256_mul(base, base);
        exp >>= 1;
    }
    Ok(acc)
}

fn build_systematic_cauchy_matrix(k: usize, m: usize) -> AxiomResult<Vec<u8>> {
    // Total rows = k + m <= 256 so x_i = k + i and y_j = j are pairwise distinct in GF(2^8)
    let total = k
        .checked_add(m)
        .ok_or(inv_arg("RS shard count overflow"))?;
    if k == 0 || m == 0 || total > 256 {
        return Err(inv_arg(
            "Reed-Solomon requires data_shards >= 1, parity_shards >= 1, data + parity <= 256",
        ));
    }
    let mut mat = vec![0u8; total * k];
    for i in 0..k {
        mat[i * k + i] = 1;
    }
    for r in 0..m {
        let x_r = (k + r) as u8;
        for c in 0..k {
            let y_c = c as u8;
            mat[(k + r) * k + c] = gf256_inv(x_r ^ y_c)?;
        }
    }
    Ok(mat)
}

fn gf256_invert_matrix(n: usize, mat: &[u8]) -> AxiomResult<Vec<u8>> {
    let mut a = mat.to_vec();
    let mut inv = vec![0u8; n * n];
    for i in 0..n {
        inv[i * n + i] = 1;
    }
    for col in 0..n {
        let pivot_row = (col..n)
            .find(|&r| a[r * n + col] != 0)
            .ok_or(non_finite(
                "gf256_invert_matrix: singular submatrix in GF(2^8)",
            ))?;
        if pivot_row != col {
            for j in 0..n {
                a.swap(col * n + j, pivot_row * n + j);
                inv.swap(col * n + j, pivot_row * n + j);
            }
        }
        let inv_piv = gf256_inv(a[col * n + col])?;
        for j in 0..n {
            a[col * n + j] = gf256_mul(a[col * n + j], inv_piv);
            inv[col * n + j] = gf256_mul(inv[col * n + j], inv_piv);
        }
        for r in 0..n {
            if r != col && a[r * n + col] != 0 {
                let factor = a[r * n + col];
                for j in 0..n {
                    a[r * n + j] ^= gf256_mul(factor, a[col * n + j]);
                    inv[r * n + j] ^= gf256_mul(factor, inv[col * n + j]);
                }
            }
        }
    }
    Ok(inv)
}

/// Systematic MDS Cauchy Reed-Solomon encoder over $GF(2^8)$ (`0x11D`).
/// Returns `data_shards.len() + parity_shards` equal-length shards.
pub fn gf256_reed_solomon_systematic_encode(
    data_shards: &[Vec<u8>],
    parity_shards: usize,
) -> AxiomResult<Vec<Vec<u8>>> {
    let k = data_shards.len();
    let mat = build_systematic_cauchy_matrix(k, parity_shards)?;
    let shard_len = data_shards[0].len();
    if shard_len == 0 || data_shards.iter().any(|s| s.len() != shard_len) {
        return Err(inv_arg(
            "gf256_reed_solomon_systematic_encode: all data shards must have equal non-zero length",
        ));
    }
    let mut out = Vec::with_capacity(k + parity_shards);
    out.extend_from_slice(data_shards);
    for r in 0..parity_shards {
        let mut parity = vec![0u8; shard_len];
        for c in 0..k {
            let coef = mat[(k + r) * k + c];
            let src = &data_shards[c];
            for (dst_b, &src_b) in parity.iter_mut().zip(src.iter()) {
                *dst_b ^= gf256_mul(coef, src_b);
            }
        }
        out.push(parity);
    }
    Ok(out)
}

/// Reconstructs all `data_count` original data shards from any `>= data_count` surviving shards
/// of a systematic Cauchy Reed-Solomon codeword over $GF(2^8)$.
pub fn gf256_reed_solomon_reconstruct(
    shards: &[Option<Vec<u8>>],
    data_count: usize,
) -> AxiomResult<Vec<Vec<u8>>> {
    if data_count == 0 || shards.len() <= data_count {
        return Err(inv_arg(
            "gf256_reed_solomon_reconstruct: requires 1 <= data_count < shards.len()",
        ));
    }
    let parity_count = shards.len() - data_count;
    let mat = build_systematic_cauchy_matrix(data_count, parity_count)?;

    let mut present_indices = Vec::with_capacity(data_count);
    let mut shard_len = None;
    for (idx, opt) in shards.iter().enumerate() {
        if let Some(buf) = opt {
            if buf.is_empty() {
                return Err(inv_arg(
                    "gf256_reed_solomon_reconstruct: shard payload must be non-empty",
                ));
            }
            if let Some(expected) = shard_len {
                if buf.len() != expected {
                    return Err(inv_arg(
                        "gf256_reed_solomon_reconstruct: mismatched surviving shard lengths",
                    ));
                }
            } else {
                shard_len = Some(buf.len());
            }
            if present_indices.len() < data_count {
                present_indices.push(idx);
            }
        }
    }
    if present_indices.len() < data_count {
        return Err(inv_arg(
            "gf256_reed_solomon_reconstruct: fewer than data_count surviving shards available",
        ));
    }
    let slen = shard_len.unwrap_or(0);
    let mut sub_mat = vec![0u8; data_count * data_count];
    for (r, &row_idx) in present_indices.iter().enumerate() {
        sub_mat[r * data_count..(r + 1) * data_count]
            .copy_from_slice(&mat[row_idx * data_count..(row_idx + 1) * data_count]);
    }
    let inv_sub = gf256_invert_matrix(data_count, &sub_mat)?;
    let mut recovered = Vec::with_capacity(data_count);
    for d in 0..data_count {
        if let Some(Some(existing)) = shards.get(d) {
            recovered.push(existing.clone());
            continue;
        }
        let mut buf = vec![0u8; slen];
        for (c, &src_idx) in present_indices.iter().enumerate() {
            let coef = inv_sub[d * data_count + c];
            let src = shards[src_idx].as_ref().ok_or(inv_arg(
                "missing shard during RS decode",
            ))?;
            for (dst_b, &src_b) in buf.iter_mut().zip(src.iter()) {
                *dst_b ^= gf256_mul(coef, src_b);
            }
        }
        recovered.push(buf);
    }
    Ok(recovered)
}

// ============================================================================
// 6. 2D Spatial Quadtree & Exact-Cover Backtracking (Knuth Algorithm X)
// ============================================================================

#[derive(Debug, Clone)]
enum QuadNode {
    Leaf {
        bounds: (f64, f64, f64, f64),
        indices: Vec<usize>,
    },
    Internal {
        bounds: (f64, f64, f64, f64),
        children: Box<[QuadNode; 4]>,
    },
}

/// Depth-bounded 2D Spatial Quadtree supporting fast axis-aligned bounding-box (`AABB`) queries.
#[derive(Debug, Clone)]
pub struct Quadtree2D {
    points: Vec<(f64, f64)>,
    root: QuadNode,
}

impl Quadtree2D {
    /// Builds a 2D Quadtree over `bounds = (xmin, ymin, xmax, ymax)` with `bucket_cap >= 1`.
    /// Caps subdivision depth at 32 so coincident duplicate points never trigger infinite recursion.
    pub fn build(
        bounds: (f64, f64, f64, f64),
        points: &[(f64, f64)],
        bucket_cap: usize,
    ) -> AxiomResult<Self> {
        let (xmin, ymin, xmax, ymax) = bounds;
        if !xmin.is_finite()
            || !ymin.is_finite()
            || !xmax.is_finite()
            || !ymax.is_finite()
            || xmin >= xmax
            || ymin >= ymax
            || bucket_cap == 0
        {
            return Err(inv_arg(
                "Quadtree2D::build: invalid non-finite/degenerate bounds or zero bucket_cap",
            ));
        }
        for &(x, y) in points {
            if !x.is_finite() || !y.is_finite() || x < xmin || x > xmax || y < ymin || y > ymax {
                return Err(inv_arg(
                    "Quadtree2D::build: point is non-finite or outside root bounds",
                ));
            }
        }
        let all_idx: Vec<usize> = (0..points.len()).collect();
        let root = Self::build_node(bounds, points, all_idx, bucket_cap, 0);
        Ok(Self {
            points: points.to_vec(),
            root,
        })
    }

    fn build_node(
        bounds: (f64, f64, f64, f64),
        points: &[(f64, f64)],
        indices: Vec<usize>,
        bucket_cap: usize,
        depth: usize,
    ) -> QuadNode {
        let (xmin, ymin, xmax, ymax) = bounds;
        let mx = 0.5 * xmin + 0.5 * xmax;
        let my = 0.5 * ymin + 0.5 * ymax;
        if indices.len() <= bucket_cap
            || depth >= MAX_QUADTREE_DEPTH
            || mx <= xmin
            || mx >= xmax
            || my <= ymin
            || my >= ymax
        {
            return QuadNode::Leaf { bounds, indices };
        }
        let mut q = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for idx in indices {
            let (px, py) = points[idx];
            let east = usize::from(px >= mx);
            let north = usize::from(py >= my);
            q[north * 2 + east].push(idx);
        }
        let c0 = Self::build_node((xmin, ymin, mx, my), points, std::mem::take(&mut q[0]), bucket_cap, depth + 1);
        let c1 = Self::build_node((mx, ymin, xmax, my), points, std::mem::take(&mut q[1]), bucket_cap, depth + 1);
        let c2 = Self::build_node((xmin, my, mx, ymax), points, std::mem::take(&mut q[2]), bucket_cap, depth + 1);
        let c3 = Self::build_node((mx, my, xmax, ymax), points, std::mem::take(&mut q[3]), bucket_cap, depth + 1);
        QuadNode::Internal {
            bounds,
            children: Box::new([c0, c1, c2, c3]),
        }
    }

    /// Returns sorted point indices inside `rect = (qx0, qy0, qx1, qy1)` (inclusive).
    pub fn query_aabb(&self, rect: (f64, f64, f64, f64)) -> AxiomResult<Vec<usize>> {
        let (qx0, qy0, qx1, qy1) = rect;
        if !qx0.is_finite()
            || !qy0.is_finite()
            || !qx1.is_finite()
            || !qy1.is_finite()
            || qx0 > qx1
            || qy0 > qy1
        {
            return Err(inv_arg(
                "Quadtree2D::query_aabb: invalid query rectangle",
            ));
        }
        let mut hits = Vec::new();
        let mut stack = vec![&self.root];
        while let Some(node) = stack.pop() {
            match node {
                QuadNode::Leaf { bounds, indices } => {
                    if !rects_intersect(*bounds, rect) {
                        continue;
                    }
                    for &idx in indices {
                        let (px, py) = self.points[idx];
                        if px >= qx0 && px <= qx1 && py >= qy0 && py <= qy1 {
                            hits.push(idx);
                        }
                    }
                }
                QuadNode::Internal { bounds, children } => {
                    if rects_intersect(*bounds, rect) {
                        for child in children.iter() {
                            stack.push(child);
                        }
                    }
                }
            }
        }
        hits.sort_unstable();
        Ok(hits)
    }
}

#[inline]
fn rects_intersect(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> bool {
    !(a.2 < b.0 || b.2 < a.0 || a.3 < b.1 || b.3 < a.1)
}

/// Knuth Algorithm X Exact-Cover solver with MRV (minimum-remaining-values) column selection.
/// Finds a subset of row indices whose column subsets partition `0..num_cols` disjointly.
pub fn exact_cover_backtrack(
    num_cols: usize,
    rows_subsets: &[Vec<usize>],
) -> AxiomResult<Option<Vec<usize>>> {
    if num_cols == 0 || num_cols > 512 {
        return Err(inv_arg(
            "exact_cover_backtrack: num_cols must be in 1..=512",
        ));
    }
    let mut clean_rows: Vec<Vec<usize>> = Vec::with_capacity(rows_subsets.len());
    for row in rows_subsets {
        if row.is_empty() {
            return Err(inv_arg(
                "exact_cover_backtrack: row subset must be non-empty",
            ));
        }
        let mut r = row.clone();
        r.sort_unstable();
        if r.iter().any(|&c| c >= num_cols) || r.windows(2).any(|w| w[0] == w[1]) {
            return Err(inv_arg(
                "exact_cover_backtrack: column index out of bounds or duplicated within row",
            ));
        }
        clean_rows.push(r);
    }

    fn search(
        num_cols: usize,
        rows: &[Vec<usize>],
        active_cols: &mut [bool],
        active_rows: &mut [bool],
        chosen: &mut Vec<usize>,
    ) -> bool {
        if active_cols.iter().all(|&c| !c) {
            return true;
        }
        // Pick active column covered by the fewest active rows (MRV heuristic)
        let mut best_col = None;
        let mut best_count = usize::MAX;
        for (c, &is_active) in active_cols.iter().enumerate().take(num_cols) {
            if !is_active {
                continue;
            }
            let cnt = rows
                .iter()
                .enumerate()
                .filter(|&(ri, r)| active_rows[ri] && r.binary_search(&c).is_ok())
                .count();
            if cnt == 0 {
                return false;
            }
            if cnt < best_count {
                best_count = cnt;
                best_col = Some(c);
                if cnt == 1 {
                    break;
                }
            }
        }
        let target_col = best_col.unwrap();
        let candidate_rows: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter_map(|(ri, r)| {
                (active_rows[ri] && r.binary_search(&target_col).is_ok()).then_some(ri)
            })
            .collect();

        for ri in candidate_rows {
            chosen.push(ri);
            let mut deactivated_cols = Vec::new();
            let mut deactivated_rows = Vec::new();
            for &col in &rows[ri] {
                if active_cols[col] {
                    active_cols[col] = false;
                    deactivated_cols.push(col);
                }
                for (rj, other) in rows.iter().enumerate() {
                    if active_rows[rj] && other.binary_search(&col).is_ok() {
                        active_rows[rj] = false;
                        deactivated_rows.push(rj);
                    }
                }
            }
            if search(num_cols, rows, active_cols, active_rows, chosen) {
                return true;
            }
            for rj in deactivated_rows {
                active_rows[rj] = true;
            }
            for col in deactivated_cols {
                active_cols[col] = true;
            }
            chosen.pop();
        }
        false
    }

    let mut active_cols = vec![true; num_cols];
    let mut active_rows = vec![true; clean_rows.len()];
    let mut chosen = Vec::new();
    if search(
        num_cols,
        &clean_rows,
        &mut active_cols,
        &mut active_rows,
        &mut chosen,
    ) {
        chosen.sort_unstable();
        Ok(Some(chosen))
    } else {
        Ok(None)
    }
}

// ============================================================================
// 7. RFC 8439 ChaCha20 Stream Cipher & SipHash-2-4 Keyed PRF/MAC
// ============================================================================

#[inline]
fn chacha_quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut init = [0u32; 16];
    init[0] = 0x6170_7865;
    init[1] = 0x3320_646e;
    init[2] = 0x7962_2d32;
    init[3] = 0x6b20_6574;
    for i in 0..8 {
        init[4 + i] = u32::from_le_bytes([
            key[4 * i],
            key[4 * i + 1],
            key[4 * i + 2],
            key[4 * i + 3],
        ]);
    }
    init[12] = counter;
    for i in 0..3 {
        init[13 + i] = u32::from_le_bytes([
            nonce[4 * i],
            nonce[4 * i + 1],
            nonce[4 * i + 2],
            nonce[4 * i + 3],
        ]);
    }
    let mut work = init;
    for _ in 0..10 {
        // Column rounds
        chacha_quarter_round(&mut work, 0, 4, 8, 12);
        chacha_quarter_round(&mut work, 1, 5, 9, 13);
        chacha_quarter_round(&mut work, 2, 6, 10, 14);
        chacha_quarter_round(&mut work, 3, 7, 11, 15);
        // Diagonal rounds
        chacha_quarter_round(&mut work, 0, 5, 10, 15);
        chacha_quarter_round(&mut work, 1, 6, 11, 12);
        chacha_quarter_round(&mut work, 2, 7, 8, 13);
        chacha_quarter_round(&mut work, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = work[i].wrapping_add(init[i]).to_le_bytes();
        out[4 * i..4 * i + 4].copy_from_slice(&word);
    }
    out
}

/// RFC 8439 IETF ChaCha20 (96-bit nonce, 32-bit block counter) XOR keystream cipher.
/// Rejects counter wraparound across multi-block payloads to prevent keystream reuse.
pub fn chacha20_xor_stream(
    key: &[u8; 32],
    nonce: &[u8; 12],
    counter: u32,
    input: &[u8],
) -> AxiomResult<Vec<u8>> {
    let blocks = input.len().div_ceil(64);
    if blocks > 1 {
        let delta = u32::try_from(blocks - 1).map_err(|_| {
            inv_arg("chacha20_xor_stream: input exceeds 2^32 blocks")
        })?;
        if counter.checked_add(delta).is_none() {
            return Err(inv_arg(
                "chacha20_xor_stream: 32-bit block counter overflow (keystream wraparound blocked)",
            ));
        }
    }
    let mut out = vec![0u8; input.len()];
    for (blk_idx, (in_chunk, out_chunk)) in input.chunks(64).zip(out.chunks_mut(64)).enumerate() {
        let stream = chacha20_block(key, counter + (blk_idx as u32), nonce);
        for (o, (&ib, &sb)) in out_chunk.iter_mut().zip(in_chunk.iter().zip(stream.iter())) {
            *o = ib ^ sb;
        }
    }
    Ok(out)
}

#[inline]
fn sip_round(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1);
    *v1 = v1.rotate_left(13);
    *v1 ^= *v0;
    *v0 = v0.rotate_left(32);
    *v2 = v2.wrapping_add(*v3);
    *v3 = v3.rotate_left(16);
    *v3 ^= *v2;
    *v0 = v0.wrapping_add(*v3);
    *v3 = v3.rotate_left(21);
    *v3 ^= *v0;
    *v2 = v2.wrapping_add(*v1);
    *v1 = v1.rotate_left(17);
    *v1 ^= *v2;
    *v2 = v2.rotate_left(32);
}

/// Official Jean-Philippe Aumasson & Daniel J. Bernstein SipHash-2-4 64-bit keyed PRF/MAC.
pub fn siphash24_mac(key: &[u64; 2], data: &[u8]) -> u64 {
    let mut v0 = 0x736f_6d65_7073_6575_u64 ^ key[0];
    let mut v1 = 0x646f_7261_6e64_6f6d_u64 ^ key[1];
    let mut v2 = 0x6c79_6765_6e65_7261_u64 ^ key[0];
    let mut v3 = 0x7465_6462_7974_6573_u64 ^ key[1];

    let (full_chunks, rem) = data.as_chunks::<8>();
    for &chunk in full_chunks {
        let m = u64::from_le_bytes(chunk);
        v3 ^= m;
        sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
        sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
        v0 ^= m;
    }

    let mut b = ((data.len() & 0xff) as u64) << 56;
    for (i, &byte) in rem.iter().enumerate() {
        b |= (byte as u64) << (8 * i);
    }
    v3 ^= b;
    sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
    sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 ^= b;

    v2 ^= 0xff;
    for _ in 0..4 {
        sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
    }
    v0 ^ v1 ^ v2 ^ v3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ntt_poly_convolution_and_garner_crt_are_exact() {
        let a = [3_u64, 1, 4, 1, 5];
        let b = [9_u64, 2, 6, 5];
        let conv = ntt_poly_multiply_mod(&a, &b).unwrap();
        let mut expected = vec![0_u64; a.len() + b.len() - 1];
        for (i, &ai) in a.iter().enumerate() {
            for (j, &bj) in b.iter().enumerate() {
                expected[i + j] = (expected[i + j] + ai * bj) % NTT_PRIME_998244353;
            }
        }
        assert_eq!(conv, expected);

        let m1 = 998_244_353_u64;
        let m2 = 1_000_000_007_u64;
        let target: u128 = 123_456_789_012_345_678;
        let (x, prod) = crt_pair_coprime_u128(
            (target % (m1 as u128)) as u64,
            m1,
            (target % (m2 as u128)) as u64,
            m2,
        )
        .unwrap();
        assert_eq!(prod, (m1 as u128) * (m2 as u128));
        assert_eq!(x, target);
        assert!(crt_pair_coprime_u128(1, 12, 5, 18).is_err());
    }

    #[test]
    fn dpll_sat_and_twosat_solve_sat_and_reject_unsat() {
        // Satisfiable 3-CNF
        let clauses = vec![
            vec![1, 2, 3],
            vec![-1, 2],
            vec![-2, 3],
            vec![-3, -1, 4],
            vec![-4, 1],
        ];
        let sol = dpll_sat_solve(4, &clauses).unwrap().unwrap();
        for c in &clauses {
            assert!(c.iter().any(|&lit| {
                let v = sol[lit.unsigned_abs() as usize - 1];
                if lit > 0 { v } else { !v }
            }));
        }
        // Pigeonhole UNSAT (2 vars, all 4 polarity combinations forbidden)
        let unsat = vec![vec![1, 2], vec![1, -2], vec![-1, 2], vec![-1, -2]];
        assert!(dpll_sat_solve(2, &unsat).unwrap().is_none());

        // 2-SAT satisfiable vs contradictory cycle
        let ts_ok = twosat_solve(3, &[(1, 2), (-2, 3), (-1, -3)]).unwrap().unwrap();
        assert!((ts_ok[0] || ts_ok[1]) && (!ts_ok[1] || ts_ok[2]) && (!ts_ok[0] || !ts_ok[2]));
        let ts_bad = twosat_solve(1, &[(1, 1), (-1, -1)]).unwrap();
        assert!(ts_bad.is_none());
    }

    #[test]
    fn hopcroft_karp_stoer_wagner_and_gale_shapley_invariants() {
        let edges = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 0)];
        let (card, m) = hopcroft_karp_bipartite_matching(4, 4, &edges).unwrap();
        assert_eq!(card, 4);
        assert!(m.iter().all(Option::is_some));

        // Two K3 triangles connected by a single bridge of weight 1.5 -> global min cut = 1.5
        let sw_edges = [
            (0, 1, 10.0),
            (1, 2, 10.0),
            (0, 2, 10.0),
            (3, 4, 10.0),
            (4, 5, 10.0),
            (3, 5, 10.0),
            (2, 3, 1.5),
        ];
        let (cut, mask) = stoer_wagner_global_min_cut(6, &sw_edges).unwrap();
        assert!((cut - 1.5).abs() < 1e-12);
        assert_eq!(mask[0], mask[1]);
        assert_eq!(mask[1], mask[2]);
        assert_ne!(mask[2], mask[3]);

        // Gale-Shapley blocking-pair freedom check
        let prop = vec![vec![0, 1, 2], vec![1, 0, 2], vec![0, 1, 2]];
        let recv = vec![vec![1, 0, 2], vec![0, 1, 2], vec![0, 1, 2]];
        let match_p2r = gale_shapley_stable_matching(3, &prop, &recv).unwrap();
        let mut match_r2p = [0usize; 3];
        for (p, &r) in match_p2r.iter().enumerate() {
            match_r2p[r] = p;
        }
        for p in 0..3 {
            let r_assigned = match_p2r[p];
            for &r_pref in &prop[p] {
                if r_pref == r_assigned {
                    break;
                }
                let p_cur = match_r2p[r_pref];
                let rank_p = recv[r_pref].iter().position(|&x| x == p).unwrap();
                let rank_cur = recv[r_pref].iter().position(|&x| x == p_cur).unwrap();
                assert!(rank_cur < rank_p, "blocking pair ({p}, {r_pref}) detected");
            }
        }
    }

    #[test]
    fn aho_corasick_manacher_lz77_reed_solomon_quadtree_exact_cover_and_crypto() {
        // Overlapping Aho-Corasick patterns ("he", "she", "his", "hers") in "ushers"
        let pats: [&[u8]; 4] = [b"he", b"she", b"his", b"hers"];
        let hits = aho_corasick_multi_search(&pats, b"ushers").unwrap();
        assert!(hits.contains(&(1, 4))); // "she"
        assert!(hits.contains(&(0, 4))); // "he"
        assert!(hits.contains(&(3, 6))); // "hers"

        let (p_start, p_len) = manacher_longest_palindrome(b"bananas_abba").unwrap();
        assert_eq!(&b"bananas_abba"[p_start..p_start + p_len], b"anana");

        let msg = b"METML-V09-TYPHOON-ALERT-METML-V09-TYPHOON-ALERT-2027!";
        let toks = lz77_compress(msg, 64).unwrap();
        assert!(toks.len() < msg.len());
        assert_eq!(lz77_decompress(&toks).unwrap(), msg);

        // Systematic Reed-Solomon (4 data + 3 parity), erase 3 shards (shards 0, 2, 5)
        let data = vec![
            b"RADAR_CH0_DATA!!".to_vec(),
            b"SAT_IR_CH1_DATA!".to_vec(),
            b"SONDE_CH2_DATA!!".to_vec(),
            b"BUOY_CH3_DATA!!!".to_vec(),
        ];
        let encoded = gf256_reed_solomon_systematic_encode(&data, 3).unwrap();
        let mut received: Vec<Option<Vec<u8>>> = encoded.into_iter().map(Some).collect();
        received[0] = None;
        received[2] = None;
        received[5] = None;
        let recovered = gf256_reed_solomon_reconstruct(&received, 4).unwrap();
        assert_eq!(recovered, data);

        // Quadtree AABB including coincident duplicate points (adversarial depth guard)
        let pts = vec![
            (1.0, 1.0),
            (1.0, 1.0),
            (1.0, 1.0),
            (8.5, 9.0),
            (4.2, 3.8),
        ];
        let qt = Quadtree2D::build((0.0, 0.0, 10.0, 10.0), &pts, 1).unwrap();
        assert_eq!(qt.query_aabb((0.5, 0.5, 5.0, 5.0)).unwrap(), vec![0, 1, 2, 4]);

        // Knuth Exact Cover standard 7-column benchmark
        let rows = vec![
            vec![0, 3, 6],
            vec![0, 3],
            vec![3, 4, 6],
            vec![2, 4, 5],
            vec![1, 2, 5, 6],
            vec![1, 6],
        ];
        assert_eq!(exact_cover_backtrack(7, &rows).unwrap(), Some(vec![1, 3, 5]));

        // RFC 8439 Section 2.4.2 ChaCha20 & SipHash-2-4 official reference vector
        let key: [u8; 32] = core::array::from_fn(|i| i as u8);
        let nonce: [u8; 12] = [0, 0, 0, 0, 0, 0, 0, 0x4a, 0, 0, 0, 0];
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let ct = chacha20_xor_stream(&key, &nonce, 1, pt).unwrap();
        assert_eq!(&ct[..8], &[0x6e, 0x2e, 0x35, 0x9a, 0x25, 0x68, 0xf9, 0x80]);
        assert_eq!(chacha20_xor_stream(&key, &nonce, 1, &ct).unwrap(), pt);
        assert!(chacha20_xor_stream(&key, &nonce, u32::MAX, &[0u8; 65]).is_err());

        let sip_key = [
            u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7]),
            u64::from_le_bytes([8, 9, 10, 11, 12, 13, 14, 15]),
        ];
        let sip_msg: [u8; 15] = core::array::from_fn(|i| i as u8);
        assert_eq!(siphash24_mac(&sip_key, &sip_msg), 0xa129_ca61_49be_45e5);
    }
}
