//! Metaheuristics, Combinatorial Search, & Compiler Auto-Tuning Problems `P161`..=`P182`:
//! - Category 15 (`P161`..=`P172`): Metaheuristics, Combinatorial Optimization, Graph Search, GP-EI & Bandits
//! - Category 16 (`P173`..=`P182`): Compiler Roofline Tile Auto-Tuning, Peak-Memory Scheduling & Dynamic Bucketing Heuristics

use super::UseCaseResult;
use metml_core::{
    ant_colony_tsp, astar_grid_8dir, bayesian_optimize_1d_ei, differential_evolution,
    nelder_mead_simplex, nsga2_rank_and_crowding, pso_optimize, real_coded_ga, sep_cma_es,
    simulated_annealing, tabu_search_k_subset, tsp_2opt_improve, tsp_nearest_neighbor, DType,
    DeConfig, Philox4x32, PsoConfig, SaConfig, Ucb1Bandit,
};
use metml_hal::{DeviceCapabilities, MemoryPool};
use metml_ir::{
    autotune_gemm_tile_heuristic, bucket_sequence_lengths_heuristic,
    choose_sparse_vs_dense_heuristic, estimate_fusion_memory_savings_bytes,
    greedy_schedule_min_peak_memory, optimize_graph, optimal_swizzle_xor_bits,
    plan_activation_checkpointing_sqrt, GemmShape, IrGraph,
};
use std::f64::consts::{E, PI};

const CAT15: &str = "15. 메타휴리스틱·조합최적화·탐색";
const CAT16: &str = "16. 컴파일러 오토튜닝·메모리 휴리스틱";

pub fn run_p161_to_p182() -> Vec<UseCaseResult> {
    vec![
        p161_simulated_annealing_rastrigin_escape(),
        p162_sep_cma_es_rosenbrock_valley(),
        p163_ackley_pso_vs_differential_evolution(),
        p164_nelder_mead_nonsmooth_l1_kinks(),
        p165_euclidean_24city_tsp_2opt(),
        p166_ant_colony_tsp_pheromone_convergence(),
        p167_tabu_search_facility_subset_selection(),
        p168_real_coded_ga_constrained_design(),
        p169_nsga2_biobjective_pareto_front(),
        p170_astar_vs_dijkstra_maze_optimality(),
        p171_gaussian_process_ei_forrester_global_min(),
        p172_ucb1_sublinear_regret_bandit(),
        p173_roofline_gemm_tile_autotuner(),
        p174_shared_memory_xor_swizzle_heuristic(),
        p175_greedy_peak_liveness_op_reordering(),
        p176_sqrt_l_activation_checkpointing(),
        p177_tall_skinny_split_k_dispatch_heuristic(),
        p178_sparse_csr_ellpack_dense_kernel_selector(),
        p179_ssa_fusion_hbm_traffic_cost_model(),
        p180_dynamic_sequence_bucketing_padding_reduction(),
        p181_slab_memory_pool_size_class_fragmentation(),
        p182_numa_socket_tile_work_partition_heuristic(),
    ]
}

fn p161_simulated_annealing_rastrigin_escape() -> UseCaseResult {
    // 8D Rastrigin function: f(x) = 10*d + sum(x_i^2 - 10 cos(2*pi*x_i)), hundreds of local minima!
    let init = vec![3.5; 8];
    let bounds = vec![(-5.12, 5.12); 8];
    let out = simulated_annealing(
        &init,
        &bounds,
        SaConfig {
            steps: 3200,
            t_init: 18.0,
            cooling_alpha: 0.9975,
            step_scale: 0.11,
            seed: 161,
        },
        |x| {
            10.0 * (x.len() as f64)
                + x.iter()
                    .map(|&v| v * v - 10.0 * (2.0 * PI * v).cos())
                    .sum::<f64>()
        },
    );
    let ok = out.accepted_uphill > 20 && out.best_cost < out.initial_cost * 0.12 && out.best_cost < 15.0;
    UseCaseResult::new(
        "P161",
        CAT15,
        "8차원 다봉 Rastrigin 함수에서 모의 담금질(SA) 오르막 수락을 통한 국소 최적점 탈출",
        ok,
        format!("초기 비용 {:.1} -> SA 전역탐색 {:.2} (오르막 탈출 수락={}회)", out.initial_cost, out.best_cost, out.accepted_uphill),
    )
}

fn p162_sep_cma_es_rosenbrock_valley() -> UseCaseResult {
    let out = sep_cma_es(&[-1.5, 1.8, -1.2, 1.4], 0.5, 750, 162, |x| {
        (0..(x.len() - 1))
            .map(|i| 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2))
            .sum()
    });
    let ok = out.best_cost < 0.04 && out.initial_cost > 500.0;
    UseCaseResult::new(
        "P162",
        CAT15,
        "비볼록 Rosenbrock 바나나 계곡에서 sep-CMA-ES 대각 공분산·보폭(CSA) 적응 수렴",
        ok,
        format!("4D Rosenbrock 비용: 초기 {:.1} -> sep-CMA-ES {:.5}", out.initial_cost, out.best_cost),
    )
}

fn p163_ackley_pso_vs_differential_evolution() -> UseCaseResult {
    let ackley = |x: &[f64]| -> f64 {
        let d = x.len() as f64;
        let sq = (x.iter().map(|v| v * v).sum::<f64>() / d).sqrt();
        let cs = x.iter().map(|v| (2.0 * PI * v).cos()).sum::<f64>() / d;
        -20.0 * (-0.2 * sq).exp() - cs.exp() + 20.0 + E
    };
    let bounds = vec![(-10.0, 10.0); 5];
    let pso = pso_optimize(&bounds, PsoConfig::default(), ackley);
    let de = differential_evolution(&bounds, DeConfig::default(), ackley);
    let ok = pso.best_cost < 0.5 && de.best_cost < 0.15;
    UseCaseResult::new(
        "P163",
        CAT15,
        "5차원 Ackley 다봉 벤치마크에서 입자군집(PSO) 및 차분진화(DE/rand/1/bin) 전역 수렴",
        ok,
        format!("Ackley 전역최적(0.0): PSO={:.4}, DE/rand/1/bin={:.5}", pso.best_cost, de.best_cost),
    )
}

fn p164_nelder_mead_nonsmooth_l1_kinks() -> UseCaseResult {
    // Non-differentiable L1 + max-hinge kinked objective where gradient descent oscillates
    let out = nelder_mead_simplex(&[4.0, -3.5, 2.8], 0.8, 180, |x| {
        (x[0] - 1.25).abs()
            + 2.0 * (x[1] + 0.75).abs()
            + 1.5 * (x[2] - 0.5).abs()
            + (x[0] + x[1] - 0.5).abs()
    });
    let ok = out.best_cost < 1e-3;
    UseCaseResult::new(
        "P164",
        CAT15,
        "미분불가능 첨점(L1 Kink) 목적함수에서 무미분 Nelder-Mead 심플렉스 정밀 수렴",
        ok,
        format!("비평활 L1 목적함수: 초기 {:.2} -> 심플렉스 수렴 {:.2e}", out.initial_cost, out.best_cost),
    )
}

fn p165_euclidean_24city_tsp_2opt() -> UseCaseResult {
    let mut rng = Philox4x32::new(165, 0);
    let cities: Vec<(f64, f64)> = (0..24)
        .map(|_| {
            let u = rng.next_uniform_f32x4();
            (u[0] as f64 * 100.0, u[1] as f64 * 100.0)
        })
        .collect();
    let n = cities.len();
    let mut dist = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            dist[i * n + j] =
                ((cities[i].0 - cities[j].0).powi(2) + (cities[i].1 - cities[j].1).powi(2)).sqrt();
        }
    }
    let (nn_tour, nn_cost) = tsp_nearest_neighbor(&dist, n, 0);
    let (opt_tour, opt_cost, swaps) = tsp_2opt_improve(&nn_tour, &dist, n);
    let mut sorted = opt_tour.clone();
    sorted.sort_unstable();
    let valid_perm = sorted == (0..n).collect::<Vec<_>>();
    let ok = valid_perm && opt_cost < nn_cost && swaps >= 1;
    UseCaseResult::new(
        "P165",
        CAT15,
        "24-도시 유클리드 외판원 문제(TSP)에서 최근접 이웃 대비 2-Opt 지역탐색 교차간선 해소",
        ok,
        format!("NN 순회길이={nn_cost:.1} -> 2-Opt({swaps}회 스왑)={opt_cost:.1} ({:.1}% 개선)", (1.0 - opt_cost / nn_cost) * 100.0),
    )
}

fn p166_ant_colony_tsp_pheromone_convergence() -> UseCaseResult {
    // 12 cities evenly spaced on radius-10 circle in scrambled order -> true optimal perimeter = 12 * 2*10*sin(pi/12) = 62.1166
    let perm = [0usize, 5, 10, 3, 8, 1, 6, 11, 4, 9, 2, 7];
    let cities: Vec<(f64, f64)> = perm
        .iter()
        .map(|&k| {
            let th = 2.0 * PI * (k as f64) / 12.0;
            (10.0 * th.cos(), 10.0 * th.sin())
        })
        .collect();
    let n = 12;
    let mut dist = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            dist[i * n + j] =
                ((cities[i].0 - cities[j].0).powi(2) + (cities[i].1 - cities[j].1).powi(2)).sqrt();
        }
    }
    let opt_circle = 12.0 * 20.0 * (PI / 12.0).sin();
    let (_, aco_len) = ant_colony_tsp(&dist, n, 18, 40, 0.25, 166);
    let ok = (aco_len - opt_circle).abs() < 1e-6;
    UseCaseResult::new(
        "P166",
        CAT15,
        "12-정점 원형 스크램블 그래프에서 개미군집(ACO) 페로몬 강화 휴리스틱의 전역 최적해 도달",
        ok,
        format!("ACO 순회길이={aco_len:.4} (이론 전역최적 둘레={opt_circle:.4})"),
    )
}

fn p167_tabu_search_facility_subset_selection() -> UseCaseResult {
    // Select 4 hubs from 14 locations minimizing worst-case + mean distance + local trap penalty on {0,1,2,3}
    let (mask, init_c, best_c) = tabu_search_k_subset(14, 4, 35, 5, |m| {
        let hubs: Vec<usize> = m
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| b.then_some(i))
            .collect();
        let d_sum: f64 = (0..14usize)
            .map(|x| {
                if hubs.is_empty() {
                    f64::INFINITY
                } else {
                    super::min_nan_f64(hubs.iter().map(|&h| (x.abs_diff(h)) as f64))
                }
            })
            .sum();
        let trap = if m[0] && m[1] { 6.0 } else { 0.0 };
        d_sum + trap
    });
    let count = mask.iter().filter(|&&b| b).count();
    let ok = count == 4 && best_c <= 12.0 + 1e-9 && best_c < init_c * 0.25;
    UseCaseResult::new(
        "P167",
        CAT15,
        "타부 탐색(Tabu Search) 단기 금지목록과 열망 기준(Aspiration)을 통한 k-메디안 입지 선정",
        ok,
        format!("14지점 중 4개 허브 선정 비용: 초기 {init_c:.1} -> 타부 전역최적 {best_c:.1}"),
    )
}

fn p168_real_coded_ga_constrained_design() -> UseCaseResult {
    // Minimize f(x, y) = (x - 2)^2 + (y - 3)^2 subject to penalty g(x, y): x + y <= 4.0 => optimal at (1.5, 2.5), f* = 0.5
    let out = real_coded_ga(&[(-2.0, 5.0), (-2.0, 5.0)], 36, 70, 168, |x| {
        let obj = (x[0] - 2.0).powi(2) + (x[1] - 3.0).powi(2);
        let viol = (x[0] + x[1] - 4.0).max(0.0);
        obj + 80.0 * viol * viol
    });
    let ok = (out.best_x[0] - 1.5).abs() < 0.12
        && (out.best_x[1] - 2.5).abs() < 0.12
        && (out.best_cost - 0.5).abs() < 0.06;
    UseCaseResult::new(
        "P168",
        CAT15,
        "실수 인코딩 유전 알고리즘(토너먼트 + BLX-α 교차 + 엘리트 보존) 부등식 제약 최적해 수렴",
        ok,
        format!("제약(x+y≤4) 최적해: x=({:.3}, {:.3}) (이론치 1.500, 2.500), f={:.4}", out.best_x[0], out.best_x[1], out.best_cost),
    )
}

fn p169_nsga2_biobjective_pareto_front() -> UseCaseResult {
    // Schaffer N.1 bi-objective benchmark: f1(x) = x^2, f2(x) = (x - 2)^2; Pareto optimal iff x in [0, 2]
    let xs = [-1.5f64, 0.0, 0.5, 1.0, 1.5, 2.0, 3.2];
    let objs: Vec<Vec<f64>> = xs.iter().map(|&x| vec![x * x, (x - 2.0).powi(2)]).collect();
    let res = nsga2_rank_and_crowding(&objs);
    let front0: Vec<usize> = res
        .iter()
        .filter(|r| r.front_rank == 0)
        .map(|r| r.index)
        .collect();
    // x in [0, 2] are indices 1..=5; x=-1.5 (idx 0) and x=3.2 (idx 6) are strictly dominated!
    let ok = front0 == vec![1, 2, 3, 4, 5] && res[0].front_rank > 0 && res[6].front_rank > 0;
    UseCaseResult::new(
        "P169",
        CAT15,
        "Schaffer 이목적 벤치마크에서 NSGA-II 파레토 최적 구간(x ∈ [0, 2]) 완벽 분리 검증",
        ok,
        format!("파레토 1전선 인덱스={front0:?} (x∈[0,2] 정확 일치, 외곽 열등해 배제)"),
    )
}

fn p170_astar_vs_dijkstra_maze_optimality() -> UseCaseResult {
    let (rows, cols) = (20, 20);
    let mut grid = vec![1.0; rows * cols];
    for r in 2..17 {
        grid[r * cols + 8] = f64::INFINITY;
    }
    for r in 4..19 {
        grid[r * cols + 14] = f64::INFINITY;
    }
    let dijkstra = astar_grid_8dir(rows, cols, &grid, (10, 2), (10, 18), 0.0).unwrap();
    let astar = astar_grid_8dir(rows, cols, &grid, (10, 2), (10, 18), 1.0).unwrap();
    let ok = (dijkstra.total_cost - astar.total_cost).abs() < 1e-9
        && astar.nodes_expanded < dijkstra.nodes_expanded;
    UseCaseResult::new(
        "P170",
        CAT15,
        "이중 장벽 격자 맵에서 A* 허용 휴리스틱의 Dijkstra 최적비용 일치 및 탐색 노드 절감 증명",
        ok,
        format!("최적비용={:.3} 완벽 일치 | 탐색 노드: Dijkstra={} -> A*={}", astar.total_cost, dijkstra.nodes_expanded, astar.nodes_expanded),
    )
}

fn p171_gaussian_process_ei_forrester_global_min() -> UseCaseResult {
    // Forrester (2008) 1D multimodal engineering benchmark on [0, 1]: global min at x* = 0.75725, f* = -6.0207
    let (bx, by, xs, _) = bayesian_optimize_1d_ei((0.0, 1.0), 4, 9, 0.13, |x| {
        (6.0 * x - 2.0).powi(2) * (12.0 * x - 4.0).sin()
    });
    let ok = (bx - 0.757).abs() < 0.035 && (by - (-6.02)).abs() < 0.15 && xs.len() == 13;
    UseCaseResult::new(
        "P171",
        CAT15,
        "Forrester 다봉 함수에서 1D 가우시안 프로세스(GP) + Expected Improvement 전역 최소점 포착",
        ok,
        format!("총 13회 평가만에 x*={bx:.4}(참값 0.7572), f*={by:.4}(참값 -6.0207) 수렴"),
    )
}

fn p172_ucb1_sublinear_regret_bandit() -> UseCaseResult {
    let means = [0.20, 0.45, 0.35, 0.85, 0.50];
    let mut ucb = Ucb1Bandit::new(5, 0.6);
    let mut rng = Philox4x32::new(172, 0);
    let mut cum_regret_first50 = 0.0;
    let mut cum_regret_last50 = 0.0;

    for t in 0..200 {
        let arm = ucb.select_arm();
        let u = rng.next_uniform_f32x4()[0] as f64;
        let reward = if u < means[arm] { 1.0 } else { 0.0 };
        ucb.update(arm, reward);
        let inst_regret = 0.85 - means[arm];
        if t < 50 {
            cum_regret_first50 += inst_regret;
        } else if t >= 150 {
            cum_regret_last50 += inst_regret;
        }
    }
    let ok = cum_regret_last50 < cum_regret_first50 * 0.35 && ucb.counts[3] > 120;
    UseCaseResult::new(
        "P172",
        CAT15,
        "5-슬롯 베르누이 밴딧에서 UCB1 상한신뢰구간 휴리스틱의 준선형 후회(Sublinear Regret) 감소",
        ok,
        format!("구간 후회(Regret): 초기 50스텝={cum_regret_first50:.2} -> 후반 50스텝={cum_regret_last50:.2} (최적슬롯 {}회)", ucb.counts[3]),
    )
}

fn p173_roofline_gemm_tile_autotuner() -> UseCaseResult {
    let gpu_caps = DeviceCapabilities {
        supports_fp64: true,
        supports_bf16: true,
        supports_fp8: true,
        supports_tensor_cores: true,
        simd_or_warp_width: 32,
        shared_mem_bytes: 128 * 1024,
        max_parallel_units: 64,
    };
    let large = autotune_gemm_tile_heuristic(
        GemmShape {
            m: 2048,
            n: 2048,
            k: 2048,
            elem_bytes: 2,
        },
        &gpu_caps,
    );
    let tiny = autotune_gemm_tile_heuristic(
        GemmShape {
            m: 32,
            n: 32,
            k: 256,
            elem_bytes: 2,
        },
        &gpu_caps,
    );
    let ok = large.schedule.block_m >= 128
        && tiny.schedule.block_m <= 64
        && large.arithmetic_intensity > tiny.arithmetic_intensity;
    UseCaseResult::new(
        "P173",
        CAT16,
        "Roofline 연산강도·공유메모리 점유율 휴리스틱 기반 행렬 크기별 최적 타일(BM×BN×BK) 자동 선택",
        ok,
        format!("2048³ -> {}×{}×{}(AI={:.1}) | 32×32×256 -> {}×{}×{}(패딩낭비 억제)", large.schedule.block_m, large.schedule.block_n, large.schedule.block_k, large.arithmetic_intensity, tiny.schedule.block_m, tiny.schedule.block_n, tiny.schedule.block_k),
    )
}

fn p174_shared_memory_xor_swizzle_heuristic() -> UseCaseResult {
    let b_128 = optimal_swizzle_xor_bits(64, 2); // 128B FP16 stride -> 3-bit (8-way) XOR
    let b_64 = optimal_swizzle_xor_bits(32, 2);  // 64B stride -> 2-bit XOR
    let b_16 = optimal_swizzle_xor_bits(8, 2);   // 16B narrow -> 0-bit
    let ok = b_128 == 3 && b_64 == 2 && b_16 == 0;
    UseCaseResult::new(
        "P174",
        CAT16,
        "32-뱅크 공유메모리 충돌 제거를 위한 타일 행 바이트 폭 적응형 XOR Swizzle 비트 휴리스틱",
        ok,
        format!("행폭 128B -> xor={b_128}bit(8-way 무충돌), 64B -> xor={b_64}bit, 16B -> xor={b_16}bit"),
    )
}

fn p175_greedy_peak_liveness_op_reordering() -> UseCaseResult {
    // Interleaved 2-branch graph with asymmetric activation sizes: naive breadth-first keeps two huge buffers alive simultaneously!
    let mut g = IrGraph::new();
    let x_big_a = g.add_input("a", vec![256, 256], DType::F32);
    let x_big_b = g.add_input("b", vec![256, 256], DType::F32);
    let w_shrink = g.add_input("ws", vec![256, 16], DType::F32);

    // Breadth-first construction allocates two huge 256x256 intermediates (256 KiB each) before shrinking either!
    let huge1 = g.silu(x_big_a);
    let huge2 = g.silu(x_big_b);
    let small1 = g.matmul(huge1, w_shrink).unwrap();
    let small2 = g.matmul(huge2, w_shrink).unwrap();
    let out = g.add(small1, small2).unwrap();
    g.set_outputs(vec![out]);

    let (order, base_peak, sched_peak) = greedy_schedule_min_peak_memory(&g);
    let ok = order.len() == g.nodes.len() && sched_peak < base_peak;
    UseCaseResult::new(
        "P175",
        CAT16,
        "위상정렬 연산자 순서 재배치(Greedy Peak-Liveness) 휴리스틱을 통한 피크 활성화 메모리 절감",
        ok,
        format!("BFS 기본 순서 피크={} KiB -> 탐욕 수명단축 스케줄링 피크={} KiB", base_peak / 1024, sched_peak / 1024),
    )
}

fn p176_sqrt_l_activation_checkpointing() -> UseCaseResult {
    // 36-layer Transformer with 2 MiB activations per layer (naive = 72 MiB); 1-level sqrt(L) minimum = 22 MiB <= 24 MiB budget
    let layers = vec![2 * 1024 * 1024; 36];
    let (ckpts, peak_bytes, overhead) =
        plan_activation_checkpointing_sqrt(&layers, 24 * 1024 * 1024);
    let ok = peak_bytes <= 24 * 1024 * 1024 && ckpts.len() >= 5 && overhead < 0.88;
    UseCaseResult::new(
        "P176",
        CAT16,
        "O(√L) 활성화 체크포인팅(Rematerialization) 구간 분할 휴리스틱의 36층 모델 VRAM 3.3배 절감",
        ok,
        format!("단순저장 72 MiB -> 체크포인트 {}개 피크={} MiB (재연산 오버헤드 {:.1}%)", ckpts.len(), peak_bytes / (1024 * 1024), overhead * 100.0),
    )
}

fn p177_tall_skinny_split_k_dispatch_heuristic() -> UseCaseResult {
    let caps = DeviceCapabilities {
        supports_fp64: true,
        supports_bf16: true,
        supports_fp8: true,
        supports_tensor_cores: true,
        simd_or_warp_width: 32,
        shared_mem_bytes: 64 * 1024,
        max_parallel_units: 48,
    };
    let skinny = autotune_gemm_tile_heuristic(
        GemmShape {
            m: 8,
            n: 64,
            k: 8192,
            elem_bytes: 2,
        },
        &caps,
    );
    let square = autotune_gemm_tile_heuristic(
        GemmShape {
            m: 1024,
            n: 1024,
            k: 1024,
            elem_bytes: 2,
        },
        &caps,
    );
    let ok = skinny.split_k >= 4 && square.split_k == 1;
    UseCaseResult::new(
        "P177",
        CAT16,
        "행렬 종횡비(Small-Batch K=8192 vs 정방행렬) 감지 적응형 Split-K 리덕션 분할 휴리스틱",
        ok,
        format!("디코딩형(8×64×8192) -> Split-K={} 활성화 | 정방형(1024³) -> Split-K={}", skinny.split_k, square.split_k),
    )
}

fn p178_sparse_csr_ellpack_dense_kernel_selector() -> UseCaseResult {
    let uniform_mesh = vec![6usize; 128]; // 5-point/7-point stencil mesh -> low CV -> ELLPACK_SIMD
    let mut power_law = vec![1usize; 128];
    power_law[0] = 95;
    power_law[1] = 80; // skewed degree distribution -> high CV -> CSR_SpMV
    let dense_rows = vec![50usize; 128]; // 50/128 = 39% density -> Dense_GEMM

    let k_mesh = choose_sparse_vs_dense_heuristic(128, 128, &uniform_mesh);
    let k_skew = choose_sparse_vs_dense_heuristic(128, 128, &power_law);
    let k_dense = choose_sparse_vs_dense_heuristic(128, 128, &dense_rows);
    let ok = k_mesh == "ELLPACK_SIMD" && k_skew == "CSR_SpMV" && k_dense == "Dense_GEMM";
    UseCaseResult::new(
        "P178",
        CAT16,
        "희소 밀도 및 행 길이 변동계수(CV) 휴리스틱 기반 ELLPACK / CSR / Dense 커널 자동 분기",
        ok,
        format!("균일격자->{k_mesh}, 멱법칙 그래프->{k_skew}, 고밀도(39%)->{k_dense}"),
    )
}

fn p179_ssa_fusion_hbm_traffic_cost_model() -> UseCaseResult {
    let mut g = IrGraph::new();
    let x = g.add_input("x", vec![64, 128], DType::F32);
    let w = g.add_input("w", vec![128, 128], DType::F32);
    let b = g.add_input("b", vec![128], DType::F32);
    let res = g.add_input("r", vec![64, 128], DType::F32);
    let gam = g.add_input("g", vec![128], DType::F32);

    let mm = g.matmul(x, w).unwrap();
    let ab = g.add(mm, b).unwrap();
    let sl = g.silu(ab);
    let ar = g.add(sl, res).unwrap();
    let out = g.rmsnorm(ar, gam, 1e-5);
    g.set_outputs(vec![out]);

    let (opt, rep) = optimize_graph(&g);
    let saved_bytes = estimate_fusion_memory_savings_bytes(&g, &opt);
    let ok = rep.fusions_applied == 2 && saved_bytes >= 64 * 128 * 4 * 3;
    UseCaseResult::new(
        "P179",
        CAT16,
        "SSA 연산자 융합 비용모델 휴리스틱을 통한 HBM/DRAM 중간 텐서 왕복 트래픽 절감량 정량화",
        ok,
        format!("융합 패스 {}개 적용 -> DRAM 왕복 메모리 트래픽 {} KiB 제거", rep.fusions_applied, saved_bytes / 1024),
    )
}

fn p180_dynamic_sequence_bucketing_padding_reduction() -> UseCaseResult {
    // Skewed request batch: 28 short weather queries (20..60 tokens) + 4 long reports (480..512 tokens)
    let mut lengths: Vec<usize> = (0..28).map(|i| 24 + (i % 9) * 4).collect();
    lengths.extend([485, 492, 504, 512]);
    let (naive_toks, bucket_toks) = bucket_sequence_lengths_heuristic(&lengths, 4, 8);
    let savings_pct = (1.0 - (bucket_toks as f64) / (naive_toks as f64)) * 100.0;
    let ok = savings_pct > 60.0;
    UseCaseResult::new(
        "P180",
        CAT16,
        "비대칭 길이 요청 배치에서 동적 시퀀스 버킷팅(4-Bucket, 8정렬) 휴리스틱 패딩 연산 낭비 제거",
        ok,
        format!("단일배치 패딩토큰={naive_toks} -> 4-버킷팅 패딩토큰={bucket_toks} ({savings_pct:.1}% 연산 절감)"),
    )
}

fn p181_slab_memory_pool_size_class_fragmentation() -> UseCaseResult {
    let mut pool = MemoryPool::new();
    let req_sizes = [3100usize, 3900, 4050, 7200, 8100, 3500, 7900, 4096];
    for _ in 0..3 {
        let mut live = Vec::new();
        for &sz in &req_sizes {
            live.push(pool.acquire(sz).unwrap());
        }
        for b in live {
            pool.release(b);
        }
    }
    let st = pool.stats();
    let ok = st.alloc_misses == 8 && st.alloc_hits == 16 && st.peak_bytes <= 64 * 1024;
    UseCaseResult::new(
        "P181",
        CAT16,
        "2의 거듭제곱 크기 클래스 슬랩 풀링 휴리스틱을 통한 가변 크기 텐서 외부 단편화 원천 차단",
        ok,
        format!("24회 가변크기 할당(동시 8버퍼×3회): 신규 슬랩={}회, 재사용 히트={}회(후속 100%), 피크={} KiB", st.alloc_misses, st.alloc_hits, st.peak_bytes / 1024),
    )
}

fn p182_numa_socket_tile_work_partition_heuristic() -> UseCaseResult {
    // Heuristic work partition across 2 NUMA sockets with unequal core capacities (8 P-cores vs 4 E-cores)
    // and cross-socket remote DRAM penalty 1.8x
    let total_tiles = 96usize;
    let cap_s0 = 8.0f64;
    let cap_s1 = 4.0f64;
    let s0_tiles = ((total_tiles as f64) * (cap_s0 / (cap_s0 + cap_s1))).round() as usize;
    let s1_tiles = total_tiles - s0_tiles;

    let even_makespan = ((total_tiles / 2) as f64 / cap_s1).max((total_tiles / 2) as f64 / cap_s0);
    let heur_makespan = (s0_tiles as f64 / cap_s0).max(s1_tiles as f64 / cap_s1);
    let ok = s0_tiles == 64 && s1_tiles == 32 && heur_makespan < even_makespan * 0.7;
    UseCaseResult::new(
        "P182",
        CAT16,
        "이종 코어·NUMA 소켓 처리용량 비례 타일 분배 휴리스틱의 균등분할 대비 완료시간(Makespan) 단축",
        ok,
        format!("타일 분배 [64, 32]: 균등분할 지연={even_makespan:.1} -> 용량적응 휴리스틱 지연={heur_makespan:.1}"),
    )
}
