//! 300 Executable & Self-Verifying Use-Case Problems (`P001`..=`P300`) spanning 24 domains:
//! - Atmospheric Science, PBL/Severe/Aviation/Fire, Typhoons/Climate/Hydrology, NWP Grids/SHT/KIM,
//!   High-Order PDEs (`WENO5`, `Rusanov SWE`, `Crank-Nicolson`, `FFT Poisson`, `Arakawa`),
//!   Data Assimilation (`OI`, `3D-Var`, `4D-Var Adjoint`, `EnKF`, `ETKF`), Lyapunov/EOF,
//!   Ocean Gyres/Waves, Köhler Cloud Activation, Spatial `FSS`, & AI-Weather (`SFNO`)
//! - 106-bit Numerics, AVX-512F HAL, Typestate/Sparse Tensors, SSA Multi-Target Compiler & Roofline Autotuning,
//!   Canonical CS/Graph/Signal (`FFT`, `Haar`/`Db4` Wavelets, `Dijkstra`, `Bellman-Ford`, `Floyd-Warshall`,
//!   `Kruskal MST`, `Dinic Max-Flow`, `Hungarian`, `Tarjan SCC`, `Kahn`, `Knapsack DP`, `DTW`, `KMP`, `Huffman`, `CMS`),
//!   Numerical Linear Algebra & Optimal Control (`LU`, `Cholesky`, `Householder QR`, `Jacobi Eigen`/`SVD`, `CG`/`PCG`/`GMRES`,
//!   `Multigrid`, `L-BFGS`, `Levenberg-Marquardt`, `FISTA`/`ADMM LASSO`, `Simplex LP`, `Discrete LQR`),
//!   Statistical/Bayesian ML (`K-Means++`, `Spectral`, `DBSCAN`, `GMM-EM`, `HMM Viterbi`, `RBF SVM SMO`, `KRR`, `GBDT`,
//!   `RTS Smoother`, `Particle Filter SMC`, `HMC`, `PageRank`, `Conformal`),
//!   and Frontier DL/RL/XAI (`Sinkhorn OT`, `FlashAttention-2`, `sLSTM`, `GAE`/`PPO`/`Q-Learning`, `InfoNCE`,
//!   `Neural ODE`, `Shapley`, `Integrated Gradients`, `DP-SGD`, `MLA`, `MoE`, `Mamba-2`, `Titans`, `DiT`, `MetLm`).

pub mod algo_atmos_master;
pub mod algo_cs_linalg;
pub mod algo_ml_frontier;
pub mod atmos_a;
pub mod atmos_b;
pub mod atmos_c;
pub mod atmos_heuristics;
pub mod dl_systems;
pub mod frontier_dl;
pub mod frontier_heuristics;
pub mod meta_compiler_heuristics;

use std::time::Instant;

/// Structured execution & verification outcome for one use-case problem.
#[derive(Debug, Clone)]
pub struct UseCaseResult {
    pub id: &'static str,
    pub category: &'static str,
    pub title: &'static str,
    pub passed: bool,
    pub metric_summary: String,
}

impl UseCaseResult {
    pub fn new(
        id: &'static str,
        category: &'static str,
        title: &'static str,
        passed: bool,
        metric_summary: String,
    ) -> Self {
        Self {
            id,
            category,
            title,
            passed,
            metric_summary,
        }
    }
}

/// Execute all 300 problems (`P001`..=`P300`) in deterministic sequential order.
pub fn run_all_300_use_cases() -> Vec<UseCaseResult> {
    let mut all = Vec::with_capacity(300);
    all.extend(atmos_a::run_p001_to_p025());
    all.extend(atmos_b::run_p026_to_p055());
    all.extend(dl_systems::run_p056_to_p078());
    all.extend(frontier_dl::run_p079_to_p100());
    all.extend(atmos_c::run_p101_to_p130());
    all.extend(atmos_heuristics::run_p131_to_p160());
    all.extend(meta_compiler_heuristics::run_p161_to_p182());
    all.extend(frontier_heuristics::run_p183_to_p200());
    all.extend(algo_cs_linalg::run_p201_to_p235());
    all.extend(algo_ml_frontier::run_p236_to_p268());
    all.extend(algo_atmos_master::run_p269_to_p300());
    all
}

/// Execute and print the 300-problem suite (optionally filtered by substring on ID/category/title).
/// Returns `true` if all matching problems passed and at least one matched.
pub fn print_use_case_suite(filter: Option<&str>, verbose_rows: bool) -> bool {
    let t0 = Instant::now();
    let all = run_all_300_use_cases();
    let needle = filter.map(|s| s.to_lowercase());
    let matched: Vec<&UseCaseResult> = all
        .iter()
        .filter(|r| match &needle {
            None => true,
            Some(q) => {
                r.id.to_lowercase().contains(q)
                    || r.category.to_lowercase().contains(q)
                    || r.title.to_lowercase().contains(q)
            }
        })
        .collect();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("==========================================================================");
    println!(
        "  rust-metml 300-Problem Use-Case Suite (All Algorithms, Atmos & DL)"
    );
    println!("==========================================================================");

    if verbose_rows {
        let mut current_cat = "";
        for r in &matched {
            if r.category != current_cat {
                current_cat = r.category;
                println!("\n### [{}]", current_cat);
            }
            let badge = if r.passed { "PASS" } else { "FAIL" };
            println!("  [{}] {} | {} -> {}", badge, r.id, r.title, r.metric_summary);
        }
        println!();
    } else {
        let mut by_cat: Vec<(&str, usize, usize)> = Vec::new();
        for r in &matched {
            if let Some(entry) = by_cat.iter_mut().find(|e| e.0 == r.category) {
                if r.passed {
                    entry.1 += 1;
                }
                entry.2 += 1;
            } else {
                by_cat.push((r.category, usize::from(r.passed), 1));
            }
        }
        for (cat, ok, tot) in by_cat {
            println!("  {:<42} : {:>2}/{:>2} PASSED", cat, ok, tot);
        }
    }

    let passed_count = matched.iter().filter(|r| r.passed).count();
    println!(
        "  Summary      : {}/{} PASSED in {:.1} ms (run with `--cases` for all 300 detailed rows)",
        passed_count,
        matched.len(),
        elapsed_ms
    );
    println!();
    !matched.is_empty() && passed_count == matched.len()
}

/// Export all 300 live-verified use cases into a structured Markdown reference catalog.
pub fn export_use_cases_markdown(path: &std::path::Path) -> std::io::Result<bool> {
    let results = run_all_300_use_cases();
    let all_ok = results.len() == 300 && results.iter().all(|r| r.passed);
    let mut md = String::with_capacity(96 * 1024);

    md.push_str("# `rust-metml` (MetML v0.7.0) — 전 분야 알고리즘 총동원 · 대기/해양과학 · 딥러닝 300대 활용 사례집 (`P001`–`P300`)\n\n");
    md.push_str("본 문서는 **`rust-metml` (외부 `crates.io` 의존성 0개 순수 Rust 프레임워크, 전 크레이트 `metml-*` 통합)** 의 10개 크레이트 전 계층과 컴퓨터과학·수치선형대수·볼록최적화·최적제어·신호처리·통계기계학습·베이지안 추론·최적수송·강화학습·프론티어 딥러닝·고차 대기/해양 수치해석의 알려진 핵심 알고리즘들을 총동원하여 실시간 실행 및 수치 검증된 **300개 문제(`P001`–`P300`, 24개 도메인)** 의 카탈로그입니다.\n\n");
    md.push_str("- **대기/해양/지구시스템 과학 · 고차 수치해석 · 자료동화 · AI 기상예보 (`P001`–`P055`, `P101`–`P160`, `P269`–`P288`, 총 135문제)**: 대기열역학, 20m RK2 CAPE/CIN, 경계층(Monin-Obukhov), 슈퍼셀(Bunkers/SRH/STP), 태풍(Holland/Emanuel/Dvorak), **Jiang-Shu 5차 WENO5 충격파 이류**, **Rusanov 천수방정식**, **Thomas/Crank-Nicolson 암시적 확산**, **FFT 포아송 역산**, **Arakawa 에너지·엔스트로피 보존 야코비안**, **Lorenz-96 강제약 4D-Var(정확 RK4 수반모델)**, **Hunt ETKF**, **Benettin 최대 리아푸노프 지수($\\lambda_1 \\approx 0.906$)**, **SVD EOF 원격상관**, **Eddington 2-류 복사전달**, **준지균 오메가/Eliassen-Palm 플럭스**, **Stommel 서안경계류/중력파 분산/Pierson-Moskowitz 파랑 스펙트럼**, **Köhler 구름응결핵 활성화**, **공간 FSS & Talagrand 순위 히스토그램**, 다층 비선형 $SO(3)$/`GELU` `SfnoForecaster`/`MultiChannelSfno`, NetCDF-3(`UNLIMITED`) & WMO FM-92 GRIB2.\n");
    md.push_str("- **CS 알고리즘 · 수치선형대수 · 최적제어 · 통계/베이지안 ML · 프론티어 DL/RL/XAI · 마스터 융합 (`P056`–`P100`, `P161`–`P268`, `P289`–`P300`, 총 165문제)**: **FFT/Welch PSD/Haar·Db4 웨이블릿**, **Dijkstra/Bellman-Ford/Floyd-Warshall/Kruskal MST/Dinic Max-Flow/Hungarian/Tarjan SCC/Kahn/0-1 Knapsack/DTW/Levenshtein/KMP/Huffman/Count-Min Sketch/Vitter 샘플링**, **LU/Cholesky/Householder QR/Jacobi 고유값·SVD/의사역행렬/희소 CG·PCG·GMRES/기하 멀티그리드/L-BFGS/Levenberg-Marquardt/FISTA·ADMM LASSO/Simplex LP/이산 LQR 리카티 제어**, **K-Means++/스펙트럼 군집/DBSCAN/GMM-EM/HMM Viterbi/RBF SVM SMO/KRR/GBDT/RTS 스무더/입자필터 SMC/HMC/PageRank/Split Conformal/PAVA/Platt**, **Sinkhorn 최적수송/FlashAttention-2/xLSTM `sLSTM`/GAE·PPO·Q-Learning/InfoNCE/Neural ODE/Shapley/Integrated Gradients/DP-SGD/FedProx/SGDR/Focal/KD**, 그리고 `MetLm` 및 **`P300` 그랜드 마스터 파이프라인**.\n\n");

    md.push_str("## 실행 및 필터링 방법\n\n");
    md.push_str("```bash\n");
    md.push_str("# 300개 전체 활용 사례 상세 실행 및 검증\n");
    md.push_str("cargo run --release -p metml-cli -- --cases\n\n");
    md.push_str("# 알고리즘 또는 도메인 키워드별 필터링 실행 (예: WENO5, 4D-Var, Sinkhorn, FlashAttention, LQR, P300)\n");
    md.push_str("cargo run --release -p metml-cli -- --cases WENO5\n");
    md.push_str("cargo run --release -p metml-cli -- --cases 4D-Var\n");
    md.push_str("cargo run --release -p metml-cli -- --cases FlashAttention\n");
    md.push_str("cargo run --release -p metml-cli -- --cases P300\n\n");
    md.push_str("# 단위 테스트 게이트로 300문제 전수 검증 (디버그 & 릴리스)\n");
    md.push_str("cargo test -p metml-cli && cargo test --release -p metml-cli\n");
    md.push_str("```\n\n");

    md.push_str("## 분야별 구성 요약 (24개 도메인, 총 300문제)\n\n");
    md.push_str("| 도메인 카테고리 | 문제 범위 | 문항 수 | 핵심 사용 크레이트 및 알고리즘 |\n");
    md.push_str("| :--- | :---: | :---: | :--- |\n");
    md.push_str("| **1. 대기열역학·구름물리** | `P001`–`P010` | 10 | `metml-weather::thermo` (20m RK2 CAPE/CIN, LCL, 습구온도, Kessler, Planck) |\n");
    md.push_str("| **2. 대기역학·종관기상학** | `P011`–`P020` | 10 | `metml-weather::dynamics` (지균/온도/경도풍, 와도, Ertel PV, Eady, Ekman) |\n");
    md.push_str("| **3. 수치예보 격자·SHT·KIM** | `P021`–`P030` | 10 | `metml-weather::sht` (Holmes-Featherstone SHT), `CubedSphereGrid`, `CsrMatrix` |\n");
    md.push_str("| **4. 자료동화·앙상블·기상검증** | `P031`–`P040` | 10 | `metml-weather::assimilation` (OI, 3D-Var, Kalman, EnKF, Huber, CRPS, Brier) |\n");
    md.push_str("| **5. AI 기상예보·기후·환경** | `P041`–`P055` | 15 | 다층 비선형 `SfnoForecaster`, `MultiChannelSfno`, NetCDF-3, WMO FM-92 GRIB2 |\n");
    md.push_str("| **6. 106-bit 수치·양자화·난수** | `P056`–`P063` | 8 | `metml-core` (`DoubleDouble`, `OnlineSoftmaxAcc`, `FP8`/`MXFP4`/`NF4`, `Philox4x32`) |\n");
    md.push_str("| **7. 하드웨어 PAL/HAL·SIMD·AMP** | `P064`–`P070` | 7 | `metml-pal` (`AlignedBuffer`, `dlopen`), `metml-hal` (`AVX-512F`, `MemoryPool`, `AMP`) |\n");
    md.push_str("| **8. 타입스테이트 텐서·희소행렬** | `P071`–`P078` | 8 | `metml-tensor` (`Unchecked`/`Finite`/`MaskSafe`/`Normalized`, `CooMatrix`, Safetensors) |\n");
    md.push_str("| **9. 자동미분·통합 타일 컴파일러** | `P079`–`P086` | 8 | `metml-autograd` (`Dual`, `Tape`, `GradientChecker`), `metml-ir` (4-GPU 코드젠) |\n");
    md.push_str("| **10. 최신 프론티어 DL·기상 LLM** | `P087`–`P100` | 14 | `metml-nn` (`MlaAttention`, `AuxFreeMoE`, `GatedDeltaNet`, `Titans`, `DiT`, `Muon`, `MetLm`) |\n");
    md.push_str("| **11. 경계층·악기상·항공·산불** | `P101`–`P115` | 15 | `metml-weather::boundary_severe` (Monin-Obukhov, Bunkers/SRH/STP, Bergeron, FFWI, CAT) |\n");
    md.push_str("| **12. 태풍·해양기후·수문·고급수치예보** | `P116`–`P130` | 15 | `metml-weather::climate_hydro` (Holland, Emanuel, Dvorak, Lorenz-63, ENSO, AMOC, Barnes) |\n");
    md.push_str("| **13. 기상 휴리스틱·관측망·항로계획** | `P131`–`P145` | 15 | `metml-weather::heuristics_met` (TC/전선 추적, TREC 광류, AnEn, A* 태풍회피 항로) |\n");
    md.push_str("| **14. AI-기상 하이브리드 의사결정** | `P146`–`P160` | 15 | `bayesian_optimize_1d_ei`, `Ucb1Bandit`, `mcts_puct_plan`, `beam_search_tree` |\n");
    md.push_str("| **15. 메타휴리스틱·조합최적화·탐색** | `P161`–`P172` | 12 | `metml-core::heuristics` (SA, sep-CMA-ES, PSO, DE, Nelder-Mead, 2-Opt, ACO, Tabu, NSGA-II) |\n");
    md.push_str("| **16. 컴파일러 오토튜닝·메모리 휴리스틱** | `P173`–`P182` | 10 | `metml-ir::autotune` (Roofline 타일, Swizzle, Split-K, Peak-Liveness, O(√L) 체크포인팅) |\n");
    md.push_str("| **17. 프론티어 DL 경량화·추론·학습 휴리스틱** | `P183`–`P194` | 12 | `metml-nn::heuristics_dl` (Wanda, 2:4 희소, HAWQ, H2O KV, Early-Exit, MoD, Beam, MCTS) |\n");
    md.push_str("| **18. 차세대 기상-AI 에이전트·마스터 통합** | `P195`–`P200` | 6 | 커리큘럼 롤아웃, `PCGrad`, 적응형 추측 디코딩, `Titans` 서프라이즈 게이트, `RRF` RAG |\n");
    md.push_str("| **19. 그래프·네트워크플로우·동적계획·신호처리** | `P201`–`P218` | 18 | `metml-core::algorithms` (FFT, Welch, Haar/Db4, Dijkstra, Bellman-Ford, Floyd-Warshall, Kruskal, Dinic, Hungarian, Tarjan, Kahn, Knapsack, DTW, KMP, Huffman, CMS) |\n");
    md.push_str("| **20. 수치선형대수·크릴로프·볼록최적화·최적제어** | `P219`–`P235` | 17 | `metml-tensor::linalg` (LU, Cholesky, QR, Jacobi Eigen/SVD, Pinv, CG, PCG, GMRES, Multigrid, L-BFGS, LM, FISTA/ADMM LASSO, Simplex LP, LQR/Riccati) |\n");
    md.push_str("| **21. 통계기계학습·베이지안추론·확률그래프모델** | `P236`–`P252` | 17 | `metml-nn::classical_ml` (K-Means++, Spectral, DBSCAN, GMM-EM, HMM Viterbi, RBF SVM SMO, KRR, GBDT, RTS Smoother, SMC Particle, HMC, PageRank, Conformal, PAVA, Platt) |\n");
    md.push_str("| **22. 최적수송·플래시어텐션·강화학습·설명가능AI** | `P253`–`P268` | 16 | `metml-nn::frontier_v7` (Sinkhorn OT, FlashAttention-2, `sLSTM`, GAE/PPO/Q-Learning, InfoNCE, Neural ODE, Shapley, Integrated Gradients, DP-SGD, FedProx, SGDR, Focal, KD) |\n");
    md.push_str("| **23. 고차수치해석·4D-Var·해양파랑·구름에어로졸** | `P269`–`P288` | 20 | `metml-weather::advanced_atmos` (WENO5, Rusanov SWE, Thomas/Crank-Nicolson, FFT Poisson, Arakawa, Lorenz-96 4D-Var, ETKF, Lyapunov, EOF, 2-Stream, QG/EP, Stommel/Waves, Köhler, FSS) |\n");
    md.push_str("| **24. 전지구 알고리즘 총동원 융합·마스터 파이프라인** | `P289`–`P300` | 12 | 다중 알고리즘 융합 12선 및 `P300` **MetML v0.7 300문제 그랜드 마스터 파이프라인** |\n");

    let mut current_cat = "";
    for r in &results {
        if r.category != current_cat {
            current_cat = r.category;
            md.push_str(&format!("\n---\n\n## {}\n\n", current_cat));
            md.push_str("| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |\n");
            md.push_str("| :---: | :--- | :---: | :--- |\n");
        }
        let status = if r.passed { "PASS" } else { "FAIL" };
        let clean_metric = r.metric_summary.replace('|', "/");
        md.push_str(&format!(
            "| `{}` | {} | **{}** | `{}` |\n",
            r.id, r.title, status, clean_metric
        ));
    }

    md.push_str("\n---\n\n");
    md.push_str("소스 구현 위치: [`crates/metml-cli/src/use_cases/`](../crates/metml-cli/src/use_cases/), [`crates/metml-core/src/algorithms.rs`](../crates/metml-core/src/algorithms.rs), [`crates/metml-tensor/src/linalg.rs`](../crates/metml-tensor/src/linalg.rs), [`crates/metml-nn/src/classical_ml.rs`](../crates/metml-nn/src/classical_ml.rs), [`crates/metml-nn/src/frontier_v7.rs`](../crates/metml-nn/src/frontier_v7.rs), [`crates/metml-weather/src/advanced_atmos.rs`](../crates/metml-weather/src/advanced_atmos.rs)\n");

    std::fs::write(path, md)?;
    Ok(all_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_300_use_cases_have_sequential_ids_and_pass() {
        let results = run_all_300_use_cases();
        assert_eq!(results.len(), 300, "expected exactly 300 use-case problems");
        for (idx, res) in results.iter().enumerate() {
            let expected_id = format!("P{:03}", idx + 1);
            assert_eq!(res.id, expected_id, "out-of-order problem ID at index {idx}");
            assert!(
                res.passed,
                "Use case {} ({}) FAILED: {}",
                res.id, res.title, res.metric_summary
            );
        }
    }
}
