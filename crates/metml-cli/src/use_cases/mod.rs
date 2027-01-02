//! 500 Executable & Self-Verifying Use-Case Problems (`P001`..=`P500`) spanning 36 domains:
//! - Atmospheric Science, PBL/Severe/Aviation/Fire, Typhoons/Climate/Hydrology, NWP Grids/SHT/KIM,
//!   Space Weather & Ionosphere (`Plasma MUF`, `GNSS TEC`, `Burton Dst`, `Parker Spiral`),
//!   Stratospheric Dynamics (`TEM Brewer-Dobson`, `Holton-Lindzen QBO`, `WMO SSW`),
//!   Harmonic Tides, Tsunami `Green's Law` Shoaling, `Vialov-Glen` Ice Dome, `Revelle` Carbon Cycle,
//!   Renewable Meteorology (`Jensen Wake`, `Weibull-Lanczos`, `PV NOCT`), Acoustics/Optics (`Fried r0`, `Rytov`),
//!   Urban Canyon `UHI`, Canopy `VPD-GPP`, `Schmidt-Appleman` Contrails,
//!   High-Order PDEs (`WENO5`, `Rusanov SWE`, `Crank-Nicolson`, `2D ADI`, `Pseudospectral Burgers`, `TVD MUSCL`, `Eikonal`),
//!   Data Assimilation (`OI`, `3D-Var`, `4D-Var Adjoint`, `EnKF`, `ETKF`, `UKF`), Lyapunov/EOF,
//!   Ocean Gyres/Waves/Cabbeling, Köhler & Kessler Microphysics, Weather Radar & Satellite OEM,
//!   Atmospheric Photochemistry (`Chapman`, `Leighton`, `Pasquill-Gifford`), Spatial `FSS`, & AI-Weather (`SFNO`, `FNO`, `PINN`)
//! - 106-bit Numerics, AVX-512F HAL, Typestate/Sparse Tensors, SSA Multi-Target Compiler & Roofline Autotuning,
//!   Algebra, Combinatorics, SAT/CSP, Strings & Crypto (`NTT`, `Garner CRT`, `DPLL SAT`, `2-SAT`, `Hopcroft-Karp`,
//!   `Stoer-Wagner`, `Gale-Shapley`, `Aho-Corasick`, `Manacher`, `LZ77`, `GF(2^8) Reed-Solomon`, `Quadtree2D`,
//!   `Knuth Exact Cover`, `ChaCha20`, `SipHash-2-4`, `FFT`, `Db4`, `Dijkstra`, `Dinic`, `Hungarian`, `Tarjan`, `SHA-256`, `Shamir`),
//!   Numerical Linear Algebra, Tensor Decompositions & Optimal Control (`BiCGSTAB`, `ILU(0)`, `Randomized SVD`,
//!   `3D HOSVD/Tucker`, `Sylvester`, `Receding-Horizon MPC`, `Chambolle-Pock TV`, `Interior-Point QP`,
//!   `Golub-Welsch`, `Wynn Epsilon`, `Yoshida 4th Symplectic`, `Kabsch SO(3)`),
//!   TDA, Variational Bayes & Time-Series (`Vietoris-Rips H0/H1`, `Betti Curve`, `SSA`, `Burg AR`, `Exact DMD`, `SINDy`,
//!   `Mean-Field CAVI`, `Laplace Evidence`, `Belief Propagation`, `Chow-Liu`, `CUSUM/BOCPD`, `Holt-Winters`,
//!   `Isomap`, `CCA`, `FastICA`, `Temperature Scaling`, `Mondrian Conformal`),
//!   and Frontier Certified/Mechanistic AI (`Top-K SAE`, `Activation Patching`, `IBP L_inf`, `Randomized Smoothing`,
//!   `EWC`, `Hypernetwork`, `Test-Time Training`, `PRM Best-of-N`, `ORPO`, `SAC`, `CQL`, `EGNN E(3)`,
//!   `Clifford G(3,0) Rotor`, `RVQ`, `Tweedie`, `Kirchenbauer Watermark`, `Mamba-2 SSD`, `MetLm`).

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
pub mod v8_causal_frontier;
pub mod v8_earth_master;
pub mod v8_geom_scicomp;
pub mod v9_algebra_pde_control;
pub mod v9_space_cosmos_master;
pub mod v9_tda_frontier;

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

/// `NaN`-propagating maximum over `f64` values (`0.0` only when empty; preserves all-negative sets).
#[inline]
pub(crate) fn max_nan_f64(it: impl IntoIterator<Item = f64>) -> f64 {
    let mut iter = it.into_iter();
    let Some(first) = iter.next() else {
        return 0.0;
    };
    iter.fold(first, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            acc.max(x)
        }
    })
}

/// `NaN`-propagating minimum over `f64` values (`0.0` only when empty).
#[inline]
pub(crate) fn min_nan_f64(it: impl IntoIterator<Item = f64>) -> f64 {
    let mut iter = it.into_iter();
    let Some(first) = iter.next() else {
        return 0.0;
    };
    iter.fold(first, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else {
            acc.min(x)
        }
    })
}

/// `NaN`-propagating maximum over `f32` values (`0.0` only when empty; preserves all-negative sets).
#[inline]
pub(crate) fn max_nan_f32(it: impl IntoIterator<Item = f32>) -> f32 {
    let mut iter = it.into_iter();
    let Some(first) = iter.next() else {
        return 0.0;
    };
    iter.fold(first, |acc, x| {
        if acc.is_nan() || x.is_nan() {
            f32::NAN
        } else {
            acc.max(x)
        }
    })
}

/// Execute all 500 problems (`P001`..=`P500`) in deterministic sequential order.
pub fn run_all_500_use_cases() -> Vec<UseCaseResult> {
    let mut all = Vec::with_capacity(500);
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
    all.extend(v8_geom_scicomp::run_p301_to_p335());
    all.extend(v8_causal_frontier::run_p336_to_p368());
    all.extend(v8_earth_master::run_p369_to_p400());
    all.extend(v9_algebra_pde_control::run_p401_to_p435());
    all.extend(v9_tda_frontier::run_p436_to_p468());
    all.extend(v9_space_cosmos_master::run_p469_to_p500());
    all
}

/// Execute and print the 500-problem suite (optionally filtered by substring on ID/category/title).
/// Returns `true` if all matching problems passed and at least one matched.
pub fn print_use_case_suite(filter: Option<&str>, verbose_rows: bool) -> bool {
    let t0 = Instant::now();
    let all = run_all_500_use_cases();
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
        "  rust-metml 500-Problem Use-Case Suite (All Algorithms, Space-Earth & DL)"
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
        "  Summary      : {}/{} PASSED in {:.1} ms (run with `--cases` for all 500 detailed rows)",
        passed_count,
        matched.len(),
        elapsed_ms
    );
    println!();
    !matched.is_empty() && passed_count == matched.len()
}

/// Export all 500 live-verified use cases into a structured Markdown reference catalog.
pub fn export_use_cases_markdown(path: &std::path::Path) -> std::io::Result<bool> {
    let results = run_all_500_use_cases();
    let all_ok = results.len() == 500 && results.iter().all(|r| r.passed);
    let mut md = String::with_capacity(160 * 1024);

    md.push_str("# `rust-metml` (MetML v0.9.0) — 전 분야 알고리즘 총동원 · 우주/지구시스템/대기/해양과학 · 인증 프론티어 AI 500대 활용 사례집 (`P001`–`P500`)\n\n");
    md.push_str("본 문서는 **`rust-metml` (외부 `crates.io` 의존성 0개 순수 Rust 프레임워크, 전 크레이트 `metml-*` 통합 및 누적 98건[v0.8 54건 + v0.9 44건] 적대적 하드닝 완료)** 의 10개 크레이트 전 계층과 대수/정수론·조합최적화·SAT/제약해법·소거부호/스트림암호·텐서분해·고차/스펙트럼 PDE·최적제어·위상데이터분석(TDA)·변분베이지안·인과추론·메카니스틱해석·인증강건성·프론티어 딥러닝·우주환경/성층권/기상레이더/위성복사/대기화학/수문/빙권/해양/신재생기상 과학의 핵심 알고리즘들을 총동원하여 실시간 실행 및 수치 검증된 **500개 문제(`P001`–`P500`, 36개 도메인)** 의 카탈로그입니다.\n\n");
    md.push_str("- **우주환경/전리층 · 성층권역학 · 대기/해양/지구시스템 · 탄소순환/신재생기상 · 고차 수치해석 · 자료동화 (`P001`–`P055`, `P101`–`P160`, `P269`–`P288`, `P369`–`P388`, `P469`–`P488`, 총 175문제)**: 대기열역학, 20m RK2 CAPE/CIN, 경계층(Monin-Obukhov), 슈퍼셀(Bunkers/SRH/STP), 태풍(Holland/Emanuel/Dvorak), **전리층 플라즈마 MUF/이중주파수 GNSS TEC/Burton $Dst$ 지자기폭풍/Parker 나선**, **변환 오일러 평균(TEM) Brewer-Dobson/Holton-Lindzen QBO/WMO SSW**, **4분조 조화조석/Green 법칙 쓰나미 천수증폭/Vialov-Glen 대륙빙상 돔/Revelle 3박스 탄소순환**, **Jensen 풍력후류/Weibull-Lanczos/PV NOCT/음향덕트/Fried $r_0$·Rytov/Oke 도시열섬/수관 VPD-GPP/Schmidt-Appleman 비행운**, **이중편파 레이더/Rodgers OEM/Chapman·Leighton 암시적 광화학/Penman-Monteith·Green-Ampt·Muskingum/UNESCO Cabbeling·Budyko-Sellers**, **WENO5/Rusanov SWE/2D ADI/의사스펙트럼 Burgers/TVD MUSCL/2D Eikonal**, **Lorenz-96 4D-Var/ETKF/UKF**, 다층 비선형 $SO(3)$ `SfnoForecaster`/`MultiChannelSfno`, NetCDF-3 & WMO FM-92 GRIB2.\n");
    md.push_str("- **대수/조합/SAT/암호 · 텐서분해/스펙트럼PDE/최적제어 · TDA/변분베이지안/인과 ML · 인증/메카니스틱 프론티어 AI · 마스터 초융합 (`P056`–`P100`, `P161`–`P268`, `P289`–`P368`, `P389`–`P468`, `P489`–`P500`, 총 325문제)**: **NTT($p=998244353$)/Garner CRT/DPLL SAT/2-SAT/Hopcroft-Karp/Stoer-Wagner/Gale-Shapley/Aho-Corasick/Manacher/LZ77/$GF(2^8)$ Reed-Solomon/Quadtree2D/Knuth Exact Cover/ChaCha20/SipHash-2-4**, **BiCGSTAB/ILU(0)/Randomized SVD/3D HOSVD(Tucker)/Sylvester/Receding-Horizon MPC/Chambolle-Pock TV/내부점 QP/Golub-Welsch/Wynn $\\varepsilon$/Yoshida 4차 심플렉틱/Kabsch $SO(3)$**, **Vietoris-Rips $H_0,H_1$/베티곡선/SSA/Burg AR/Exact DMD/SINDy/변분 CAVI/라플라스 주변우도/신뢰전파/Chow-Liu/CUSUM·BOCPD/Holt-Winters/Isomap/CCA/FastICA/Temperature Scaling/Mondrian 컨포멀**, **Top-K SAE/인과 활성패칭/IBP $L_\\infty$ 인증/Randomized Smoothing/EWC/Hypernetwork/Test-Time Training/PRM Best-of-N/ORPO/SAC/CQL/EGNN $E(3)$/Clifford $\\mathcal{G}(3,0)$/RVQ/Tweedie/Kirchenbauer 워터마크**, `MetLm` 및 **`P500` 그랜드 마스터 파이프라인**.\n\n");

    md.push_str("## 실행 및 필터링 방법\n\n");
    md.push_str("```bash\n");
    md.push_str("# 500개 전체 활용 사례 상세 실행 및 검증\n");
    md.push_str("cargo run --release -p metml-cli -- --cases\n\n");
    md.push_str("# 알고리즘 또는 도메인 키워드별 필터링 실행 (예: Reed-Solomon, HOSVD, Vietoris-Rips, IBP, Contrail, P500)\n");
    md.push_str("cargo run --release -p metml-cli -- --cases Reed-Solomon\n");
    md.push_str("cargo run --release -p metml-cli -- --cases HOSVD\n");
    md.push_str("cargo run --release -p metml-cli -- --cases Vietoris-Rips\n");
    md.push_str("cargo run --release -p metml-cli -- --cases P500\n\n");
    md.push_str("# 단위 테스트 게이트로 500문제 전수 검증 (디버그 & 릴리스)\n");
    md.push_str("cargo test -p metml-cli && cargo test --release -p metml-cli\n");
    md.push_str("```\n\n");

    md.push_str("## 분야별 구성 요약 (36개 도메인, 총 500문제)\n\n");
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
    md.push_str("| **24. 전지구 알고리즘 총동원 융합·마스터 파이프라인** | `P289`–`P300` | 12 | 다중 알고리즘 융합 12선 및 `P300` 300문제 마스터 파이프라인 |\n");
    md.push_str("| **25. 계산기하·공간인덱싱·부호이론·암호무결성** | `P301`–`P318` | 18 | `metml-core::geom_crypto` (볼록껍질, 클리핑, RDP, KD-Tree, Voronoi, Fenwick/Segment, SA/BWT, Bloom/HLL, CRC-32, Hamming(8,4), SHA-256/HMAC, Miller-Rabin, Shamir) |\n");
    md.push_str("| **26. 고수준수치해석·체비쇼프스펙트럼·유한요소·비선형해법** | `P319`–`P335` | 17 | `metml-tensor::scientific_computing` (Lanczos, Padé $\\exp(A)$, 1D FEM, Chebyshev BVP, Gauss-Kronrod, 스플라인, Savitzky-Golay, Brent/Broyden, Backward-Euler, RK45, Verlet, QP, NMF) |\n");
    md.push_str("| **27. 인과추론·밴딧·가우시안프로세스·분위수컨포멀·생존분석** | `P336`–`P352` | 17 | `metml-nn::probabilistic_causal` (Exact GPR, UCB1/Thompson/LinUCB, Huber IRLS, 로지스틱 Newton, RANSAC, Pinball/CQR, LDA/KDE, iForest/LOF, Pearl 백도어/Granger, Kaplan-Meier, 크리깅) |\n");
    md.push_str("| **28. Mamba-2(SSD)·MoE무보조라우팅·플로우매칭·PINN·연합보안집계** | `P353`–`P368` | 16 | `metml-nn::frontier_v8` (Mamba-2 SSD, 무보조 MoE, CFM/일관성 증류, 1D FNO, PINN, MPNN, DPO, Lion/SAM, Twin-Q, TIES 병합, AWQ INT4, Matryoshka, Bonawitz SecAgg) |\n");
    md.push_str("| **29. 기상레이더·위성복사전달·대기화학·수문빙권·생물기상** | `P369`–`P388` | 20 | `metml-weather::earth_system` (이중편파 레이더, 도플러 언래핑, Planck/SST, Rodgers OEM, Chapman/Leighton/Plume, Kessler, Penman-Monteith/Green-Ampt/Muskingum, 적설/해빙, UNESCO/Munk, Budyko-Sellers) |\n");
    md.push_str("| **30. 지구시스템 초융합·보안원격탐사·400문제 그랜드 마스터** | `P389`–`P400` | 12 | 지구시스템-암호-인과-물리AI 초융합 12선 및 `P400` 400문제 마스터 파이프라인 |\n");
    md.push_str("| **31. 대수정수론·조합알고리즘·SAT/제약해법·고급문자열·네트워크설계** | `P401`–`P418` | 18 | `metml-core::combinatorics_algebra` (NTT, Garner CRT, DPLL SAT, 2-SAT, Hopcroft-Karp, Stoer-Wagner, Gale-Shapley, Aho-Corasick, Manacher, LZ77, $GF(2^8)$ Reed-Solomon, Quadtree2D, Exact Cover, ChaCha20, SipHash-2-4) |\n");
    md.push_str("| **32. 미분기하·텐서분해·스펙트럼PDE·제어추정·전역최적화** | `P419`–`P435` | 17 | `metml-tensor::pde_control_decomp` (BiCGSTAB, ILU(0), Randomized SVD, 3D HOSVD/Tucker, Sylvester, MPC, UKF, 2D ADI, Pseudospectral Burgers, TVD MUSCL, 2D Eikonal, Chambolle-Pock TV, 내부점 QP, Golub-Welsch, Wynn $\\varepsilon$, Yoshida 4차, Kabsch $SO(3)$) |\n");
    md.push_str("| **33. 위상데이터분석(TDA)·그래프신호·변분베이지안·시계열분해·공정성ML** | `P436`–`P452` | 17 | `metml-nn::tda_timeseries_bayes` (Vietoris-Rips $H_0/H_1$, 베티곡선, SSA, Burg AR, Exact DMD, SINDy, 변분 CAVI, 라플라스 증거/BIC, 신뢰전파, Chow-Liu, CUSUM/BOCPD, Holt-Winters, Isomap, CCA, FastICA, Temperature Scaling, Mondrian 컨포멀) |\n");
    md.push_str("| **34. 테스트타임컴퓨트·뉴로심볼릭·메카니스틱해석·강건성검증·연속학습** | `P453`–`P468` | 16 | `metml-nn::frontier_v9` (Top-K SAE, 인과 활성패칭, IBP $L_\\infty$, Randomized Smoothing, EWC, Hypernetwork, TTT, PRM Best-of-N, ORPO, SAC, CQL, EGNN $E(3)$, Clifford $\\mathcal{G}(3,0)$, RVQ, Tweedie, Kirchenbauer 워터마크) |\n");
    md.push_str("| **35. 우주환경·전리층·성층권역학·빙하조석·탄소순환·신재생기상** | `P469`–`P488` | 20 | `metml-weather::space_climate_energy` (전리층 MUF, GNSS TEC, Burton $Dst$, Parker 나선, TEM Brewer-Dobson, QBO, WMO SSW, 4분조 조석, 쓰나미 Green, Vialov-Glen 빙상, Revelle 탄소순환, Jensen 후류/Weibull/PV NOCT, 음향덕트, Fried $r_0$/Rytov, UHI, VPD-GPP, Appleman 비행운) |\n");
    md.push_str("| **36. 전우주-지구-문명 초융합·인증AI·500문제 그랜드 마스터** | `P489`–`P500` | 12 | 우주-성층권-해양-탄소-인증AI 초융합 12선 및 `P500` **MetML v0.9 500문제 그랜드 마스터 파이프라인** |\n");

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
    md.push_str("소스 구현 위치: [`crates/metml-cli/src/use_cases/`](../crates/metml-cli/src/use_cases/), [`crates/metml-core/src/combinatorics_algebra.rs`](../crates/metml-core/src/combinatorics_algebra.rs), [`crates/metml-tensor/src/pde_control_decomp.rs`](../crates/metml-tensor/src/pde_control_decomp.rs), [`crates/metml-nn/src/tda_timeseries_bayes.rs`](../crates/metml-nn/src/tda_timeseries_bayes.rs), [`crates/metml-nn/src/frontier_v9.rs`](../crates/metml-nn/src/frontier_v9.rs), [`crates/metml-weather/src/space_climate_energy.rs`](../crates/metml-weather/src/space_climate_energy.rs)\n");

    std::fs::write(path, md)?;
    Ok(all_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_500_use_cases_have_sequential_ids_and_pass() {
        let results = run_all_500_use_cases();
        assert_eq!(results.len(), 500, "expected exactly 500 use-case problems");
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

    #[test]
    fn adversarial_nan_propagating_reduction_helpers() {
        assert!(max_nan_f64([0.1, f64::NAN, 0.2]).is_nan());
        assert!(max_nan_f64([f64::NAN, 0.1]).is_nan());
        assert_eq!(max_nan_f64([-5.0, -2.0, -9.0]), -2.0);
        assert_eq!(max_nan_f64(core::iter::empty()), 0.0);

        assert!(min_nan_f64([1.0, f64::NAN, -1.0]).is_nan());
        assert!(min_nan_f64([f64::NAN, 1.0]).is_nan());
        assert_eq!(min_nan_f64([5.0, 2.0, 9.0]), 2.0);

        assert!(max_nan_f32([0.1_f32, f32::NAN, 0.2]).is_nan());
        assert_eq!(max_nan_f32([-3.0_f32, -1.5]), -1.5);
    }
}
