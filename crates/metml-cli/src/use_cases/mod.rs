//! 200 Executable & Self-Verifying Use-Case Problems (`P001`..=`P200`) spanning:
//! - Atmospheric Science, PBL/Severe/Aviation/Fire, Typhoons/Climate/Hydrology, NWP Grids/SHT/KIM,
//!   Data Assimilation, Operational Weather Heuristics, & AI-Weather (`P001`..=`P055`, `P101`..=`P160` — 115 problems)
//! - 0-ULP Numerics, AVX-512F HAL, Typestate/Sparse Tensors, SSA Multi-Target Compiler & Roofline Autotuning,
//!   Metaheuristics & Combinatorial Search (A*, Beam, SA, PSO, DE, sep-CMA-ES, Nelder-Mead, 2-Opt, ACO, Tabu,
//!   Submodular, NSGA-II, GP-EI, UCB1), Frontier 2025–2027 Deep Learning & Compression/Inference Heuristics
//!   (MLA, Aux-Free MoE, Mamba-2, Gated DeltaNet, DiffAttn, Titans, Rectified Flow, DiT, KAN, GraphCast GNN,
//!   Wanda, 2:4 Sparsity, HAWQ, H2O KV, Early-Exit, MoD, PUCT MCTS, PCGrad, RRF), and Master `MetLm` Pipelines
//!   (`P056`..=`P100`, `P161`..=`P200` — 85 problems).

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

/// Execute all 200 problems (`P001`..=`P200`) in deterministic sequential order.
pub fn run_all_200_use_cases() -> Vec<UseCaseResult> {
    let mut all = Vec::with_capacity(200);
    all.extend(atmos_a::run_p001_to_p025());
    all.extend(atmos_b::run_p026_to_p055());
    all.extend(dl_systems::run_p056_to_p078());
    all.extend(frontier_dl::run_p079_to_p100());
    all.extend(atmos_c::run_p101_to_p130());
    all.extend(atmos_heuristics::run_p131_to_p160());
    all.extend(meta_compiler_heuristics::run_p161_to_p182());
    all.extend(frontier_heuristics::run_p183_to_p200());
    all
}

/// Execute and print the 200-problem suite (optionally filtered by substring on ID/category/title).
/// Returns `true` if all matching problems passed and at least one matched.
pub fn print_use_case_suite(filter: Option<&str>, verbose_rows: bool) -> bool {
    let t0 = Instant::now();
    let all = run_all_200_use_cases();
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
        "  rust-metml 200-Problem Use-Case Suite (Atmospheric, Heuristics & DL)"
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
            println!("  {:<36} : {:>2}/{:>2} PASSED", cat, ok, tot);
        }
    }

    let passed_count = matched.iter().filter(|r| r.passed).count();
    println!(
        "  Summary      : {}/{} PASSED in {:.1} ms (run with `--cases` for all 200 detailed rows)",
        passed_count,
        matched.len(),
        elapsed_ms
    );
    println!();
    !matched.is_empty() && passed_count == matched.len()
}

/// Export all 200 live-verified use cases into a structured Markdown reference catalog.
pub fn export_use_cases_markdown(path: &std::path::Path) -> std::io::Result<bool> {
    let results = run_all_200_use_cases();
    let all_ok = results.len() == 200 && results.iter().all(|r| r.passed);
    let mut md = String::with_capacity(64 * 1024);

    md.push_str("# `rust-metml` (MetML v0.6.0) — 대기과학·휴리스틱·최신 딥러닝 200대 활용 사례집 (`P001`–`P200`)\n\n");
    md.push_str("본 문서는 **`rust-metml` (외부 의존성 0개 순수 Rust 프레임워크, 전 크레이트 `metml-*` 통합)** 의 10개 크레이트 전 계층과 적대적 하드닝(v0.6.0)을 거친 **메타휴리스틱·탐색·컴파일러 오토튜닝·기상/딥러닝 휴리스틱 엔진**을 활용하여 실제 실행 및 수치 검증된 **200개 문제(`P001`–`P200`)** 의 카탈로그입니다.\n\n");
    md.push_str("- **대기과학 · 악기상 · 태풍/해양기후 · 수치예보 · 기상 휴리스틱 · AI 기상예보 (`P001`–`P055`, `P101`–`P160`, 총 115문제)**: 대기열역학, 20m RK2 CAPE/역전층 CIN, 습구온도, 경계층(Monin-Obukhov, Ri_g, 벌크 플럭스), 슈퍼셀(AGL Bunkers, SRH, EHI, STP), Bergeron-Findeisen, Marshall-Palmer, Chapman/Leighton 오존 광화학, 체감 열지수/WBGT, Fosberg 산불지수, Ellrod 항공난류/착빙, Holland/Emanuel/Dvorak 태풍, Lorenz-63 혼돈, ENSO 진동자, Stommel AMOC, Budyko 이력현상, Mann-Kendall/Sen 추세, SCS 유출/NSE/KGE, 적응형 CFL, RAW 필터, Gaspari-Cohn 국소화, Barnes 객관분석, 북·남반구 태풍/전선 추적 휴리스틱, TREC 레이더 광류 나우캐스팅, Analog Ensemble, A* 태풍 회피 기상항로, 부분모듈러 AWS 배치, 2-Opt/ACO/타부 관측망 경로, SA/PSO/DE/CMA-ES/NSGA-II/GP-EI/UCB1 물리모수 튜닝, PUCT MCTS 방재 계획, 다층 비선형 $SO(3)$/`GELU` `SfnoForecaster` & `MultiChannelSfno`, NetCDF-3(`UNLIMITED`) & WMO FM-92 GRIB2.\n");
    md.push_str("- **106-bit 수치 · SIMD HAL · 타입스테이트 · 컴파일러 오토튜닝 · 메타휴리스틱 · 프론티어 DL & 휴리스틱 (`P056`–`P100`, `P161`–`P200`, 총 85문제)**: Double-Double 106-bit 순서불변 합산, FP8/MXFP4/NF4/BitNet b1.58, Philox 난수, AVX-512F GEMM, 뷰 강등 4단계 팬텀 타입스테이트, LSD 기수정렬 CSR, Safetensors v1, 이원수 `Dual` JVP & `Tape` VJP, 레지스터 타일링 4대 GPU 코드젠, **Roofline 타일 오토튜너/Split-K/Swizzle/O(√L) 체크포인팅/피크 수명 스케줄링/시퀀스 버킷팅**, **A*/Beam/SA/PSO/DE/sep-CMA-ES/Nelder-Mead/2-Opt/ACO/Tabu/GA/NSGA-II/GP-EI/UCB1**, **DeepSeek Decoupled-RoPE MLA**, **Aux-Free MoE**, **Mamba-2 SSM**, **Gated DeltaNet**, **Differential Attention**, **Titans Memory**, **DiT AdaLN-Zero**, **비선형 Rectified Flow**, **Wanda & 2:4 구조적 희소성**, **HAWQ 혼합양자화**, **H2O KV 캐시 퇴거**, **엔트로피 Early-Exit**, **Mixture-of-Depths**, **Nucleus/Min-P/Beam/PUCT MCTS 추론**, **LR Range Finder**, **PCGrad**, **RRF 하이브리드 RAG**, **전 레이어 RoPE + PagedKV 한국어 BPE `MetLm`**, 및 **자율 기상-방재 마스터 파이프라인(`P200`)**.\n\n");

    md.push_str("## 실행 및 필터링 방법\n\n");
    md.push_str("```bash\n");
    md.push_str("# 200개 전체 활용 사례 상세 실행 및 검증\n");
    md.push_str("cargo run --release -p metml-cli -- --cases\n\n");
    md.push_str("# 카테고리 또는 키워드별 필터링 실행 (예: 휴리스틱, 태풍, MCTS, Wanda, P200)\n");
    md.push_str("cargo run --release -p metml-cli -- --cases 휴리스틱\n");
    md.push_str("cargo run --release -p metml-cli -- --cases 태풍\n");
    md.push_str("cargo run --release -p metml-cli -- --cases MCTS\n");
    md.push_str("cargo run --release -p metml-cli -- --cases P200\n\n");
    md.push_str("# 단위 테스트 게이트로 200문제 전수 검증 (디버그 & 릴리스)\n");
    md.push_str("cargo test -p metml-cli && cargo test --release -p metml-cli\n");
    md.push_str("```\n\n");

    md.push_str("## 분야별 구성 요약 (18개 도메인, 총 200문제)\n\n");
    md.push_str("| 도메인 카테고리 | 문제 범위 | 문항 수 | 핵심 사용 크레이트 및 모듈 |\n");
    md.push_str("| :--- | :---: | :---: | :--- |\n");
    md.push_str("| **1. 대기열역학·구름물리** | `P001`–`P010` | 10 | `metml-weather::thermo`, `metml-autograd::Dual`, `metml-core::repro` |\n");
    md.push_str("| **2. 대기역학·종관기상학** | `P011`–`P020` | 10 | `metml-weather::dynamics`, `metml-weather::physics`, `LatLonGrid` |\n");
    md.push_str("| **3. 수치예보 격자·SHT·KIM** | `P021`–`P030` | 10 | `metml-weather::sht`, `CubedSphereGrid`, `metml-tensor::CsrMatrix` |\n");
    md.push_str("| **4. 자료동화·앙상블·기상검증** | `P031`–`P040` | 10 | `metml-weather::assimilation`, `EnsembleSkillReport`, `metml-autograd::Tape` |\n");
    md.push_str("| **5. AI 기상예보·기후·환경** | `P041`–`P055` | 15 | `SfnoForecaster`, `MultiChannelSfno`, `io` (NetCDF-3/WMO-GRIB2), `metml-nn::frontier` |\n");
    md.push_str("| **6. 106-bit 수치·양자화·난수** | `P056`–`P063` | 8 | `metml-core` (`DoubleDouble`, `OnlineSoftmaxAcc`, `FP8`/`MXFP4`/`NF4`/`BitNet`, `Philox4x32`) |\n");
    md.push_str("| **7. 하드웨어 PAL/HAL·SIMD·AMP** | `P064`–`P070` | 7 | `metml-pal` (`AlignedBuffer`, `dlopen`), `metml-hal` (`AVX-512F`, `MemoryPool`, `AmpController`) |\n");
    md.push_str("| **8. 타입스테이트 텐서·희소행렬** | `P071`–`P078` | 8 | `metml-tensor` (`Unchecked`/`Finite`/`MaskSafe`/`Normalized`, `CooMatrix`, Safetensors v1) |\n");
    md.push_str("| **9. 자동미분·통합 타일 컴파일러** | `P079`–`P086` | 8 | `metml-autograd` (`Dual`, `Tape`, `GradientChecker`), `metml-ir` (`TileSchedule`, 4-GPU 코드젠) |\n");
    md.push_str("| **10. 최신 프론티어 DL·기상 LLM** | `P087`–`P100` | 14 | `metml-nn` (`MlaAttention`, `AuxFreeMoE`, `GatedDeltaNet`, `DiffAttn`, `Titans`, `DiT`, `DPO`/`SimPO`/`GRPO`, `Muon`, `MetLm`) |\n");
    md.push_str("| **11. 경계층·악기상·항공·산불** | `P101`–`P115` | 15 | `metml-weather::boundary_severe` (Monin-Obukhov, Bunkers/SRH/STP, Bergeron, FFWI, Ellrod CAT) |\n");
    md.push_str("| **12. 태풍·해양기후·수문·고급수치예보** | `P116`–`P130` | 15 | `metml-weather::climate_hydro` (Holland, Emanuel MPI, Dvorak, Lorenz-63, ENSO, AMOC, Gaspari-Cohn, Barnes) |\n");
    md.push_str("| **13. 기상 휴리스틱·관측망·항로계획** | `P131`–`P145` | 15 | `metml-weather::heuristics_met` (TC/전선 추적, TREC 광류, AnEn, A* 기상항로) + `metml-core::heuristics` |\n");
    md.push_str("| **14. AI-기상 하이브리드 의사결정** | `P146`–`P160` | 15 | `bayesian_optimize_1d_ei`, `Ucb1Bandit`, `mcts_puct_plan`, `beam_search_tree`, `SfnoForecaster`, `MetLm` |\n");
    md.push_str("| **15. 메타휴리스틱·조합최적화·탐색** | `P161`–`P172` | 12 | `metml-core::heuristics` (SA, sep-CMA-ES, PSO, DE, Nelder-Mead, 2-Opt, ACO, Tabu, GA, NSGA-II, A*, GP-EI, UCB1) |\n");
    md.push_str("| **16. 컴파일러 오토튜닝·메모리 휴리스틱** | `P173`–`P182` | 10 | `metml-ir::autotune` (Roofline 타일, Swizzle, Split-K, Peak-Liveness, O(√L) 체크포인팅, 시퀀스 버킷팅) |\n");
    md.push_str("| **17. 프론티어 DL 경량화·추론·학습 휴리스틱** | `P183`–`P194` | 12 | `metml-nn::heuristics_dl` (Wanda, 2:4 희소, HAWQ, H2O KV, Early-Exit, MoD, Nucleus/Min-P, Beam, PUCT MCTS, LR Finder) |\n");
    md.push_str("| **18. 차세대 기상-AI 에이전트·마스터 통합** | `P195`–`P200` | 6 | 커리큘럼 롤아웃, `PCGrad`, 적응형 추측 디코딩, `Titans` 서프라이즈 게이트, `RRF` RAG, `MetML v0.6` 자율방재 |\n");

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
    md.push_str("소스 구현 위치: [`crates/metml-cli/src/use_cases/`](../crates/metml-cli/src/use_cases/), [`crates/metml-core/src/heuristics.rs`](../crates/metml-core/src/heuristics.rs), [`crates/metml-ir/src/autotune.rs`](../crates/metml-ir/src/autotune.rs), [`crates/metml-nn/src/heuristics_dl.rs`](../crates/metml-nn/src/heuristics_dl.rs), [`crates/metml-weather/src/`](../crates/metml-weather/src/)\n");

    std::fs::write(path, md)?;
    Ok(all_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_200_use_cases_have_sequential_ids_and_pass() {
        let results = run_all_200_use_cases();
        assert_eq!(results.len(), 200, "expected exactly 200 use-case problems");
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
