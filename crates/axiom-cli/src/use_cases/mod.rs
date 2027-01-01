//! 100 Executable & Self-Verifying Use-Case Problems (`P001`..=`P100`) spanning:
//! - Atmospheric Science, Synoptic Dynamics, NWP Grids/SHT/KIM, Data Assimilation, & AI-Weather (`P001`..=`P055`)
//! - 0-ULP Numerics, AVX-512F HAL, Typestate/Sparse Tensors, SSA Multi-Target Compiler,
//!   Frontier 2025-2027 Deep Learning (MLA, Aux-Free MoE, Mamba-2, Gated DeltaNet, DiffAttn, Titans,
//!   Rectified Flow, DiT AdaLN-Zero, KAN, GraphCast GNN, Patch ViT, Speculative Decoding, DPO/SimPO,
//!   GRPO, Muon, QLoRA), and End-to-End KIM Weather-LLM Integration (`P056`..=`P100`).

pub mod atmos_a;
pub mod atmos_b;
pub mod dl_systems;
pub mod frontier_dl;

use std::collections::BTreeMap;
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

/// Execute all 100 problems (`P001`..=`P100`) in deterministic order.
pub fn run_all_100_use_cases() -> Vec<UseCaseResult> {
    let mut all = Vec::with_capacity(100);
    all.extend(atmos_a::run_p001_to_p025());
    all.extend(atmos_b::run_p026_to_p055());
    all.extend(dl_systems::run_p056_to_p078());
    all.extend(frontier_dl::run_p079_to_p100());
    all
}

/// Execute and print the 100-problem suite (optionally filtered by substring on ID/category/title).
/// Returns `true` if all matching problems passed and at least one matched.
pub fn print_use_case_suite(filter: Option<&str>, verbose_rows: bool) -> bool {
    let t0 = Instant::now();
    let all = run_all_100_use_cases();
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
        "  rust-metml 100-Problem Use-Case Suite (Atmospheric Science & Frontier DL)"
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
        let mut by_cat: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for r in &matched {
            let entry = by_cat.entry(r.category).or_insert((0, 0));
            if r.passed {
                entry.0 += 1;
            }
            entry.1 += 1;
        }
        for (cat, (ok, tot)) in by_cat {
            println!("  {:<32} : {:>2}/{:>2} PASSED", cat, ok, tot);
        }
    }

    let passed_count = matched.iter().filter(|r| r.passed).count();
    println!(
        "  Summary      : {}/{} PASSED in {:.1} ms (run with `--cases` for all 100 detailed rows)",
        passed_count,
        matched.len(),
        elapsed_ms
    );
    println!();
    !matched.is_empty() && passed_count == matched.len()
}

/// Export all 100 live-verified use cases into a structured Markdown reference catalog.
pub fn export_use_cases_markdown(path: &std::path::Path) -> std::io::Result<bool> {
    let results = run_all_100_use_cases();
    let all_ok = results.len() == 100 && results.iter().all(|r| r.passed);
    let mut md = String::with_capacity(32 * 1024);

    md.push_str("# `rust-metml` (MetML v0.4) — 대기과학 및 최신 딥러닝 100대 활용 사례집 (`P001`–`P100`)\n\n");
    md.push_str("본 문서는 **`rust-metml` (외부 의존성 0개 순수 Rust 프레임워크)** 의 10개 크레이트 전 계층을 활용하여 실제 실행 및 수치 검증된 **100개 문제(`P001`–`P100`)** 의 카탈로그입니다.\n\n");
    md.push_str("- **대기과학 · 수치예보 · 자료동화 · 기후 · AI 기상예보 (`P001`–`P055`, 55문제)**: 대기열역학, 구름미세물리, CAPE/CIN, 습구온도, 지균풍/온도풍/경도풍, 에르텔 위치와도(PV), Eady 경압불안정, 에크만 나선, SHT 구면조화변환, KIM 6면 큐브드스피어, 반라그랑주 이류, 희소 헬름홀츠 CG 솔버, WMO 면적가중 RMSE/ACC/CRPS, 최적내삽법(OI), 3D-Var 자동미분 동화, 칼만/앙상블칼만필터(EnKF), 1D/3D `MultiChannelSfno`, Rectified Flow 기상 다운스케일링, GraphCast형 메쉬 GNN, ClimaX/Aurora 2D 패치 ViT, Mamba-2 AWS 돌풍 추적, KAN 포화수증기압 법칙 학습, NetCDF-3 & KMA GRIB2 아카이빙.\n");
    md.push_str("- **0-ULP 수치해석 · SIMD HAL · 타입스테이트 · 타일 컴파일러 · 최신 프론티어 딥러닝 (`P056`–`P100`, 45문제)**: Double-Double 0-ULP, FP8/MXFP4/NF4/BitNet b1.58, Philox 병렬 난수, AVX-512F 멀티스레드 GEMM, AMP GradScaler, 4단계 팬텀 타입스테이트(`Unchecked -> Finite -> MaskSafe -> Normalized`), LSD 기수정렬 희소 CSR, Zero-Pickle Safetensors, 이원수 `Dual` JVP & `Tape` VJP, 4대 GPU(CUDA/WGSL/Metal/HIP) 타일 코드젠, **DeepSeek MLA**, **Aux-Loss-Free MoE**, **Mamba-2 Selective SSM**, **Gated DeltaNet**, **Differential Attention**, **Titans Test-Time Memory**, **DiT AdaLN-Zero**, **Speculative Decoding**, **DPO & SimPO**, **GRPO**, **Muon (Newton-Schulz)**, **QLoRA**, **RoPE+YaRN**, **PagedKV & RadixPrefixCache**, **한국어 BPE `MetLm`**, 그리고 **KIM → 3D-SFNO → NetCDF/GRIB2 → BPE 예보 브리핑 종단간 통합 파이프라인**.\n\n");

    md.push_str("## 실행 및 필터링 방법\n\n");
    md.push_str("```bash\n");
    md.push_str("# 100개 전체 활용 사례 상세 실행 및 검증\n");
    md.push_str("cargo run --release -p axiom-cli -- --cases\n\n");
    md.push_str("# 카테고리 또는 키워드별 필터링 실행 (예: 대기열역학, SFNO, MLA, P006)\n");
    md.push_str("cargo run --release -p axiom-cli -- --cases 대기열역학\n");
    md.push_str("cargo run --release -p axiom-cli -- --cases 프론티어\n");
    md.push_str("cargo run --release -p axiom-cli -- --cases P100\n\n");
    md.push_str("# 단위 테스트 게이트로 100문제 전수 검증\n");
    md.push_str("cargo test --release -p axiom-cli\n");
    md.push_str("```\n\n");

    md.push_str("## 분야별 구성 요약 (10개 도메인, 총 100문제)\n\n");
    md.push_str("| 도메인 카테고리 | 문제 범위 | 문항 수 | 핵심 사용 크레이트 및 모듈 |\n");
    md.push_str("| :--- | :---: | :---: | :--- |\n");
    md.push_str("| **1. 대기열역학·구름물리** | `P001`–`P010` | 10 | `metml-weather::thermo`, `axiom-autograd::Dual`, `axiom-core::repro` |\n");
    md.push_str("| **2. 대기역학·종관기상학** | `P011`–`P020` | 10 | `metml-weather::dynamics`, `metml-weather::physics`, `LatLonGrid` |\n");
    md.push_str("| **3. 수치예보 격자·SHT·KIM** | `P021`–`P030` | 10 | `metml-weather::sht`, `CubedSphereGrid`, `axiom-tensor::CsrMatrix` |\n");
    md.push_str("| **4. 자료동화·앙상블·기상검증** | `P031`–`P040` | 10 | `metml-weather::assimilation`, `EnsembleSkillReport`, `axiom-autograd::Tape` |\n");
    md.push_str("| **5. AI 기상예보·기후·환경** | `P041`–`P055` | 15 | `SfnoForecaster`, `MultiChannelSfno`, `io` (NetCDF-3/GRIB2), `axiom-nn::frontier` |\n");
    md.push_str("| **6. 0-ULP 수치·양자화·난수** | `P056`–`P063` | 8 | `axiom-core` (`DoubleDouble`, `OnlineSoftmaxAcc`, `FP8`/`MXFP4`/`NF4`/`BitNet`, `Philox4x32`) |\n");
    md.push_str("| **7. 하드웨어 PAL/HAL·SIMD·AMP** | `P064`–`P070` | 7 | `axiom-pal` (`AlignedBuffer`, `dlopen`), `axiom-hal` (`AVX-512F`, `MemoryPool`, `AmpController`) |\n");
    md.push_str("| **8. 타입스테이트 텐서·희소행렬** | `P071`–`P078` | 8 | `axiom-tensor` (`Unchecked`/`Finite`/`MaskSafe`/`Normalized`, `CooMatrix`, Safetensors v1) |\n");
    md.push_str("| **9. 자동미분·통합 타일 컴파일러** | `P079`–`P086` | 8 | `axiom-autograd` (`Dual`, `Tape`, `GradientChecker`), `axiom-ir` (`TileSchedule`, 4-GPU 코드젠) |\n");
    md.push_str("| **10. 최신 프론티어 DL·기상 LLM** | `P087`–`P100` | 14 | `axiom-nn` (`MlaAttention`, `AuxFreeMoE`, `GatedDeltaNet`, `DiffAttn`, `Titans`, `DiT`, `DPO`/`SimPO`/`GRPO`, `Muon`, `MetLm`) |\n");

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
    md.push_str("소스 구현 위치: [`crates/axiom-cli/src/use_cases/`](../crates/axiom-cli/src/use_cases/), [`crates/metml-weather/src/`](../crates/metml-weather/src/), [`crates/axiom-nn/src/frontier.rs`](../crates/axiom-nn/src/frontier.rs)\n");

    std::fs::write(path, md)?;
    Ok(all_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_100_use_cases_have_sequential_ids_and_pass() {
        let results = run_all_100_use_cases();
        assert_eq!(results.len(), 100, "expected exactly 100 use-case problems");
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
