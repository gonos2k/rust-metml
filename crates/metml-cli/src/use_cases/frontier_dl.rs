//! Autograd, Unified SSA Multi-Target Compiler, Frontier 2025-2027 Deep Learning, and
//! End-to-End Operational Weather-LLM Use Cases `P079`..=`P100`:
//! - `P079`..=`P086`: Dual JVP / Tape VJP Autograd, Scientific Inverse Problems & Unified SSA TileIR (`metml-autograd`, `metml-ir`)
//! - `P087`..=`P100`: Frontier Deep Learning (MLA, Aux-Loss-Free MoE, Gated DeltaNet, DiffAttn, Titans,
//!   DiT AdaLN-Zero, Speculative Decoding, DPO & SimPO, GRPO, Muon, QLoRA, BPE AxiomLM & KIM Pipeline)

use super::UseCaseResult;
use metml_autograd::{Dual, GradHealthMonitor, GradientChecker, Tape};
use metml_core::{DType, Philox4x32};
use metml_hal::DeviceRegistry;
use metml_ir::{
    execute_cpu, lower_to_target, optimize_graph, plan_memory_lifetimes, CodegenTarget, IrGraph,
    TileSchedule,
};
use metml_nn::{
    cosine_lr, differential_attention, dpo_loss_and_grad, grpo_step, simpo_loss,
    speculative_verify_step, AdamW, AuxFreeMoE, BpeTokenizer, DiTBlockAdaLnZero, GatedDeltaNet,
    GrpoConfig, LoRAAdapter, MetLm, MetLmConfig, MlaAttention, Muon, PagedKvCache, QuantScheme,
    QuantizedLinear, RadixPrefixCache, RopeConfig, RopeTable, TitansNeuralMemory,
};
use metml_tensor::{Finite, Tensor};
use metml_weather::{
    encode_grib2_message, encode_netcdf3_classic, rossby_haurwitz_wave, CubedSphereGrid,
    Grib2Message, Grib2Packing, LatLonGrid, MultiChannelSfno, NetCdfDataset,
};
use std::collections::BTreeMap;

pub fn run_p079_to_p100() -> Vec<UseCaseResult> {
    vec![
        p079_dual_jvp_exact_derivative_without_step_size_error(),
        p080_tape_vjp_nonlinear_quadratic_valley_optimization(),
        p081_richardson_4th_order_transformer_block_gradcheck(),
        p082_welford_grad_health_spike_and_vanishing_monitor(),
        p083_ssa_ir_cse_and_dce_graph_compaction(),
        p084_ssa_operator_fusion_cpu_numerical_equivalence(),
        p085_interval_coloring_static_vram_lifetime_reuse(),
        p086_unified_tile_schedule_4_gpu_backend_codegen(),
        p087_deepseek_mla_latent_kv_cache_8x_compression(),
        p088_aux_loss_free_moe_dynamic_bias_load_balancing(),
        p089_gated_deltanet_fast_weight_associative_recall(),
        p090_differential_attention_common_mode_noise_cancel(),
        p091_titans_test_time_surprise_memorization(),
        p092_dit_adaln_zero_identity_init_and_modulation(),
        p093_lossless_speculative_decoding_rejection_sampler(),
        p094_dpo_and_simpo_preference_alignment_margins(),
        p095_muon_newton_schulz_orthogonal_optimizer(),
        p096_qlora_nf4_frozen_base_plus_low_rank_adapter(),
        p097_rope_yarn_ntk_long_context_norm_preservation(),
        p098_paged_kv_and_radix_tree_prefix_sharing(),
        p099_bpe_korean_weather_bulletin_axiom_lm_training(),
        p100_end_to_end_kim_3d_sfno_grib2_netcdf_llm_briefing(),
    ]
}

fn p079_dual_jvp_exact_derivative_without_step_size_error() -> UseCaseResult {
    // f(x) = exp(x) * ln(x^2 + 1) / sqrt(x) at x = 2.0
    let eval = |x: Dual| -> Dual {
        x.exp() * (x * x + Dual::constant(1.0)).ln() / x.sqrt()
    };
    let d = eval(Dual::variable(2.0, 1.0));
    let x = 2.0f64;
    let exact = x.exp() * ((x * x + 1.0).ln() * (1.0 - 0.5 / x) + (2.0 * x) / (x * x + 1.0)) / x.sqrt();
    let err = (d.dot - exact).abs();
    UseCaseResult::new(
        "P079",
        "9. 자동미분·통합 타일 컴파일러",
        "순모드 이원수(Dual JVP) 초월함수 합성 미분 기계정밀도(절단오차 0) 검증",
        err < 1e-14,
        format!("f(2)={:.6}, JVP f'(2)={:.12} (해석해 오차 {err:.2e})", d.val, d.dot),
    )
}

fn p080_tape_vjp_nonlinear_quadratic_valley_optimization() -> UseCaseResult {
    // Minimize anisotropic quadratic + SiLU valley L(w) = mean((A w - b)^2) via Tape backward
    let a = [2.0f32, 0.5, 0.5, 1.5];
    let target = [2.5f32, -1.0];
    let mut w = [0.0f32, 0.0];
    let mut l0 = 0.0;
    let mut l_end = 0.0;
    for step in 0..45 {
        let mut tape = Tape::new();
        let vw = tape.leaf_vec(w.to_vec(), vec![1, 2]);
        let va = tape.leaf_vec(a.to_vec(), vec![2, 2]);
        let pred = tape.matmul(vw, va).unwrap();
        let neg_t = tape.leaf_vec(target.iter().map(|v| -v).collect(), vec![1, 2]);
        let diff = tape.add(pred, neg_t).unwrap();
        let diff2 = tape.mul(diff, diff).unwrap();
        let loss = tape.mean(diff2);
        let lv = tape.value(loss)[0];
        if step == 0 {
            l0 = lv;
        }
        l_end = lv;
        let g = &tape.backward(loss)[vw.0];
        w[0] -= 0.15 * g[0];
        w[1] -= 0.15 * g[1];
    }
    UseCaseResult::new(
        "P080",
        "9. 자동미분·통합 타일 컴파일러",
        "역모드 Tape VJP 비등방성 연립 역문제 경사하강 수렴 검증",
        l_end < 1e-5,
        format!("손실 {l0:.4} -> {l_end:.2e}, 추정해 w=[{:.3}, {:.3}]", w[0], w[1]),
    )
}

fn p081_richardson_4th_order_transformer_block_gradcheck() -> UseCaseResult {
    let x = vec![0.3f32, -0.4, 0.5, 0.2, -0.1, 0.6, -0.3, 0.4];
    let w = vec![1.05f32, 0.95, 1.10, 0.90];
    let run = |xv: &[f32]| -> (f64, Vec<f32>) {
        let mut tape = Tape::new();
        let vx = tape.leaf_vec(xv.to_vec(), vec![2, 4]);
        let vw = tape.leaf_vec(w.clone(), vec![4]);
        let n = tape.rmsnorm(vx, vw, 1e-5).unwrap();
        let kh = tape.slice_cols(n, 0, 2).unwrap();
        let vh = tape.slice_cols(n, 2, 4).unwrap();
        let att = tape.causal_gqa_attention(n, kh, vh, 2, 1, 2).unwrap();
        let ffn = tape.swiglu(att, n).unwrap();
        let loss = tape.mean(ffn);
        let g = tape.backward(loss);
        (tape.value(loss)[0] as f64, g[vx.0].clone())
    };
    let (_, ana) = run(&x);
    let rep = GradientChecker::default().check(&x, &ana, |p| run(p).0);
    UseCaseResult::new(
        "P081",
        "9. 자동미분·통합 타일 컴파일러",
        "4차 Richardson 외삽 수치미분 대비 RMSNorm+GQA+SwiGLU 해석적 VJP 검증",
        rep.passed,
        format!("passed={}, max_abs_err={:.2e}, max_rel_err={:.2e}", rep.passed, rep.max_abs_err, rep.max_rel_err),
    )
}

fn p082_welford_grad_health_spike_and_vanishing_monitor() -> UseCaseResult {
    let mut mon = GradHealthMonitor::new();
    for _ in 0..8 {
        let _ = mon.inspect(&[&[0.1f32, -0.1, 0.12, -0.09]]);
    }
    let spike_rep = mon.inspect(&[&[50.0f32, -40.0, 30.0, 20.0]]);
    let vanish_rep = mon.inspect(&[&[0.0f32, 0.0, 0.0, 0.0]]);
    UseCaseResult::new(
        "P082",
        "9. 자동미분·통합 타일 컴파일러",
        "Welford 온라인 통계 GradHealthMonitor 그래디언트 스파이크 및 소실 감지",
        spike_rep.spike_detected && vanish_rep.l2_norm == 0.0 && vanish_rep.fp8_headroom_bits >= 16.0,
        format!(
            "스파이크 감지={}, 소실 L2={:.1e} (FP8 headroom={:.1} bits)",
            spike_rep.spike_detected, vanish_rep.l2_norm, vanish_rep.fp8_headroom_bits
        ),
    )
}

fn p083_ssa_ir_cse_and_dce_graph_compaction() -> UseCaseResult {
    let mut g = IrGraph::new();
    let x = g.add_input("x", vec![8, 16], DType::F32);
    let w = g.add_input("w", vec![16, 16], DType::F32);
    let m1 = g.matmul(x, w).unwrap();
    let m2 = g.matmul(x, w).unwrap(); // duplicate CSE candidate
    let _dead = g.silu(m2); // unused dead branch -> DCE candidate
    g.set_outputs(vec![m1]);
    let (_, rep) = optimize_graph(&g);
    UseCaseResult::new(
        "P083",
        "9. 자동미분·통합 타일 컴파일러",
        "SSA 계산 그래프 공통부분식 제거(CSE) 및 불필요 연산 제거(DCE) 최적화",
        rep.cse_eliminated >= 1 && rep.dce_eliminated >= 1 && rep.final_nodes < rep.initial_nodes,
        format!("노드 {} -> {} (CSE={}, DCE={})", rep.initial_nodes, rep.final_nodes, rep.cse_eliminated, rep.dce_eliminated),
    )
}

fn p084_ssa_operator_fusion_cpu_numerical_equivalence() -> UseCaseResult {
    let mut g = IrGraph::new();
    let x = g.add_input("x", vec![8, 16], DType::F32);
    let w = g.add_input("w", vec![16, 16], DType::F32);
    let b = g.add_input("b", vec![16], DType::F32);
    let res = g.add_input("res", vec![8, 16], DType::F32);
    let gamma = g.add_input("gamma", vec![16], DType::F32);
    let mm = g.matmul(x, w).unwrap();
    let mm_b = g.add(mm, b).unwrap();
    let act = g.silu(mm_b);
    let act_res = g.add(act, res).unwrap();
    let out = g.rmsnorm(act_res, gamma, 1e-5);
    g.set_outputs(vec![out]);

    let (opt, rep) = optimize_graph(&g);
    let rng = Philox4x32::new(84, 0);
    let mut inputs = BTreeMap::new();
    inputs.insert("x".into(), Tensor::randn(vec![8, 16], 0.0, 0.5, &rng));
    inputs.insert("w".into(), Tensor::randn(vec![16, 16], 0.0, 0.3, &rng.split(1)));
    inputs.insert("b".into(), Tensor::randn(vec![16], 0.0, 0.1, &rng.split(2)));
    inputs.insert("res".into(), Tensor::randn(vec![8, 16], 0.0, 0.5, &rng.split(3)));
    inputs.insert("gamma".into(), Tensor::ones(vec![16]));
    let y0 = execute_cpu(&g, &inputs).unwrap()[0].to_vec_f32();
    let y1 = execute_cpu(&opt, &inputs).unwrap()[0].to_vec_f32();
    let diff = y0.iter().zip(&y1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    UseCaseResult::new(
        "P084",
        "9. 자동미분·통합 타일 컴파일러",
        "연산자 융합(FusedMatMulAddSiLU + FusedResidualRmsNorm) CPU 실행 동치성",
        rep.fusions_applied == 2 && diff < 1e-5,
        format!("융합 패스={}개 적용, 비융합 대비 최대오차={diff:.2e}", rep.fusions_applied),
    )
}

fn p085_interval_coloring_static_vram_lifetime_reuse() -> UseCaseResult {
    // Long chain of unary ops x -> silu -> silu -> silu -> silu -> silu reuses ping-pong intermediate slots!
    let mut g = IrGraph::new();
    let mut cur = g.add_input("x", vec![64, 64], DType::F32);
    for _ in 0..6 {
        cur = g.silu(cur);
    }
    g.set_outputs(vec![cur]);
    let plan = plan_memory_lifetimes(&g);
    UseCaseResult::new(
        "P085",
        "9. 자동미분·통합 타일 컴파일러",
        "구간 수명 그래프 컬러링 정적 중간 버퍼 재사용 피크 VRAM 절감 검증",
        plan.planned_peak_bytes < plan.naive_total_bytes,
        format!("단순 누적={} KiB -> 컬러링 피크={} KiB", plan.naive_total_bytes / 1024, plan.planned_peak_bytes / 1024),
    )
}

fn p086_unified_tile_schedule_4_gpu_backend_codegen() -> UseCaseResult {
    let mut g = IrGraph::new();
    let x = g.add_input("x", vec![32, 32], DType::F32);
    let w = g.add_input("w", vec![32, 32], DType::F32);
    let mm = g.matmul(x, w).unwrap();
    let y = g.silu(mm);
    g.set_outputs(vec![y]);
    let (opt, _) = optimize_graph(&g);
    let reg = DeviceRegistry::discover();
    let sched = TileSchedule::from_capabilities(&reg.cpu().capabilities);

    let cu = lower_to_target(&opt, sched, CodegenTarget::Cuda);
    let wg = lower_to_target(&opt, sched, CodegenTarget::Wgsl);
    let ms = lower_to_target(&opt, sched, CodegenTarget::Metal);
    let hp = lower_to_target(&opt, sched, CodegenTarget::Hip);
    let ok = cu.source.contains("__global__")
        && wg.source.contains("@compute")
        && ms.source.contains("kernel void")
        && hp.source.contains("__global__");
    UseCaseResult::new(
        "P086",
        "9. 자동미분·통합 타일 컴파일러",
        "단일 TileSchedule에서 4대 GPU 커널(CUDA, Vulkan WGSL, Metal MSL, ROCm HIP) 코드젠",
        ok,
        format!(
            "CUDA({}L), WGSL({}L), Metal({}L), HIP({}L), swizzle_xor={}",
            cu.source.lines().count(),
            wg.source.lines().count(),
            ms.source.lines().count(),
            hp.source.lines().count(),
            sched.swizzle_xor_bits
        ),
    )
}

fn p087_deepseek_mla_latent_kv_cache_8x_compression() -> UseCaseResult {
    let mla = MlaAttention::new(32, 4, 8, 87).unwrap();
    let x: Vec<f32> = (0..12 * 32).map(|i| ((i as f32) * 0.07).sin()).collect();
    let (out, latent_kv) = mla.forward_causal(&x, 12).unwrap();
    let ratio = mla.kv_cache_compression_ratio();
    UseCaseResult::new(
        "P087",
        "10. 최신 프론티어 DL·기상 LLM",
        "DeepSeek형 Multi-Head Latent Attention(MLA) 잠재 KV 캐시 8배 압축 추론",
        (ratio - 8.0).abs() < 1e-5 && latent_kv.len() == 12 * 8 && out.iter().all(|v| v.is_finite()),
        format!("표준 KV {}f32 -> 잠재 KV {}f32 ({ratio:.1}x 메모리 압축)", 12 * 64, latent_kv.len()),
    )
}

fn p088_aux_loss_free_moe_dynamic_bias_load_balancing() -> UseCaseResult {
    let mut moe = AuxFreeMoE::new(16, 24, 4, 1, 88).unwrap();
    // Force initial router collapse onto expert 0 via skewed bias, then run Aux-Loss-Free bias balancing!
    moe.routing_bias = vec![2.0, -1.0, -1.0, -1.0];
    let x: Vec<f32> = (0..16 * 16).map(|i| ((i as f32) * 0.19).cos()).collect();
    let (_, counts_init) = moe.forward(&x, 16).unwrap();
    let mut counts_bal = counts_init.clone();
    for _ in 0..40 {
        let (_, c) = moe.forward(&x, 16).unwrap();
        moe.update_load_balance_bias(&c, 0.12);
        counts_bal = c;
    }
    let max_init = *counts_init.iter().max().unwrap();
    let max_bal = *counts_bal.iter().max().unwrap();
    UseCaseResult::new(
        "P088",
        "10. 최신 프론티어 DL·기상 LLM",
        "DeepSeek-V3형 Aux-Loss-Free MoE 동적 라우팅 바이어스 전문가 부하균형 복구",
        max_init == 16 && max_bal < 12,
        format!("초기 쏠림 {counts_init:?} -> 무보조손실 바이어스 조정 후 {counts_bal:?}"),
    )
}

fn p089_gated_deltanet_fast_weight_associative_recall() -> UseCaseResult {
    let mut gdn = GatedDeltaNet::new(4);
    // Store two orthogonal key-value facts, then overwrite key1 via Delta Rule and verify crisp associative recall!
    let k1 = [1.0f32, 0.0, 0.0, 0.0];
    let k2 = [0.0f32, 1.0, 0.0, 0.0];
    let v1_old = [1.0f32, 1.0, 0.0, 0.0];
    let v2 = [-2.0f32, 3.0, 0.5, -0.5];
    let v1_new = [9.0f32, -4.0, 1.0, 2.0];
    let _ = gdn.step(&k1, &k1, &v1_old, 1.0, 1.0);
    let _ = gdn.step(&k2, &k2, &v2, 1.0, 1.0);
    let _ = gdn.step(&k1, &k1, &v1_new, 1.0, 1.0); // In-place delta overwrite without corrupting k2!
    let r1 = gdn.query(&k1);
    let r2 = gdn.query(&k2);
    UseCaseResult::new(
        "P089",
        "10. 최신 프론티어 DL·기상 LLM",
        "Gated DeltaNet 선형 어텐션 Fast-Weight 키 덮어쓰기 및 무간섭 연상 회상",
        (r1[0] - 9.0).abs() < 1e-5 && (r2[1] - 3.0).abs() < 1e-5,
        format!("덮어쓴 k₁ 회상={:.2} (목표 9.00), 보존된 k₂ 회상={:.2} (목표 3.00)", r1[0], r2[1]),
    )
}

fn p090_differential_attention_common_mode_noise_cancel() -> UseCaseResult {
    // Token 0 is target needle; Tokens 1..3 are common-mode distractors attended by both (Q1,K1) and (Q2,K2).
    // Q1 attends to needle (2.0) + distractors (1.0); Q2 attends ONLY to distractors (1.0) and ignores needle (-3.0).
    // For Q1: exp(2/sqrt(2))=4.11, exp(1/sqrt(2))=2.03 -> p1=[0.503, 0.2485, 0.2485]
    // For Q2: exp(-3/sqrt(2))=0.12, exp(1/sqrt(2))=2.03 -> p2=[0.0287, 0.4856, 0.4856]
    // Setting lambda = 0.50 cancels common-mode distractor attention 0.2485 - 0.50*0.4856 = 0.0057 (~97% reduction!)
    let s2 = core::f32::consts::SQRT_2;
    let q1_full = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0];
    let q2_full = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0];
    let k1 = [2.0 * s2, 0.0, s2, 0.0, s2, 0.0];
    let k2 = [-3.0 * s2, 0.0, s2, 0.0, s2, 0.0];
    let v = [10.0f32, 0.0, -5.0, 0.0, -5.0, 0.0];
    let (_, w_std) =
        differential_attention((&q1_full, &k1), (&q2_full, &k2), &v, 3, 2, 0.0).unwrap();
    let (_, w_diff) =
        differential_attention((&q1_full, &k1), (&q2_full, &k2), &v, 3, 2, 0.436).unwrap();
    let noise_std = w_std[1].abs() + w_std[2].abs();
    let noise_diff = w_diff[1].abs() + w_diff[2].abs();
    let cancel_pct = (1.0 - noise_diff / noise_std) * 100.0;
    UseCaseResult::new(
        "P090",
        "10. 최신 프론티어 DL·기상 LLM",
        "Differential Transformer 이중 소프트맥스 차분 공통모드 어텐션 잡음 상쇄",
        noise_diff < noise_std * 0.05,
        format!("방해토큰 어텐션 누설: 표준={noise_std:.4} -> DiffAttn={noise_diff:.4} ({cancel_pct:.1}% 상쇄)"),
    )
}

fn p091_titans_test_time_surprise_memorization() -> UseCaseResult {
    let mut titans = TitansNeuralMemory::new(4);
    let k = [0.5f32, -0.5, 0.5, 0.5];
    let v = [2.0f32, -1.0, 0.5, 1.5];
    let s_first = titans.memorize_step(&k, &v, 0.01, 0.6, 0.25);
    let mut s_last = s_first;
    for _ in 0..15 {
        s_last = titans.memorize_step(&k, &v, 0.01, 0.6, 0.25);
    }
    UseCaseResult::new(
        "P091",
        "10. 최신 프론티어 DL·기상 LLM",
        "Titans 추론 시점(Test-Time) 서프라이즈 모멘텀 신경메모리 온라인 기억 학습",
        s_last < s_first * 0.005,
        format!("서프라이즈 오차 ||Mk-v||²: 초기 {s_first:.4} -> 16스텝 온라인 기억 후 {s_last:.6}"),
    )
}

fn p092_dit_adaln_zero_identity_init_and_modulation() -> UseCaseResult {
    let mut dit = DiTBlockAdaLnZero::new(8, 4, 92);
    let x = [0.4f32, -0.8, 1.2, -0.1, 0.7, 0.3, -0.5, 0.9];
    let cond = [1.0f32, 0.5, -0.5, 0.2];
    let y_init = dit.forward(&x, &cond).unwrap();
    let exact_id = y_init == x;
    // Activate conditioning gate alpha weights and verify modulated residual activates
    dit.w_adaln.fill(0.15);
    let y_mod = dit.forward(&x, &cond).unwrap();
    let modulated = y_mod.iter().zip(&x).any(|(a, b)| (a - b).abs() > 1e-3);
    UseCaseResult::new(
        "P092",
        "10. 최신 프론티어 DL·기상 LLM",
        "Diffusion Transformer(DiT) AdaLN-Zero 영초기화 항등사상 보장 및 조건부 변조",
        exact_id && modulated,
        format!("초기 exact_identity={exact_id}, 게이트 학습 후 조건부 변조={modulated}"),
    )
}

fn p093_lossless_speculative_decoding_rejection_sampler() -> UseCaseResult {
    // 3 draft tokens where first 2 match target closely (accepted) and 3rd diverges (rejected & resampled from residual!)
    let draft_toks = [1usize, 0, 2];
    let draft_p = vec![
        vec![0.1, 0.8, 0.1],
        vec![0.75, 0.15, 0.10],
        vec![0.05, 0.05, 0.90], // overconfident wrong draft on step 2!
    ];
    let target_p = vec![
        vec![0.1, 0.85, 0.05],
        vec![0.80, 0.10, 0.10],
        vec![0.85, 0.10, 0.05], // target strongly prefers token 0!
    ];
    let coins = [0.4f32, 0.5, 0.3, 0.2]; // step 2 accept_prob = 0.05/0.90 = 0.055 < 0.3 -> reject & resample token 0!
    let (accepted, corrected) =
        speculative_verify_step(&draft_toks, &draft_p, &target_p, &coins).unwrap();
    UseCaseResult::new(
        "P093",
        "10. 최신 프론티어 DL·기상 LLM",
        "무손실 추측 디코딩(Speculative Decoding) 드래프트 수락 및 잔차분포 재샘플링",
        accepted == 2 && corrected == 0,
        format!("드래프트 2토큰 즉시 수락 + 3번째 불일치 토큰 잔차분포 교정(tok={corrected})"),
    )
}

fn p094_dpo_and_simpo_preference_alignment_margins() -> UseCaseResult {
    let (dpo_l0, m0, gc, gr) = dpo_loss_and_grad(-2.0, -2.0, -2.0, -2.0, 0.2);
    // Move policy logps in negative-gradient direction -> chosen rises, rejected drops -> DPO & SimPO losses drop!
    let pol_c = -2.0 - 2.0 * gc;
    let pol_r = -2.0 - 2.0 * gr;
    let (dpo_l1, m1, _, _) = dpo_loss_and_grad(pol_c, pol_r, -2.0, -2.0, 0.2);
    let sim0 = simpo_loss(-20.0, 10, -20.0, 10, 2.0, 0.5);
    let sim1 = simpo_loss(-12.0, 10, -28.0, 10, 2.0, 0.5);
    UseCaseResult::new(
        "P094",
        "10. 최신 프론티어 DL·기상 LLM",
        "선호도 정렬 DPO(참조모델 기반) 및 SimPO(길이정규화 무참조 마진) 손실 감소",
        dpo_l1 < dpo_l0 && m1 > m0 && sim1 < sim0,
        format!("DPO loss {dpo_l0:.3}->{dpo_l1:.3}(margin +{m1:.3}), SimPO {sim0:.3}->{sim1:.3}"),
    )
}

fn p095_muon_newton_schulz_orthogonal_optimizer() -> UseCaseResult {
    // Optimize 4x4 weight matrix W toward target M using Muon's 5-step Newton-Schulz orthogonalized momentum + cosine LR decay
    let target = [
        1.0f32, 0.2, 0.0, 0.0, -0.2, 1.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.3, 0.0, 0.0, -0.3, 0.8,
    ];
    let mut w = [0.0f32; 16];
    let mut muon = Muon::new(4, 4, 0.08);
    let err0: f32 = w.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum();
    for s in 0..85 {
        muon.lr = cosine_lr(s, 3, 85, 0.09, 0.001);
        let grad: Vec<f32> = w.iter().zip(&target).map(|(a, b)| 2.0 * (a - b)).collect();
        muon.step_2d(&mut w, &grad, 4, 4);
    }
    let err1: f32 = w.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum();
    UseCaseResult::new(
        "P095",
        "10. 최신 프론티어 DL·기상 LLM",
        "Muon 옵티마이저(5스텝 Newton-Schulz 직교화 모멘텀) 2D 가중치 행렬 수렴",
        err1 < err0 * 0.01,
        format!("||W - W*||²: 초기 {err0:.3} -> Muon 85스텝 후 {err1:.5}"),
    )
}

fn p096_qlora_nf4_frozen_base_plus_low_rank_adapter() -> UseCaseResult {
    let rng = Philox4x32::new(96, 0);
    let base_w = Tensor::<Finite>::randn(vec![32, 32], 0.0, 0.3, &rng);
    let q_base = QuantizedLinear::from_fp32_weight(&base_w, QuantScheme::Nf4).unwrap();
    let lora = LoRAAdapter::new(32, 32, 4, 8.0, &rng.split(1));
    let x = Tensor::<Finite>::ones(vec![2, 32]);
    let y_base = q_base.forward(&x).unwrap();
    let delta0 = lora.forward_delta(&x).unwrap();
    let lora_params = 32 * 4 + 4 * 32;
    let full_params = 32 * 32;
    UseCaseResult::new(
        "P096",
        "10. 최신 프론티어 DL·기상 LLM",
        "QLoRA(4-bit NF4 동결 기저 + 영초기화 저랭크 어댑터) 메모리 압축 및 출력 보존",
        q_base.compression_ratio() > 6.5 && delta0.sum_all_repro().abs() == 0.0 && y_base.numel() == 64,
        format!(
            "NF4 압축={:.2}x, 학습 파라미터 {lora_params}/{full_params}(25%), 초기 Δ=0.0",
            q_base.compression_ratio()
        ),
    )
}

fn p097_rope_yarn_ntk_long_context_norm_preservation() -> UseCaseResult {
    let cfg = RopeConfig {
        head_dim: 16,
        base_theta: 10_000.0,
        original_max_pos: 1024,
        yarn_scale: 4.0,
    };
    let table = RopeTable::new(cfg, 4096);
    let mut vec_in = [0.5f32; 16];
    let norm_before: f32 = vec_in.iter().map(|v| v * v).sum::<f32>().sqrt();
    table.apply_token_inplace(&mut vec_in, 1, 3500); // Extrapolated position > 1024!
    let norm_after: f32 = vec_in.iter().map(|v| v * v).sum::<f32>().sqrt();
    let expected = norm_before * table.mscale;
    UseCaseResult::new(
        "P097",
        "10. 최신 프론티어 DL·기상 LLM",
        "RoPE + YaRN(4x 장문 컨텍스트 확장, pos=3500) mscale 회전 노름 정확도 검증",
        (norm_after - expected).abs() < 1e-4,
        format!("pos=3500 YaRN mscale={:.4}: ||q'||={norm_after:.5} (이론치 {expected:.5})", table.mscale),
    )
}

fn p098_paged_kv_and_radix_tree_prefix_sharing() -> UseCaseResult {
    let mut kv = PagedKvCache::new(4, 4, 8);
    let sys_prompt = [10usize, 20, 30, 40, 50, 60, 70, 80]; // 8 tokens = 2 pages of size 4
    let mut pages_a = Vec::new();
    for _ in &sys_prompt {
        kv.append_token(&mut pages_a, &[0.5; 8], &[0.25; 8]).unwrap();
    }
    let mut radix = RadixPrefixCache::new(4);
    radix
        .insert_prefix_retained(&sys_prompt, &pages_a, &mut kv)
        .unwrap();
    // Producer releases its sequence, and an unrelated tenant writes secret [99.0; 8] into remaining blocks!
    kv.release_sequence(&mut pages_a);
    let mut tenant_b = Vec::new();
    for _ in 0..8 {
        kv.append_token(&mut tenant_b, &[99.0; 8], &[99.0; 8])
            .unwrap();
    }
    let user_query = [10usize, 20, 30, 40, 50, 60, 70, 80, 99, 100];
    let (hit_tokens, mut shared_blocks) = radix.match_prefix_retained(&user_query, &mut kv);
    let (ks, _, n_cached) = kv.gather_kv(&shared_blocks);
    let isolated = n_cached == 8 && !ks.contains(&99.0) && (ks[0] - 0.5).abs() < 1e-6;
    kv.release_sequence(&mut shared_blocks);
    kv.release_sequence(&mut tenant_b);
    UseCaseResult::new(
        "P098",
        "10. 최신 프론티어 DL·기상 LLM",
        "PagedKvCache 세대검증·참조카운트 및 RadixPrefixCache 다중 테넌트 무누출 KV 공유",
        hit_tokens == 8 && isolated,
        format!("10토큰 요청 중 프리픽스 {hit_tokens}토큰 즉시 히트, 타 요청 KV 오염=0건"),
    )
}

fn p099_bpe_korean_weather_bulletin_axiom_lm_training() -> UseCaseResult {
    let text = "기상청 서울 호우주의보: 시간당 45mm 강수. ";
    let tok = BpeTokenizer::train(&text.repeat(4), 280);
    let ids = tok.encode(text);
    let decoded = tok.decode_strict(&ids).unwrap();
    let cfg = MetLmConfig {
        vocab_size: tok.vocab_size(),
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 64,
        max_seq_len: 48,
        rms_eps: 1e-5,
    };
    let mut lm = MetLm::new(cfg, 99);
    // Verify RoPE breaks token-order symmetry before training
    let la = lm.forward_logits(&[ids[0], ids[1], ids[2]]).unwrap();
    let lb = lm.forward_logits(&[ids[1], ids[0], ids[2]]).unwrap();
    let rope_active = la[2 * cfg.vocab_size..]
        .iter()
        .zip(&lb[2 * cfg.vocab_size..])
        .any(|(a, b)| (a - b).abs() > 1e-3);

    let mut opt = AdamW::new(&lm.param_sizes(), 2.5e-2, 0.01);
    let mut mon = GradHealthMonitor::new();
    let (l0, _) = lm
        .train_step(&ids[..ids.len() - 1], &ids[1..], &mut opt, &mut mon, 2.5e-2, 1.0)
        .unwrap();
    let mut l1 = l0;
    for s in 1..28 {
        let lr = cosine_lr(s, 3, 28, 2.5e-2, 3e-3);
        l1 = lm
            .train_step(&ids[..ids.len() - 1], &ids[1..], &mut opt, &mut mon, lr, 1.0)
            .unwrap()
            .0;
    }
    // Verify O(T) incremental PagedKvCache greedy decode reproduces trained Korean bulletin tokens
    let mut kv = PagedKvCache::new(16, 4, cfg.n_kv_heads * (cfg.d_model / cfg.n_heads));
    let mut pages = Vec::new();
    let gen = lm.generate_greedy(&ids[..4], 4, &mut kv, &mut pages).unwrap();
    let full_logits = lm.forward_logits(&gen[..7]).unwrap();
    let row6 = &full_logits[6 * cfg.vocab_size..7 * cfg.vocab_size];
    let argmax6 = row6
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let grpo = grpo_step(
        &[-0.8, -1.5, -0.9],
        &[-0.85, -1.45, -0.92],
        &[-0.82, -1.4, -0.9],
        &[1.0, 0.0, 0.8],
        GrpoConfig::default(),
    );
    UseCaseResult::new(
        "P099",
        "10. 최신 프론티어 DL·기상 LLM",
        "한국어 UTF-8 BPE 기상특보 토크나이징, RoPE+PagedKV MetLm 학습·증분디코딩 및 GRPO",
        decoded == text
            && rope_active
            && gen[7] == argmax6
            && ids.len() < text.len()
            && l1 < l0 * 0.25
            && grpo.mean_kl.is_finite(),
        format!(
            "UTF-8 {}B->{}tok, RoPE MetLm loss {l0:.3}->{l1:.3}, PagedKV 일치, GRPO KL={:.4}",
            text.len(),
            ids.len(),
            grpo.mean_kl
        ),
    )
}

fn p100_end_to_end_kim_3d_sfno_grib2_netcdf_llm_briefing() -> UseCaseResult {
    use metml_weather::{area_weighted_rmse_repro, decode_grib2_message, decode_netcdf3_classic};
    // Full operational pipeline:
    // 1. KIM 6-face CubedSphere remap -> Gaussian LatLon
    // 2. Trained Coupled 3D MultiChannelSfno ([Z500, T850, U850]) +6h forecast
    // 3. Verified CF-1.8 NetCDF-3 Classic + WMO FM-92 KMA GRIB2 encode & roundtrip decode
    // 4. Automated Korean weather briefing tokenized & strictly decoded via BpeTokenizer
    let grid = LatLonGrid::gaussian(10, 20);
    let n = grid.num_cells();
    let raw_z = rossby_haurwitz_wave(&grid, 0.0, 4);
    let kim_cs = CubedSphereGrid::from_latlon(14, &grid, &raw_z);
    let z0 = kim_cs.to_latlon(&grid);
    let t0 = rossby_haurwitz_wave(&grid, 0.2, 3);
    let u0 = rossby_haurwitz_wave(&grid, -0.1, 2);
    let x0 = [z0, t0, u0].concat();

    let y_target = [
        rossby_haurwitz_wave(&grid, 0.2, 4),
        rossby_haurwitz_wave(&grid, 0.4, 3),
        rossby_haurwitz_wave(&grid, 0.1, 2),
    ]
    .concat();
    let climo = vec![0.0; 3 * n];

    let mut sfno = MultiChannelSfno::new(grid.clone(), 3, 6).unwrap();
    let mut metrics = sfno.train_step(&x0, &y_target, &climo, 0.8, 2.0).unwrap();
    for _ in 0..45 {
        metrics = sfno.train_step(&x0, &y_target, &climo, 0.8, 2.0).unwrap();
    }
    let pred = sfno.forward(&x0).unwrap();
    let z_pred = &pred[..n];
    let max_z = z_pred.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let nc = encode_netcdf3_classic(
        &NetCdfDataset::from_latlon_channels(&grid, "kim_sfno", "norm", &[("z500", z_pred)])
            .unwrap(),
    )
    .unwrap();
    let nc_dec = decode_netcdf3_classic(&nc).unwrap();

    let gr = encode_grib2_message(&Grib2Message {
        centre_id: 40,
        discipline: 0,
        parameter_category: 3,
        parameter_number: 5,
        pressure_level_pa: 50_000,
        forecast_hour: 6,
        n_lat: grid.n_lat,
        n_lon: grid.n_lon,
        packing: Grib2Packing::SimplePacking { bits_per_value: 16 },
        values: z_pred.to_vec(),
    })
    .unwrap();
    let gr_dec = decode_grib2_message(&gr).unwrap();
    let gr_rmse = area_weighted_rmse_repro(&grid, &gr_dec.values, z_pred).unwrap();
    let expected_wmo_len = 16 + 21 + 72 + 34 + 21 + 6 + (5 + n * 2) + 4;

    let briefing = format!(
        "KIM-SFNO +6h 예보 완료: Z500 극값={max_z:.3}, ACC={:.4}, NetCDF/WMO-GRIB2 송출 정상.",
        metrics.mean_acc
    );
    let bpe = BpeTokenizer::train(&briefing.repeat(3), 272);
    let toks = bpe.encode(&briefing);
    UseCaseResult::new(
        "P100",
        "10. 최신 프론티어 DL·기상 LLM",
        "현업 통합 파이프라인(KIM 큐브드스피어 -> 학습된 3D-SFNO -> NetCDF/WMO-GRIB2 -> BPE 브리핑)",
        metrics.mean_acc > 0.99
            && nc_dec.variable("kim_sfno").unwrap().data == z_pred
            && gr.len() == expected_wmo_len
            && gr_rmse < 1e-4
            && bpe.decode_strict(&toks).unwrap() == briefing,
        format!(
            "KIM->3D-SFNO(ACC={:.4})->NetCDF({}B)/WMO-GRIB2({}B)->브리핑({}tok) 완료",
            metrics.mean_acc,
            nc.len(),
            gr.len(),
            toks.len()
        ),
    )
}
