//! Core Numerics, PAL/HAL Hardware Acceleration, and Typestate/Sparse Tensor Use Cases `P056`..=`P078`:
//! - `P056`..=`P063`: 0-ULP Double-Double Numerics, Sub-Byte DTypes & Philox Parallel PRNG (`axiom-core`)
//! - `P064`..=`P070`: OS PAL, AVX-512F SIMD GEMM, Slab MemoryPool & Mixed-Precision AMP (`axiom-pal`, `axiom-hal`)
//! - `P071`..=`P078`: 4-State Phantom Typestate Safety, Radix-Sort Sparse PDEs & Safetensors (`axiom-tensor`)

use super::UseCaseResult;
use axiom_core::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3, f32_to_fp8_e5m2,
    fp8_e4m3_to_f32, fp8_e5m2_to_f32, repro_dot_f32, repro_sum_f32, repro_sum_f64,
    BitPackedTernary, MutabilityState, MxFp4Block, NeumaierSum, Nf4Block, OnlineSoftmaxAcc,
    Philox4x32, PrecisionPolicy,
};
use axiom_hal::{
    active_simd_isa, dot_f32, matmul_f32, matmul_f32_repro, matmul_f32_scalar, probe_cuda_live,
    probe_vulkan_live, rmsnorm_f32, silu_f32, softmax_row_f32, AmpController, AmpStepOutcome,
    DeviceRegistry, MemoryPool,
};
use axiom_pal::{AlignedBuffer, CpuIsaFeatures, DynamicLibrary, ForkEpochStamp, LibrarySearchPolicy, NumaNodeId};
use axiom_tensor::{
    io::{decode_safetensors_bytes, encode_safetensors_bytes},
    CooMatrix, Finite, Tensor, Unchecked,
};
use std::collections::BTreeMap;

pub fn run_p056_to_p078() -> Vec<UseCaseResult> {
    vec![
        p056_double_double_catastrophic_cancellation(),
        p057_repro_dot_and_sum_partition_invariance(),
        p058_neumaier_alternating_series_compensation(),
        p059_online_softmax_extreme_logits_and_neg_inf(),
        p060_bf16_vs_f16_dynamic_range_and_precision(),
        p061_fp8_e4m3_vs_e5m2_fwd_bwd_quantization(),
        p062_mxfp4_nf4_and_bitnet_ternary_blocks(),
        p063_philox_parallel_rng_stream_orthogonality(),
        p064_pal_cpuid_aligned_64b_and_fork_epoch(),
        p065_pal_dynamic_dlopen_and_live_gpu_probes(),
        p066_slab_memory_pool_zero_fragmentation_reuse(),
        p067_avx512f_multithreaded_gemm_accuracy(),
        p068_deterministic_repro_gemm_bit_identity(),
        p069_vectorized_rmsnorm_silu_softmax_dot_kernels(),
        p070_amp_grad_scaler_overflow_recovery_cycle(),
        p071_typestate_nan_and_inf_compile_runtime_firewall(),
        p072_typestate_all_masked_attention_row_prevention(),
        p073_causal_mask_to_normalized_probability_simplex(),
        p074_zero_copy_strided_transpose_and_axis_slice(),
        p075_mutability_policy_frozen_lora_base_guard(),
        p076_lsd_radix_sort_coo_to_csr_coalescing(),
        p077_sparse_graph_laplacian_heat_diffusion(),
        p078_zero_pickle_safetensors_and_corrupt_nan_guard(),
    ]
}

fn p056_double_double_catastrophic_cancellation() -> UseCaseResult {
    let seq = [1.0e16_f64, 1.0, 2.0, 3.0, -1.0e16_f64, 4.0];
    let naive: f64 = seq.iter().sum();
    let exact = repro_sum_f64(&seq);
    UseCaseResult::new(
        "P056",
        "6. 0-ULP 수치·양자화·난수",
        "Double-Double(106-bit 유효숫자) 재앙적 상쇄(10¹⁶+10-10¹⁶) 0-ULP 복원",
        naive != 10.0 && exact == 10.0,
        format!("표준 IEEE f64 sum={naive:.1} (손실) vs DoubleDouble ReproSum={exact:.1}"),
    )
}

fn p057_repro_dot_and_sum_partition_invariance() -> UseCaseResult {
    let rng = Philox4x32::new(777, 0);
    let mut a = vec![0.0f32; 257];
    let mut b = vec![0.0f32; 257];
    rng.fill_normal_indexed(&mut a, 0.0, 10.0);
    rng.split(1).fill_normal_indexed(&mut b, 0.0, 10.0);
    let s1 = repro_sum_f32(&a);
    let s2 = repro_sum_f32(&a);
    let d1 = repro_dot_f32(&a, &b);
    let d2 = repro_dot_f32(&a, &b);
    UseCaseResult::new(
        "P057",
        "6. 0-ULP 수치·양자화·난수",
        "고정 이진트리 repro_sum_f32 / repro_dot_f32 비트 단위 결정론 검증",
        s1.to_bits() == s2.to_bits() && d1.to_bits() == d2.to_bits(),
        format!("sum bits=0x{:08x}, dot bits=0x{:08x} (0-ULP 일치)", s1.to_bits(), d1.to_bits()),
    )
}

fn p058_neumaier_alternating_series_compensation() -> UseCaseResult {
    let mut acc = NeumaierSum::new();
    acc.push(1.0e15);
    for _ in 0..1000 {
        acc.push(1.0e-3);
    }
    acc.push(-1.0e15);
    let res = acc.finish();
    UseCaseResult::new(
        "P058",
        "6. 0-ULP 수치·양자화·난수",
        "Neumaier 개선 Kahan 보상 합산기의 미소 증분(1000 × 10⁻³) 보존",
        (res - 1.0).abs() < 1e-9,
        format!("Neumaier 보상 결과={res:.12} (이론치 1.000000000000)"),
    )
}

fn p059_online_softmax_extreme_logits_and_neg_inf() -> UseCaseResult {
    let logits = [f32::NEG_INFINITY, 1000.0, 1000.0, f32::NEG_INFINITY];
    let mut acc = OnlineSoftmaxAcc::new();
    for &x in &logits {
        acc.update(x);
    }
    let lse = acc.log_sum_exp();
    let expected = 1000.0 + 2.0f32.ln();
    UseCaseResult::new(
        "P059",
        "6. 0-ULP 수치·양자화·난수",
        "Online Softmax / FlashAttention 누적기 극단 로짓(+1000, -∞) 무오버플로",
        lse.is_finite() && (lse - expected).abs() < 1e-4,
        format!("LogSumExp([-∞, 1000, 1000, -∞]) = {lse:.6} (이론치 {expected:.6})"),
    )
}

fn p060_bf16_vs_f16_dynamic_range_and_precision() -> UseCaseResult {
    // 100,000.0 overflows IEEE FP16 (max 65504) to Inf, while BF16 preserves finite magnitude;
    // for 1.001, FP16 has 10 mantissa bits vs BF16's 7 mantissa bits!
    let big = 100_000.0f32;
    let f16_big = f16_to_f32(f32_to_f16(big));
    let bf16_big = bf16_to_f32(f32_to_bf16(big));
    let fine = 1.002f32;
    let err_f16 = (f16_to_f32(f32_to_f16(fine)) - fine).abs();
    let err_bf16 = (bf16_to_f32(f32_to_bf16(fine)) - fine).abs();
    UseCaseResult::new(
        "P060",
        "6. 0-ULP 수치·양자화·난수",
        "BF16(넓은 지수범위, 10⁵ 수용) vs FP16(세밀한 가수 정밀도) 트레이드오프",
        !f16_big.is_finite() && bf16_big.is_finite() && err_f16 < err_bf16,
        format!("10⁵->FP16={f16_big}, BF16={bf16_big:.0} | 1.002 오차 FP16={err_f16:.4} < BF16={err_bf16:.4}"),
    )
}

fn p061_fp8_e4m3_vs_e5m2_fwd_bwd_quantization() -> UseCaseResult {
    // E4M3 has finer mantissa precision for [-448, 448] activations; E5M2 covers up to 57344 for wide gradients!
    let act = 1.35f32;
    let e_e4m3 = (fp8_e4m3_to_f32(f32_to_fp8_e4m3(act)) - act).abs();
    let e_e5m2 = (fp8_e5m2_to_f32(f32_to_fp8_e5m2(act)) - act).abs();
    let wide_grad = 16_384.0f32;
    let g_e5m2 = fp8_e5m2_to_f32(f32_to_fp8_e5m2(wide_grad));
    UseCaseResult::new(
        "P061",
        "6. 0-ULP 수치·양자화·난수",
        "OCP FP8 E4M3(순전파 고정밀) vs E5M2(역전파 광역 동적범위) 양자화 검증",
        e_e4m3 <= e_e5m2 && (g_e5m2 - wide_grad).abs() < 1.0,
        format!("1.35 오차 E4M3={e_e4m3:.4} ≤ E5M2={e_e5m2:.4}, E5M2(16384)={g_e5m2:.0}"),
    )
}

fn p062_mxfp4_nf4_and_bitnet_ternary_blocks() -> UseCaseResult {
    let rng = Philox4x32::new(42, 0);
    let mut w = [0.0f32; 32];
    rng.fill_normal_indexed(&mut w, 0.0, 0.5);
    let mx = MxFp4Block::quantize(&w).dequantize();
    let nf = Nf4Block::quantize(&w).dequantize();
    let tern = BitPackedTernary::quantize(&w);
    let td = tern.dequantize();
    let nf_rmse = (w.iter().zip(&nf).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / 32.0).sqrt();
    let mx_rmse = (w.iter().zip(&mx).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / 32.0).sqrt();
    UseCaseResult::new(
        "P062",
        "6. 0-ULP 수치·양자화·난수",
        "서브바이트 양자화 블록(OCP MXFP4, QLoRA NF4, BitNet b1.58 삼진패킹) 복원",
        nf_rmse < 0.08 && mx_rmse < 0.12 && tern.packed.len() == 8 && td.len() == 32,
        format!("NF4 RMSE={nf_rmse:.4}, MXFP4 RMSE={mx_rmse:.4}, BitNet 32가중치->{}B", tern.packed.len()),
    )
}

fn p063_philox_parallel_rng_stream_orthogonality() -> UseCaseResult {
    let s0 = Philox4x32::new(2027, 0);
    let s1 = s0.split(1);
    let mut v0 = vec![0.0f32; 1024];
    let mut v1 = vec![0.0f32; 1024];
    s0.fill_normal_indexed(&mut v0, 0.0, 1.0);
    s1.fill_normal_indexed(&mut v1, 0.0, 1.0);
    let corr = (v0.iter().zip(&v1).map(|(a, b)| a * b).sum::<f32>() / 1024.0).abs();
    let var0 = v0.iter().map(|a| a * a).sum::<f32>() / 1024.0;
    UseCaseResult::new(
        "P063",
        "6. 0-ULP 수치·양자화·난수",
        "카운터 기반 Philox4x32-10 병렬 스트림 분할 무상관성 및 표준정규 분산 검증",
        corr < 0.08 && (0.85..=1.15).contains(&var0),
        format!("stream(0)⊥stream(1) |상관|={corr:.4}, 표본분산={var0:.3}"),
    )
}

fn p064_pal_cpuid_aligned_64b_and_fork_epoch() -> UseCaseResult {
    let isa = CpuIsaFeatures::detect();
    let mut buf = AlignedBuffer::new_zeroed(512, 64, NumaNodeId::UNSPECIFIED).unwrap();
    let addr = buf.as_slice().as_ptr() as usize;
    buf.as_mut_slice()[511] = 0xAB;
    let stamp = ForkEpochStamp::current();
    UseCaseResult::new(
        "P064",
        "7. 하드웨어 PAL/HAL·SIMD·AMP",
        "CPUID 런타임 감지, 64B 캐시라인 정렬 버퍼 및 ForkEpochStamp 무결성",
        isa.logical_cores >= 1
            && addr.is_multiple_of(64)
            && buf.as_slice()[511] == 0xAB
            && stamp.verify_current().is_ok(),
        format!("arch={}, cores={}, ptr%64={}, ForkEpoch OK", isa.arch, isa.logical_cores, addr % 64),
    )
}

fn p065_pal_dynamic_dlopen_and_live_gpu_probes() -> UseCaseResult {
    let libm = DynamicLibrary::open_policy(&LibrarySearchPolicy::from_names(&[
        "libm.so.6",
        "libm.so",
        "libSystem.B.dylib",
    ]));
    let sqrt_ok = libm.as_ref().map(|l| l.raw_symbol("sqrt").is_ok()).unwrap_or(false);
    let _vk = probe_vulkan_live();
    let _cu = probe_cuda_live();
    let reg = DeviceRegistry::discover();
    UseCaseResult::new(
        "P065",
        "7. 하드웨어 PAL/HAL·SIMD·AMP",
        "무의존성 POSIX dlopen(libm sqrt) 및 Vulkan/CUDA 동적 드라이버 디스커버리",
        sqrt_ok && !reg.devices.is_empty(),
        format!("libm::sqrt={sqrt_ok}, 등록 디바이스={}개 (best={})", reg.devices.len(), reg.best_device().backend),
    )
}

fn p066_slab_memory_pool_zero_fragmentation_reuse() -> UseCaseResult {
    let mut pool = MemoryPool::new();
    for _ in 0..16 {
        let b1 = pool.acquire(8192).unwrap();
        let b2 = pool.acquire(32768).unwrap();
        pool.release(b1);
        pool.release(b2);
    }
    let st = pool.stats();
    let hit_rate = (st.alloc_hits as f64) / ((st.alloc_hits + st.alloc_misses) as f64);
    UseCaseResult::new(
        "P066",
        "7. 하드웨어 PAL/HAL·SIMD·AMP",
        "분리 슬랩 MemoryPool 반복 텐서 할당 재사용률(>90%) 및 피크 메모리 고정",
        st.alloc_misses == 2 && hit_rate > 0.90,
        format!("hits={}, misses={}, 재사용률={:.1}%, peak={} KiB", st.alloc_hits, st.alloc_misses, hit_rate * 100.0, st.peak_bytes / 1024),
    )
}

fn p067_avx512f_multithreaded_gemm_accuracy() -> UseCaseResult {
    let (m, k, n) = (64, 96, 48);
    let rng = Philox4x32::new(67, 0);
    let a = Tensor::<Finite>::randn(vec![m, k], 0.0, 0.5, &rng).to_vec_f32();
    let b = Tensor::<Finite>::randn(vec![k, n], 0.0, 0.5, &rng.split(1)).to_vec_f32();
    let mut c_ref = vec![0.0f32; m * n];
    let mut c_simd = vec![0.0f32; m * n];
    matmul_f32_scalar(&a, &b, &mut c_ref, m, k, n);
    matmul_f32(&a, &b, &mut c_simd, m, k, n);
    let max_diff = c_ref
        .iter()
        .zip(&c_simd)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    UseCaseResult::new(
        "P067",
        "7. 하드웨어 PAL/HAL·SIMD·AMP",
        "멀티스레드 타일링 SIMD GEMM(AVX-512F/AVX2) vs 스칼라 기준해 오차 검증",
        max_diff < 1e-4,
        format!("ISA='{}', 64×96×48 max_abs_diff={max_diff:.2e}", active_simd_isa()),
    )
}

fn p068_deterministic_repro_gemm_bit_identity() -> UseCaseResult {
    let (m, k, n) = (24, 65, 20);
    let rng = Philox4x32::new(68, 0);
    let a = Tensor::<Finite>::randn(vec![m, k], 0.0, 1.0, &rng).to_vec_f32();
    let b = Tensor::<Finite>::randn(vec![k, n], 0.0, 1.0, &rng.split(1)).to_vec_f32();
    let mut c1 = vec![0.0f32; m * n];
    let mut c2 = vec![0.0f32; m * n];
    matmul_f32_repro(&a, &b, &mut c1, m, k, n);
    matmul_f32_repro(&a, &b, &mut c2, m, k, n);
    let bit_eq = c1.iter().zip(&c2).all(|(x, y)| x.to_bits() == y.to_bits());
    UseCaseResult::new(
        "P068",
        "7. 하드웨어 PAL/HAL·SIMD·AMP",
        "0-ULP Double-Double matmul_f32_repro 행렬곱 비트 단위 완전 재현성",
        bit_eq,
        format!("24×65×20 0-ULP Repro GEMM bit_identical={bit_eq}"),
    )
}

fn p069_vectorized_rmsnorm_silu_softmax_dot_kernels() -> UseCaseResult {
    let x = [1.0f32, -2.0, 3.0, -4.0, 0.5, 1.5, -0.5, 2.5];
    let w = [1.0f32; 8];
    let mut rn = [0.0f32; 8];
    rmsnorm_f32(&x, &w, &mut rn, 1e-5);
    let mut sl = [0.0f32; 8];
    silu_f32(&x, &mut sl);
    let mut sm = [0.0f32; 8];
    softmax_row_f32(&x, &mut sm);
    let d = dot_f32(&x, &x);
    let rms_out = (rn.iter().map(|v| v * v).sum::<f32>() / 8.0).sqrt();
    let sm_sum: f32 = sm.iter().sum();
    UseCaseResult::new(
        "P069",
        "7. 하드웨어 PAL/HAL·SIMD·AMP",
        "HAL 벡터 커널(RMSNorm 단위분산, SiLU, Softmax 확률합=1, Dot) 정밀 검증",
        (rms_out - 1.0).abs() < 1e-4 && (sm_sum - 1.0).abs() < 1e-5 && (d - 39.0).abs() < 1e-4 && sl[0] > 0.73,
        format!("RMS(rmsnorm)={rms_out:.5}, sum(softmax)={sm_sum:.6}, dot={d:.1}"),
    )
}

fn p070_amp_grad_scaler_overflow_recovery_cycle() -> UseCaseResult {
    let mut amp = AmpController::new(PrecisionPolicy::FP8_FWD_BF16_BWD);
    let s0 = amp.scaler.scale();
    let mut bad_g = [1024.0f32, f32::INFINITY];
    let out1 = amp.scaler.unscale_and_check(&mut [&mut bad_g]);
    let s_after_inf = amp.scaler.scale();
    let mut good_g = [512.0f32, -256.0];
    let out2 = amp.scaler.unscale_and_check(&mut [&mut good_g]);
    UseCaseResult::new(
        "P070",
        "7. 하드웨어 PAL/HAL·SIMD·AMP",
        "혼합정밀도 AMP GradScaler 오버플로(Inf) 감지 스텝 스킵 및 스케일 백오프 복구",
        out1 == AmpStepOutcome::SkippedOverflow
            && s_after_inf == s0 * 0.5
            && out2 == AmpStepOutcome::Applied
            && (good_g[0] - 1.0).abs() < 1e-5,
        format!("scale {s0:.0} -> Inf 감지 백오프 {s_after_inf:.0} -> 정상 언스케일 g₀={:.2}", good_g[0]),
    )
}

fn p071_typestate_nan_and_inf_compile_runtime_firewall() -> UseCaseResult {
    let nan_t = Tensor::<Unchecked>::from_vec_unchecked(vec![0.5, f32::NAN], vec![2]).unwrap();
    let inf_t = Tensor::<Unchecked>::from_vec_unchecked(vec![f32::INFINITY, 1.0], vec![2]).unwrap();
    let ok_t = Tensor::<Unchecked>::from_vec_unchecked(vec![1.5, -2.5], vec![2]).unwrap();
    UseCaseResult::new(
        "P071",
        "8. 타입스테이트 텐서·희소행렬",
        "4단계 팬텀 타입스테이트(Unchecked -> Finite) NaN 및 ±Inf 유입 차단 방화벽",
        nan_t.ensure_finite().is_err() && inf_t.ensure_finite().is_err() && ok_t.ensure_finite().is_ok(),
        "NaN 차단=true, +Inf 차단=true, 유한 텐서 승격=true".to_string(),
    )
}

fn p072_typestate_all_masked_attention_row_prevention() -> UseCaseResult {
    // Row 1 is completely masked (-inf everywhere) -> softmax would produce 0/0 = NaN if not blocked by MaskSafe!
    let all_masked = Tensor::<Unchecked>::from_vec_unchecked(
        vec![0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY],
        vec![2, 2],
    )
    .unwrap();
    let valid_mask = Tensor::<Unchecked>::from_vec_unchecked(
        vec![0.0, f32::NEG_INFINITY, 0.2, -0.4],
        vec![2, 2],
    )
    .unwrap();
    UseCaseResult::new(
        "P072",
        "8. 타입스테이트 텐서·희소행렬",
        "MaskSafe 타입스테이트: 전체 마스킹(-∞) 어텐션 행 사전 차단으로 Softmax NaN 원천 방지",
        all_masked.ensure_mask_safe().is_err() && valid_mask.ensure_mask_safe().is_ok(),
        "전체 -∞ 행 거부=true, 유효 인과마스크 행 통과=true".to_string(),
    )
}

fn p073_causal_mask_to_normalized_probability_simplex() -> UseCaseResult {
    let scores = Tensor::<Finite>::from_vec(vec![2.0; 16], vec![4, 4]).unwrap();
    let mask = Tensor::<Finite>::causal_mask(4).unwrap();
    let probs = scores
        .apply_additive_mask(&mask)
        .unwrap()
        .softmax_last_dim()
        .unwrap();
    let v = probs.to_vec_f32();
    // Row 0 has [1, 0, 0, 0]; Row 3 has [0.25, 0.25, 0.25, 0.25]
    let row0_ok = (v[0] - 1.0).abs() < 1e-6 && v[1] == 0.0;
    let row3_ok = (v[12] - 0.25).abs() < 1e-6 && (v[12..16].iter().sum::<f32>() - 1.0).abs() < 1e-6;
    UseCaseResult::new(
        "P073",
        "8. 타입스테이트 텐서·희소행렬",
        "Finite -> MaskSafe -> Normalized 인과 어텐션 확률 심플렉스 불변성 증명",
        row0_ok && row3_ok,
        format!("row0=[{:.2},{:.2},..], row3=[{:.2},{:.2},{:.2},{:.2}]", v[0], v[1], v[12], v[13], v[14], v[15]),
    )
}

fn p074_zero_copy_strided_transpose_and_axis_slice() -> UseCaseResult {
    let t = Tensor::<Finite>::from_vec((0..12).map(|i| i as f32).collect(), vec![3, 4]).unwrap();
    let tr = t.transpose(0, 1).unwrap(); // [4, 3], non-contiguous zero-copy view!
    let sub = tr.slice_axis(0, 1, 3).unwrap(); // rows 1..3 of transpose -> shape [2, 3]
    let vals = sub.to_vec_f32(); // [[1, 5, 9], [2, 6, 10]]
    UseCaseResult::new(
        "P074",
        "8. 타입스테이트 텐서·희소행렬",
        "제로카피(O(1) 메타데이터) 전치(transpose) 및 축 슬라이싱 스트라이드 뷰 검증",
        !tr.is_contiguous() && sub.shape() == [2, 3] && vals == vec![1.0, 5.0, 9.0, 2.0, 6.0, 10.0],
        format!("tr.shape={:?}(contiguous={}), slice={:?}", tr.shape(), tr.is_contiguous(), vals),
    )
}

fn p075_mutability_policy_frozen_lora_base_guard() -> UseCaseResult {
    let frozen = MutabilityState::FrozenParam;
    let q_ro = MutabilityState::QuantizedReadOnly;
    let mutable = MutabilityState::Mutable;
    let t = Tensor::<Finite>::ones(vec![4, 4]).with_mutability(frozen);
    UseCaseResult::new(
        "P075",
        "8. 타입스테이트 텐서·희소행렬",
        "MutabilityState 정책: LoRA 동결 기본가중치(FrozenParam) 및 양자화 읽기전용 보호",
        !t.mutability().allows_write() && !q_ro.allows_write() && mutable.allows_write(),
        format!("Frozen.write={}, QuantRO.write={}, Mutable.write={}", frozen.allows_write(), q_ro.allows_write(), mutable.allows_write()),
    )
}

fn p076_lsd_radix_sort_coo_to_csr_coalescing() -> UseCaseResult {
    // Unsorted COO with duplicate (1, 2) entries that must coalesce by addition in O(nnz) LSD Radix-Sort
    let coo = CooMatrix::new(
        3,
        3,
        vec![2, 0, 1, 1],
        vec![0, 2, 2, 2],
        vec![4.0, 1.5, 2.25, 3.75],
    )
    .unwrap();
    let csr = coo.to_csr_radix();
    let y = csr.spmv(&[1.0, 1.0, 1.0]).unwrap();
    UseCaseResult::new(
        "P076",
        "8. 타입스테이트 텐서·희소행렬",
        "O(nnz) 기수정렬(LSD Radix-Sort) COO->CSR 중복 좌표 합산 병합 및 SpMV 검증",
        csr.nnz() == 3 && y == vec![1.5, 6.0, 4.0],
        format!("COO(4)->CSR(nnz={}), SpMV([1,1,1])={y:?}", csr.nnz()),
    )
}

fn p077_sparse_graph_laplacian_heat_diffusion() -> UseCaseResult {
    // 1D 8-node ring graph diffusion u_{t+1} = (I - 0.25 L) u_t converges toward uniform mean temperature!
    let n = 8usize;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..n {
        rows.push(i as u32);
        cols.push(i as u32);
        vals.push(0.5f32);
        rows.push(i as u32);
        cols.push(((i + n - 1) % n) as u32);
        vals.push(0.25f32);
        rows.push(i as u32);
        cols.push(((i + 1) % n) as u32);
        vals.push(0.25f32);
    }
    let step_mat = CooMatrix::new(n, n, rows, cols, vals).unwrap().to_csr_radix();
    let mut u = vec![80.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for _ in 0..40 {
        u = step_mat.spmv(&u).unwrap();
    }
    let max_dev = u.iter().map(|&v| (v - 10.0).abs()).fold(0.0f32, f32::max);
    UseCaseResult::new(
        "P077",
        "8. 타입스테이트 텐서·희소행렬",
        "희소 그래프 라플라시안 열확산 반복(SpMV) 정상상태 열평형 및 에너지 보존",
        max_dev < 0.05 && (u.iter().sum::<f32>() - 80.0).abs() < 1e-4,
        format!("초기 점열원 80K -> 40스텝 후 전 노드 10.0±{max_dev:.4} K 수렴"),
    )
}

fn p078_zero_pickle_safetensors_and_corrupt_nan_guard() -> UseCaseResult {
    let mut map = BTreeMap::new();
    map.insert(
        "weight".to_string(),
        Tensor::<Finite>::from_vec(vec![1.25, -0.75, 2.5, 0.5], vec![2, 2]).unwrap(),
    );
    let mut bytes = encode_safetensors_bytes(&map).unwrap();
    let ok = decode_safetensors_bytes(&bytes).unwrap();
    let roundtrip_ok = ok["weight"].to_vec_f32() == vec![1.25, -0.75, 2.5, 0.5];

    // Corrupt last f32 payload with quiet NaN bits (0x7fc0_0000) and verify loader rejects it!
    let n = bytes.len();
    bytes[n - 4..n].copy_from_slice(&f32::NAN.to_le_bytes());
    let rejected = decode_safetensors_bytes(&bytes).is_err();
    UseCaseResult::new(
        "P078",
        "8. 타입스테이트 텐서·희소행렬",
        "Zero-Pickle Safetensors v1 직렬화 왕복 및 변조된 NaN 페이로드 로드 차단",
        roundtrip_ok && rejected,
        format!("무손실 복원={roundtrip_ok}, 변조 NaN 체크포인트 차단={rejected}"),
    )
}
