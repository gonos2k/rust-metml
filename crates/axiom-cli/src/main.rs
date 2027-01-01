#![forbid(unsafe_code)]
//! AxiomDL Layer 5 CLI:
//! Runs live hardware discovery, typestate safety proof, 0-ULP determinism check,
//! Radix-sort sparse benchmark, unified SSA Tile IR fusion + multi-target codegen,
//! end-to-end AxiomLM training + Safetensors checkpoint + PagedKV/RadixCache generation,
//! and CPU SIMD vs Scalar & Quantization benchmarks.

use axiom_autograd::{GradHealthMonitor, GradientChecker, Tape};
use axiom_core::{repro_sum_f64, DType, Philox4x32, PrecisionPolicy};
use axiom_hal::{
    matmul_f32, matmul_f32_repro, matmul_f32_scalar, AmpController, DeviceRegistry, MemoryPool,
};
use axiom_ir::{
    execute_cpu, lower_to_target, optimize_graph, plan_memory_lifetimes, CodegenTarget, IrGraph,
    TileSchedule,
};
use axiom_nn::{
    cosine_lr, grpo_step, AdamW, AxiomLm, AxiomLmConfig, GrpoConfig, LoRAAdapter, PagedKvCache,
    QuantScheme, QuantizedLinear, RadixPrefixCache,
};
use axiom_tensor::{CooMatrix, Finite, Tensor, Unchecked};
use std::collections::BTreeMap;
use std::time::Instant;

fn main() {
    println!("=========================================================================");
    println!("  AxiomDL v0.1.0 — Next-Gen Pure-Rust Local Deep Learning Framework");
    println!("  Zero-Dep Core | Strict #![forbid(unsafe_code)] | 0-ULP | Unified TileIR");
    println!("=========================================================================\n");

    demo_layer0_and_layer1();
    demo_layer2_typestate_and_sparse();
    demo_layer3_unified_ssa_tile_ir();
    demo_layer4_llm_training_serving_and_rl();
    run_benchmarks();
}

fn demo_layer0_and_layer1() {
    println!("[1/5] Layer 0 (PAL/Core) & Layer 1 (HAL / MemoryPool / AMP)");
    let reg = DeviceRegistry::discover();
    println!("  Host CPU     : {}", reg.cpu().name);
    for note in &reg.probe_notes {
        println!("  HAL Probe    : {note}");
    }

    // 0-ULP Double-Double deterministic reduction proof
    let ill_conditioned = [1e16_f64, 1.0, 1.0, 1.0, -1e16_f64];
    let naive_sum: f64 = ill_conditioned.iter().sum();
    let repro_sum = repro_sum_f64(&ill_conditioned);
    println!(
        "  0-ULP Repro  : naive_sum={naive_sum:.1} (lost precision) vs DoubleDouble ReproSum={repro_sum:.1}"
    );

    // Slab MemoryPool reuse telemetry
    let mut pool = MemoryPool::new();
    for _ in 0..8 {
        let buf = pool.acquire(16 * 1024).unwrap();
        pool.release(buf);
    }
    let st = pool.stats();
    println!(
        "  MemoryPool   : peak={} KiB, hits={}, misses={} ({:.1}% slab reuse)",
        st.peak_bytes / 1024,
        st.alloc_hits,
        st.alloc_misses,
        100.0 * (st.alloc_hits as f64) / ((st.alloc_hits + st.alloc_misses) as f64)
    );

    // AMP FP8 Forward + BF16 Backward policy
    let amp = AmpController::new(PrecisionPolicy::FP8_FWD_BF16_BWD);
    let sample = [0.125f32, -1.75, 3.5, 42.0];
    let fp8_sim = amp.cast_for_forward(&sample);
    println!(
        "  AMP Policy   : fwd={} / bwd={} / init_scale={:.0} | sample {:?} -> {:?}",
        amp.policy.forward_compute,
        amp.policy.backward_compute,
        amp.scaler.scale(),
        sample,
        fp8_sim
    );
    println!();
}

fn demo_layer2_typestate_and_sparse() {
    println!("[2/5] Layer 2 (4-State Phantom Typestate Safety & O(nnz) Radix Sparse)");
    let poisoned = Tensor::<Unchecked>::from_vec_unchecked(vec![1.0, f32::NAN, 2.0], vec![3]).unwrap();
    let rejected = poisoned.ensure_finite().is_err();
    println!("  NaN Firewall : Tensor<Unchecked> with NaN rejected before compute = {rejected}");

    let scores = Tensor::<Finite>::from_vec(vec![1.2, 2.5, -0.3, 0.8, 1.1, -0.5, 0.2, 0.9, 1.4], vec![3, 3]).unwrap();
    let mask = Tensor::<Finite>::causal_mask(3).unwrap();
    let masked = scores.apply_additive_mask(&mask).unwrap();
    let probs = masked.softmax_last_dim().unwrap();
    let row0_sum: f32 = probs.to_vec_f32()[0..3].iter().sum();
    let row2_sum: f32 = probs.to_vec_f32()[6..9].iter().sum();
    println!(
        "  MaskSafe -> Normalized: Finite + CausalMask -> Softmax row sums = [{row0_sum:.6}, ..., {row2_sum:.6}] (0 NaN guaranteed)"
    );

    // Radix Sort COO -> CSR
    let n = 1024;
    let nnz = 20_000;
    let mut rng = Philox4x32::new(77, 1);
    let mut rows = Vec::with_capacity(nnz);
    let mut cols = Vec::with_capacity(nnz);
    let mut vals = Vec::with_capacity(nnz);
    for _ in 0..nnz / 4 {
        let w = rng.next_u32x4();
        for &word in &w {
            rows.push(word % n as u32);
            cols.push((word >> 16) % n as u32);
            vals.push(0.25);
        }
    }
    let coo = CooMatrix::new(n, n, rows, cols, vals).unwrap();
    let t0 = Instant::now();
    let csr = coo.to_csr_radix();
    let radix_ms = t0.elapsed().as_secs_f64() * 1e3;
    let x = vec![1.0f32; n];
    let y = csr.spmv(&x).unwrap();
    println!(
        "  Radix Sparse : {n}x{n} COO({nnz} entries) -> CSR(nnz={}) in {radix_ms:.2} ms | SpMV[0]={:.2}",
        csr.nnz(),
        y[0]
    );
    println!();
}

fn demo_layer3_unified_ssa_tile_ir() {
    println!("[3/5] Layer 3 (Unified SSA Graph -> Fusion -> Memory Plan -> Multi-Target TileSchedule)");
    let mut g = IrGraph::new();
    let x = g.add_input("x", vec![16, 64], DType::F32);
    let w = g.add_input("w", vec![64, 64], DType::F32);
    let b = g.add_input("b", vec![64], DType::F32);
    let res = g.add_input("res", vec![16, 64], DType::F32);
    let gamma = g.add_input("gamma", vec![64], DType::F32);

    let mm = g.matmul(x, w).unwrap();
    let _dup_mm = g.matmul(x, w).unwrap(); // Redundant op -> CSE
    let add_b = g.add(mm, b).unwrap();
    let act = g.silu(add_b); // Fuses into FusedMatMulAddSiLU
    let added_res = g.add(act, res).unwrap();
    let norm = g.rmsnorm(added_res, gamma, 1e-5); // Fuses into FusedResidualRmsNorm
    g.set_outputs(vec![norm]);

    let (opt, report) = optimize_graph(&g);
    let plan = plan_memory_lifetimes(&opt);
    println!(
        "  SSA Passes   : nodes {} -> {} (CSE={}, Fusions={}, DCE={})",
        report.initial_nodes,
        report.final_nodes,
        report.cse_eliminated,
        report.fusions_applied,
        report.dce_eliminated
    );
    println!(
        "  LifetimePlan : naive={} B -> planned_peak={} B ({:.1}% static buffer savings)",
        plan.naive_total_bytes,
        plan.planned_peak_bytes,
        plan.savings_percent()
    );

    let rng = Philox4x32::new(123, 0);
    let mut inputs = BTreeMap::new();
    inputs.insert("x".to_string(), Tensor::randn(vec![16, 64], 0.0, 0.5, &rng));
    inputs.insert("w".to_string(), Tensor::randn(vec![64, 64], 0.0, 0.2, &rng.split(1)));
    inputs.insert("b".to_string(), Tensor::randn(vec![64], 0.0, 0.1, &rng.split(2)));
    inputs.insert("res".to_string(), Tensor::randn(vec![16, 64], 0.0, 0.5, &rng.split(3)));
    inputs.insert("gamma".to_string(), Tensor::ones(vec![64]));

    let y_ref = execute_cpu(&g, &inputs).unwrap()[0].to_vec_f32();
    let y_opt = execute_cpu(&opt, &inputs).unwrap()[0].to_vec_f32();
    let max_diff = y_ref
        .iter()
        .zip(y_opt.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("  CPU Verify   : unfused vs fused max_abs_diff = {max_diff:.2e}");

    let reg = DeviceRegistry::discover();
    let sched = TileSchedule::from_capabilities(&reg.cpu().capabilities);
    for target in [
        CodegenTarget::Cuda,
        CodegenTarget::Wgsl,
        CodegenTarget::Metal,
        CodegenTarget::Hip,
    ] {
        let k = lower_to_target(&opt, sched, target);
        println!(
            "  Tile Codegen : {:?} -> entry='{}' ({} lines, BM={}, BN={}, BK={}, swizzle_xor={})",
            k.target,
            k.entry_point,
            k.source.lines().count(),
            k.schedule.block_m,
            k.schedule.block_n,
            k.schedule.block_k,
            k.schedule.swizzle_xor_bits
        );
    }
    println!();
}

fn demo_layer4_llm_training_serving_and_rl() {
    println!("[4/5] Layer 4 (Autograd Check -> Live AxiomLM Training -> Safetensors -> PagedKV -> GRPO)");

    // Analytical VJP vs 4th-order Richardson finite differences
    let x_chk = vec![0.4f32, -0.3, 0.6, -0.2, 0.5, -0.1, 0.2, 0.3];
    let w_chk = vec![1.0f32, 1.1, 0.9, 1.05];
    let eval_fn = |xv: &[f32]| -> (f64, Vec<f32>) {
        let mut tape = Tape::new();
        let vx = tape.leaf_vec(xv.to_vec(), vec![2, 4]);
        let vw = tape.leaf_vec(w_chk.clone(), vec![4]);
        let n = tape.rmsnorm(vx, vw, 1e-5).unwrap();
        let a = tape.causal_gqa_attention(n, n, n, 2, 1, 2).unwrap();
        let g = tape.swiglu(a, n).unwrap();
        let loss = tape.mean(g);
        let grads = tape.backward(loss);
        (tape.value(loss)[0] as f64, grads[vx.0].clone())
    };
    let (_, ana) = eval_fn(&x_chk);
    let chk = GradientChecker::default().check(&x_chk, &ana, |p| eval_fn(p).0);
    println!(
        "  GradCheck    : passed={} (Richardson 4th-order max_abs_err={:.2e}, max_rel_err={:.2e})",
        chk.passed, chk.max_abs_err, chk.max_rel_err
    );

    // End-to-End AxiomLM training on a byte-level pattern
    let cfg = AxiomLmConfig {
        vocab_size: 32,
        d_model: 48,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 96,
        max_seq_len: 32,
        rms_eps: 1e-5,
    };
    let mut model = AxiomLm::new(cfg, 2027);
    let mut optim = AdamW::new(&model.param_sizes(), 1.5e-2, 0.01);
    let mut monitor = GradHealthMonitor::new();
    let seq = [2, 5, 9, 14, 21, 7, 11, 18, 25, 3, 6, 12];
    let inputs = &seq[..seq.len() - 1];
    let targets = &seq[1..];

    let t0 = Instant::now();
    let mut first_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut last_health = None;
    let steps = 45;
    for step in 0..steps {
        let lr = cosine_lr(step, 5, steps, 1.5e-2, 2e-3);
        let (loss, health) = model
            .train_step(inputs, targets, &mut optim, &mut monitor, lr, 1.0)
            .unwrap();
        if step == 0 {
            first_loss = loss;
        }
        final_loss = loss;
        last_health = Some(health);
    }
    let train_ms = t0.elapsed().as_secs_f64() * 1e3;
    let h = last_health.unwrap();
    println!(
        "  AxiomLM Train: params={}, {steps} steps in {train_ms:.1} ms | loss {first_loss:.4} -> {final_loss:.4} | grad_l2={:.3}, fp8_headroom={:.1} bits",
        model.param_count(),
        h.l2_norm,
        h.fp8_headroom_bits
    );

    // Zero-pickle Safetensors save & reload roundtrip
    let ckpt_path = std::env::temp_dir().join("axiom_lm_demo.safetensors");
    model.save_checkpoint(&ckpt_path).unwrap();
    let mut reloaded = AxiomLm::new(cfg, 9999);
    reloaded.load_checkpoint(&ckpt_path).unwrap();
    let _ = std::fs::remove_file(&ckpt_path);

    // Autoregressive generation with PagedKvCache + RadixPrefixCache
    let kv_dim = cfg.n_kv_heads * (cfg.d_model / cfg.n_heads);
    let mut kv_cache = PagedKvCache::new(16, 4, kv_dim);
    let mut page_table = Vec::new();
    let generated = reloaded
        .generate_greedy(&seq[..4], 8, &mut kv_cache, &mut page_table)
        .unwrap();
    let mut radix = RadixPrefixCache::new(4);
    radix.insert_prefix(&generated, &page_table);
    let (matched_toks, _) = radix.match_prefix(&generated);
    println!(
        "  Serving      : prompt={:?} -> generated={:?} | target={:?}",
        &seq[..4],
        generated,
        seq
    );
    println!(
        "  KV & Radix   : allocated_blocks={}, free_blocks={}, radix_prefix_matched={matched_toks} tokens",
        page_table.len(),
        kv_cache.free_blocks()
    );

    // LoRA + GRPO RL Post-Training check
    let lora = LoRAAdapter::new(48, 48, 4, 8.0, &Philox4x32::new(55, 0));
    let x_l = Tensor::<Finite>::ones(vec![2, 48]);
    let delta = lora.forward_delta(&x_l).unwrap();
    let grpo = grpo_step(
        &[-0.9, -1.4, -0.7, -1.8],
        &[-0.95, -1.35, -0.75, -1.75],
        &[-0.92, -1.30, -0.80, -1.70],
        &[1.0, 0.2, 1.0, 0.0],
        GrpoConfig::default(),
    );
    println!(
        "  LoRA & GRPO  : LoRA init delta_sum={:.1} (exact 0) | GRPO loss={:.4}, KL={:.5}",
        delta.sum_all_repro(),
        grpo.loss,
        grpo.mean_kl
    );
    println!();
}

fn run_benchmarks() {
    println!("[5/5] Hardware & Quantization Benchmarks (Release Build)");
    let (m, k, n) = (256, 256, 256);
    let rng = Philox4x32::new(404, 0);
    let a = Tensor::<Finite>::randn(vec![m, k], 0.0, 0.5, &rng).to_vec_f32();
    let b = Tensor::<Finite>::randn(vec![k, n], 0.0, 0.5, &rng.split(1)).to_vec_f32();
    let mut c_scalar = vec![0.0f32; m * n];
    let mut c_simd = vec![0.0f32; m * n];
    let mut c_repro = vec![0.0f32; m * n];
    let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);

    let t0 = Instant::now();
    matmul_f32_scalar(&a, &b, &mut c_scalar, m, k, n);
    let scalar_s = t0.elapsed().as_secs_f64();

    // Warmup + average 5 iterations for AVX2+FMA multi-threaded GEMM
    matmul_f32(&a, &b, &mut c_simd, m, k, n);
    let iters = 5;
    let t1 = Instant::now();
    for _ in 0..iters {
        matmul_f32(&a, &b, &mut c_simd, m, k, n);
    }
    let simd_s = t1.elapsed().as_secs_f64() / iters as f64;

    let t2 = Instant::now();
    matmul_f32_repro(&a, &b, &mut c_repro, m, k, n);
    let repro_s = t2.elapsed().as_secs_f64();

    println!(
        "  GEMM 256^3   : Scalar={:.2} ms ({:.2} GFLOP/s) | AVX2+FMA+MT={:.2} ms ({:.2} GFLOP/s, {:.1}x speedup) | 0-ULP Repro={:.2} ms",
        scalar_s * 1e3,
        flops / scalar_s / 1e9,
        simd_s * 1e3,
        flops / simd_s / 1e9,
        scalar_s / simd_s,
        repro_s * 1e3,
    );

    // Quantization comparison on 128x256 linear projection
    let x = Tensor::<Finite>::randn(vec![16, 128], 0.0, 0.5, &rng.split(2));
    let w = Tensor::<Finite>::randn(vec![128, 256], 0.0, 0.25, &rng.split(3));
    let ref_y = x.matmul(&w).unwrap().to_vec_f32();
    for scheme in [QuantScheme::Fp8E4M3, QuantScheme::MxFp4, QuantScheme::Nf4] {
        let ql = QuantizedLinear::from_fp32_weight(&w, scheme).unwrap();
        let qy = ql.forward(&x).unwrap().to_vec_f32();
        let rmse = (ref_y
            .iter()
            .zip(qy.iter())
            .map(|(u, v)| (u - v) * (u - v))
            .sum::<f32>()
            / ref_y.len() as f32)
            .sqrt();
        println!(
            "  QuantLinear  : {:<8} | bytes={:>6} ({:.2}x compression vs FP32) | RMSE={:.4}",
            format!("{scheme:?}"),
            ql.compressed_bytes(),
            ql.compression_ratio(),
            rmse
        );
    }
}
