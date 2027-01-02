#![forbid(unsafe_code)]
//! `rust-metml` (AxiomDL v0.3.0) Layer 5 CLI:
//! Runs live hardware discovery (AVX-512F + Vulkan/CUDA PAL bridges + Vulkan Compute queue probe),
//! typestate NaN/MaskSafe proof, Radix-Sort sparse benchmark, unified SSA Tile IR fusion + codegen,
//! real UTF-8 Byte-Level BPE text training & serving with MetLM,
//! `metml-weather` SHT / Cubed-Sphere / 3D Multi-Channel SFNO / CRPS / NetCDF-3 & GRIB2 I/O,
//! and AVX-512F GEMM & sub-byte quantization benchmarks.

use metml_autograd::{GradHealthMonitor, GradientChecker, Tape};
use metml_core::{repro_sum_f64, DType, Philox4x32, PrecisionPolicy};
use metml_hal::{
    active_simd_isa, matmul_f32, matmul_f32_repro, matmul_f32_scalar, probe_cuda_live,
    probe_vulkan_live, AmpController, DeviceRegistry, MemoryPool,
};
use metml_ir::{
    execute_cpu, lower_to_target, optimize_graph, plan_memory_lifetimes, CodegenTarget, IrGraph,
    TileSchedule,
};
use metml_nn::{
    cosine_lr, grpo_step, AdamW, MetLm, MetLmConfig, BpeTokenizer, GrpoConfig, LoRAAdapter,
    PagedKvCache, QuantScheme, QuantizedLinear, RadixPrefixCache,
};
use metml_tensor::{CooMatrix, Finite, Tensor, Unchecked};
use metml_weather::{
    anomaly_correlation_acc_repro, area_weighted_ensemble_crps_repro, area_weighted_rmse_repro,
    decode_grib2_message, decode_netcdf3_classic, encode_grib2_message, encode_netcdf3_classic,
    hydrostatic_balance_residual, rossby_haurwitz_wave, spherical_gradient, CubedSphereGrid,
    Grib2Message, Grib2Packing, LatLonGrid, MultiChannelSfno, NetCdfDataset, SfnoForecaster,
    SphericalHarmonics, RD_DRY_AIR,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

pub mod use_cases;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(pos) = args.iter().position(|a| a == "--export-cases-md") {
        let out_path = args
            .get(pos + 1)
            .map(String::as_str)
            .unwrap_or("docs/USE_CASES_200.md");
        let ok = use_cases::export_use_cases_markdown(Path::new(out_path))
            .expect("failed to write USE_CASES_200.md");
        println!("Exported 200 use-case problems to '{out_path}' (all_passed={ok})");
        if !ok {
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--cases" || a == "--use-cases") {
        let filter = args.get(pos + 1).map(String::as_str);
        if !use_cases::print_use_case_suite(filter, true) {
            std::process::exit(1);
        }
        return;
    }

    println!("==========================================================================");
    println!("  rust-metml (MetML v0.6.0) — Pure-Rust Local DL, Heuristics & AI-Weather");
    println!("  Zero-Dep Core | AVX-512F | 106-bit Repro | Hardened Safety | 200 Cases");
    println!("==========================================================================\n");

    demo_layer0_and_layer1();
    demo_layer2_typestate_and_sparse();
    demo_layer3_unified_ssa_tile_ir();
    demo_layer4_bpe_text_llm_and_rl();
    demo_layer48_metml_weather();
    run_benchmarks();
    println!();
    if !use_cases::print_use_case_suite(None, false) {
        std::process::exit(1);
    }
}

fn demo_layer0_and_layer1() {
    println!("[1/6] Layer 0 (PAL/Core) & Layer 1 (HAL / AVX-512F / Live Driver Bridges / AMP)");
    let reg = DeviceRegistry::discover();
    println!("  Host CPU     : {}", reg.cpu().name);
    println!("  Active SIMD  : {}", active_simd_isa());
    match probe_vulkan_live() {
        Some(vk) => {
            println!(
                "  Vulkan Live  : loaded '{}' -> API {}.{}.{} ({} physical ICD device(s))",
                vk.library_name,
                vk.api_major,
                vk.api_minor,
                vk.api_patch,
                vk.physical_devices.len()
            );
            for dev in &vk.physical_devices {
                println!(
                    "    -> Vulkan Device: '{}' [{}] (compute_families={}, queues={})",
                    dev.device_name,
                    dev.device_type,
                    dev.compute_queue_families,
                    dev.total_compute_queues
                );
            }
        }
        None => println!("  Vulkan Live  : not present (CPU fallback)"),
    }
    match probe_cuda_live() {
        Some(cu) => println!(
            "  CUDA Live    : '{}' ver={} devices={} nvrtc={:?}",
            cu.driver_library, cu.driver_version, cu.device_count, cu.nvrtc_version
        ),
        None => println!("  CUDA Live    : not present (CPU fallback active)"),
    }

    let ill_conditioned = [1e16_f64, 1.0, 1.0, 1.0, -1e16_f64];
    let naive_sum: f64 = ill_conditioned.iter().sum();
    let repro_sum = repro_sum_f64(&ill_conditioned);
    println!(
        "  0-ULP Repro  : naive_sum={naive_sum:.1} vs DoubleDouble ReproSum={repro_sum:.1}"
    );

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

    let amp = AmpController::new(PrecisionPolicy::FP8_FWD_BF16_BWD);
    let sample = [0.125f32, -1.75, 3.5, 42.0];
    let fp8_sim = amp.cast_for_forward(&sample);
    println!(
        "  AMP Policy   : fwd={} / bwd={} / scale={:.0} | {:?} -> {:?}",
        amp.policy.forward_compute,
        amp.policy.backward_compute,
        amp.scaler.scale(),
        sample,
        fp8_sim
    );
    println!();
}

fn demo_layer2_typestate_and_sparse() {
    println!("[2/6] Layer 2 (4-State Phantom Typestate Safety & O(nnz) Radix Sparse)");
    let poisoned =
        Tensor::<Unchecked>::from_vec_unchecked(vec![1.0, f32::NAN, 2.0], vec![3]).unwrap();
    println!(
        "  NaN Firewall : Tensor<Unchecked> with NaN rejected before compute = {}",
        poisoned.ensure_finite().is_err()
    );

    let scores = Tensor::<Finite>::from_vec(
        vec![1.2, 2.5, -0.3, 0.8, 1.1, -0.5, 0.2, 0.9, 1.4],
        vec![3, 3],
    )
    .unwrap();
    let mask = Tensor::<Finite>::causal_mask(3).unwrap();
    let probs = scores
        .apply_additive_mask(&mask)
        .unwrap()
        .softmax_last_dim()
        .unwrap();
    let pv = probs.to_vec_f32();
    println!(
        "  MaskSafe->Norm: Finite + CausalMask -> Softmax row sums = [{:.6}, {:.6}] (0 NaN)",
        pv[0..3].iter().sum::<f32>(),
        pv[6..9].iter().sum::<f32>()
    );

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
    let y = csr.spmv(&vec![1.0f32; n]).unwrap();
    println!(
        "  Radix Sparse : {n}x{n} COO({nnz}) -> CSR(nnz={}) in {radix_ms:.2} ms | SpMV[0]={:.2}",
        csr.nnz(),
        y[0]
    );
    println!();
}

fn demo_layer3_unified_ssa_tile_ir() {
    println!("[3/6] Layer 3 (Unified SSA Graph -> Fusion -> Memory Plan -> Multi-Target Codegen)");
    let mut g = IrGraph::new();
    let x = g.add_input("x", vec![16, 64], DType::F32);
    let w = g.add_input("w", vec![64, 64], DType::F32);
    let b = g.add_input("b", vec![64], DType::F32);
    let res = g.add_input("res", vec![16, 64], DType::F32);
    let gamma = g.add_input("gamma", vec![64], DType::F32);

    let mm = g.matmul(x, w).unwrap();
    let _dup_mm = g.matmul(x, w).unwrap();
    let add_b = g.add(mm, b).unwrap();
    let act = g.silu(add_b);
    let added_res = g.add(act, res).unwrap();
    let norm = g.rmsnorm(added_res, gamma, 1e-5);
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
        "  LifetimePlan : naive={} B -> planned_peak={} B",
        plan.naive_total_bytes, plan.planned_peak_bytes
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
            "  Tile Codegen : {:?} -> '{}' ({} lines, BM={}, BN={}, BK={}, swizzle_xor={})",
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

fn demo_layer4_bpe_text_llm_and_rl() {
    println!("[4/6] Layer 4 (Autograd Check -> Byte-Level BPE Text MetLM -> Safetensors -> GRPO)");

    let x_chk = vec![0.4f32, -0.3, 0.6, -0.2, 0.5, -0.1, 0.2, 0.3];
    let w_chk = vec![1.0f32, 1.1, 0.9, 1.05];
    let eval_fn = |xv: &[f32]| -> (f64, Vec<f32>) {
        let mut tape = Tape::new();
        let vx = tape.leaf_vec(xv.to_vec(), vec![2, 4]);
        let vw = tape.leaf_vec(w_chk.clone(), vec![4]);
        let n = tape.rmsnorm(vx, vw, 1e-5).unwrap();
        let kh = tape.slice_cols(n, 0, 2).unwrap();
        let vh = tape.slice_cols(n, 2, 4).unwrap();
        let a = tape.causal_gqa_attention(n, kh, vh, 2, 1, 2).unwrap();
        let g = tape.swiglu(a, n).unwrap();
        let loss = tape.mean(g);
        let grads = tape.backward(loss);
        (tape.value(loss)[0] as f64, grads[vx.0].clone())
    };
    let (_, ana) = eval_fn(&x_chk);
    let chk = GradientChecker::default().check(&x_chk, &ana, |p| eval_fn(p).0);
    println!(
        "  GradCheck    : passed={} (Richardson 4th-order abs={:.2e}, rel={:.2e})",
        chk.passed, chk.max_abs_err, chk.max_rel_err
    );

    // Train Byte-Level BPE on a real weather bulletin corpus
    let corpus = "KIM FORECAST 500hPa: Seoul clear 12C, Busan wind 8m/s. ";
    let bpe_train_text = corpus.repeat(4);
    let tokenizer = BpeTokenizer::train(&bpe_train_text, 288);
    let tokens = tokenizer.encode(corpus);
    println!(
        "  BPE Tokenizer: vocab={}, merges={}, '{}' ({} bytes -> {} tokens)",
        tokenizer.vocab_size(),
        tokenizer.num_merges(),
        corpus.trim(),
        corpus.len(),
        tokens.len()
    );

    let cfg = MetLmConfig {
        vocab_size: tokenizer.vocab_size(),
        d_model: 48,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 96,
        max_seq_len: 64,
        rms_eps: 1e-5,
    };
    let mut model = MetLm::new(cfg, 2027);
    let mut optim = AdamW::new(&model.param_sizes(), 2e-2, 0.01);
    let mut monitor = GradHealthMonitor::new();
    let inputs = &tokens[..tokens.len() - 1];
    let targets = &tokens[1..];

    let t0 = Instant::now();
    let mut first_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let steps = 55;
    for step in 0..steps {
        let lr = cosine_lr(step, 5, steps, 2e-2, 2e-3);
        let (loss, _) = model
            .train_step(inputs, targets, &mut optim, &mut monitor, lr, 1.0)
            .unwrap();
        if step == 0 {
            first_loss = loss;
        }
        final_loss = loss;
    }
    let train_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "  BPE MetLM  : params={}, {steps} steps in {train_ms:.1} ms | loss {first_loss:.4} -> {final_loss:.4}",
        model.param_count()
    );

    // Zero-pickle Safetensors roundtrip + PagedKV/RadixCache text generation
    let ckpt_path = std::env::temp_dir().join("metml_bpe_lm.safetensors");
    model.save_checkpoint(&ckpt_path).unwrap();
    let mut reloaded = MetLm::new(cfg, 9999);
    reloaded.load_checkpoint(&ckpt_path).unwrap();
    let _ = std::fs::remove_file(&ckpt_path);

    let prompt_ids = tokenizer.encode("KIM FORECAST");
    let kv_dim = cfg.n_kv_heads * (cfg.d_model / cfg.n_heads);
    let mut kv_cache = PagedKvCache::new(16, 4, kv_dim);
    let mut page_table = Vec::new();
    let gen_len = tokens.len().saturating_sub(prompt_ids.len());
    let gen_ids = reloaded
        .generate_greedy(&prompt_ids, gen_len, &mut kv_cache, &mut page_table)
        .unwrap();
    let mut radix = RadixPrefixCache::new(4);
    radix
        .insert_prefix_retained(&gen_ids, &page_table, &mut kv_cache)
        .unwrap();
    let (matched_toks, mut shared_pages) = radix.match_prefix_retained(&gen_ids, &mut kv_cache);
    kv_cache.release_sequence(&mut shared_pages);
    println!(
        "  Text Decode  : prompt='KIM FORECAST' -> '{}'",
        tokenizer.decode(&gen_ids).trim()
    );
    println!(
        "  KV & Radix   : blocks={}, free={}, radix_prefix_matched={matched_toks} tokens",
        page_table.len(),
        kv_cache.free_blocks()
    );

    let lora = LoRAAdapter::new(48, 48, 4, 8.0, &Philox4x32::new(55, 0));
    let delta = lora.forward_delta(&Tensor::<Finite>::ones(vec![2, 48])).unwrap();
    let grpo = grpo_step(
        &[-0.9, -1.4, -0.7, -1.8],
        &[-0.95, -1.35, -0.75, -1.75],
        &[-0.92, -1.30, -0.80, -1.70],
        &[1.0, 0.2, 1.0, 0.0],
        GrpoConfig::default(),
    );
    println!(
        "  LoRA & GRPO  : LoRA init delta={:.1} | GRPO loss={:.4}, KL={:.5}",
        delta.sum_all_repro(),
        grpo.loss,
        grpo.mean_kl
    );
    println!();
}

fn demo_layer48_metml_weather() {
    println!(
        "[5/6] Layer 4.8 (metml-weather: SHT, Cubed-Sphere, 3D-SFNO, CRPS, NetCDF-3 & WMO GRIB2)"
    );
    let grid = LatLonGrid::gaussian(16, 32);
    let sht = SphericalHarmonics::new(grid.clone(), 10);

    // 1. Rossby-Haurwitz wave & SHT roundtrip + Spherical Laplacian
    let z500_t0 = rossby_haurwitz_wave(&grid, 0.0, 4);
    let z500_t1 = rossby_haurwitz_wave(&grid, 0.25, 4);
    let climo = vec![0.0; grid.num_cells()];
    let spec = sht.forward(&z500_t0);
    let rec = sht.inverse(&spec);
    let sht_err = area_weighted_rmse_repro(&grid, &rec, &z500_t0).unwrap();
    let lap = spec.apply_spherical_laplacian();
    let (gx, _gy) = spherical_gradient(&grid, &z500_t0).unwrap();
    println!(
        "  SHT & Stencil: Gaussian {}x{} T10 | SHT RMSE={sht_err:.2e} | max|grad_x|={:.2e} m^-1 | lap_E(4)={:.2e}",
        grid.n_lat,
        grid.n_lon,
        gx.iter().map(|v| v.abs()).fold(0.0f64, f64::max),
        lap.degree_spectrum()[4]
    );

    // 2. KIM-compatible 6-face Cubed-Sphere <-> LatLon Remap
    let cs = CubedSphereGrid::from_latlon(16, &grid, &z500_t0);
    let cs_back = cs.to_latlon(&grid);
    let cs_rmse = area_weighted_rmse_repro(&grid, &cs_back, &z500_t0).unwrap();
    let cs_acc = anomaly_correlation_acc_repro(&grid, &cs_back, &z500_t0, &climo).unwrap();
    println!(
        "  Cubed-Sphere : LatLon -> 6x16x16 KIM Panel -> LatLon | 0-ULP RMSE={cs_rmse:.4}, ACC={cs_acc:.5}"
    );

    // 3. Vertical Hydrostatic Balance Check
    let p_pa: [f64; 4] = [100_000.0, 85_000.0, 50_000.0, 20_000.0];
    let tv_k = [265.0; 4];
    let phi: Vec<f64> = p_pa
        .iter()
        .map(|&p| -RD_DRY_AIR * 265.0 * (p / p_pa[0]).ln())
        .collect();
    let hydro_res = hydrostatic_balance_residual(&phi, &tv_k, &p_pa).unwrap();
    println!("  Hydrostatic  : 4-level isothermal profile balance residual = {hydro_res:.2e}");

    // 4. Single-Channel & Coupled 3-Channel [Z500, T850, U850] SFNO Training + Rollout
    let mut sfno = SfnoForecaster::new(grid.clone(), 8);
    let t0 = Instant::now();
    let first = sfno.train_step(&z500_t0, &z500_t1, &climo, 0.8, 2.0).unwrap();
    let mut last = first;
    for _ in 0..79 {
        last = sfno.train_step(&z500_t0, &z500_t1, &climo, 0.8, 2.0).unwrap();
    }
    let sfno_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "  1D-SFNO      : params={}, 80 steps in {sfno_ms:.1} ms | RMSE {:.4} -> {:.6} | ACC {:.4} -> {:.6} | mass_drift={:.2e}",
        sfno.param_count(),
        first.rmse,
        last.rmse,
        first.acc,
        last.acc,
        last.loss.mass_drift_abs
    );

    let t850_t0 = rossby_haurwitz_wave(&grid, 0.3, 3);
    let u850_t0 = rossby_haurwitz_wave(&grid, -0.2, 2);
    let t850_t1 = rossby_haurwitz_wave(&grid, 0.5, 3);
    let u850_t1 = rossby_haurwitz_wave(&grid, -0.05, 2);
    let z500_coupled: Vec<f64> = z500_t1
        .iter()
        .zip(t850_t0.iter())
        .map(|(&z, &t)| 0.85 * z + 0.15 * t)
        .collect();
    let mut x3 = Vec::with_capacity(3 * grid.num_cells());
    x3.extend_from_slice(&z500_t0);
    x3.extend_from_slice(&t850_t0);
    x3.extend_from_slice(&u850_t0);
    let mut y3 = Vec::with_capacity(3 * grid.num_cells());
    y3.extend_from_slice(&z500_coupled);
    y3.extend_from_slice(&t850_t1);
    y3.extend_from_slice(&u850_t1);
    let climo3 = vec![0.0; 3 * grid.num_cells()];

    let mut mc_sfno = MultiChannelSfno::new(grid.clone(), 3, 8).unwrap();
    let t_mc = Instant::now();
    let mc_first = mc_sfno.train_step(&x3, &y3, &climo3, 0.8, 2.0).unwrap();
    let mut mc_last = mc_first.clone();
    for _ in 0..79 {
        mc_last = mc_sfno.train_step(&x3, &y3, &climo3, 0.8, 2.0).unwrap();
    }
    let mc_ms = t_mc.elapsed().as_secs_f64() * 1e3;
    let traj = mc_sfno.rollout(&x3, 4).unwrap();
    println!(
        "  3D-SFNO (3ch): params={}, 80 steps in {mc_ms:.1} ms | RMSE {:.4} -> {:.6} | ACC {:.4} -> {:.6} | 4-step rollout OK",
        mc_sfno.param_count(),
        mc_first.mean_rmse,
        mc_last.mean_rmse,
        mc_first.mean_acc,
        mc_last.mean_acc
    );

    // 5. 4-Member Ensemble Probabilistic Verification (0-ULP CRPS & Spread-Skill)
    let pred_z = &traj[0][..grid.num_cells()];
    let m0: Vec<f64> = pred_z.iter().map(|&v| v - 0.015).collect();
    let m1: Vec<f64> = pred_z.iter().map(|&v| v - 0.005).collect();
    let m2: Vec<f64> = pred_z.iter().map(|&v| v + 0.005).collect();
    let m3: Vec<f64> = pred_z.iter().map(|&v| v + 0.015).collect();
    let ens =
        area_weighted_ensemble_crps_repro(&grid, &[&m0, &m1, &m2, &m3], &z500_coupled).unwrap();
    println!(
        "  Ensemble CRPS: 4 members | 0-ULP CRPS={:.6} | ens_RMSE={:.6} | spread={:.6}",
        ens.crps, ens.ensemble_mean_rmse, ens.ensemble_spread
    );

    // 6. Zero-Dependency NetCDF-3 Classic (`CDF\x01`) & WMO GRIB2 Binary I/O
    let nc_ds = NetCdfDataset::from_latlon_channels(
        &grid,
        "kim_state",
        "normalized",
        &[("z500", &z500_t0), ("t850", &t850_t0), ("u850", &u850_t0)],
    )
    .unwrap();
    let nc_bytes = encode_netcdf3_classic(&nc_ds).unwrap();
    let nc_rec = decode_netcdf3_classic(&nc_bytes).unwrap();
    let grib_msg = Grib2Message {
        centre_id: 40, // KMA (Seoul)
        discipline: 0,
        parameter_category: 3,
        parameter_number: 5,
        pressure_level_pa: 50_000,
        forecast_hour: 6,
        n_lat: grid.n_lat,
        n_lon: grid.n_lon,
        packing: Grib2Packing::SimplePacking { bits_per_value: 16 },
        values: z500_t0.clone(),
    };
    let grib_bytes = encode_grib2_message(&grib_msg).unwrap();
    let grib_rec = decode_grib2_message(&grib_bytes).unwrap();
    let grib_rmse = area_weighted_rmse_repro(&grid, &grib_rec.values, &z500_t0).unwrap();
    println!(
        "  Met I/O      : NetCDF-3 ({} B, {} vars, lossless={}) | KMA GRIB2 16-bit ({} B, {:.2}x vs f64, RMSE={grib_rmse:.2e})",
        nc_bytes.len(),
        nc_rec.variables.len(),
        nc_rec.variable("kim_state").unwrap().data == nc_ds.variable("kim_state").unwrap().data,
        grib_bytes.len(),
        ((z500_t0.len() * 8) as f64) / (grib_bytes.len() as f64)
    );
    println!();
}

fn run_benchmarks() {
    println!("[6/6] Hardware ({}) & Quantization Benchmarks", active_simd_isa());
    let rng = Philox4x32::new(404, 0);

    for &dim in &[256usize, 512usize] {
        let (m, k, n) = (dim, dim, dim);
        let a = Tensor::<Finite>::randn(vec![m, k], 0.0, 0.5, &rng).to_vec_f32();
        let b = Tensor::<Finite>::randn(vec![k, n], 0.0, 0.5, &rng.split(1)).to_vec_f32();
        let mut c_scalar = vec![0.0f32; m * n];
        let mut c_simd = vec![0.0f32; m * n];
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);

        let t0 = Instant::now();
        matmul_f32_scalar(&a, &b, &mut c_scalar, m, k, n);
        let scalar_s = t0.elapsed().as_secs_f64();

        matmul_f32(&a, &b, &mut c_simd, m, k, n);
        let iters = if dim == 256 { 8 } else { 4 };
        let t1 = Instant::now();
        for _ in 0..iters {
            matmul_f32(&a, &b, &mut c_simd, m, k, n);
        }
        let simd_s = t1.elapsed().as_secs_f64() / iters as f64;

        let repro_str = if dim == 256 {
            let mut c_repro = vec![0.0f32; m * n];
            let t2 = Instant::now();
            matmul_f32_repro(&a, &b, &mut c_repro, m, k, n);
            format!(" | 0-ULP Repro={:.2} ms", t2.elapsed().as_secs_f64() * 1e3)
        } else {
            String::new()
        };

        println!(
            "  GEMM {:>3}^3   : Scalar={:>6.2} ms ({:>5.2} GFLOP/s) | SIMD+MT={:>5.2} ms ({:>6.2} GFLOP/s, {:.2}x){repro_str}",
            dim,
            scalar_s * 1e3,
            flops / scalar_s / 1e9,
            simd_s * 1e3,
            flops / simd_s / 1e9,
            scalar_s / simd_s,
        );
    }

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
