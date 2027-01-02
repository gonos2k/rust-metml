//! Categories 31 & 32 (`P401`..=`P435`):
//! - 31. 대수정수론·조합알고리즘·SAT/제약해법·고급문자열·네트워크설계 (`P401`..=`P418`)
//! - 32. 미분기하·텐서분해·스펙트럼PDE·제어추정·전역최적화 (`P419`..=`P435`)

use super::UseCaseResult;
use core::f64::consts::PI;
use metml_core::{
    aho_corasick_multi_search, chacha20_xor_stream, crt_pair_coprime_u128, dpll_sat_solve,
    exact_cover_backtrack, gale_shapley_stable_matching, gf256_reed_solomon_reconstruct,
    gf256_reed_solomon_systematic_encode, hopcroft_karp_bipartite_matching, lz77_compress,
    lz77_decompress, manacher_longest_palindrome, ntt_poly_multiply_mod, siphash24_mac,
    stoer_wagner_global_min_cut, twosat_solve, Quadtree2D, NTT_PRIME_998244353,
};
use metml_tensor::{
    adi_peaceman_rachford_2d_heat, chambolle_pock_tv_denoise_1d, csr_bicgstab_f64,
    csr_ilu0_bicgstab_f64, fast_sweeping_eikonal_2d, golub_welsch_gauss_legendre, hosvd_tucker_3d,
    interior_point_ineq_qp, kabsch_procrustes_align_3d, mpc_receding_horizon_step,
    pseudospectral_viscous_burgers_1d, randomized_svd_f64, svd_jacobi_f64, sylvester_solve_f64,
    tvd_van_leer_advect_1d, ukf_unscented_update_2d_radar, wynn_epsilon_accelerate,
    yoshida_4th_order_symplectic, CooMatrix,
};

const CAT31: &str = "31. 대수정수론·조합알고리즘·SAT/제약해법·고급문자열·네트워크설계";
const CAT32: &str = "32. 미분기하·텐서분해·스펙트럼PDE·제어추정·전역최적화";

#[inline]
fn max_nan(it: impl IntoIterator<Item = f64>) -> f64 {
    super::max_nan_f64(it)
}

#[inline]
fn min_nan(it: impl IntoIterator<Item = f64>) -> f64 {
    super::min_nan_f64(it)
}

pub fn run_p401_to_p435() -> Vec<UseCaseResult> {
    vec![
        p401_ntt_exact_precipitation_pmf_convolution(),
        p402_garner_crt_dual_prf_radar_range_unfolding(),
        p403_dpll_sat_multi_satellite_pass_scheduling(),
        p404_twosat_dualpol_radar_channel_deconfliction(),
        p405_hopcroft_karp_dropsonde_aircraft_assignment(),
        p406_stoer_wagner_meteorological_backbone_mincut(),
        p407_gale_shapley_forecast_center_hpc_matching(),
        p408_aho_corasick_metar_hazard_multi_pattern_scan(),
        p409_manacher_barometric_oscillation_palindrome(),
        p410_lz77_weather_bulletin_lossless_compression(),
        p411_gf256_reed_solomon_satellite_downlink_erasure(),
        p412_quadtree_lightning_strike_aabb_spatial_index(),
        p413_knuth_exact_cover_polar_orbit_swath_partition(),
        p414_chacha20_radiosonde_telemetry_stream_cipher(),
        p415_siphash24_aws_telemetry_packet_mac(),
        p416_ntt_plus_crt_exact_large_integer_convolution(),
        p417_twosat_plus_hopcroft_karp_drone_fleet_dispatch(),
        p418_lz77_chacha20_rs_siphash_resilient_downlink(),
        p419_bicgstab_nonsymmetric_convection_diffusion(),
        p420_ilu0_preconditioned_bicgstab_acceleration(),
        p421_randomized_svd_spatiotemporal_anomaly_compression(),
        p422_hosvd_tucker_3d_reanalysis_tensor_compression(),
        p423_sylvester_equation_anisotropic_elliptic_solve(),
        p424_receding_horizon_mpc_stratospheric_balloon(),
        p425_ukf_polar_doppler_radar_branch_cut_tracking(),
        p426_adi_peaceman_rachford_2d_ground_heat_diffusion(),
        p427_pseudospectral_viscous_burgers_front_steepening(),
        p428_tvd_van_leer_muscl_square_plume_advection(),
        p429_fast_sweeping_eikonal_acoustic_wavefront_arrival(),
        p430_chambolle_pock_tv_cold_front_step_denoising(),
        p431_interior_point_qp_multi_reservoir_allocation(),
        p432_golub_welsch_gauss_legendre_machine_precision(),
        p433_wynn_epsilon_radiative_scattering_acceleration(),
        p434_yoshida_4th_order_symplectic_orbital_conservation(),
        p435_kabsch_so3_procrustes_lidar_cloud_registration(),
    ]
}

// ============================================================================
// Category 31: Algebra, Combinatorics, SAT/CSP, Strings & Network Design
// ============================================================================

fn p401_ntt_exact_precipitation_pmf_convolution() -> UseCaseResult {
    // Integer-scaled PMF of two 6-hour rainfall distributions (sum = 1000 each -> convolved sum = 1,000,000)
    let p_a = [120_u64, 250, 310, 180, 90, 50];
    let p_b = [80_u64, 220, 340, 210, 100, 50];
    let conv = ntt_poly_multiply_mod(&p_a, &p_b).unwrap();
    let mut naive = vec![0_u64; p_a.len() + p_b.len() - 1];
    for (i, &a) in p_a.iter().enumerate() {
        for (j, &b) in p_b.iter().enumerate() {
            naive[i + j] = (naive[i + j] + a * b) % NTT_PRIME_998244353;
        }
    }
    let total_mass: u64 = conv.iter().sum();
    let ok = conv == naive && total_mass == 1_000_000;
    UseCaseResult::new(
        "P401",
        CAT31,
        "소수체 수론변환 NTT(p=998244353) 기반 이산 강수 확률질량 합성곱 무오차 계산",
        ok,
        format!("NTT 길이={}, O(N²) 기준해 완전일치={}, 총확률질량={total_mass}", conv.len(), conv == naive),
    )
}

fn p402_garner_crt_dual_prf_radar_range_unfolding() -> UseCaseResult {
    // Dual-PRF weather radar staggered unambiguous ranges m1 = 149 km, m2 = 199 km (coprime -> 29,651 km)
    // Also test large 60-bit prime CRT reconstruction without u128 overflow
    let true_range_m = 247_813_u64;
    let (m1, m2) = (743_u64, 997_u64); // coprime unambiguous intervals in 100m bins -> 740,771
    let (rec_small, mod_small) =
        crt_pair_coprime_u128(true_range_m % m1, m1, true_range_m % m2, m2).unwrap();
    let big_target: u128 = 888_777_666_555_444_333;
    let (p1, p2) = (998_244_353_u64, 1_000_000_007_u64);
    let (rec_big, _) = crt_pair_coprime_u128(
        (big_target % p1 as u128) as u64,
        p1,
        (big_target % p2 as u128) as u64,
        p2,
    )
    .unwrap();
    let ok = rec_small == true_range_m as u128 && mod_small == 740_771 && rec_big == big_target;
    UseCaseResult::new(
        "P402",
        CAT31,
        "Garner 혼합기수 중국인의 나머지 정리(CRT) 이중 PRF 기상레이더 모호거리 128-bit 복원",
        ok,
        format!("레이더 거리 복원={rec_small} (참값 {true_range_m}), 대형 소수쌍 CRT 일치={}", rec_big == big_target),
    )
}

fn p403_dpll_sat_multi_satellite_pass_scheduling() -> UseCaseResult {
    // 6 imaging tasks with power mutexes and mandatory typhoon eye coverage clauses
    let clauses = vec![
        vec![1, 2],       // Pass 1 or Pass 2 must image Typhoon Eye
        vec![-1, -3],     // Thermal mutex between sensor modes 1 & 3
        vec![-2, 4, 5],   // Pass 2 requires downlink slot 4 or 5
        vec![-4, -5],     // Downlink slots 4 & 5 mutually exclusive
        vec![3, -5, 6],   // Backup calibration constraint
        vec![-6, 1],      // Calibration 6 requires Pass 1
        vec![-2, -4],     // Ground station conflict
    ];
    let model = dpll_sat_solve(6, &clauses).unwrap().unwrap();
    let all_clauses_sat = clauses.iter().all(|c| {
        c.iter().any(|&lit| {
            let val = model[lit.unsigned_abs() as usize - 1];
            if lit > 0 { val } else { !val }
        })
    });
    let unsat = dpll_sat_solve(2, &[vec![1, 2], vec![1, -2], vec![-1, 2], vec![-1, -2]]).unwrap();
    let ok = all_clauses_sat && unsat.is_none();
    UseCaseResult::new(
        "P403",
        CAT31,
        "반복 스택 DPLL(단위전파 + Jeroslow-Wang) 다중 기상위성 관측·다운링크 제약 CNF-SAT 해법",
        ok,
        format!("6변수 7절 SAT 해={model:?}, 모순 제약 UNSAT 판별={}", unsat.is_none()),
    )
}

fn p404_twosat_dualpol_radar_channel_deconfliction() -> UseCaseResult {
    // 5 radar sites assigning H/V frequency pair (true=Band-A, false=Band-B) under adjacency constraints
    let clauses_2 = [
        (1, 2),
        (-1, -2),
        (2, 3),
        (-2, -3),
        (3, 4),
        (-4, 5),
        (1, 5),
    ];
    let assign = twosat_solve(5, &clauses_2).unwrap().unwrap();
    let valid = clauses_2.iter().all(|&(a, b)| {
        let va = if a > 0 { assign[a as usize - 1] } else { !assign[(-a) as usize - 1] };
        let vb = if b > 0 { assign[b as usize - 1] } else { !assign[(-b) as usize - 1] };
        va || vb
    });
    // Odd 3-cycle of XORs is unsatisfiable
    let odd_cycle = [(1, 2), (-1, -2), (2, 3), (-2, -3), (3, 1), (-3, -1)];
    let unsat = twosat_solve(3, &odd_cycle).unwrap();
    let ok = valid && unsat.is_none();
    UseCaseResult::new(
        "P404",
        CAT31,
        "Tarjan 강연결요소 O(V+E) 2-SAT 기반 인접 기상레이더 주파수 비간섭 배정 및 홀수사이클 모순 검출",
        ok,
        format!("5사이트 무간섭 배정={assign:?}, 홀수 간섭사이클 UNSAT={}", unsat.is_none()),
    )
}

fn p405_hopcroft_karp_dropsonde_aircraft_assignment() -> UseCaseResult {
    // 6 storm sectors matched to 6 reconnaissance aircraft slots requiring multi-hop augmenting path
    let edges = [
        (0, 0),
        (0, 1),
        (1, 1),
        (1, 2),
        (2, 2),
        (2, 3),
        (3, 3),
        (3, 4),
        (4, 4),
        (4, 5),
        (5, 0),
    ];
    let (card, matching) = hopcroft_karp_bipartite_matching(6, 6, &edges).unwrap();
    let mut seen_r = [false; 6];
    for &opt_r in &matching {
        if let Some(r) = opt_r {
            seen_r[r] = true;
        }
    }
    let ok = card == 6 && seen_r.iter().all(|&b| b);
    UseCaseResult::new(
        "P405",
        CAT31,
        "Hopcroft-Karp O(E√V) 최단 증강경로 이분 매칭 기반 태풍 드롭존데 구역–정찰기 완전 할당",
        ok,
        format!("최대 매칭 크기={card}/6, 정찰기 슬롯 배정={matching:?}"),
    )
}

fn p406_stoer_wagner_meteorological_backbone_mincut() -> UseCaseResult {
    // East & West regional AWS clusters (0..3 and 4..7) bridged by two submarine cables (2.5 + 1.2 = 3.7 Gbps)
    let edges = [
        (0, 1, 20.0),
        (1, 2, 20.0),
        (2, 3, 20.0),
        (3, 0, 20.0),
        (0, 2, 15.0),
        (4, 5, 20.0),
        (5, 6, 20.0),
        (6, 7, 20.0),
        (7, 4, 20.0),
        (5, 7, 15.0),
        (2, 4, 2.5),
        (3, 5, 1.2),
    ];
    let (min_cut, side) = stoer_wagner_global_min_cut(8, &edges).unwrap();
    let west_same = side[0] == side[1] && side[1] == side[2] && side[2] == side[3];
    let east_same = side[4] == side[5] && side[5] == side[6] && side[6] == side[7];
    let ok = (min_cut - 3.7).abs() < 1e-12 && west_same && east_same && side[0] != side[4];
    UseCaseResult::new(
        "P406",
        CAT31,
        "Stoer-Wagner 전역 최소 컷 기반 권역별 기상통신 백본망 해저케이블 병목 용량(3.7 Gbps) 식별",
        ok,
        format!("전역 최소 컷 용량={min_cut:.2} Gbps, 동·서 클러스터 정확 분리={}", side[0] != side[4]),
    )
}

fn p407_gale_shapley_forecast_center_hpc_matching() -> UseCaseResult {
    let prop_prefs = vec![
        vec![0, 1, 2, 3],
        vec![1, 0, 3, 2],
        vec![0, 2, 1, 3],
        vec![1, 2, 0, 3],
    ];
    let recv_prefs = vec![
        vec![2, 0, 1, 3],
        vec![0, 3, 1, 2],
        vec![1, 2, 3, 0],
        vec![3, 2, 1, 0],
    ];
    let p2r = gale_shapley_stable_matching(4, &prop_prefs, &recv_prefs).unwrap();
    let mut r2p = [0usize; 4];
    for (p, &r) in p2r.iter().enumerate() {
        r2p[r] = p;
    }
    let mut blocking_pairs = 0usize;
    for p in 0..4 {
        let r_cur = p2r[p];
        for &r_better in &prop_prefs[p] {
            if r_better == r_cur {
                break;
            }
            let p_incumbent = r2p[r_better];
            let rank_p = recv_prefs[r_better].iter().position(|&x| x == p).unwrap();
            let rank_inc = recv_prefs[r_better]
                .iter()
                .position(|&x| x == p_incumbent)
                .unwrap();
            if rank_p < rank_inc {
                blocking_pairs += 1;
            }
        }
    }
    let ok = blocking_pairs == 0;
    UseCaseResult::new(
        "P407",
        CAT31,
        "Gale-Shapley 지연수락 안정 매칭 기반 지역 예보센터–슈퍼컴퓨터 클러스터 무차단쌍 할당",
        ok,
        format!("예보센터->HPC 매칭={p2r:?}, 불안정 차단 쌍(Blocking Pair)={blocking_pairs}건"),
    )
}

fn p408_aho_corasick_metar_hazard_multi_pattern_scan() -> UseCaseResult {
    let patterns: [&[u8]; 5] = [b"+TSRA", b"WS R", b"FG", b"FZFG", b"CB"];
    let metar = b"METAR RKSI 021100Z 25028G42KT 0400 +TSRA FZFG VV002 CB WS R15L RMK";
    let hits = aho_corasick_multi_search(&patterns, metar).unwrap();
    // Note "FZFG" must emit BOTH pattern 3 ("FZFG") and suffix pattern 2 ("FG") via dictionary link!
    let found_ids: Vec<usize> = hits.iter().map(|&(pid, _)| pid).collect();
    let ok = (0..5).all(|pid| found_ids.contains(&pid)) && hits.len() == 5;
    UseCaseResult::new(
        "P408",
        CAT31,
        "Aho-Corasick 실패·사전 링크 오토마타 기반 항공 METAR 전문 중첩 위험기상(FZFG/FG/+TSRA/WS) 동시 검출",
        ok,
        format!("탐지 위험코드 {}건(중첩 접미사 FZFG->FG 포함), 패턴ID={found_ids:?}", hits.len()),
    )
}

fn p409_manacher_barometric_oscillation_palindrome() -> UseCaseResult {
    // Encoded pressure tendency regime sequence containing symmetric 12-step atmospheric wave reflection
    let seq = b"UUDLR+ABCDCBA_XYZZYX_ABCDDCBA_123";
    let (start, len) = manacher_longest_palindrome(seq).unwrap();
    let pal = &seq[start..start + len];
    let is_sym = pal.iter().eq(pal.iter().rev());
    let ok = pal == b"DCBA_XYZZYX_ABCD" && len == 16 && is_sym;
    UseCaseResult::new(
        "P409",
        CAT31,
        "Manacher O(N) 선형시간 회문 알고리즘 기반 기압파 위상 반전 최장 대칭 구간 검출",
        ok,
        format!("최장 대칭구간='{}' (시작={start}, 길이={len})", core::str::from_utf8(pal).unwrap()),
    )
}

fn p410_lz77_weather_bulletin_lossless_compression() -> UseCaseResult {
    let bulletin = b"KMA_HEAVY_RAIN_WARNING_SEOUL_45MM_HR::KMA_HEAVY_RAIN_WARNING_SEOUL_60MM_HR::KMA_HEAVY_RAIN_WARNING_SEOUL_45MM_HR";
    let tokens = lz77_compress(bulletin, 256).unwrap();
    let restored = lz77_decompress(&tokens).unwrap();
    // Each LZ77 token serializes efficiently; token count is much smaller than raw byte length
    let bad_backref = lz77_decompress(&[(5, 3, Some(b'A'))]);
    let ok = restored == bulletin && tokens.len() < bulletin.len() / 2 && bad_backref.is_err();
    UseCaseResult::new(
        "P410",
        CAT31,
        "슬라이딩 윈도우 LZ77 반복 기상특보 전문 무손실 압축·복원 및 불법 역참조 차단",
        ok,
        format!("원본 {}B -> LZ77 {}토큰 (무손실 일치={}, 불법 역참조 차단=true)", bulletin.len(), tokens.len(), restored == bulletin),
    )
}

fn p411_gf256_reed_solomon_satellite_downlink_erasure() -> UseCaseResult {
    let shards = vec![
        b"GK2A_CH13_IR_ROW00_PAYLOAD_32BYT".to_vec(),
        b"GK2A_CH13_IR_ROW01_PAYLOAD_32BYT".to_vec(),
        b"GK2A_CH13_IR_ROW02_PAYLOAD_32BYT".to_vec(),
        b"GK2A_CH13_IR_ROW03_PAYLOAD_32BYT".to_vec(),
    ];
    let codeword = gf256_reed_solomon_systematic_encode(&shards, 3).unwrap();
    let mut rx: Vec<Option<Vec<u8>>> = codeword.into_iter().map(Some).collect();
    // Erase 3 out of 7 shards (2 data shards + 1 parity shard due to rain attenuation)
    rx[0] = None;
    rx[3] = None;
    rx[5] = None;
    let recovered = gf256_reed_solomon_reconstruct(&rx, 4).unwrap();
    let ok = recovered == shards;
    UseCaseResult::new(
        "P411",
        CAT31,
        "GF(2⁸) 코시 행렬 체계적 Reed-Solomon(7,4) 소거부호 강우감쇠 위성 다운링크 3샤드 손실 완벽 복구",
        ok,
        format!("7샤드 중 3샤드(0,3,5번) 소실 -> 4개 원본 데이터 샤드 100% 비트 일치={ok}"),
    )
}

fn p412_quadtree_lightning_strike_aabb_spatial_index() -> UseCaseResult {
    let mut strikes = Vec::with_capacity(120);
    for i in 0..120 {
        let lon = 124.0 + ((i * 37) % 80) as f64 * 0.1; // 124..132 E
        let lat = 33.0 + ((i * 53) % 60) as f64 * 0.1; // 33..39 N
        strikes.push((lon, lat));
    }
    let qt = Quadtree2D::build((124.0, 33.0, 132.0, 39.0), &strikes, 4).unwrap();
    let box_seoul = (126.5, 37.0, 127.8, 38.0);
    let hits = qt.query_aabb(box_seoul).unwrap();
    let brute: Vec<usize> = strikes
        .iter()
        .enumerate()
        .filter_map(|(idx, &(x, y))| {
            (x >= box_seoul.0 && x <= box_seoul.2 && y >= box_seoul.1 && y <= box_seoul.3)
                .then_some(idx)
        })
        .collect();
    let ok = hits == brute && !hits.is_empty();
    UseCaseResult::new(
        "P412",
        CAT31,
        "깊이 안전 2차원 쿼드트리(Quadtree2D) 수도권 경계상자(AABB) 낙뢰 공간 질의 정확성 검증",
        ok,
        format!("총 120개 낙뢰 중 수도권 AABB 검출={}건 (전수탐색 100% 일치)", hits.len()),
    )
}

fn p413_knuth_exact_cover_polar_orbit_swath_partition() -> UseCaseResult {
    // 12 longitude zones 0..12 covered by candidate polar-orbit satellite swaths
    let swaths = vec![
        vec![0, 1, 2],
        vec![0, 1, 3, 4],
        vec![2, 5, 6],
        vec![3, 4, 7],
        vec![5, 6, 8, 9],
        vec![7, 10, 11],
        vec![8, 9, 10, 11],
        vec![8, 9],
        vec![2, 3, 4],
    ];
    let chosen = exact_cover_backtrack(12, &swaths).unwrap().unwrap();
    let mut count = [0usize; 12];
    for &ri in &chosen {
        for &c in &swaths[ri] {
            count[c] += 1;
        }
    }
    let ok = count.iter().all(|&c| c == 1);
    UseCaseResult::new(
        "P413",
        CAT31,
        "Knuth Algorithm X(MRV) 정확 덮개 기반 전구 12경도대 무중복·무공백 극궤도 위성 스와스 분할",
        ok,
        format!("선택 스와스 인덱스={chosen:?}, 12개 전 구역 단일 피복={ok}"),
    )
}

fn p414_chacha20_radiosonde_telemetry_stream_cipher() -> UseCaseResult {
    let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
    let nonce: [u8; 12] = [0x20, 0x27, 0x01, 0x02, 0x4b, 0x4d, 0x41, 0x00, 0, 0, 0, 1];
    let telemetry = b"SONDE_47108_P=500.0hPa_T=-18.4C_TD=-24.1C_U=34.2KT_V=12.8KT_GPS_OK_BLOCK2_PADDING!";
    let cipher = chacha20_xor_stream(&key, &nonce, 1, telemetry).unwrap();
    let plain = chacha20_xor_stream(&key, &nonce, 1, &cipher).unwrap();
    let wrap_blocked = chacha20_xor_stream(&key, &nonce, u32::MAX, telemetry).is_err();
    let ok = plain == telemetry && cipher != telemetry && wrap_blocked;
    UseCaseResult::new(
        "P414",
        CAT31,
        "RFC 8439 ChaCha20 스트림 암호 라디오존데 다중블록 텔레메트리 암·복호화 및 카운터 오버플로 차단",
        ok,
        format!("{}B 암·복호화 일치=true, u32::MAX 블록 카운터 재사용 차단={wrap_blocked}", telemetry.len()),
    )
}

fn p415_siphash24_aws_telemetry_packet_mac() -> UseCaseResult {
    let key = [0x0706_0504_0302_0100_u64, 0x0f0e_0d0c_0b0a_0908_u64];
    let pkt = b"AWS_STN=108|SLP=1013.2|TEMP=22.4|RAIN=0.0";
    let tag_ok = siphash24_mac(&key, pkt);
    let mut tampered = *pkt;
    tampered[38] = b'9'; // flip RAIN=0.0 -> RAIN=9.0
    let tag_tampered = siphash24_mac(&key, &tampered);
    let wrong_key_tag = siphash24_mac(&[key[0] ^ 1, key[1]], pkt);
    let ok = tag_ok != tag_tampered && tag_ok != wrong_key_tag;
    UseCaseResult::new(
        "P415",
        CAT31,
        "SipHash-2-4 64-bit 키잉 PRF/MAC 기반 자동기상관측(AWS) 전문 1바이트 위변조 검출",
        ok,
        format!("정상 MAC=0x{tag_ok:016x} vs 1B 변조 MAC=0x{tag_tampered:016x} (즉시 검출)"),
    )
}

fn p416_ntt_plus_crt_exact_large_integer_convolution() -> UseCaseResult {
    // Reconstruct exact integer convolution exceeding 998,244,353 via NTT mod 998,244,353 + direct mod 1,000,000,007 + Garner CRT!
    let a = [600_000_u64, 800_000, 750_000];
    let b = [500_000_u64, 900_000, 400_000];
    let m1 = NTT_PRIME_998244353;
    let m2 = 1_000_000_007_u64;
    let r1_vec = ntt_poly_multiply_mod(&a, &b).unwrap();
    let mut exact = Vec::with_capacity(r1_vec.len());
    for k in 0..r1_vec.len() {
        let mut r2 = 0_u64;
        for i in 0..a.len() {
            if k >= i && k - i < b.len() {
                r2 = ((r2 as u128 + a[i] as u128 * b[k - i] as u128) % m2 as u128) as u64;
            }
        }
        let (val, _) = crt_pair_coprime_u128(r1_vec[k], m1, r2, m2).unwrap();
        exact.push(val);
    }
    // Middle coefficient k=2: 6e5*4e5 + 8e5*9e5 + 7.5e5*5e5 = 2.4e11 + 7.2e11 + 3.75e11 = 1,335,000,000,000 (> m1!)
    let ok = exact[2] == 1_335_000_000_000_u128 && exact[1] == 940_000_000_000_u128;
    UseCaseResult::new(
        "P416",
        CAT31,
        "NTT(mod 998244353) + Garner CRT 결합 32-bit 소수 한계 초과 초거대 정수 합성곱 무오차 복원",
        ok,
        format!("복원 중심계수 c₂={} (> p_NTT={}, 오차=0)", exact[2], m1),
    )
}

fn p417_twosat_plus_hopcroft_karp_drone_fleet_dispatch() -> UseCaseResult {
    // Step 1: 2-SAT selects conflict-free radio channel polarity for 4 weather drones
    let ch = twosat_solve(4, &[(1, 2), (-1, -2), (3, 4), (-2, 3)])
        .unwrap()
        .unwrap();
    // Step 2: Build compatible drone -> storm-cell edges conditioned on assigned channel
    let mut edges = vec![(0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (2, 3)];
    if ch[0] != ch[1] {
        edges.push((1, 0));
    }
    let (matched, _) = hopcroft_karp_bipartite_matching(4, 4, &edges).unwrap();
    let ok = matched == 4;
    UseCaseResult::new(
        "P417",
        CAT31,
        "2-SAT 무선채널 비간섭 배정 + Hopcroft-Karp 이분 매칭 결합 기상관측 드론 편대 동시 출격",
        ok,
        format!("2-SAT 채널배정={ch:?} -> 드론-대류셀 매칭={matched}/4대 완료"),
    )
}

fn p418_lz77_chacha20_rs_siphash_resilient_downlink() -> UseCaseResult {
    let raw = b"TYPHOON_EYE_DROPSONDE_932HPA_62MPS::TYPHOON_EYE_DROPSONDE_932HPA_62MPS::VALIDATED!";
    let toks = lz77_compress(raw, 128).unwrap();
    let mut packed = Vec::with_capacity(toks.len() * 6);
    for &(d, l, lit) in &toks {
        packed.extend_from_slice(&d.to_le_bytes());
        packed.extend_from_slice(&l.to_le_bytes());
        packed.push(u8::from(lit.is_some()));
        packed.push(lit.unwrap_or(0));
    }
    while packed.len() % 4 != 0 {
        packed.push(0);
    }
    let key_enc = [0x42u8; 32];
    let nonce = [0x09u8; 12];
    let mac_key = [0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321];
    let tag_tx = siphash24_mac(&mac_key, raw);
    let ct = chacha20_xor_stream(&key_enc, &nonce, 7, &packed).unwrap();
    let slen = ct.len() / 4;
    let data_shards: Vec<Vec<u8>> = (0..4)
        .map(|i| ct[i * slen..(i + 1) * slen].to_vec())
        .collect();
    let rs = gf256_reed_solomon_systematic_encode(&data_shards, 2).unwrap();
    let mut rx: Vec<Option<Vec<u8>>> = rs.into_iter().map(Some).collect();
    rx[1] = None;
    rx[4] = None;
    let rec_shards = gf256_reed_solomon_reconstruct(&rx, 4).unwrap();
    let rec_ct: Vec<u8> = rec_shards.into_iter().flatten().collect();
    let rec_packed = chacha20_xor_stream(&key_enc, &nonce, 7, &rec_ct).unwrap();
    let mut rec_toks = Vec::with_capacity(toks.len());
    for chunk in rec_packed[..toks.len() * 6].as_chunks::<6>().0 {
        let d = u16::from_le_bytes([chunk[0], chunk[1]]);
        let l = u16::from_le_bytes([chunk[2], chunk[3]]);
        let lit = if chunk[4] == 1 { Some(chunk[5]) } else { None };
        rec_toks.push((d, l, lit));
    }
    let rec_raw = lz77_decompress(&rec_toks).unwrap();
    let tag_rx = siphash24_mac(&mac_key, &rec_raw);
    let ok = rec_raw == raw && tag_tx == tag_rx;
    UseCaseResult::new(
        "P418",
        CAT31,
        "LZ77 압축 + ChaCha20 암호화 + Reed-Solomon(6,4) 2샤드 소거복구 + SipHash-2-4 인증 통합 링크",
        ok,
        format!("2샤드 소실 복원 후 평문 일치={}, SipHash MAC=0x{tag_rx:016x}", rec_raw == raw),
    )
}

// ============================================================================
// Category 32: Tensor Decompositions, Spectral PDEs, Optimal Control & Geometry
// ============================================================================

fn build_nonsymmetric_convdiff_csr(n: usize, peclet_beta: f32) -> metml_tensor::CsrMatrix {
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..n {
        rows.push(i as u32);
        cols.push(i as u32);
        vals.push(4.0_f32);
        if i > 0 {
            rows.push(i as u32);
            cols.push((i - 1) as u32);
            vals.push(-1.0 - peclet_beta);
        }
        if i + 1 < n {
            rows.push(i as u32);
            cols.push((i + 1) as u32);
            vals.push(-1.0 + peclet_beta);
        }
        if i >= 4 {
            rows.push(i as u32);
            cols.push((i - 4) as u32);
            vals.push(-0.35);
        }
        if i + 4 < n {
            rows.push(i as u32);
            cols.push((i + 4) as u32);
            vals.push(-0.20);
        }
    }
    CooMatrix::new(n, n, rows, cols, vals).unwrap().to_csr_radix()
}

fn p419_bicgstab_nonsymmetric_convection_diffusion() -> UseCaseResult {
    let n = 48usize;
    let a = build_nonsymmetric_convdiff_csr(n, 0.55);
    let b: Vec<f64> = (0..n).map(|i| ((i as f64 + 1.0) * 0.2).sin() + 1.0).collect();
    let out = csr_bicgstab_f64(&a, &b, 1e-10, 200).unwrap();
    let ok = out.residual_norm < 1e-9 && out.x.iter().all(|v| v.is_finite());
    UseCaseResult::new(
        "P419",
        CAT32,
        "van der Vorst BiCGSTAB 기반 이류 우세 비대칭 이류-확산(Convection-Diffusion) 희소 선형계 해법",
        ok,
        format!("N={n} 비대칭 CSR: {}회 반복 수렴, 실제 잔차 ||Ax-b||₂={:.2e}", out.iters, out.residual_norm),
    )
}

fn p420_ilu0_preconditioned_bicgstab_acceleration() -> UseCaseResult {
    let n = 64usize;
    let a = build_nonsymmetric_convdiff_csr(n, 0.65);
    let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.17).cos()).collect();
    let plain = csr_bicgstab_f64(&a, &b, 1e-10, 300).unwrap();
    let precond = csr_ilu0_bicgstab_f64(&a, &b, 1e-10, 300).unwrap();
    let diff = max_nan(plain.x.iter().zip(&precond.x).map(|(u, v)| (u - v).abs()));
    let ok = precond.iters < plain.iters && precond.residual_norm < 1e-9 && diff < 1e-7;
    UseCaseResult::new(
        "P420",
        CAT32,
        "희소 패턴 보존 ILU(0) 전처리 BiCGSTAB의 비전처리 크릴로프 대비 반복 수 단축 검증",
        ok,
        format!("반복 횟수: BiCGSTAB={}회 -> ILU(0)-BiCGSTAB={}회, 해 일치오차={diff:.2e}", plain.iters, precond.iters),
    )
}

fn p421_randomized_svd_spatiotemporal_anomaly_compression() -> UseCaseResult {
    // 24 x 18 matrix with dominant rank-3 synoptic teleconnection modes + tiny noise
    let (m, n) = (24usize, 18usize);
    let mut mat = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let fi = i as f64 / m as f64;
            let fj = j as f64 / n as f64;
            let mode1 = 12.0 * (2.0 * PI * fi).sin() * (2.0 * PI * fj).cos();
            let mode2 = 5.0 * (4.0 * PI * fi).cos() * (2.0 * PI * fj).sin();
            let mode3 = 2.0 * (fi - 0.5) * (fj - 0.5);
            let noise = 1e-3 * ((i * 7 + j * 13) as f64).sin();
            mat[i * n + j] = mode1 + mode2 + mode3 + noise;
        }
    }
    let exact = svd_jacobi_f64(m, n, &mat).unwrap();
    let rsvd = randomized_svd_f64(m, n, &mat, 3, 4, 2, 421).unwrap();
    let s_err = max_nan((0..3).map(|k| (exact.s[k] - rsvd.s[k]).abs() / exact.s[0]));
    let ok = rsvd.s.len() == 3 && s_err < 1e-4;
    UseCaseResult::new(
        "P421",
        CAT32,
        "Halko-Martinsson-Tropp Randomized SVD(부분공간 반복 q=2) 시공간 기상 아노말리 상위 3모드 추출",
        ok,
        format!("상위 3특이값=[{:.2}, {:.2}, {:.2}], 정확 SVD 대비 상대오차={s_err:.2e}", rsvd.s[0], rsvd.s[1], rsvd.s[2]),
    )
}

fn p422_hosvd_tucker_3d_reanalysis_tensor_compression() -> UseCaseResult {
    // 6 x 8 x 5 [lat x lon x level] separable 2-mode atmospheric field compressed to Tucker rank (2, 2, 2)
    let (d0, d1, d2) = (6usize, 8usize, 5usize);
    let mut x = vec![0.0_f64; d0 * d1 * d2];
    for i in 0..d0 {
        for j in 0..d1 {
            for k in 0..d2 {
                let m1 = ((i as f64 + 0.5) * 0.4).sin()
                    * ((j as f64) * 0.7).cos()
                    * (1.0 - 0.15 * k as f64);
                let m2 = 0.4 * ((i as f64) * 0.8).cos() * ((j as f64) * 0.3).sin() * (k as f64 * 0.5).cos();
                x[(i * d1 + j) * d2 + k] = m1 + m2;
            }
        }
    }
    let (core, rec, rmse) = hosvd_tucker_3d(d0, d1, d2, &x, (2, 2, 2)).unwrap();
    let ok = core.len() == 8 && rec.len() == d0 * d1 * d2 && rmse < 1e-10;
    UseCaseResult::new(
        "P422",
        CAT32,
        "3차원 HOSVD/Tucker 분해([6×8×5] -> 코어 [2×2×2], 30배 코어 압축) 무손실 대기장 복원",
        ok,
        format!("원본 240원소 -> Tucker 코어 {}원소, 복원 Frobenius RMSE={rmse:.2e}", core.len()),
    )
}

fn p423_sylvester_equation_anisotropic_elliptic_solve() -> UseCaseResult {
    // Solve A X + X B = C where A (4x4) and B (3x3) are SPD tridiagonal operators
    let a = [
        3.0, -1.0, 0.0, 0.0,
        -1.0, 3.0, -1.0, 0.0,
        0.0, -1.0, 3.0, -1.0,
        0.0, 0.0, -1.0, 3.0,
    ];
    let b = [
        2.5, -0.5, 0.0,
        -0.5, 2.5, -0.5,
        0.0, -0.5, 2.5,
    ];
    let c: Vec<f64> = (0..12).map(|k| (k as f64 + 1.0) * 0.5).collect();
    let x = sylvester_solve_f64(4, &a, 3, &b, &c).unwrap();
    let mut max_res = 0.0_f64;
    for i in 0..4 {
        for j in 0..3 {
            let mut ax_xb = 0.0;
            for p in 0..4 {
                ax_xb += a[i * 4 + p] * x[p * 3 + j];
            }
            for q in 0..3 {
                ax_xb += x[i * 3 + q] * b[q * 3 + j];
            }
            max_res = max_nan([max_res, (ax_xb - c[i * 3 + j]).abs()]);
        }
    }
    let ok = max_res < 1e-12;
    UseCaseResult::new(
        "P423",
        CAT32,
        "실베스터 행렬 방정식(A X + X B = C) 크로네커 해법 기반 이방성 타원형 연산자 정확 역산",
        ok,
        format!("4×3 Sylvester 해 복원 최대잔차 max|AX + XB - C|={max_res:.2e}"),
    )
}

fn p424_receding_horizon_mpc_stratospheric_balloon() -> UseCaseResult {
    // 2-state altitude/vertical-velocity balloon dynamics x_{t+1} = A x_t + B u_t with |u_t| <= 1.2
    let a = [1.0, 0.25, 0.0, 0.94];
    let b = [0.03, 0.25];
    let mut x = [4.5_f64, 1.2]; // +4.5 km altitude offset, ascending +1.2
    let init_norm = (x[0] * x[0] + x[1] * x[1]).sqrt();
    let mut max_u = 0.0_f64;
    for _ in 0..35 {
        let u_seq =
            mpc_receding_horizon_step(2, 1, &a, &b, &x, 8, &[10.0, 2.0], &[0.4], 1.2).unwrap();
        let u0 = u_seq[0];
        max_u = max_nan([max_u, u0.abs()]);
        let nx0 = a[0] * x[0] + a[1] * x[1] + b[0] * u0;
        let nx1 = a[2] * x[0] + a[3] * x[1] + b[1] * u0;
        x = [nx0, nx1];
    }
    let final_norm = (x[0] * x[0] + x[1] * x[1]).sqrt();
    let ok = max_u <= 1.2 + 1e-9 && final_norm < init_norm * 0.05;
    UseCaseResult::new(
        "P424",
        CAT32,
        "입력 포화 제약(|u|≤1.2) Receding-Horizon 선형 MPC 성층권 관측기구 고도 안정화 제어",
        ok,
        format!("초기 상태노름 {init_norm:.2} -> 35스텝 후 {final_norm:.4}, 최대제어입력 |u|={max_u:.3}≤1.2"),
    )
}

fn p425_ukf_polar_doppler_radar_branch_cut_tracking() -> UseCaseResult {
    // Storm near (-20 km, +0.5 km) right across the ±pi radar azimuth branch cut!
    let prior_mean = [-20.0_f64, -1.2];
    let prior_cov = [4.0_f64, 0.2, 0.2, 2.5];
    let true_xy = [-20.0_f64, 0.8];
    let obs_rb = [true_xy[0].hypot(true_xy[1]), true_xy[1].atan2(true_xy[0])]; // bearing ~ +3.1016 rad (+177.7 deg), prior bearing ~ -3.0817 rad!
    let (post_mean, post_cov) =
        ukf_unscented_update_2d_radar(prior_mean, prior_cov, obs_rb, [0.25, 0.0004]).unwrap();
    let err_before = ((prior_mean[0] - true_xy[0]).powi(2) + (prior_mean[1] - true_xy[1]).powi(2)).sqrt();
    let err_after = ((post_mean[0] - true_xy[0]).powi(2) + (post_mean[1] - true_xy[1]).powi(2)).sqrt();
    let trace_before = prior_cov[0] + prior_cov[3];
    let trace_after = post_cov[0] + post_cov[3];
    let ok = err_after < err_before * 0.25 && trace_after < trace_before * 0.35;
    UseCaseResult::new(
        "P425",
        CAT32,
        "무향 칼만 필터(UKF) 도플러 레이더 극좌표 방위각 ±π 분기선 교차 태풍 중심 비선형 위치 추정",
        ok,
        format!("±π 경계 위치오차 {err_before:.2}km -> UKF {err_after:.3}km, 공분산합 {trace_before:.2}->{trace_after:.3}"),
    )
}

fn p426_adi_peaceman_rachford_2d_ground_heat_diffusion() -> UseCaseResult {
    // Compare 2D ADI against exact eigenmode u(x,y,t) = sin(pi x) sin(pi y) exp(-2 kappa pi^2 t) on [0,1]^2!
    let (nx, ny) = (17usize, 17usize);
    let h = 1.0 / ((nx - 1) as f64);
    let kappa = 0.05_f64;
    let dt = 0.02_f64; // Explicit 2D FTCS limit would be h^2/(4*kappa) = 0.0195 -> ADI is unconditionally stable past explicit limit!
    let steps = 10usize;
    let mut u0 = vec![0.0_f64; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            let x = ix as f64 * h;
            let y = iy as f64 * h;
            u0[iy * nx + ix] = (PI * x).sin() * (PI * y).sin();
        }
    }
    let u_num = adi_peaceman_rachford_2d_heat(nx, ny, &u0, kappa, h, h, dt, steps).unwrap();
    let decay = (-2.0 * kappa * PI * PI * (steps as f64 * dt)).exp();
    let max_err = max_nan(
        u_num
            .iter()
            .zip(&u0)
            .map(|(&un, &ui)| (un - ui * decay).abs()),
    );
    let ok = max_err < 2e-3;
    UseCaseResult::new(
        "P426",
        CAT32,
        "2차원 Peaceman-Rachford ADI 교대방향 암시적 열확산 해법 초임계 시간간격 해석해 정밀 일치",
        ok,
        format!("17×17 격자 10스텝(명시적 한계 초과 Δt) 해석해 대비 최대오차={max_err:.2e}"),
    )
}

fn p427_pseudospectral_viscous_burgers_front_steepening() -> UseCaseResult {
    let n = 64usize;
    let l_dom = 2.0 * PI;
    let u0: Vec<f64> = (0..n)
        .map(|i| (2.0 * PI * (i as f64) / (n as f64)).sin())
        .collect();
    let dx = l_dom / (n as f64);
    let grad0 = max_nan((0..n).map(|i| ((u0[(i + 1) % n] - u0[i]) / dx).abs()));
    let u1 = pseudospectral_viscous_burgers_1d(&u0, l_dom, 0.03, 0.01, 75).unwrap();
    let grad1 = max_nan((0..n).map(|i| ((u1[(i + 1) % n] - u1[i]) / dx).abs()));
    let mean1 = u1.iter().sum::<f64>() / (n as f64);
    let e0: f64 = u0.iter().map(|v| v * v).sum();
    let e1: f64 = u1.iter().map(|v| v * v).sum();
    // Nonlinear advection steepens gradient near x=pi while viscosity dissipates kinetic energy and preserves zero mean!
    let ok = grad1 > grad0 * 2.2 && e1 < e0 && mean1.abs() < 1e-12;
    UseCaseResult::new(
        "P427",
        CAT32,
        "Orszag 2/3 탈에일리어싱 푸리에 의사스펙트럼 1D 점성 Burgers 전선 급격화 및 운동량 보존",
        ok,
        format!("최대 기울기 |u_x|: {grad0:.2} -> {grad1:.2} (전선 급격화), 평균보존={mean1:.1e}"),
    )
}

fn p428_tvd_van_leer_muscl_square_plume_advection() -> UseCaseResult {
    let n = 64usize;
    let u0: Vec<f64> = (0..n)
        .map(|i| if (16..32).contains(&i) { 1.0 } else { 0.0 })
        .collect();
    let tv = |v: &[f64]| -> f64 { (0..v.len()).map(|i| (v[(i + 1) % v.len()] - v[i]).abs()).sum() };
    let tv0 = tv(&u0);
    let u1 = tvd_van_leer_advect_1d(&u0, 1.0, 1.0, 0.4, 40).unwrap();
    let tv1 = tv(&u1);
    let min_u = min_nan(u1.iter().copied());
    let max_u = max_nan(u1.iter().copied());
    let mass_err = (u1.iter().sum::<f64>() - u0.iter().sum::<f64>()).abs();
    let ok = tv1 <= tv0 + 1e-12 && min_u >= -1e-12 && max_u <= 1.0 + 1e-12 && mass_err < 1e-11;
    UseCaseResult::new(
        "P428",
        CAT32,
        "van Leer 조화 플럭스 제한자 TVD MUSCL 불연속 오염 플룸 이류 총변동 감소(TVD)·무진동 검증",
        ok,
        format!("총변동 TV: {tv0:.4} -> {tv1:.4} (≤TV₀), 범위=[{min_u:.4}, {max_u:.4}], 질량오차={mass_err:.1e}"),
    )
}

fn p429_fast_sweeping_eikonal_acoustic_wavefront_arrival() -> UseCaseResult {
    // Homogeneous slowness s = 2.0 s/km on 10 km x 10 km domain: compare 21x21 (h=0.5) vs 41x41 (h=0.25)
    let s_coarse = vec![2.0_f64; 21 * 21];
    let t_coarse = fast_sweeping_eikonal_2d(21, 21, &s_coarse, (10, 10), 0.5, 4).unwrap();
    let s_fine = vec![2.0_f64; 41 * 41];
    let t_fine = fast_sweeping_eikonal_2d(41, 41, &s_fine, (20, 20), 0.25, 4).unwrap();
    let axis_err = (t_fine[20 * 41 + 40] - 10.0).abs(); // distance 5 km * slowness 2 = 10.0 s
    let diag_exact = 2.0 * (5.0_f64.hypot(5.0));
    let err_coarse = (t_coarse[20 * 21 + 20] - diag_exact).abs();
    let err_fine = (t_fine[40 * 41 + 40] - diag_exact).abs();
    let ok = axis_err < 1e-12 && err_fine < err_coarse * 0.65 && err_fine < 0.55;
    UseCaseResult::new(
        "P429",
        CAT32,
        "Zhao 4사분면 고속 스위핑(Fast Sweeping) 2D Eikonal 방정식 대기 음파/지진파 최초 도달시간 추적",
        ok,
        format!("축방향 오차={axis_err:.2e}, 대각 격자수렴 오차 {err_coarse:.3}s -> {err_fine:.3}s"),
    )
}

fn p430_chambolle_pock_tv_cold_front_step_denoising() -> UseCaseResult {
    // Sharp cold-front temperature drop from +12 C to -2 C at index 24 corrupted by sensor noise
    let n = 48usize;
    let clean: Vec<f64> = (0..n).map(|i| if i < 24 { 12.0 } else { -2.0 }).collect();
    let noisy: Vec<f64> = clean
        .iter()
        .enumerate()
        .map(|(i, &v)| v + 1.4 * ((i as f64 * 1.9).sin() - 0.5 * (i as f64 * 3.1).cos()))
        .collect();
    let denoised = chambolle_pock_tv_denoise_1d(&noisy, 2.2, 160).unwrap();
    let rmse_noisy = (noisy.iter().zip(&clean).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n as f64).sqrt();
    let rmse_tv = (denoised.iter().zip(&clean).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n as f64).sqrt();
    let jump_preserved = denoised[22] - denoised[25];
    let ok = rmse_tv < rmse_noisy * 0.35 && jump_preserved > 11.5;
    UseCaseResult::new(
        "P430",
        CAT32,
        "Chambolle-Pock 원시-쌍대 1D Total Variation(ROF) 한랭전선 급강하 불연속 경계 보존 잡음 제거",
        ok,
        format!("RMSE {rmse_noisy:.3}K -> TV 복원 {rmse_tv:.3}K, 전선 급강하 폭 보존={jump_preserved:.2}K"),
    )
}

fn p431_interior_point_qp_multi_reservoir_allocation() -> UseCaseResult {
    // Minimize 0.5 * ((x0 - 4)^2 + (x1 - 4)^2) = 0.5 x^T I x - [4, 4]^T x + const
    // subject to x0 + x1 < 5, -x0 < 0, -x1 < 0 -> exact constrained optimum x* = [2.5, 2.5]!
    let q = [1.0, 0.0, 0.0, 1.0];
    let c = [-4.0, -4.0];
    let a_ineq = [1.0, 1.0, -1.0, 0.0, 0.0, -1.0];
    let b_ineq = [5.0, 0.0, 0.0];
    let x_opt = interior_point_ineq_qp(2, 3, &q, &c, &a_ineq, &b_ineq, &[1.0, 1.0]).unwrap();
    let err = ((x_opt[0] - 2.5).powi(2) + (x_opt[1] - 2.5).powi(2)).sqrt();
    let strictly_feasible = x_opt[0] + x_opt[1] <= 5.0 + 1e-6 && x_opt[0] > 0.0 && x_opt[1] > 0.0;
    let ok = err < 1e-4 && strictly_feasible;
    UseCaseResult::new(
        "P431",
        CAT32,
        "로그 장벽 뉴턴 내부점(Interior-Point) 부등식 제약 QP 다중 저수지 총방류 한계 최적 배분",
        ok,
        format!("최적 배분=[{:.5}, {:.5}] (해석해 [2.5, 2.5], 오차={err:.2e})", x_opt[0], x_opt[1]),
    )
}

fn p432_golub_welsch_gauss_legendre_machine_precision() -> UseCaseResult {
    // 8-point Golub-Welsch Gauss-Legendre integrates degree 2*8 - 1 = 15 polynomial x^14 + 3 x^8 - x^2 exactly!
    // Integral_{-1}^1 (x^14 + 3 x^8 - x^2) dx = 2/15 + 6/9 - 2/3 = 2/15
    let (nodes, weights) = golub_welsch_gauss_legendre(8).unwrap();
    let quad: f64 = nodes
        .iter()
        .zip(&weights)
        .map(|(&x, &w)| w * (x.powi(14) + 3.0 * x.powi(8) - x.powi(2)))
        .sum();
    let exact = 2.0 / 15.0;
    let err = (quad - exact).abs();
    let ok = err < 1e-14 && (weights.iter().sum::<f64>() - 2.0).abs() < 1e-14;
    UseCaseResult::new(
        "P432",
        CAT32,
        "Golub-Welsch 대칭 삼중대각 고유값 분해 8점 Gauss-Legendre 구적법 14차 다항식 기계정밀도 적분",
        ok,
        format!("구적값={quad:.15} (정확해 2/15={exact:.15}, 오차={err:.2e})"),
    )
}

fn p433_wynn_epsilon_radiative_scattering_acceleration() -> UseCaseResult {
    // Slowly converging Leibniz alternating series 4 * sum_{k=0}^n (-1)^k / (2k + 1) -> pi
    let mut partial = Vec::with_capacity(11);
    let mut s = 0.0_f64;
    for k in 0..11 {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        s += 4.0 * sign / (2 * k + 1) as f64;
        partial.push(s);
    }
    let raw_err = (partial[10] - PI).abs();
    let accel = wynn_epsilon_accelerate(&partial).unwrap();
    let accel_err = (accel - PI).abs();
    let ok = accel_err < 1e-7 && accel_err < raw_err * 1e-5;
    UseCaseResult::new(
        "P433",
        CAT32,
        "Wynn ε-알고리즘 파데 수열 가속 기반 11항 교대 산란 급수의 10만 배 이상 수렴 오차 감축",
        ok,
        format!("11항 단순합 오차={raw_err:.2e} -> Wynn ε 가속 오차={accel_err:.2e}"),
    )
}

fn p434_yoshida_4th_order_symplectic_orbital_conservation() -> UseCaseResult {
    // 2D Kepler orbit H = 0.5 ||p||^2 - 1 / ||q|| with eccentricity e = 0.4: r_peri = 0.6, v_peri = sqrt((1+e)/(1-e))
    let e = 0.4_f64;
    let q0 = [1.0 - e, 0.0];
    let p0 = [0.0, ((1.0 + e) / (1.0 - e)).sqrt()];
    let energy = |q: &[f64], p: &[f64]| -> f64 {
        0.5 * (p[0] * p[0] + p[1] * p[1]) - 1.0 / (q[0] * q[0] + q[1] * q[1]).sqrt()
    };
    let h0 = energy(&q0, &p0);
    let (qf, pf) = yoshida_4th_order_symplectic(&q0, &p0, 1.0, 0.01, 628, |q| {
        let r2 = q[0] * q[0] + q[1] * q[1];
        let r3 = r2 * r2.sqrt();
        vec![-q[0] / r3, -q[1] / r3]
    })
    .unwrap();
    let hf = energy(&qf, &pf);
    let drift = (hf - h0).abs();
    let ok = drift < 1e-7;
    UseCaseResult::new(
        "P434",
        CAT32,
        "Yoshida 4차 3단계 심플렉틱 적분기 타원 케플러 궤도(e=0.4) 장기 해밀토니안 에너지 보존",
        ok,
        format!("628스텝 궤도 적분 에너지 드리프트 |H(T)-H(0)|={drift:.2e} (< 1e-7)"),
    )
}

fn p435_kabsch_so3_procrustes_lidar_cloud_registration() -> UseCaseResult {
    let src: [[f64; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.5],
        [0.0, 3.0, -0.4],
        [1.2, 1.5, 2.2],
        [-1.1, 0.8, 1.4],
    ];
    // Apply 35-deg rotation around Z + 20-deg around X + translation [12.5, -4.0, 8.0]
    let (cz, sz) = (0.61_f64.cos(), 0.61_f64.sin());
    let (cx, sx) = (0.35_f64.cos(), 0.35_f64.sin());
    let t_true = [12.5_f64, -4.0, 8.0];
    let dst: Vec<[f64; 3]> = src
        .iter()
        .map(|&[x, y, z]| {
            let x1 = cz * x - sz * y;
            let y1 = sz * x + cz * y;
            let y2 = cx * y1 - sx * z;
            let z2 = sx * y1 + cx * z;
            [x1 + t_true[0], y2 + t_true[1], z2 + t_true[2]]
        })
        .collect();
    let (r, t_est, rmsd) = kabsch_procrustes_align_3d(&src, &dst).unwrap();
    let det_r = r[0] * (r[4] * r[8] - r[5] * r[7])
        - r[1] * (r[3] * r[8] - r[5] * r[6])
        + r[2] * (r[3] * r[7] - r[4] * r[6]);
    let t_err = ((t_est[0] - t_true[0]).powi(2)
        + (t_est[1] - t_true[1]).powi(2)
        + (t_est[2] - t_true[2]).powi(2))
    .sqrt();
    // Also verify mirrored point cloud still yields det(R) = +1 (strict SO(3), never improper O(3) reflection!)
    let mirrored: Vec<[f64; 3]> = src.iter().map(|&[x, y, z]| [x, y, -z]).collect();
    let (r_mir, _, _) = kabsch_procrustes_align_3d(&src, &mirrored).unwrap();
    let det_mir = r_mir[0] * (r_mir[4] * r_mir[8] - r_mir[5] * r_mir[7])
        - r_mir[1] * (r_mir[3] * r_mir[8] - r_mir[5] * r_mir[6])
        + r_mir[2] * (r_mir[3] * r_mir[7] - r_mir[4] * r_mir[6]);
    let ok = rmsd < 1e-12 && t_err < 1e-12 && (det_r - 1.0).abs() < 1e-12 && (det_mir - 1.0).abs() < 1e-12;
    UseCaseResult::new(
        "P435",
        CAT32,
        "Kabsch 3D 강체 프로크루스테스 정합(반사 보정 det(R)=+1 순수 SO(3)) 라이다 구름 클라우드 정합",
        ok,
        format!("정합 RMSD={rmsd:.2e}, 평행이동 오차={t_err:.2e}, 반사입력 det(R)={det_mir:.6}"),
    )
}
