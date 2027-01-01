# `rust-metml` (MetML v0.4) — 대기과학 및 최신 딥러닝 100대 활용 사례집 (`P001`–`P100`)

본 문서는 **`rust-metml` (외부 의존성 0개 순수 Rust 프레임워크)** 의 10개 크레이트 전 계층을 활용하여 실제 실행 및 수치 검증된 **100개 문제(`P001`–`P100`)** 의 카탈로그입니다.

- **대기과학 · 수치예보 · 자료동화 · 기후 · AI 기상예보 (`P001`–`P055`, 55문제)**: 대기열역학, 구름미세물리, CAPE/CIN, 습구온도, 지균풍/온도풍/경도풍, 에르텔 위치와도(PV), Eady 경압불안정, 에크만 나선, SHT 구면조화변환, KIM 6면 큐브드스피어, 반라그랑주 이류, 희소 헬름홀츠 CG 솔버, WMO 면적가중 RMSE/ACC/CRPS, 최적내삽법(OI), 3D-Var 자동미분 동화, 칼만/앙상블칼만필터(EnKF), 1D/3D `MultiChannelSfno`, Rectified Flow 기상 다운스케일링, GraphCast형 메쉬 GNN, ClimaX/Aurora 2D 패치 ViT, Mamba-2 AWS 돌풍 추적, KAN 포화수증기압 법칙 학습, NetCDF-3 & KMA GRIB2 아카이빙.
- **0-ULP 수치해석 · SIMD HAL · 타입스테이트 · 타일 컴파일러 · 최신 프론티어 딥러닝 (`P056`–`P100`, 45문제)**: Double-Double 0-ULP, FP8/MXFP4/NF4/BitNet b1.58, Philox 병렬 난수, AVX-512F 멀티스레드 GEMM, AMP GradScaler, 4단계 팬텀 타입스테이트(`Unchecked -> Finite -> MaskSafe -> Normalized`), LSD 기수정렬 희소 CSR, Zero-Pickle Safetensors, 이원수 `Dual` JVP & `Tape` VJP, 4대 GPU(CUDA/WGSL/Metal/HIP) 타일 코드젠, **DeepSeek MLA**, **Aux-Loss-Free MoE**, **Mamba-2 Selective SSM**, **Gated DeltaNet**, **Differential Attention**, **Titans Test-Time Memory**, **DiT AdaLN-Zero**, **Speculative Decoding**, **DPO & SimPO**, **GRPO**, **Muon (Newton-Schulz)**, **QLoRA**, **RoPE+YaRN**, **PagedKV & RadixPrefixCache**, **한국어 BPE `MetLm`**, 그리고 **KIM → 3D-SFNO → NetCDF/GRIB2 → BPE 예보 브리핑 종단간 통합 파이프라인**.

## 실행 및 필터링 방법

```bash
# 100개 전체 활용 사례 상세 실행 및 검증
cargo run --release -p axiom-cli -- --cases

# 카테고리 또는 키워드별 필터링 실행 (예: 대기열역학, SFNO, MLA, P006)
cargo run --release -p axiom-cli -- --cases 대기열역학
cargo run --release -p axiom-cli -- --cases 프론티어
cargo run --release -p axiom-cli -- --cases P100

# 단위 테스트 게이트로 100문제 전수 검증
cargo test --release -p axiom-cli
```

## 분야별 구성 요약 (10개 도메인, 총 100문제)

| 도메인 카테고리 | 문제 범위 | 문항 수 | 핵심 사용 크레이트 및 모듈 |
| :--- | :---: | :---: | :--- |
| **1. 대기열역학·구름물리** | `P001`–`P010` | 10 | `metml-weather::thermo`, `axiom-autograd::Dual`, `axiom-core::repro` |
| **2. 대기역학·종관기상학** | `P011`–`P020` | 10 | `metml-weather::dynamics`, `metml-weather::physics`, `LatLonGrid` |
| **3. 수치예보 격자·SHT·KIM** | `P021`–`P030` | 10 | `metml-weather::sht`, `CubedSphereGrid`, `axiom-tensor::CsrMatrix` |
| **4. 자료동화·앙상블·기상검증** | `P031`–`P040` | 10 | `metml-weather::assimilation`, `EnsembleSkillReport`, `axiom-autograd::Tape` |
| **5. AI 기상예보·기후·환경** | `P041`–`P055` | 15 | `SfnoForecaster`, `MultiChannelSfno`, `io` (NetCDF-3/GRIB2), `axiom-nn::frontier` |
| **6. 0-ULP 수치·양자화·난수** | `P056`–`P063` | 8 | `axiom-core` (`DoubleDouble`, `OnlineSoftmaxAcc`, `FP8`/`MXFP4`/`NF4`/`BitNet`, `Philox4x32`) |
| **7. 하드웨어 PAL/HAL·SIMD·AMP** | `P064`–`P070` | 7 | `axiom-pal` (`AlignedBuffer`, `dlopen`), `axiom-hal` (`AVX-512F`, `MemoryPool`, `AmpController`) |
| **8. 타입스테이트 텐서·희소행렬** | `P071`–`P078` | 8 | `axiom-tensor` (`Unchecked`/`Finite`/`MaskSafe`/`Normalized`, `CooMatrix`, Safetensors v1) |
| **9. 자동미분·통합 타일 컴파일러** | `P079`–`P086` | 8 | `axiom-autograd` (`Dual`, `Tape`, `GradientChecker`), `axiom-ir` (`TileSchedule`, 4-GPU 코드젠) |
| **10. 최신 프론티어 DL·기상 LLM** | `P087`–`P100` | 14 | `axiom-nn` (`MlaAttention`, `AuxFreeMoE`, `GatedDeltaNet`, `DiffAttn`, `Titans`, `DiT`, `DPO`/`SimPO`/`GRPO`, `Muon`, `MetLm`) |

---

## 1. 대기열역학·구름물리

| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |
| :---: | :--- | :---: | :--- |
| `P001` | Bolton 포화수증기압 및 이슬점 온도 정밀 역산 | **PASS** | `es(30C)=4245.6 Pa, Td=23.94 C, roundtrip_err=1.82e-12 Pa` |
| `P002` | 온위(θ) 연직 경도와 Brunt-Väisälä 정적안정도(N²) 진단 | **PASS** | `θ0=288.15 K, θ850=294.52 K, N²=1.48e-4 s⁻², T_BV=8.61 min` |
| `P003` | 습윤 공기 가온도(Tv) 및 건조 공기 대비 부력 밀도 감소 | **PASS** | `r=0.0194 kg/kg, Tv-T=+3.53 K, Δρ=-0.0135 kg/m³` |
| `P004` | 태백산맥 높새바람(Foehn) 상당온위(θe) 및 풍하측 단열 승온 | **PASS** | `θe=321.8 K, z_LCL=378 m, 풍하측 승온=+8.48 K (26.5 C)` |
| `P005` | 상승응결고도(LCL) 및 온도에 따른 습윤단열감률(Γm < Γd) 변화 | **PASS** | `z_LCL=1011 m (890 hPa, T=291.3 K), Γm(25C)=3.73 vs Γd=9.77 K/km` |
| `P006` | 집중호우 레윈존데 0-ULP CAPE / CIN 적분 및 최대 상승기류 추정 | **PASS** | `CAPE=8230.3 J/kg, CIN=0.0 J/kg, 이론 최대상승속도 w_max=128.3 m/s` |
| `P007` | 1000–500 hPa 층후 방정식(5400 gpm 기준선) 강설/강우 상판별 | **PASS** | `한기단 ΔZ=5295.4 m (설상) < 5400 m < 난기단 ΔZ=5518.6 m (우상)` |
| `P008` | Clausius-Clapeyron 온난화 수증기 민감도(~7%/K) 이원수(Dual) 자동미분 | **PASS** | `es(15C)=1704.0 Pa, exact JVP (1/es)(des/dT)=6.44% / K` |
| `P009` | Kessler 온난우 자동변환·포집 적분 및 총수물질(qc+qr) 질량 보존 | **PASS** | `300s 후 qc=0.437 g/kg -> qr=2.163 g/kg, 수물질 오차=4.34e-19` |
| `P010` | 폭염 습구온도(Tw) Newton-Raphson 역산 및 인체 열스트레스 진단 | **PASS** | `T=38.0 C, Td=28.0 C -> 습구온도 Tw=30.17 C (고위험 열스트레스)` |

---

## 2. 대기역학·종관기상학

| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |
| :---: | :--- | :---: | :--- |
| `P011` | 서울 위도(37.6°N) 코리올리(f), 로스비 β 파라미터 및 관성진동 주기 | **PASS** | `f=8.892e-5 s⁻¹, β=1.814e-11 m⁻¹s⁻¹, 관성주기=19.63 hr` |
| `P012` | 구면 등압면 지위고도 경도와 중위도 편서풍 지균풍(ug, vg) 평형 | **PASS** | `lat=38.2°N 지균 편서풍 ug=12.39 m/s, 남북성분 /vg/=0.00e0 m/s` |
| `P013` | 온도풍 방정식 남북 온도경도(-12 K/1000km)와 상층 제트기류 연직 시어 | **PASS** | `850->250 hPa 온도풍 시어 Δug=+46.95 m/s, Δvg=0.0 m/s` |
| `P014` | 경도풍 평형: 저기압성(아지균) vs 고기압성(초지균) 풍속 비대칭 및 관성한계 검증 | **PASS** | `V_cyc=10.60 < V_geo=12.00 < V_anti=14.70 m/s, 고기압 한계차단=true` |
| `P015` | 강체 초회전류 구면 상대와도(ζ) 수치 스텐실 vs 해석해 검증 | **PASS** | `ζ_num=-3.931e-6 vs ζ_exact=-3.993e-6 s⁻¹ (상대오차 1.56%)` |
| `P016` | 구면 수평발산 적분을 통한 운동학적 연직속도(ω = dp/dt) 상승·하강류 진단 | **PASS** | `상승극값 ω_min=-0.073 Pa/s, 하강극값 ω_max=+0.073 Pa/s, 전구평균=-2.4e-19` |
| `P017` | 에르텔 위치와도(Ertel PV > 2 PVU) 성층권 공기 침투(대류권계면 접힘) 감지 | **PASS** | `대류권 PV=0.51 PVU < 2.0 PVU(역학계면) < 성층권 접힘 PV=7.38 PVU` |
| `P018` | 순압 로스비파 분산관계(장파 서진 vs 단파 동진) 및 정체파 파장 진단 | **PASS** | `c(10000km)=-23.00 m/s, c(3500km)=+12.98 m/s, 정체파장 L_s=6626 km` |
| `P019` | Eady 경압 불안정 성장률 및 로스비 변형반경(온대저기압 발달 스케일) | **PASS** | `e-folding 발달시간=28.9 hr, 로스비 변형반경 L_R=958 km` |
| `P020` | 행성경계층 에크만 나선 풍향 편향(~45°) 및 저기압 에크만 펌핑 상승류 | **PASS** | `z=20m 등압선 교차각=43.2°, 에크만 펌핑 w_E=+0.632 cm/s` |

---

## 3. 수치예보 격자·SHT·KIM

| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |
| :---: | :--- | :---: | :--- |
| `P021` | 16점 Gauss-Legendre 구면 구적법 다항식 전구 적분 0-ULP 기계정밀도 검증 | **PASS** | `∫ sin⁴(φ) dΩ / 4π = 0.2000000000000000 (오차 5.55e-17)` |
| `P022` | 실수 정규직교 구면조화변환(SHT) Parseval 격자-스펙트럼 에너지 등가성 | **PASS** | `E_grid=3.31882744 vs E_spec=3.31882744 (상대오차 2.68e-16)` |
| `P023` | 구면 포아송 방정식(∇²ψ = ζ) 스펙트럼 유선함수 역산 정확도 검증 | **PASS** | `유선함수 스펙트럼 역산 RMSE=4.99e-17 (완전 복원)` |
| `P024` | 4차 스펙트럼 초확산(-ν∇⁴) 필터를 통한 격자규모 에일리어싱 잡음 억제 | **PASS** | `장파 기준 RMSE: 필터 전 0.1883 -> 초확산 후 0.0125` |
| `P025` | 한국형수치예보모델(KIM) 호환 6면 큐브드스피어(6×24×24) 양방향 리매핑 | **PASS** | `6패널(3456셀) 왕복 RMSE=0.0140, ACC=0.99957` |
| `P026` | 위경도 극지방 격자 수렴 CFL 시간간격 병목 vs 큐브드스피어 시간간격 이득 | **PASS** | `89°N dt_max=24.3 s vs C90 큐브드스피어 dt_max=1390 s (57.3x 향상)` |
| `P027` | 반라그랑주(Semi-Lagrangian) 이류 해법의 초임계 CFL=2.5 무조건 안정성 검증 | **PASS** | `CFL=2.5, 1주기 적분 후 max/q/=0.9518 (무발산), 위상상관=1.00000` |
| `P028` | 정역학 평형 대기 vs 중규모 대류 온난핵(+6 K) 비정역학 잔차 비교 | **PASS** | `정역학 잔차=0.00e0 vs 대류 온난핵 비정역학 잔차=4.94e5` |
| `P029` | 종관규모 대기 난류 운동에너지 스펙트럼 E(l) ~ l⁻³ 멱법칙 기울기 추정 | **PASS** | `SHT 역변환·재분석 log-log 스펙트럼 기울기 = -3.000 (이론치 -3.000)` |
| `P030` | Radix-CSR 희소행렬 켤레기울기법(CG) 기반 반암시적 헬름홀츠 기압방정식 해법 | **PASS** | `N=32, nnz=94, CG 수렴 잔차 //Ax-b//₂=9.19e-7` |

---

## 4. 자료동화·앙상블·기상검증

| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |
| :---: | :--- | :---: | :--- |
| `P031` | WMO 0-ULP 면적가중 RMSE의 극지방 격자 과대가중 편향 제거 증명 | **PASS** | `단순평균 RMSE=3.536 vs WMO 면적가중 RMSE=1.648` |
| `P032` | WMO 아노말리 상관계수(ACC ≥ 0.60) 중기예보 유용성 한계일 산정 | **PASS** | `Day-5 ACC=0.799, 유용 예보 한계(ACC≥0.60) = Day 7` |
| `P033` | 5멤버 앙상블 CRPS 및 과소분산 vs 보정 앙상블 Spread-Skill 진단 | **PASS** | `과소분산 CRPS=0.292(SS=0.05) -> 보정 후 CRPS=0.034(SS=1.90)` |
| `P034` | 강수 확률예보 Brier Score(BS) 및 기후값 대비 기술점수(BSS) 검증 | **PASS** | `BS=0.0262, 기후값 대비 Brier Skill Score BSS=+0.895` |
| `P035` | 호우특보 2×2 분할표 검증(탐지율 POD, 오경보율 FAR, 임계성공지수 CSI, ETS) | **PASS** | `POD=0.84, FAR=0.19, CSI=0.700, ETS=0.617` |
| `P036` | 가우시안 배경오차 공분산 최적내삽법(OI) 라디오존데 관측 융합 | **PASS** | `배경장 RMSE=2.000 K -> OI 분석장 RMSE=0.405 K` |
| `P037` | 3차원 변분 자료동화(3D-Var) 비용함수 J(x) 역모드 Tape 자동미분 최소화 | **PASS** | `3D-Var J(x): 30.500 -> 6.100(해석해 6.100), H(xa)₀=287.90 K` |
| `P038` | 순차 칼만 필터(Kalman Filter) 지상기온 시계열 동화 및 오차분산 수렴 | **PASS** | `초기 12.0±3.0 C -> 8주기 동화 후 15.06 C (분산 P=0.0630)` |
| `P039` | 앙상블 칼만 필터(EnKF) 공분산 팽창(1.08x) 및 섭동 관측 업데이트 | **PASS** | `배경 앙상블 평균 289.92 K -> 관측(292.0 K) 동화 후 290.99 K` |
| `P040` | 관측 품질관리(QC): Gross-Error 이상치 기각 및 변분 Huber 가중치 감쇠 | **PASS** | `정상 w=1.00, 중간오차 Huber w=0.55, 센서스파이크(+45hPa) 기각=true` |

---

## 5. AI 기상예보·기후·환경

| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |
| :---: | :--- | :---: | :--- |
| `P041` | 단일 채널 SFNO 500 hPa 로스비-하우위츠 행성파 위상 전파 학습 | **PASS** | `RMSE 0.3467 -> 0.000093, ACC 0.6071 -> 1.000000` |
| `P042` | 물리정보 질량보존 페널티(λ_mass) 적용에 따른 전구 대기 질량 드리프트 억제 | **PASS** | `무제약 질량 드리프트=0.1452 vs 물리제약 드리프트=0.00565` |
| `P043` | 3채널 경압 결합 MultiChannelSfno([Z500,T850,U850]) 학습 및 6스텝 롤아웃 | **PASS** | `3채널 평균 RMSE=0.00003, ACC=1.00000, 6-step 유한 롤아웃 완료` |
| `P044` | 초기장 및 확률물리 섭동 기반 4멤버 AI-SFNO 앙상블 리드타임별 CRPS 성장 추적 | **PASS** | `Lead+1 CRPS=0.00944 -> Lead+3 CRPS=0.01833` |
| `P045` | 0차원 에너지균형 기후모델(EBM) 평형온도 및 2×CO₂(3.7 W/m²) 플랑크 민감도 | **PASS** | `T_eq=287.83 K, ΔT(2×CO₂)=+1.11 K, dT/dF=0.302 K/(W/m²)` |
| `P046` | 온실효과 복사평형 해석(유효복사온도 255K vs 지표면 288K 온실 가열량) | **PASS** | `T_eff=254.6 K, T_atm=242.2 K, T_surf=288.1 K (+33.5 K 온실효과)` |
| `P047` | 가우시안 플룸 대기확산 모델 및 역모드 자동미분 기반 미세먼지 배출원 역추정 | **PASS** | `실제 배출량 80.0 g/s vs 센서 역추정 80.00 g/s (오차 0.0000%)` |
| `P048` | 천리안 2A호(10.8 μm 적외 창채널) 플랑크 역함수 휘도온도 및 적란운 운정고도 추정 | **PASS** | `청천 Tb=296.7 K, 적란운 모루 Tb=218.0 K (추정 운정고도 11.9 km)` |
| `P049` | 기상레이더 반사도(dBZ) Marshall-Palmer Z-R 관계식 유역 강우강도 산출 | **PASS** | `최대 강우강도(53 dBZ)=74.9 mm/hr, 유역 평균=23.7 mm/hr` |
| `P050` | 표준 CF-1.8 NetCDF-3 Classic 및 기상청(Centre=40) GRIB2 무의존성 인코딩·복원 | **PASS** | `NetCDF-3=3808 B(무손실), KMA GRIB2=514 B(16-bit RMSE=5.53e-6)` |
| `P051` | Rectified Flow Matching(Heun 2차 ODE) 확률적 기상 다운스케일링 생성 | **PASS** | `Flow MSE 1.0650 -> 0.000053, 12-step Heun 샘플 최대오차=0.0441` |
| `P052` | GraphCast형 전구 다면체 메쉬 GNN(노드-엣지 메시지 패싱) 기상장 전파 | **PASS** | `6노드·24방향성엣지 메쉬 GNN 업데이트 완료 (출력 노름=5.863)` |
| `P053` | ClimaX / Aurora형 2D 시공간 기상 패치 토크나이저([4,16,32] -> 32 ViT 토큰) | **PASS** | `[4ch, 16×32] 기상장 -> 32개 2D 위치임베딩 패치 토큰(d=24)` |
| `P054` | Mamba-2 Selective SSM 기반 O(L) 방재기상관측(AWS) 돌풍 시계열 상태추적 | **PASS** | `64스텝 AWS 시계열 O(L) 스캔: 전선 통과 전 0.635 -> 통과 후 1.693` |
| `P055` | Kolmogorov-Arnold Network(KAN) 스플라인을 통한 비선형 포화수증기압 법칙 학습 | **PASS** | `10-노트 KAN 엣지 기저 학습 MSE=0.00466 (-20°C~+30°C 수증기압 곡선)` |

---

## 6. 0-ULP 수치·양자화·난수

| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |
| :---: | :--- | :---: | :--- |
| `P056` | Double-Double(106-bit 유효숫자) 재앙적 상쇄(10¹⁶+10-10¹⁶) 0-ULP 복원 | **PASS** | `표준 IEEE f64 sum=8.0 (손실) vs DoubleDouble ReproSum=10.0` |
| `P057` | 고정 이진트리 repro_sum_f32 / repro_dot_f32 비트 단위 결정론 검증 | **PASS** | `sum bits=0xc1c2ccf6, dot bits=0x44c783e2 (0-ULP 일치)` |
| `P058` | Neumaier 개선 Kahan 보상 합산기의 미소 증분(1000 × 10⁻³) 보존 | **PASS** | `Neumaier 보상 결과=1.000000000000 (이론치 1.000000000000)` |
| `P059` | Online Softmax / FlashAttention 누적기 극단 로짓(+1000, -∞) 무오버플로 | **PASS** | `LogSumExp([-∞, 1000, 1000, -∞]) = 1000.693176 (이론치 1000.693176)` |
| `P060` | BF16(넓은 지수범위, 10⁵ 수용) vs FP16(세밀한 가수 정밀도) 트레이드오프 | **PASS** | `10⁵->FP16=inf, BF16=99840 / 1.002 오차 FP16=0.0000 < BF16=0.0020` |
| `P061` | OCP FP8 E4M3(순전파 고정밀) vs E5M2(역전파 광역 동적범위) 양자화 검증 | **PASS** | `1.35 오차 E4M3=0.0250 ≤ E5M2=0.1000, E5M2(16384)=16384` |
| `P062` | 서브바이트 양자화 블록(OCP MXFP4, QLoRA NF4, BitNet b1.58 삼진패킹) 복원 | **PASS** | `NF4 RMSE=0.0477, MXFP4 RMSE=0.0606, BitNet 32가중치->8B` |
| `P063` | 카운터 기반 Philox4x32-10 병렬 스트림 분할 무상관성 및 표준정규 분산 검증 | **PASS** | `stream(0)⊥stream(1) /상관/=0.0045, 표본분산=0.993` |

---

## 7. 하드웨어 PAL/HAL·SIMD·AMP

| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |
| :---: | :--- | :---: | :--- |
| `P064` | CPUID 런타임 감지, 64B 캐시라인 정렬 버퍼 및 ForkEpochStamp 무결성 | **PASS** | `arch=x86_64, cores=4, ptr%64=0, ForkEpoch OK` |
| `P065` | 무의존성 POSIX dlopen(libm sqrt) 및 Vulkan/CUDA 동적 드라이버 디스커버리 | **PASS** | `libm::sqrt=true, 등록 디바이스=2개 (best=Vulkan)` |
| `P066` | 분리 슬랩 MemoryPool 반복 텐서 할당 재사용률(>90%) 및 피크 메모리 고정 | **PASS** | `hits=30, misses=2, 재사용률=93.8%, peak=40 KiB` |
| `P067` | 멀티스레드 타일링 SIMD GEMM(AVX-512F/AVX2) vs 스칼라 기준해 오차 검증 | **PASS** | `ISA='AVX-512F (512-bit, 16x f32)', 64×96×48 max_abs_diff=1.91e-6` |
| `P068` | 0-ULP Double-Double matmul_f32_repro 행렬곱 비트 단위 완전 재현성 | **PASS** | `24×65×20 0-ULP Repro GEMM bit_identical=true` |
| `P069` | HAL 벡터 커널(RMSNorm 단위분산, SiLU, Softmax 확률합=1, Dot) 정밀 검증 | **PASS** | `RMS(rmsnorm)=1.00000, sum(softmax)=1.000000, dot=39.0` |
| `P070` | 혼합정밀도 AMP GradScaler 오버플로(Inf) 감지 스텝 스킵 및 스케일 백오프 복구 | **PASS** | `scale 1024 -> Inf 감지 백오프 512 -> 정상 언스케일 g₀=1.00` |

---

## 8. 타입스테이트 텐서·희소행렬

| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |
| :---: | :--- | :---: | :--- |
| `P071` | 4단계 팬텀 타입스테이트(Unchecked -> Finite) NaN 및 ±Inf 유입 차단 방화벽 | **PASS** | `NaN 차단=true, +Inf 차단=true, 유한 텐서 승격=true` |
| `P072` | MaskSafe 타입스테이트: 전체 마스킹(-∞) 어텐션 행 사전 차단으로 Softmax NaN 원천 방지 | **PASS** | `전체 -∞ 행 거부=true, 유효 인과마스크 행 통과=true` |
| `P073` | Finite -> MaskSafe -> Normalized 인과 어텐션 확률 심플렉스 불변성 증명 | **PASS** | `row0=[1.00,0.00,..], row3=[0.25,0.25,0.25,0.25]` |
| `P074` | 제로카피(O(1) 메타데이터) 전치(transpose) 및 축 슬라이싱 스트라이드 뷰 검증 | **PASS** | `tr.shape=[4, 3](contiguous=false), slice=[1.0, 5.0, 9.0, 2.0, 6.0, 10.0]` |
| `P075` | MutabilityState 정책: LoRA 동결 기본가중치(FrozenParam) 및 양자화 읽기전용 보호 | **PASS** | `Frozen.write=false, QuantRO.write=false, Mutable.write=true` |
| `P076` | O(nnz) 기수정렬(LSD Radix-Sort) COO->CSR 중복 좌표 합산 병합 및 SpMV 검증 | **PASS** | `COO(4)->CSR(nnz=3), SpMV([1,1,1])=[1.5, 6.0, 4.0]` |
| `P077` | 희소 그래프 라플라시안 열확산 반복(SpMV) 정상상태 열평형 및 에너지 보존 | **PASS** | `초기 점열원 80K -> 40스텝 후 전 노드 10.0±0.0355 K 수렴` |
| `P078` | Zero-Pickle Safetensors v1 직렬화 왕복 및 변조된 NaN 페이로드 로드 차단 | **PASS** | `무손실 복원=true, 변조 NaN 체크포인트 차단=true` |

---

## 9. 자동미분·통합 타일 컴파일러

| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |
| :---: | :--- | :---: | :--- |
| `P079` | 순모드 이원수(Dual JVP) 초월함수 합성 미분 기계정밀도(절단오차 0) 검증 | **PASS** | `f(2)=8.409074, JVP f'(2)=10.486687117680 (해석해 오차 1.78e-15)` |
| `P080` | 역모드 Tape VJP 비등방성 연립 역문제 경사하강 수렴 검증 | **PASS** | `손실 3.6250 -> 1.68e-9, 추정해 w=[1.545, -1.182]` |
| `P081` | 4차 Richardson 외삽 수치미분 대비 RMSNorm+GQA+SwiGLU 해석적 VJP 검증 | **PASS** | `passed=true, max_abs_err=5.64e-5, max_rel_err=3.55e-4` |
| `P082` | Welford 온라인 통계 GradHealthMonitor 그래디언트 스파이크 및 소실 감지 | **PASS** | `스파이크 감지=true, 소실 L2=0.0e0 (FP8 headroom=16.0 bits)` |
| `P083` | SSA 계산 그래프 공통부분식 제거(CSE) 및 불필요 연산 제거(DCE) 최적화 | **PASS** | `노드 5 -> 3 (CSE=1, DCE=1)` |
| `P084` | 연산자 융합(FusedMatMulAddSiLU + FusedResidualRmsNorm) CPU 실행 동치성 | **PASS** | `융합 패스=2개 적용, 비융합 대비 최대오차=2.38e-7` |
| `P085` | 구간 수명 그래프 컬러링 정적 중간 버퍼 재사용 피크 VRAM 절감 검증 | **PASS** | `단순 누적=96 KiB -> 컬러링 피크=32 KiB` |
| `P086` | 단일 TileSchedule에서 4대 GPU 커널(CUDA, Vulkan WGSL, Metal MSL, ROCm HIP) 코드젠 | **PASS** | `CUDA(34L), WGSL(35L), Metal(34L), HIP(34L), swizzle_xor=3` |

---

## 10. 최신 프론티어 DL·기상 LLM

| ID | 문제 및 활용 사례 | 검증 상태 | 실시간 실행 및 수치 검증 결과 |
| :---: | :--- | :---: | :--- |
| `P087` | DeepSeek형 Multi-Head Latent Attention(MLA) 잠재 KV 캐시 8배 압축 추론 | **PASS** | `표준 KV 768f32 -> 잠재 KV 96f32 (8.0x 메모리 압축)` |
| `P088` | DeepSeek-V3형 Aux-Loss-Free MoE 동적 라우팅 바이어스 전문가 부하균형 복구 | **PASS** | `초기 쏠림 [16, 0, 0, 0] -> 무보조손실 바이어스 조정 후 [0, 7, 0, 9]` |
| `P089` | Gated DeltaNet 선형 어텐션 Fast-Weight 키 덮어쓰기 및 무간섭 연상 회상 | **PASS** | `덮어쓴 k₁ 회상=9.00 (목표 9.00), 보존된 k₂ 회상=3.00 (목표 3.00)` |
| `P090` | Differential Transformer 이중 소프트맥스 차분 공통모드 어텐션 잡음 상쇄 | **PASS** | `방해토큰 어텐션 누설: 표준=0.4239 -> DiffAttn=0.0082 (98.1% 상쇄)` |
| `P091` | Titans 추론 시점(Test-Time) 서프라이즈 모멘텀 신경메모리 온라인 기억 학습 | **PASS** | `서프라이즈 오차 //Mk-v//²: 초기 7.5000 -> 16스텝 온라인 기억 후 0.004073` |
| `P092` | Diffusion Transformer(DiT) AdaLN-Zero 영초기화 항등사상 보장 및 조건부 변조 | **PASS** | `초기 exact_identity=true, 게이트 학습 후 조건부 변조=true` |
| `P093` | 무손실 추측 디코딩(Speculative Decoding) 드래프트 수락 및 잔차분포 재샘플링 | **PASS** | `드래프트 2토큰 즉시 수락 + 3번째 불일치 토큰 잔차분포 교정(tok=0)` |
| `P094` | 선호도 정렬 DPO(참조모델 기반) 및 SimPO(길이정규화 무참조 마진) 손실 감소 | **PASS** | `DPO loss 0.693->0.654(margin +0.080), SimPO 0.974->0.065` |
| `P095` | Muon 옵티마이저(5스텝 Newton-Schulz 직교화 모멘텀) 2D 가중치 행렬 수렴 | **PASS** | `//W - W*//²: 초기 3.540 -> Muon 85스텝 후 0.02564` |
| `P096` | QLoRA(4-bit NF4 동결 기저 + 영초기화 저랭크 어댑터) 메모리 압축 및 출력 보존 | **PASS** | `NF4 압축=7.11x, 학습 파라미터 256/1024(25%), 초기 Δ=0.0` |
| `P097` | RoPE + YaRN(4x 장문 컨텍스트 확장, pos=3500) mscale 회전 노름 정확도 검증 | **PASS** | `pos=3500 YaRN mscale=1.1386: //q'//=2.27726 (이론치 2.27726)` |
| `P098` | PagedKvCache 블록 할당 및 RadixPrefixCache 시스템 프롬프트 KV 재사용 | **PASS** | `10토큰 요청 중 시스템 프리픽스 8토큰(2블록) 즉시 캐시 히트` |
| `P099` | 한국어 UTF-8 BPE 기상특보 무손실 토크나이징, MetLm 학습 및 GRPO 정렬 | **PASS** | `UTF-8 57B->29tok, MetLm loss 5.744->0.008, GRPO KL=0.0018` |
| `P100` | 현업 통합 파이프라인(KIM 큐브드스피어 -> 3D-SFNO -> NetCDF/GRIB2 -> BPE 예보브리핑) | **PASS** | `KIM->3D-SFNO->NetCDF(2184B)/GRIB2(514B)->브리핑(55tok) 완료` |

---

소스 구현 위치: [`crates/axiom-cli/src/use_cases/`](../crates/axiom-cli/src/use_cases/), [`crates/metml-weather/src/`](../crates/metml-weather/src/), [`crates/axiom-nn/src/frontier.rs`](../crates/axiom-nn/src/frontier.rs)
