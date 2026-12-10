# BOOST sim 평가 v3 — GC v2 / soft 접촉

상태: `complete` · 완료 episode: 16/16

| 항목 | 값 |
|---|---:|
| 평가 정책 | GC v2 EMA 100k |
| 접촉 | soft |
| 보정 | mean_shift, ε=0 |
| 초기 상태 | pairs.json first-open 16개 |
| 제어 주기 / 최대 주기 | 25 Hz / 750 |
| 카메라 해상도 | 640×480, head + right_wrist |
| 그립 closed/open 판정 경계 | (q_closed + q_open) / 2 |
| 완료 episode | 16 / 16 |
| 단일 episode worker | 1 |
| GPU 정책 프로세스 | 1 |
| 실행 MemoryMax | 17,228,930,252 bytes (가용 RAM의 70%) |
| CPUQuota | 400% |
| OMP / MKL / OPENBLAS / NUMEXPR threads | 1 / 1 / 1 / 1 |
| torch intra-op / inter-op threads | 1 / 1 |
| CUDA process memory fraction | 0.5 |
| Theia input batch / dtype | 2 / fp16 |
| MuJoCo EGL contexts | 1 |

## Split 결과

| 초기 상태 split | 완료 | 성공 / 완료 | grasp / 완료 | transport / 완료 | 실패 원인 분포 |
|---|---:|---:|---:|---:|---|
| train | 15 | 0 / 15 | 3 / 15 | 0 / 15 | `{"no_grasp": 12, "no_transport": 3}` |
| held_out | 1 | 0 / 1 | 0 / 1 | 0 / 1 | `{"no_grasp": 1}` |

## Episode 진단

| # | trial | split | grasp s | transport s | success s | failure | first close s | base surface mm | finger center mm | contact max | force max N | slip mm | min surface mm | IK fail rate | target move p50 mm | grip transitions | wall s |
|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | path_wrist_experiment_007 | train | 0.24 | — | — | no_transport | 0.2 | -0.2724 | 114 | 4 | 8.961 | 80.9 | -1.442 | 0.9667 | 92.71 | 1 | 38.86 |
| 1 | path_wrist_experiment_008 | held_out | — | — | — | no_grasp | 0.2 | 471.9 | 646.6 | 0 | 0 | 823.6 | 28.79 | 0.96 | 21.56 | 1 | 32.65 |
| 2 | path_wrist_experiment_010 | train | — | — | — | no_grasp | 0.2 | -4.57 | 196.3 | 7 | 9.414 | 1058 | -4.57 | 0.62 | 16.12 | 4 | 15.96 |
| 3 | path_wrist_experiment_021 | train | — | — | — | no_grasp | 0.2 | 224.2 | 360.4 | 0 | 0 | 499.1 | 173.1 | 0.9467 | 25.01 | 3 | 24.95 |
| 4 | path_wrist_experiment_022 | train | — | — | — | no_grasp | 0.2 | 25.62 | 177.8 | 8 | 6.786 | 146.8 | 0.8792 | 0.7533 | 39.73 | 8 | 31.98 |
| 5 | path_wrist_experiment_025 | train | — | — | — | no_grasp | 0.2 | 145 | 307.8 | 0 | 0 | 479.7 | 100.2 | 0.9733 | 34.33 | 9 | 32.55 |
| 6 | path_wrist_experiment_028 | train | — | — | — | no_grasp | 0.2 | 341.1 | 463.2 | 0 | 0 | 713.1 | 260.2 | 0.9667 | 27.31 | 5 | 30.97 |
| 7 | path_wrist_experiment_034 | train | — | — | — | no_grasp | 0.2 | 169.6 | 338.8 | 0 | 0 | 605.1 | 112.5 | 0.9733 | 78.53 | 1 | 32.7 |
| 8 | path_wrist_experiment_035 | train | — | — | — | no_grasp | 0.2 | 367 | 467.7 | 0 | 0 | 553.2 | 230 | 0.9467 | 22.44 | 7 | 28.64 |
| 9 | path_wrist_experiment_036 | train | — | — | — | no_grasp | 0.2 | 146.5 | 300.9 | 1 | 0.2515 | 819.1 | 59.94 | 0.7133 | 22.59 | 10 | 23.9 |
| 10 | path_wrist_experiment_037 | train | — | — | — | no_grasp | 0.2 | 247.6 | 363.6 | 0 | 0 | 528.6 | 74.62 | 0.1933 | 31.99 | 4 | 31.79 |
| 11 | path_wrist_experiment_039 | train | — | — | — | no_grasp | 0.2 | 35.63 | 211.7 | 11 | 13.6 | 289.4 | 7.498 | 0.9733 | 80.88 | 1 | 32.35 |
| 12 | path_wrist_experiment_040 | train | 0.76 | — | — | no_transport | 0.2 | -16.92 | 140.5 | 5 | 12.44 | 117.2 | -16.92 | 0.9533 | 93.36 | 1 | 28.29 |
| 13 | path_wrist_experiment_053 | train | 0.24 | — | — | no_transport | 0.2 | 10.25 | 150.5 | 0 | 0 | 263 | -7.295 | 0.98 | 92.72 | 1 | 36.96 |
| 14 | path_wrist_experiment_064 | train | — | — | — | no_grasp | 0.2 | 111.8 | 285.9 | 0 | 0 | 813.9 | 17.11 | 0.48 | 22.66 | 4 | 30.2 |
| 15 | path_wrist_experiment_088 | train | — | — | — | no_grasp | 0.2 | 123.5 | 314.3 | 0 | 0 | 459.8 | 76.26 | 0.7 | 16.69 | 2 | 32.47 |

## 요약 (episode 값의 p50 / p90)

| 지표 | p50 | p90 | count |
|---|---:|---:|---:|
| first_close_time_s | 0.2 | 0.2 | 16 |
| first_close_base_surface_distance_mm | 134.3 | 354 | 16 |
| first_close_finger_center_distance_mm | 304.4 | 465.4 | 16 |
| closed_contact_count_max | 0 | 7.5 | 16 |
| closed_max_normal_force_n | 0 | 10.93 | 16 |
| closed_1s_slip_mm | 513.8 | 821.3 | 16 |
| episode_min_hand_parcel_surface_distance_mm | 44.36 | 201.6 | 16 |
| gc_ik_failure_rate | 0.95 | 0.9733 | 16 |
| gc_target_movement_mm_p50 | 29.65 | 92.71 | 16 |
| gripper_open_close_transition_count | 3.5 | 8.5 | 16 |
| wall_time_s | 31.88 | 34.83 | 16 |

## 거리 기준 수

| 조건 | episode 수 |
|---|---:|
| 닫힘 시 finger center–parcel center ≤20 mm, grasp 실패 | 0 |
| 닫힘 시 finger center–parcel center >50 mm | 16 |
| 닫힘 명령 미발생 | 0 |

## 사전 검사

| 검사 | 결과 | 값 | 기준 |
|---|---|---:|---:|
| nvidia-smi | pass | 48 °C | — |
| recent GPU kernel errors | 0 | — | 0 |
| input max abs Δs̄′ | pass | 0.009052 | ≤0.01 |
| input GC T_goal position Δ max | pass | 0.02323 mm | ≤1 mm |
| qpos FK position error max | pass | 0.224 mm | ≤1 mm |
| qpos FK rotation error max | pass | 8.344e-05° | ≤0.5° |
| soft 2 s rest NaN | pass | True | false 없음 |
| soft rest parcel sink | — | 2.845 mm | 기록 |
| soft rest parcel wobble p90 | — | 96.46 mm | 기록 |

## Soft 접촉 설정

cone: elliptic; noslip_iterations: 0

parcel 질량: 0.5 kg; right Dex1 actuator kp: 500; forcerange: `[-20.0, 20.0]`

| geom | 변경 전 | 변경 후 |
|---|---|---|
| right_dex1_finger_pad_1 | `{"condim": 3, "friction": [0.85, 0.005, 0.0001], "margin": 0.0, "solimp": [0.9, 0.95, 0.001, 0.5, 2.0], "solref": [0.02, 1.0]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| right_dex1_finger_pad_2 | `{"condim": 3, "friction": [0.85, 0.005, 0.0001], "margin": 0.0, "solimp": [0.9, 0.95, 0.001, 0.5, 2.0], "solref": [0.02, 1.0]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col00 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col01 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col02 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col03 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col04 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col05 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col06 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col07 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col08 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col09 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col10 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col11 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col12 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col13 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col14 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col15 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col16 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col17 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col18 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col19 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col20 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col21 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col22 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |
| parcel_orange_col23 | `{"condim": 3, "friction": [0.65, 0.01, 0.001], "margin": 0.0, "solimp": [0.55, 0.92, 0.006, 0.5, 2.0], "solref": [0.038, 1.15]}` | `{"condim": 6, "friction": [1.5, 0.02, 0.002], "margin": 0.002, "solimp": [0.8, 0.95, 0.003, 0.5, 2.0], "solref": [0.02, 1.0]}` |

## Health

| 샘플 수 | GPU 온도 최대 | GPU 메모리 최대 | process RSS 최대 | 자동 중단 | 원인 |
|---:|---:|---:|---:|---|---|
| 24 | 52 °C | 762 MiB | 4462866432 bytes | no | `—` |

## 실행 및 영상

episode wall time p50: 31.88 s; episode 최소 표면 거리 표본: 25 Hz; 실행 중 GUI에서 이미지·영상을 열지 않음: yes

| episode | video |
|---:|---|
| 0 | [episode_00.mp4](/home/yjw/data/boost/derived/prep_v1/sim_eval_v3_gc_soft/videos/episode_00.mp4) |
| 8 | [episode_08.mp4](/home/yjw/data/boost/derived/prep_v1/sim_eval_v3_gc_soft/videos/episode_08.mp4) |

## Commit 목록

- `1133457 Add stable sim eval v3 runner and health monitor`
- `6571f94 Fix sim-eval-v3 episode index metadata`
- `2595c3a Fix sim-eval-v3 episode row lookup`
- `7a711c5 Fix sim-eval-v3 input check time alignment`
- `276deca Fix sim-eval-v3 input check row key`
- `e70ec83 Fix GPU preflight kernel log matching`
- `1ee146f Add sequential GC v2 soft-contact evaluation`
- `2865346 Harden sim-eval-v3 GPU health monitor`
