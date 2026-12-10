# BOOST sim 평가 v4 — BC/GC walk 보고

## 새 scene 확인 (C1′, C7, C6′)

| 확인 | 결과 |
|---|---|
| C1′ compile_walk_model / compile_model(soft) | pass |
| 카메라 | 10개, 중복 0개; 정책 카메라 `head_camera_left`, `right_wrist_camera` 존재 |
| soft 대상 | 26 geom; v3 설정값 일치 |
| scene body | `white_wall`, `air_purifier`, `monitor`, `white_side_table`, `scissors` 존재 |
| colmap_context_visual | geom group 5 |
| walk equality | generated lock 0, pelvis weld 0 |
| 새 scene signature | `bb649de3919f8a305b1a5c746f8405e3bdf1dce19c0e0fb3ac0d036314f7a25c` |
| pre-scene frozen signature / 카메라 수 | `09237f5632e6092b4106b5d8c779e9b08af33fffd12de0317dd06189d017513c` / 8 |
| 새 scene frozen signature / 카메라 수 | `bb649de3919f8a305b1a5c746f8405e3bdf1dce19c0e0fb3ac0d036314f7a25c` / 10 |

### C7 scene 비교 (16 first-open 상태)

| 카메라 | 거리 | 이전 p50 / p90 | 새 scene p50 / p90 |
|---|---|---:|---:|
| head | pooled vs pooled_sim | 5.778310 / 6.673838 | 0.706515 / 0.813494 |
| head | pooled vs pooled_real | 6.990011 / 7.466185 | 5.442996 / 5.864805 |
| head | PCA64 vs pooled_sim | 38.266268 / 45.573189 | 4.673518 / 5.770749 |
| head | PCA64 vs pooled_real | 43.406464 / 46.911251 | 40.206831 / 44.345304 |
| right_wrist | pooled vs pooled_sim | 7.062158 / 8.630200 | 1.199632 / 3.051103 |
| right_wrist | pooled vs pooled_real | 10.191163 / 11.325323 | 8.080398 / 10.097435 |
| right_wrist | PCA64 vs pooled_sim | 23.514977 / 32.412045 | 4.367079 / 9.447467 |
| right_wrist | PCA64 vs pooled_real | 35.956188 / 39.469893 | 28.067957 / 33.976054 |

| C7 hard check | 결과 |
|---|---:|
| 새 scene p50 < 이전 scene p50 (카메라 × 4 거리) | 8 / 8 |
| `right_dex1_base_link`, pelvis, torso 최대 abs xpos 차이 (m) | 0 |
| 같은 body 최대 abs xmat 차이 | 0 |
| gate | pass |

state00 preview: [new head](/home/yjw/data/boost/derived/prep_v1/gc_walk/scene_check/state00_new_head.png), [new right wrist](/home/yjw/data/boost/derived/prep_v1/gc_walk/scene_check/state00_new_wrist.png), [old head](/home/yjw/data/boost/derived/prep_v1/gc_walk/scene_check/state00_old_head.png), [old right wrist](/home/yjw/data/boost/derived/prep_v1/gc_walk/scene_check/state00_old_wrist.png).

### C6′ smoke (`K=0`, `GC EMA 100k`, 50 cycles)

| 항목 | 값 |
|---|---:|
| status / failure | complete / `no_grasp` |
| grasp / transport / success | 0 / 0 / 0 |
| first close time | 0.600000 s |
| close-time Dex1 base–parcel surface distance | 435.134 mm |
| close-time finger-center–parcel-center distance | 582.363 mm |
| max finger–parcel contacts / normal force | 0 / 0 N |
| closed 1 s slip | 49.682 mm |
| episode min hand–parcel surface distance | 432.432 mm |
| GC IK failure rate / target movement p50 | 0 / 13.651 mm |
| pelvis z change max / roll-pitch change max | 0.307 mm / 0.493° |
| GPU max temperature / memory; RSS max | 46 °C / 125 MiB; 1,215,664,128 bytes |
| monitor stop | no |
| generated report | `/home/yjw/data/boost/derived/prep_v1/gc_walk/smoke_scene2/report.md` |
| camera-preview parser check | rejected with `--headless` and `--viewer-keyboard` (exit 2) |

## Previous scene smoke

입력 root: `/home/yjw/data/boost/derived/prep_v1/gc_walk/smoke`

| # | policy | checkpoint | trial | split | status | grasp s | transport s | success s | failure | close s | base surface mm | finger center mm | contacts max | force max N | slip mm | min surface mm | IK fail rate | target move p50 mm | grip toggles | grip output p50/min | closed fraction | pelvis dz mm | tilt deg | flap ΔL/R deg | nonfinger force N | wall s |
|---:|---|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|
| 0 | GC v2 | /home/yjw/data/boost/derived/prep_v1/policy_v2/gc/ema_100000.pt | path_wrist_experiment_007 | train | complete | — | — | — | no_grasp | — | — | — | 0 | 0.0 | 0.0 | 445.022274549037 | 0.0 | 4.229610149040485 | 0 | 4.222479820251465 / 3.9396023750305176 | 0.0 | 0.018453767434589707 | 0.023073040795835078 | 1.005e-19,7.222e-17 | 0.0 | 1.4349393929987855 |

## 시작 pose 및 task-object 접촉

| # | pelvis xyz m | pelvis rpy deg | data pelvis x/y/yaw | task-object contact count | contact names | nonfinger max force N | geom pair |
|---:|---|---|---|---:|---|---:|---|
| 0 | [0.0226566533677632, 0.007060611000609359, 0.7724861017367699] | [0.19149964928558416, 0.0010575680061833922, -0.04150897562526736] | 0.330594759728169, -0.1330125117609701, -0.34066152370752223 | 0 | — | 0.0 | — |

## Split 결과

| split | episodes | success | grasp | transport | failure cause counts |
|---|---:|---:|---:|---:|---|
| train | 1 | 0 | 0 | 0 | `{"no_grasp": 1}` |
| held_out | 0 | 0 | 0 | 0 | `{}` |

## 요약 p50 / p90

| metric | p50 | p90 | n |
|---|---:|---:|---:|
| first_close_finger_center_mm | — | — | 0 |
| first_close_base_surface_mm | — | — | 0 |
| closed_contact_count_max | 0.0 | 0.0 | 1 |
| closed_max_normal_force_n | 0.0 | 0.0 | 1 |
| closed_1s_slip_mm | 0.0 | 0.0 | 1 |
| episode_min_hand_parcel_surface_distance_mm | 445.022274549037 | 445.022274549037 | 1 |
| gc_ik_failure_rate | 0.0 | 0.0 | 1 |
| gc_target_movement_mm_p50 | 4.229610149040485 | 4.229610149040485 | 1 |
| policy_grip_output_p50 | 4.222479820251465 | 4.222479820251465 | 1 |
| gc_ik_position_error_mm_p50 | 0.4871214452902094 | 0.4871214452902094 | 1 |
| gc_ik_position_error_mm_p90 | 0.8530406758325768 | 0.8530406758325768 | 1 |
| pelvis_z_change_max_mm | 0.018453767434589707 | 0.018453767434589707 | 1 |
| pelvis_roll_pitch_change_max_deg | 0.023073040795835078 | 0.023073040795835078 | 1 |
| non_finger_robot_object_force_max_n | 0.0 | 0.0 | 1 |
| wall_time_s | 1.4349393929987855 | 1.4349393929987855 | 1 |

## 거리 기준 수

- 닫힘 시 finger center–parcel center ≤20 mm인데 grasp 실패: 0
- 닫힘 시 finger center–parcel center >50 mm: 0
- 닫힘 명령 미발생: 1

## 사전 검사 및 실행 자원

| 항목 | 결과 | 값 | 기준 |
|---|---|---:|---:|
| C2 입력 동일성 | pass | max Δs̄′=0.009052097797393799; T_goal Δ=0.023229494605927842 mm | ≤0.01; ≤1 mm |
| C4 continuous grip clip | pass | jaw max error=3.7037037043177734e-08 m | ≤1e-5 m |
| C5 lockstep | pass | step Δ=0.03999999999997783 s; no-step Δ=0.0 s | 0.04 s; 0 s |
| nvidia-smi preflight | pass | 49 °C; 125 MiB | — |
| 최근 kernel GPU 오류 | 0 | source=journalctl | 0 |
| health samples | 5 | GPU max=50 °C; GPU memory max=748 MiB; RSS max=3408445440 bytes | — |
| 자동 중단 | no | `[]` | no stop |
| MemoryMax | — | 11523310796 bytes | client 55% MemAvailable |
| 모델 signature | — | `09237f5632e6092b4106b5d8c779e9b08af33fffd12de0317dd06189d017513c` | client/server equal |
| selected policy/checkpoint | — | `gc / /home/yjw/data/boost/derived/prep_v1/policy_v2/gc/ema_100000.pt` | — |
| C2 GC reference checkpoint | — | `/home/yjw/data/boost/derived/prep_v1/policy_v2/gc/ema_100000.pt` | C2 goal check |
| C6 50-cycle smoke | pass | cycles=50; finite=True; monitor stop=False; files={"cycles": true, "decisions": true, "episode": true, "health": true, "run": true} | finite; run/episode/decisions/cycles/health; no stop |

## 접촉 설정

- profile=soft; cone=elliptic; noslip_iterations=0; changed geoms=26

| geom | before | after |
|---|---|---|
| right_dex1_finger_pad_1 | `{"condim":3,"friction":[0.85,0.005,0.0001],"solref":[0.02,1.0],"solimp":[0.9,0.95,0.001,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| right_dex1_finger_pad_2 | `{"condim":3,"friction":[0.85,0.005,0.0001],"solref":[0.02,1.0],"solimp":[0.9,0.95,0.001,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col00 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col01 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col02 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col03 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col04 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col05 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col06 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col07 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col08 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col09 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col10 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col11 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col12 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col13 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col14 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col15 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col16 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col17 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col18 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col19 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col20 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col21 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col22 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
| parcel_orange_col23 | `{"condim":3,"friction":[0.65,0.01,0.001],"solref":[0.038,1.15],"solimp":[0.55,0.92,0.006,0.5,2.0],"margin":0.0}` | `{"condim":6,"friction":[1.5,0.02,0.002],"solref":[0.02,1.0],"solimp":[0.8,0.95,0.003,0.5,2.0],"margin":0.002}` |
