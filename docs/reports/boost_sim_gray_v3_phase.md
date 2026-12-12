# BOOST gray sim — phase 인식과 GC zhat 되먹임 진단

## 실행

- branch: `gray-abs-v1`; 시작 기준 조상: `ffcded8`
- 저장 경로: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/sim_real_phase_v3/20261212_161711_712367_current`
- 요청: `hello, snapshot`
- snapshot: sim_time=586.180 s; mode=`NORMAL`; table_dz=0.00997 m; parcel_place_seq=23; parcel_place_time=221.726 s
- grasp assist: enabled=True; radius=0.020 m; window=0.500 s; theta=4.602490 rad
- right_grip_q=4.902603 rad; source=`measured_joint_fallback`
- close threshold theta=4.602490 rad
- 입력 행 수: 22,435
- Z2 행 수: 4477; held-out 기준선 행 수: 4

## Real 기준선

- split: `/home/yjw/data/boost/derived/prep_gray_v1/policy_v1/split.json`
- held-out trials: `path_wrist_experiment_024, path_wrist_experiment_039, path_wrist_experiment_067, path_wrist_experiment_047`
- 각 trial에서 u ≥ 0.1인 첫 행을 질의로 사용. 최근접 real row는 같은 trial을 제외하고 trial별 최대 1행, 20개.

| trial | row | query u | feature | nearest u p10 | p50 | p90 | phase count 전/중/후 | d_start | d_end | margin |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| path_wrist_experiment_024 | 10 | 0.100000 | align_prime (raw = mean_shift) | 0.084735 | 0.105356 | 0.148576 | 20/0/0 | 0.080036 | 2.134661 | 2.054626 |
| path_wrist_experiment_024 | 10 | 0.100000 | h_gc | 0.025975 | 0.057502 | 0.118780 | 20/0/0 | 7.131737 | 10.738464 | 3.606728 |
| path_wrist_experiment_024 | 10 | 0.100000 | h_bc | 0.016358 | 0.102667 | 0.156414 | 20/0/0 | 5.931945 | 10.022317 | 4.090372 |
| path_wrist_experiment_024 | 10 | 0.100000 | wrist | 0.049117 | 0.147969 | 0.361763 | 20/0/0 | 6.111995 | 7.843925 | 1.731930 |
| path_wrist_experiment_039 | 10 | 0.107527 | align_prime (raw = mean_shift) | 0.109609 | 0.151550 | 0.176256 | 20/0/0 | 0.064329 | 1.971546 | 1.907216 |
| path_wrist_experiment_039 | 10 | 0.107527 | h_gc | 0.054581 | 0.133833 | 0.232984 | 20/0/0 | 7.044256 | 10.952616 | 3.908360 |
| path_wrist_experiment_039 | 10 | 0.107527 | h_bc | 0.182249 | 0.288555 | 1.361261 | 11/9/0 | 6.503930 | 8.657477 | 2.153548 |
| path_wrist_experiment_039 | 10 | 0.107527 | wrist | 0.087263 | 0.176170 | 0.325731 | 20/0/0 | 4.731631 | 7.715677 | 2.984046 |
| path_wrist_experiment_067 | 7 | 0.111111 | align_prime (raw = mean_shift) | 0.065266 | 0.111163 | 0.134502 | 20/0/0 | 0.064772 | 1.849936 | 1.785164 |
| path_wrist_experiment_067 | 7 | 0.111111 | h_gc | 0.099755 | 0.124144 | 0.158367 | 20/0/0 | 5.598495 | 10.978781 | 5.380285 |
| path_wrist_experiment_067 | 7 | 0.111111 | h_bc | 0.053560 | 0.111111 | 0.135511 | 20/0/0 | 5.787178 | 9.809519 | 4.022341 |
| path_wrist_experiment_067 | 7 | 0.111111 | wrist | 0.057078 | 0.122316 | 0.193030 | 20/0/0 | 5.279173 | 7.936030 | 2.656857 |
| path_wrist_experiment_047 | 12 | 0.103448 | align_prime (raw = mean_shift) | 0.068376 | 0.112257 | 0.136788 | 20/0/0 | 0.052403 | 1.979242 | 1.926839 |
| path_wrist_experiment_047 | 12 | 0.103448 | h_gc | 0.063070 | 0.120966 | 0.173511 | 20/0/0 | 6.856886 | 10.137993 | 3.281106 |
| path_wrist_experiment_047 | 12 | 0.103448 | h_bc | 0.035600 | 0.084674 | 0.132789 | 20/0/0 | 7.033855 | 10.103156 | 3.069301 |
| path_wrist_experiment_047 | 12 | 0.103448 | wrist | 0.057804 | 0.162924 | 0.265081 | 20/0/0 | 4.780543 | 7.588179 | 2.807636 |

## Sim phase 공간

| feature | nearest u p10 | p50 | p90 | phase count 전/중/후 | d_start | d_end | margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| align_prime_raw | 0.140041 | 0.174167 | 0.238462 | 20/0/0 | 0.723441 | 1.743327 | 1.019886 |
| align_prime_mean_shift | 0.079576 | 0.120471 | 0.152901 | 20/0/0 | 0.220713 | 1.855582 | 1.634869 |
| h_gc | 0.532308 | 1.099822 | 2.070578 | 5/12/3 | 12.050672 | 12.225771 | 0.175099 |
| h_bc | 1.239231 | 1.352617 | 1.553659 | 0/19/1 | 8.561788 | 8.462778 | -0.099010 |
| wrist | 0.063478 | 0.237726 | 0.729327 | 19/0/1 | 10.817397 | 10.401280 | -0.416117 |

## Sim align′ 카메라 교체

| mode | camera pair | nearest u p10 | p50 | p90 | phase count 전/중/후 | d_start | d_end | margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| raw | head_sim_wrist_sim | 0.140041 | 0.174167 | 0.238462 | 20/0/0 | 0.723441 | 1.743327 | 1.019886 |
| raw | head_sim_wrist_r0 | 0.034752 | 0.088312 | 0.129883 | 20/0/0 | 0.298964 | 2.379464 | 2.080500 |
| raw | head_r0_wrist_sim | 0.143932 | 0.196105 | 0.312028 | 19/1/0 | 0.635528 | 1.401318 | 0.765791 |
| mean_shift | head_sim_wrist_sim | 0.079576 | 0.120471 | 0.152901 | 20/0/0 | 0.220713 | 1.855582 | 1.634869 |
| mean_shift | head_sim_wrist_r0 | 0.009489 | 0.038095 | 0.107433 | 20/0/0 | 0.282313 | 2.503067 | 2.220753 |
| mean_shift | head_r0_wrist_sim | 0.152538 | 0.223112 | 0.324785 | 20/0/0 | 0.301662 | 1.501443 | 1.199781 |

## GC zhat 및 BC 출력

| policy | image | zhat | wp1 이동량 mm | 접근량 mm | 방향 cos | grip rad | 닫힘 |
|---|---|---|---:|---:|---:|---:|---|
| GC | I_sim | Z0 | 30.551 | 11.519 | 0.541046 | 5.213598 | False |
| GC | I_sim | Z1 | 36.003 | 16.118 | 0.620751 | 5.236137 | False |
| GC | I_sim | Z2 | 38.339 | 17.292 | 0.630078 | 5.258239 | False |
| GC | I_r0 | Z0 | 41.323 | 10.894 | 0.574745 | 5.370389 | False |
| GC | I_r0 | Z1 | 43.373 | 9.496 | 0.555292 | 5.378261 | False |
| GC | I_r0 | Z2 | 43.709 | 9.330 | 0.559080 | 5.377446 | False |
| BC | I_sim | — | 35.747 | 12.767 | 0.580400 | 5.238875 | False |
| BC | I_r0 | — | 42.106 | 11.816 | 0.553007 | 5.345702 | False |

## Held-out real GC `I_self, Z2` 확인

| trial | row | u | finite | wp1 이동량 mm | 접근량 mm |
|---|---:|---:|---|---:|---:|
| path_wrist_experiment_024 | 10 | 0.100000 | True | 24.395 | unavailable |
| path_wrist_experiment_039 | 10 | 0.107527 | True | 34.546 | unavailable |
| path_wrist_experiment_067 | 7 | 0.111111 | True | 57.275 | unavailable |
| path_wrist_experiment_047 | 12 | 0.103448 | True | 38.023 | unavailable |

- real row parcel pose available: `False`; live sim `I_r0/Z2` 접근량: 9.330 mm.

## Z2 및 r0

- Z2 median zhat (6D): `[0.000816512037999928, -0.006651464384049177, 0.0012399953557178378, -0.010813815519213676, 6.585953087778762e-05, -0.009644175879657269]`; mprev=1; u range=[0.1, 0.6]; n=4477.
- r0: path_wrist_experiment_109 row 6; u=0.146341; phase=0; hand-position distance=6.814 mm.
- panel: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/sim_real_phase_v3/20261212_161711_712367_current/panel.png`.

## 부록: 실행 및 수정 사항

- Sim에 보낸 요청은 `hello`, `snapshot`뿐이다. `begin`, `step`, `end`, `release`, F5 요청은 보내지 않았다.
- 실행 전 feature 공간을 명시적으로 대응시키도록 진단 코드를 정리했다. 진단 실행 중 runtime 코드 오류는 없었다.
- 최초 standalone 데이터 로딩 명령은 launcher의 `PYTHONPATH`가 빠져 `transformers` import에 실패했다. `client-gray` launcher로 재실행해 완료했다.
- `py_compile`: 통과; `git diff --check`: 통과; 테스트와 물리 하드웨어 실행: 하지 않음.
