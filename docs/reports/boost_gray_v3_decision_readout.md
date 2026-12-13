# BOOST gray v3 — 추론 중 결정 로그 결과

## 실행 범위

- 브랜치: `gray-abs-v1`
- 구현 commit: `e22a1ee` (`Add gray v3 decision readout`)
- `readout_pack` stage: 1회 완료, `V3_ROOT/readout_pack.done.json` 기록
- 실행 자원 설정: 프로세스 1개, OMP/MKL/OpenBLAS/NumExpr 스레드 1, GPU 확인은 `MemoryMax = MemAvailable × 0.8`
- 학습·시뮬레이션 run·하드웨어 run: 실행 안 함

## 판독 팩

경로: `/home/yjw/data/boost/derived/prep_gray_v1/policy_v3/readout/`

| 파일 | 크기(bytes) | SHA256 |
|---|---:|---|
| `common.npz` | 14,217,555 | `ba24ed0379a9ea226db58b768c5b085800e4335121c0cd403a2f1535261f1ce5` |
| `align_head.pt` | 3,807,445 | `128193bd957b7aab6f634f924db6a1ca5d9698a1d37c30921f39854403504c3b` |
| `align_norm.npz` | 13,122 | `e978b8ad5e9878e09c97b0b287a1eaa682fdc21c49e36a35fbcbf8e69c67d0c4` |
| `h_ref/6bbd306b3b94.npz` (BC v3 100k) | 11,488,076 | `578f9c7abbe60cc3d7aeea21536657ec8e9646ddbf8539978f3ca6b3cddcb2e6` |
| `h_ref/a2b7fd87e61a.npz` (GC v3 100k) | 11,488,076 | `14f291591f1ed22d8bf7764935e0821fd28005908ebb3947229108b3969c0859` |
| `h_ref/c872157ba535.npz` (GC-obj 100k) | 11,488,080 | `baab60bc0bd6294055e316dbc7223f35993c689e91882457ec76b20e8ff15af7` |
| `manifest.json` | 550 | `97dfc6c437a7317f56fe052149764a047904d9a11aeb6184be4eeb18d5b7d94f` |

- 공통 행: 22,435개, trial 104개
- V1 진행도 누락: 0행, align 특징 누락: 0행, 세 정책 h 기준 누락: 각 0행
- `g_tip` 누락: 1 trial
- `theta`: 4.602489590644836 rad
- `o_f_tip`: `[0.1066397175, -0.0000475959, 0.0000000122]` m
- `g_median`: `[0.3631626666, -0.2287278175, -0.0125898309]` m
- stage wall time: 1.386 s, 최대 PSS: 813,616,128 bytes

## L1 — held-out 판독 5행

자기 trial을 이웃에서 제외했다. 표의 `|Δu|`는 `now_graph.u_p50`와 행 자체 u의 차이다.

| trial / row | phase | 자체 u | now u p50 | |Δu| | demo next close | target u p50 | target close | noise close |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `path_wrist_experiment_024` / 99 | 0 | 0.9900 | 1.0000 | 0.0100 | 100% | 1.0177 | 100% | 8/8 |
| `path_wrist_experiment_024` / 100 | 0 | 1.0000 | 1.0089 | 0.0089 | 100% | 1.0467 | 100% | 8/8 |
| `path_wrist_experiment_039` / 47 | 0 | 0.5054 | 0.6561 | 0.1507 | 0% | 0.9598 | 55% | 0/8 |
| `path_wrist_experiment_067` / 93 | 1 | 1.5088 | 1.6159 | 0.1071 | 100% | 1.8848 | 95% | 8/8 |
| `path_wrist_experiment_047` / 206 | 2 | 2.5128 | 2.4655 | 0.0474 | 0% | 2.7910 | 0% | 0/8 |

- `|now_graph.u_p50 − own u| ≤ 0.3`: 5/5
- grasp 인접 phase 0 두 행(row 99, 100)의 next close와 target close: 각 100%

## L2 — zero-start flow 일치

| 비교 행 | byte 일치 | 최대 절대차 | tensor 크기 |
|---:|---|---:|---:|
| 1 | 예 | 0.0 | 200 bytes |
| 2 | 예 | 0.0 | 200 bytes |
| 3 | 예 | 0.0 | 200 bytes |

전체: 3/3 byte 일치.

## L3 — GPU 판독 시간

5행을 각각 측정했다. 노이즈 on의 닫힘 샘플 수는 L1 행 순서다.

| noise | 표본 수 | p50 (ms) | p90 (ms) |
|---|---:|---:|---:|
| off | 5 | 25.936 | 33.047 |
| on | 5 | 42.777 | 47.160 |

노이즈 닫힘 수: `[8, 8, 0, 8, 0]` / 8.

## L4 — 번들 identity 4행 selftest

두 번 모두 통과했다. 실행은 offline selftest이며 로봇·sim 동작은 하지 않았다.

| checkpoint | trial / row | now u p50 | demo close wp0/wp1 | target close wp0 | readout (ms) |
|---|---|---:|---:|---:|---:|
| GC v3 100k | `024` / 93 | 0.9958 | 80% / 95% | 85% | 68.011 |
| GC v3 100k | `039` / 132 | 1.6601 | 100% / 100% | 100% | 38.599 |
| GC v3 100k | `076` / 14 | 0.3212 | 0% / 0% | 60% | 39.045 |
| GC v3 100k | `106` / 203 | 1.0691 | 85% / 90% | 90% | 37.498 |
| GC-obj 100k | `024` / 93 | 0.9958 | 80% / 95% | 95% | 69.385 |
| GC-obj 100k | `039` / 132 | 1.6601 | 100% / 100% | 100% | 36.931 |
| GC-obj 100k | `076` / 14 | 0.3212 | 0% / 0% | 55% | 36.411 |
| GC-obj 100k | `106` / 203 | 1.0691 | 85% / 90% | 90% | 37.265 |

| checkpoint | readout p50 (ms) | readout p90 (ms) |
|---|---:|---:|
| GC v3 100k | 38.822 | 59.321 |
| GC-obj 100k | 37.098 | 59.749 |

## 콘솔 출력 형식

실제 공통 formatter 출력 예 (GC v3 100k identity selftest):

```text
[GC_V3 2.76s] 구간 now u=1.00 ph=16/3/1 (head u=0.88) → target u=1.00 ph=9/10/1 | wp0Δ=(-44,-73,-6)mm | grip=5.13 4.46 3.93 3.82 3.81 θ=4.60 close@1 | demo_close now 80% next 95% target 85% | noise 0/8 | 68ms
```

sim은 위 공통 줄 끝에 다음 필드를 붙인다. sim run은 이 작업에서 하지 않았으므로 sim 전용 값은 placeholder다.

```text
| d_parcel=<distance>mm Δz=<height_delta>mm assist=<on/off> geo_close=<wp0%>/<wp1%> d=<nearest_distance>mm
```

## 부록 — 구현 중 수정·실행 오류

- noise sampler에서 `torch` 참조 import 누락을 고쳤다.
- zero-start 기본 호출은 변경 전 Euler 결과와 3행 모두 byte 일치했다.
- target 구간은 시연 행 `n`보다 뒤(`time > time_n`)부터 2.0 s 이내로 제한했다.
- 초기 L4 시도에서 Transformers가 SSD 번들의 `hf_modules_extra` 아래에 미기록 캐시 파일 4개를 만들었고, 다음 시작에서 SHA 검사에 걸렸다. manifest에 없던 해당 런타임 생성 파일만 제거해 입력 번들을 원상복구했다. 이후 HF cache는 외부 경로를 우선 사용하고, 번들 검사는 manifest에 기록된 안정 파일을 계속 검증하며 `__pycache__`와 미기록 모듈 캐시 추가분만 무시하도록 바꿨다. 변경 후 번들 검증과 두 selftest가 통과했다.
- 첫 GC v3 selftest 명령의 checkpoint 경로가 존재하지 않아 실패했다. 번들 안의 `policy_v3/gc/ema_100000.pt`로 경로를 바로잡아 통과했다.
- 후속 시뮬레이션 추론 및 real hardware 실행은 하지 않았다.

## Commit

- `e22a1ee` Add gray v3 decision readout
- 보고서는 별도 commit으로 분리했다.
