# BOOST gray combined rebuild — 실행 보고

기준 명세: `BOOST gray combined — 새 데이터셋으로 현재 레시피 재구축`, 수정 2 (2026-12-15).

## 실행 상태

| 항목 | 결과 |
|---|---|
| 브랜치 | `gray-abs-v1` |
| 코드 검토 | checkpoint 저장 경로·단계 흐름 확인 후 GC-obj 실행 |
| 재사용 | A1–G의 `labels_cmd_obj`까지 완료된 산출물 및 done marker 재사용 |
| 수행 | `gc_obj` 100k → `check_gc_obj` → `bundle_gc_obj` → `readout_pack` |
| 미수행 | BC v3, GC v3, `check_v3`, `bundle_v3`, `diag_ref`, Thor 복구/복사 |
| push | 하지 않음 |

## 1. 코드 변경과 실행 설정

### 1-1–1-4 변경 요약

| 항목 | 구현 |
|---|---|
| Dataset variant | `BOOST_GRAY_VARIANT=combined`; 데이터, 산출물, 분석, 번들 경로와 trial 수를 combined 설정에서 읽음. 정책 이름은 `gray` 유지 |
| 기존 기본값 | variant가 비어 있을 때 기존 gray 경로와 config 문자열 유지 |
| 경로 | report, bundle, head-token fallback, GC-obj checkpoint, readout 입력 경로를 variant helper에서 선택 |
| GC-obj 전용 검사 | `GC_OBJ_ONLY`에서만 `check_gc_obj`, C1–C4, θ 요약, reference 생성 수행 |
| GC-obj 전용 bundle | GC-obj checkpoint 4개를 `gc/ema_*.pt`로 배포, `policies=["gc"]`, `gc_source="gc_obj"`, `variant="combined"`; BC v3 없음 |
| readout pack | GC-obj 100k 단일 정책으로 V2 행 순서 h reference 생성 |
| checkpoint | 내부 디스크에 25k 간격으로 저장, fsync/atomic replace 후 다시 읽기와 SHA-256 확인; 기존 파일 덮어쓰기 거부 |
| 학습 전 쓰기 시험 | 실제 학습 stage 시작 시 동일 저장 함수로 임시 checkpoint 저장·읽기·삭제 |
| 자원 선택 | cgroup 여유 공간을 고려해 token storage 방식 선택 및 선택 이유 기록 |

실행 환경은 `BOOST_DATASET=gray BOOST_GRAY_VARIANT=combined`, GPU 1개, 스레드 1개였다. 학습은 `systemd-run --user --scope`의 `MemoryMax=18,575,900,672` B(당시 MemAvailable의 80%)로 실행했다.

### grep 게이트

검사 명령:

```bash
grep -rn "prep_gray_v1\|box_parcel_gray\|boost_eval_in_gray\|docs/reports" boost/perception scripts boost/sim/mujoco/gray_alignment.py
```

| 파일:줄 | 남은 문자열이 있는 이유 |
|---|---|
| `boost/perception/policy_learning/build_gray_real_bundle.py:162` | §3 흐름에서 실행하지 않은 legacy bundle CLI 기본값 |
| `boost/perception/policy_learning/build_gray_real_bundle.py:177` | §3 흐름에서 실행하지 않은 legacy 임시 디렉터리 prefix |
| `boost/perception/policy_learning/diag_policy_v1.py:39` | §3에서 실행하지 않은 독립 진단 report 경로 |
| `boost/perception/policy_learning/diag_policy_v1.py:1050` | §3에서 실행하지 않은 old gray sim scene |
| `boost/perception/policy_learning/grasp_support_pack.py:12` | §3에서 실행하지 않은 별도 support pack 경로 |
| `boost/perception/policy_learning/grasp_support_pack.py:14` | §3에서 실행하지 않은 별도 support pack 분석 경로 |
| `boost/perception/dataset_config.py:22` | §1-1에서 지정한 combined 원본 경로 |
| `boost/perception/dataset_config.py:25` | §1-1에서 지정한 combined bundle 경로 |
| `boost/perception/dataset_config.py:60` | variant 미지정 시 보존하는 기존 gray 원본 경로; combined 실행에서는 선택되지 않음 |
| `boost/perception/dataset_config.py:61` | variant 미지정 시 보존하는 기존 gray 산출물 경로; combined 실행에서는 선택되지 않음 |
| `boost/perception/dataset_config.py:106` | variant 미지정 시 보존하는 기존 gray analysis 기본값 |
| `boost/perception/dataset_config.py:144` | variant 미지정 시 보존하는 기존 gray bundle 기본값 |
| `boost/perception/dataset_config.py:151` | 공통 `docs/reports` 루트; `report_path()`가 variant별 하위 경로를 선택 |
| `scripts/build_gray_real_bundle_thor.sh:10` | §3 범위 밖의 legacy Thor bundle 스크립트 |
| `scripts/build_gray_real_bundle_thor.sh:13` | §3 범위 밖의 legacy Thor bundle 스크립트 |
| `scripts/build_gray_real_bundle_thor.sh:14` | §3 범위 밖의 legacy Thor bundle 스크립트 |
| `scripts/build_gray_real_bundle_thor.sh:15` | §3 범위 밖의 legacy Thor bundle 스크립트 |
| `scripts/build_gray_real_bundle_thor.sh:17` | §3 범위 밖의 legacy Thor bundle 스크립트 |
| `scripts/rotate_boost_head_images.py:41` | §0에서 지정한 기존 gray G1 분류용 읽기 전용 기준 경로 |
| `scripts/run_galaxy_dreamwaq_mujoco.sh:181` | §3에서 실행하지 않은 old gray sim scene 선택 |
| `scripts/run_boost_gray_policy_diag_v1.sh:9` | §3에서 실행하지 않은 legacy 진단 출력 경로 |
| `scripts/run_boost_gray_policy_diag_v1.sh:30` | §3에서 실행하지 않은 legacy 진단 analysis 경로 |

### 1-3 기존 캠페인 불변 확인

| 검사 | 결과 |
|---|---|
| 단위 테스트 | `tests.test_dataset_variant`, `tests.test_gc_obj_only`: 12 tests, OK (object-pose `emb` Python 환경) |
| 기본 gray bundle | `verify_bundle("/media/yjw/Extreme SSD/boost_eval_in_gray_v3")` 통과, 반환 θ=4.6024896 rad |
| 기존 gray 원본의 신규 파일 | 0 |
| 기존 gray 산출물의 신규 파일 | 0 |
| 기존 gray 분석의 신규 파일 | 0 |
| 기존 gray bundle의 신규 파일 | 0 |
| 기존 `docs/reports/*.md` tracked 변경 | 0 |

## 2. 입력 확인

### G0 trial·등급·파일

| 항목 | 수 |
|---|---:|
| combined trial 폴더 | 169 |
| 기존 gray와 이름이 같은 trial | 104 |
| 새 trial 이름 | 65 |
| 기존 gray에만 있는 trial | 0 |
| 동일 이름 `data.csv` SHA-256 동일/다름/누락 | 104 / 0 / 0 |
| 동일 이름 `images_index.csv` SHA-256 동일/다름/누락 | 104 / 0 / 0 |
| metadata CSV 행 / CSV에만 있는 trial | 169 / 0 |
| 전체 metadata 등급 Best / Okay / Worse | 55 / 82 / 32 |
| eligibility 이후 등급 Best / Okay / Worse | 55 / 82 / 26 |
| eligible trial | 163 |
| 제외 trial | 6 |

제외 목록은 `path_wrist_experiment_023`, `_037`, `_038`, `_048`, `_060`, `_111`이며 모두 4초 미만이다. G0 요약의 eligible trial frame count 방식은 `data.csv` 데이터 행 수, frame rate는 30 Hz, 최소 길이는 120행이다. `trial_quality_metadata.csv`의 trial 이름과 폴더 이름은 일치했고 알 수 없는 등급은 0이었다.

U0: 169 trial, head JPEG 40,150장, 모두 1280×480, 총 4,275,959,092 B; dimension mismatch 0, index mismatch 0, unindexed file 0, read error 0, `jpegtran` 확인됨.

### G1 head 방향

| 분류/검사 | 결과 |
|---|---:|
| 기존 동일 이름 trial의 SHA-256 before match | 104 trial |
| 새 trial에서 180° 회전으로 분류 | 59 trial |
| 분류에 포함되지 않은 짧은 trial | 6 trial |
| 회전한 head image | 39,851 |
| 이미 회전된 뒤 건너뜀 | 0 |
| 픽셀 확인 표본 / 최대 절대차 | 815 / 3 |
| 픽셀 확인 trial에서 2 초과 표본이 포함된 trial | 94 |
| worker / 회전 wall time | 4 / 108.62 s |

새 trial contact sheet: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_combined_v1/head_rot_check/new_trials.png`.

### Grasp segments

| 항목 | 값 |
|---|---:|
| 규칙 | `segment_grasps(data.csv)`, stable-close windows, `trial_relative_mid` |
| trial | 163 |
| grasp segment | 161 |
| object association | false |
| orange validation | skipped |

## 3. 단계 실행 순서·산출물

모든 완료 stage는 기존 done marker를 확인해 재실행하지 않았다. `cmd_targets`, `labels_cmd_obj` 산출물을 포함해 GC-obj 이전 단계는 재사용했다. 아래 시간은 `.execution.json`의 성공 실행 wall time이고, PSS는 기록된 최대 PSS다. GC-obj의 시간은 wrapper wall time이다.

| 그룹 | stage | wall (s) | max PSS (GB) | worker | 주요 결과 |
|---|---|---:|---:|---:|---|
| A | U0 preflight | 65.72 | 0.08 | 1 | 40,150 JPEG, 오류 0 |
| A | eligibility | 2.02 | 0.02 | 1 | 169 → 163 eligible |
| A | head rotation | 113.36 | 0.24 | 4 | 39,851 image |
| A | manifest | 12.17 | 0.09 | 1 | 163 trial, incomplete 0 |
| A | grasp rule diagnostic | 15.19 | 0.23 | 1 | exit 0 |
| A | grasp segments | 14.17 | 0.10 | 1 | 161 segments / 163 trial |
| B | I1 image embedding | 499.63 | 1.52 | 1 | completed |
| B | I2 hand pose | 77.68 | 0.30 | 4 | completed |
| B | I3 image graph | 47.96 | 1.92 | 4 | completed |
| B | GSR common (retry 2) | 34.77 | 1.06 | 1 | completed |
| C | split | 1.01 | 0.01 | 1 | completed |
| C | data | 12.26 | 1.43 | 1 | 42,869 rows |
| C | graph_train | 29.66 | 0.91 | 4 | 8,258 nodes; 4,377 bridges |
| C | labels | 43.05 | 1.76 | 1 | 40,416 rows; candidate p50/p90 2/6 |
| C | dual_nolw_head | 99.98 | 1.88 | 1 | completed |
| C | dual_nolw_pca_graph | 22.46 | 0.98 | 4 | completed |
| C | dual_nolw_align_graph | 25.55 | 1.17 | 4 | completed |
| C | dual_nolw_graph_a1_5 | 4.12 | 0.96 | 4 | completed |
| D | state | 4.07 | 0.93 | 1 | 42,869 rows |
| E | cmd_targets (retry 2) | 6.11 | 0.90 | 1 | completed |
| E | head_cache | 94.76 | 5.53 | 1 | completed |
| E | theia_base | 12.32 | 2.15 | 1 | completed |
| E | head_tokens | 177.07 | 13.24 | 1 | completed |
| E | labels_cmd | 106.53 | 3.23 | 1 | 40,416 rows |
| F | align_ref_v2 | 1.01 | <0.01 | 1 | completed |
| G | labels_cmd_obj | 20.57 | 2.69 | 1 | variant `cmd`; K1 true; K2 finite/sum true/true; K3 4/unchanged true |
| G | gc_obj attempt6 | 6,152.09 | 11.85 | 1 | 100k; 40,416 train rows |
| G | check_gc_obj | 102.50 | 12.21 | 1 | C1–C4 outputs created |
| H | bundle_gc_obj retry 2 | 12.25 | 0.73 | 1 | bundle verified; 78 payload files |
| H | readout_pack | 4.07 | 0.83 | 1 | 163 trials; 42,869 rows |

### Policy graph 값: 기존 gray / combined

| 항목 | 기존 gray | combined |
|---|---:|---:|
| graph_train node count | 4,204 | 8,258 |
| τ | 41.165593 | 37.586840 |
| κ | 0.204548 | 0.246935 |
| κ_z | 3.375793 | 3.319306 |
| label row count | 20,474 | 40,416 |
| candidate count p50/p90 | 2/6 | 2/6 |

combined graph hard checks: 500-node block/double-loop match true; all bridges satisfy rule true; row costs finite true; `C ≤ C_own` true. Bridges: total 4,377, same trial 2,103, cross trial 2,274. Label goals finite and weights sum-to-one hard checks both true.

### GC-obj 학습

| 항목 | 값 |
|---|---|
| 학습 | 100,000 step, seed 0, NVIDIA GeForce RTX 5060 Laptop GPU |
| token storage | `memmap_fp16`, 10,487,887,872 B |
| 선택 사유 | cgroup 여유 공간이 `2 × token bytes + 2 GiB` 기준보다 작아 pinned CPU 경로를 선택하지 않음 |
| MemAvailable 시작 기록 | 22,549,438,464 B; token + 2 GiB보다 큼 |
| 평균 step 시간 | 0.06143 s |
| training MSE 1k → 100k | 0.388234 → 0.094596 |
| 1k–100k 중 최저 기록 MSE | 0.070154 @ 80k |
| GPU peak allocated / reserved | 1,609,652,224 / 1,944,059,904 B |
| wrapper max PSS | 11,853,904,896 B |
| cgroup MemoryMax | 18,575,900,672 B |

25k/50k/75k/100k checkpoint는 각각 학습 시점에 저장하고 `torch.load` readback을 통과했다. 파일 크기는 각 20,000,593 B이며 별도 `weights_only=True` load와 finite tensor 확인도 통과했다.

| step | SHA-256 |
|---:|---|
| 25,000 | `3cc8e9159dfaa3bcad8681094f7b70b758842c98e0053a70d3311bbe3084bdf3` |
| 50,000 | `435ef1d1df31b6562d5a61db481303e3ef8d9525adfb769ef33573f352abe6a2` |
| 75,000 | `3be8b62235538344473ccc80b4d515d8709e127f5282edb3c5e114e9585ba9e1` |
| 100,000 | `7d05d743b5c4a70fd3ad95c8b1c57473c8847a0a248bd5b3d8949c9d346246fe` |

전체 5k 간격 학습 곡선은 [GC-obj stage 보고서](boost_gray_v3_gc_obj.md)에 기록했다.

## 4. `check_gc_obj`

**held-out trial 집합이 달라 두 캠페인 수치는 같은 trial 위의 비교가 아니다.**

### C1 — action target 정의별 held-out error

각 칸은 위치 p50/p90 mm, 회전 p50/p90 도, IK 실패율이다.

| 캠페인 | target 정의 | phase | n | 위치 p50/p90 | 회전 p50/p90 | IK 실패율 |
|---|---|---:|---:|---:|---:|---:|
| 기존 gray | r | 0 | 148 | 42.49/82.11 | 8.75/27.20 | 0.00676 |
| 기존 gray | r | 1 | 128 | 33.90/72.09 | 9.66/18.49 | 0 |
| 기존 gray | r | 2 | 102 | 27.94/62.32 | 8.26/17.72 | 0 |
| 기존 gray | r+5 | 0 | 148 | 46.99/91.06 | 12.86/35.90 | 0.00676 |
| 기존 gray | r+5 | 1 | 128 | 59.03/112.24 | 12.51/26.55 | 0 |
| 기존 gray | r+5 | 2 | 102 | 41.88/65.53 | 11.31/20.93 | 0 |
| combined | r | 0 | 167 | 64.81/162.73 | 14.44/27.50 | 0.02994 |
| combined | r | 1 | 165 | 46.90/95.35 | 15.39/26.54 | 0.00606 |
| combined | r | 2 | 143 | 35.34/63.94 | 11.16/23.50 | 0 |
| combined | r+5 | 0 | 167 | 67.39/156.04 | 17.17/29.05 | 0.02994 |
| combined | r+5 | 1 | 165 | 56.56/110.99 | 16.42/27.83 | 0.00606 |
| combined | r+5 | 2 | 143 | 42.28/76.46 | 14.55/25.01 | 0 |

### C2 — parcel 추종

열의 x/y/z 값은 event-parcel 축에 대한 기울기 β이고, 마지막 열은 demo 행과의 위치 오차 p50/p90 mm다.

| 캠페인 | 구간 | split | GC-obj 행/ trial | βx/βy/βz | demo 오차 p50/p90 mm |
|---|---|---|---:|---|---:|
| 기존 gray | grasp | train | 544 / 93 | 0.503/1.125/3.013 | 24.17/104.52 |
| 기존 gray | grasp | held-out | 57 / 10 | 1.056/0.691/1.969 | 57.59/188.12 |
| 기존 gray | release | train | 539 / 93 | 0.822/0.920/0.732 | 20.62/73.64 |
| 기존 gray | release | held-out | 60 / 10 | 0.512/0.407/0.343 | 43.61/134.15 |
| combined | grasp | train | 878 / 151 | 1.054/0.981/2.179 | 19.42/103.58 |
| combined | grasp | held-out | 59 / 10 | 1.125/1.067/2.379 | 59.21/130.16 |
| combined | release | train | 879 / 151 | 0.843/0.926/0.963 | 23.36/75.83 |
| combined | release | held-out | 57 / 10 | 0.704/0.810/0.843 | 52.16/89.48 |

### C4 — 실기 추론 경로 동등성

hard check 통과. 허용치는 위치 1 mm, 회전 0.5°, grip 0.01 rad였다.

| 정책 이름 | held-out row | 위치 차 (mm) | 회전 차 (°) | grip 차 (rad) |
|---|---|---:|---:|---:|
| `gc_v3` (GC-obj 100k) | 005:752 | 0.041560 | 0.009196 | 0.0000048 |
| `gc_v3` (GC-obj 100k) | 080:17538 | 0.254072 | 0.017488 | 0.0007181 |
| `gc_v3` (GC-obj 100k) | 141:32949 | 0.072384 | 0.023172 | 0.0000134 |
| `gc_v3` (GC-obj 100k) | 143:34240 | 0.110701 | 0.026442 | 0.0000739 |
| 기존 gray | — | 비교 가능한 GC-obj C4 산출물 없음 | — | — |

combined C4 최대 오차: 위치 0.254072 mm, 회전 0.026442°, grip 0.000718 rad. 기존 gray report의 `check_gc_obj/summary.json`에는 C4가 없어 동등한 옛 수치는 없다.

## 5. 배포 산출물

| 산출물 | 위치 | 크기/값 |
|---|---|---|
| GC-obj checkpoints | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gc_obj/` | 140 MB |
| 실기 bundle | `/media/yjw/Extreme SSD/boost_eval_in_gray_combined_v3/` | 2.6 GB |
| bundle manifest SHA-256 | `manifest.json` | `afe675550bf5b149e6788fed42fcd2b5a52ad4d47423615154bc486623acacd8` |
| bundle policies/source | `real_config.json` | `policies=["gc"]`, `gc_source="gc_obj"`, `variant="combined"` |
| payload files | bundle summary | 78 |
| readout pack | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/readout/` | 51 MB; 163 trials, 42,869 rows |
| readout missing h / align / u | readout summary | 0 / 0 / 0; `missing_g_tip_trials=2` |

`bundle_gc_obj`는 publish 전후 `verify_bundle`을 통과했다. `readout_pack`은 GC-obj 100k 한 정책을 `gc_v3` runtime name으로 참조한다.

## 부록 A. 오류와 수정 이력

| 단계 | 오류/처리 | 결과 |
|---|---|---|
| GSR common 첫 실행 | `graph_right/nodes.npz` 경로에서 `FileNotFoundError` | `90006d8`에서 node hash 경로 수정 후 retry 2 통과 |
| cmd_targets 첫 실행 | 잘못된 Python 환경에 `mujoco` 없음 | sim 환경으로 실행, retry 2 통과 |
| GC-obj attempt3 | SSD exFAT에 checkpoint 저장 시 원자 교체 권한 오류; 100k 계산 후 checkpoint 없음 | checkpoint를 내부 디스크로 옮기고 즉시 저장/재읽기/해시 확인을 넣음; attempt6 성공 |
| GC-obj 저장 수정 | 덮어쓰기 방지, fsync/replace, readback, preflight 및 중간 checkpoint 시험 추가 | `3e35d7d`에서 코드·단위 시험 커밋 |
| bundle_gc_obj 첫 실행 | `IMAGE_ROOT` 정의 누락으로 `NameError` | 경로 import와 회귀 assertion 추가, `4b5706d` 커밋; retry 2 통과 |
| GC-obj attempt4/5 | 수정 2 지시에 따라 실행 중인 시도 중단 | marker/완료된 상위 stage를 보존하고 attempt6 실행 |

`labels_cmd_obj` 및 그 이전 stage는 다시 실행하지 않았다. `policy_v3_gc_obj` checkpoint 외 데이터 산출물은 repository에 커밋하지 않았다.

## 6. BC v3 학습만

| 항목 | 값 |
|---|---|
| 실행 명령 | `BOOST_DATASET=gray BOOST_GRAY_VARIANT=combined bash scripts/run_boost_bc_gc_v2.sh bc_v3` |
| 설정 | condition 220, action 50 (5×10), batch 256, 100k step, seed 0; cached Theia-base tokens와 token-grid affine crop |
| checkpoint write preflight | 통과 |
| MemoryMax | 17,665,776,025 B (런처가 당시 MemAvailable의 80%로 계산) |
| token 적재 | `memmap_fp16`, 10,487,887,872 B; cgroup headroom이 pinned CPU 기준 `2 × token bytes + 2 GiB`보다 낮아 선택 |
| 평균 step 시간 | 전체 0.062070 s/step; 100k 기록 interval 0.061479 s/step |
| training wall time | 6,206.97 s; monitor wrapper wall time 6,224.73 s |
| 최대 PSS | 11,683,934,208 B; PSS limit 14,132,620,820 B, 초과 없음 |
| GPU peak allocated/reserved | 1,077,950,976 / 1,402,994,688 B |
| stage exit | 0; 100,000 step 완료 |

### Training MSE

| 지점 | MSE |
|---|---:|
| 1k | 0.2105588913 |
| 최저: 90k | 0.0047891438 |
| 100k | 0.0117728608 |

### Checkpoints

모든 파일은 checkpoint 저장 직후 `torch.load` readback에 통과했다. 독립 재검증에서도 각 checkpoint는 70 tensor 모두 유한값이었다.

| step | 경로 | 크기 (B) | SHA-256 | readback |
|---:|---|---:|---|---|
| 25,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/bc/ema_25000.pt` | 19,992,401 | `51b52580a16078c614539302c36a373785b31c49238810160df1e93d3f1a220d` | 통과 |
| 50,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/bc/ema_50000.pt` | 19,992,401 | `0a0b4f43574c83c50ac789875616dd2e69d3ce5bcae79c6dd010532852201883` | 통과 |
| 75,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/bc/ema_75000.pt` | 19,992,401 | `2a425ecb1c45ec521b2c26d9e53be409b84e1e0f423aa4a6353a60f882d1a954` | 통과 |
| 100,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/bc/ema_100000.pt` | 19,992,401 | `83247274c74165647c95de5b7459094e0d7fdace70fa2db0307b5c6b87ff8b4a` | 통과 |

`bc_v3.done.json` 생성됨. 입력 marker의 hash와 BC config SHA-256은 완료 marker에 기록했다. 이번 실행은 `bc_v3` 학습과 산출물 기록만 수행했으며 check, 평가, simulation, bundle, readout 단계는 실행하지 않았다.

## 7. GSR v3

### 설정과 입력

| 항목 | 값 |
|---|---|
| actor / 입력 / 데이터 / 학습 설정 | BC v3와 동일; 행별 손실 가중치만 다름 |
| GSR 설정 | β1=1.0, β2=0.25, K=16, allocation=0.5 |
| 가치 | 다음 노드가 있으면 `Q̃(v) = −1 − C[n]/5`; trial 마지막 노드는 −1 |
| 점수 | `S(u,v) = −½ · (1/D[u] + 1/D[v]) · ‖f_u − f_v‖₂` |
| 가중 손실 | `mean_b(w_b * mean_d(err²))`; 함께 기록한 MSE는 무가중 |
| 그래프 입력: align 특징 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v1/dual_nolw/align/graph/features.npy`<br>SHA-256 `77b5801dc55effa25775853b1a930b437c4a067719b5e7432f002797bd015512` |
| 그래프 입력: align tolerance | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v1/dual_nolw/align/graph/D.npy`<br>SHA-256 `20466fee76b48a7dd4c254ef988271fb607eb358e1bd4c8c63a97c76b8a25017` |
| 그래프 입력: node cost | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v1/dual_nolw/a1.5/graph/node_cost.npy`<br>SHA-256 `b5dc40510e3058bbbd0ecba5172e592293b0be8b1183e1199ba909f912ecfeb3` |
| 노드 목록 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v1/graph_train/nodes.npz`<br>SHA-256 `7673fedc1b1583c7b87392387f44f0007b929d79d112e561426294f79ac510be` |
| R0 `bc_v3` 회귀 확인 | `skipped: true`; 기존 BC 산출물 재사용, 재학습 없음 |

### `labels_gsr`

| 항목 | 값 |
|---|---:|
| 노드 / 행 수 | 8,258 / 39,651 |
| K1 / K2 | 통과 / 통과 |
| node weight 합 / 기대값 / 상대 오차 | 4,129 / 4,129 / 0 |
| node weight min / p5 / p50 / p95 / max | 9.76823e−9 / 0.000540618 / 0.399208 / 1.380820 / 8.536653 |
| `w < 0.01` 노드 비율 | 0.125696 |
| 자기 할당 평균 `p(v|v)` | 0.071361 |
| Q̃ p5 / p50 / p95 | −39 / −12 / −2 |
| `D=0` 노드 / 무한 successor cost | 0 / 0 |

| 등급 | 행 수 | 행 비율 | 가중치 합 | 가중치 비율 |
|---|---:|---:|---:|---:|
| Best | 15,865 | 0.400116 | 7,955.245729 | 0.403089 |
| Okay | 17,726 | 0.447051 | 9,383.706187 | 0.475469 |
| Worse | 6,060 | 0.152833 | 2,396.750614 | 0.121442 |

| phase | 행 수 | 평균 행 가중치 |
|---:|---:|---:|
| 0 | 17,328 | 0.495679 |
| 1 | 13,391 | 0.505774 |
| 2 | 8,932 | 0.489674 |

| 행 매핑 항목 | 값 |
|---|---:|
| `row_ids − node.row` min / p50 / p90 / max | 0 / 2 / 4 / 4 |
| offset ≥ 5 행 수 | 0 |
| 첫 노드 앞 행 수 | 0 |
| 매핑 행 수 | 39,651 |
| `labels_gsr` 계산 시간 | 0.679 s |

### 학습 실행

| 항목 | 값 |
|---|---|
| 실행 명령 | `BOOST_DATASET=gray BOOST_GRAY_VARIANT=combined bash scripts/run_boost_bc_gc_v2.sh gsr_v3` |
| MemoryMax | 21,257,830,400 B (당시 MemAvailable의 80%) |
| token 적재 | `memmap_fp16`, 10,487,887,872 B; cgroup headroom 조건으로 선택 |
| steps / 학습 wall time | 100,000 / 6,346.294 s |
| wrapper wall time / exit | 6,353.592 s / 0 |
| 평균 학습 시간 | 0.063463 s/step (`summary.seconds / 100,000`) |
| 최대 PSS / 감시 한도 | 11,709,562,880 B / 17,006,264,320 B; 초과 없음 |
| GPU peak allocated / reserved | 1,078,111,232 / 1,402,996,688 B |

### Loss와 MSE

| 지점 | step | GSR 가중 loss | GSR 무가중 MSE | BC v3 무가중 MSE |
|---|---:|---:|---:|---:|
| 1k | 1,000 | 0.1126677245 | 0.3116213083 | 0.2105588913 |
| 100k | 100,000 | 0.0049994709 | 0.0970773995 | 0.0117728608 |
| GSR loss 최소 | 90,000 | 0.0024588411 | 0.1032645553 | 0.0047891438 |
| GSR MSE 최소 | 60,000 | 0.0088106142 | 0.0462308004 | 0.0129404664 |

### Checkpoints

네 checkpoint 모두 저장 직후 및 독립 검증에서 `torch.load(map_location='cpu', weights_only=True)` 재읽기에 통과했다. 파일은 모두 19,992,401 B이며 checkpoint의 `flow`, `pool` key를 읽었다.

| step | 경로 | 크기 (B) | SHA-256 | 재읽기 |
|---:|---|---:|---|---|
| 25,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gsr/ema_25000.pt` | 19,992,401 | `cfa5d99894cc87280da37f60a369f3ed7cf3ea838e70bf9378fad2889aedec00` | 통과 |
| 50,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gsr/ema_50000.pt` | 19,992,401 | `9382a464ad3b6dd771ecadd2d296c18068da66ea4fea55998f57e908f007c61d` | 통과 |
| 75,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gsr/ema_75000.pt` | 19,992,401 | `b53ffec5b441d2b3dfc2703199690a55bf944ce8b581468633984b33aa9b6545` | 통과 |
| 100,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gsr/ema_100000.pt` | 19,992,401 | `82918915ee9d445dfc128ee7239566b2e0cf6bf15777652bfc2d763fcdeeac6f` | 통과 |

`gsr_v3.done.json` 생성됨. `labels_gsr`와 `gsr_v3` 입력·설정 hash가 완료 marker에 기록되었다. 이번 실행에는 graph, token, BC v3, GC-obj, evaluation, simulation, bundle 또는 readout 재실행이 포함되지 않았다.

## 8. GC-obj w/o MAP

### 설정과 입력

| 항목 | 값 |
|---|---|
| 목적 | GC-obj DIRECT ablation; MAP 목표 슬롯을 추출하지 않는 GC-obj |
| 원본 라벨 | `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_combined_v1/policy_v3_gc_obj/labels_cmd_obj/` |
| 출력 라벨 / 학습 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/labels_cmd_obj_nomap/` / `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gc_obj_nomap/` |
| 원본 라벨 marker 확인 | `BOOST_DATASET=gray BOOST_GRAY_VARIANT=combined bash scripts/run_boost_bc_gc_v2.sh labels_cmd_obj` → `skipped: true` |
| 재가중 식 | `w′_j = exp(−(E_j−min E))/Σ exp(−(E_k−min E))`, 유한한 슬롯 0–63만; 슬롯 64는 0 |
| 변경한 값 | 행별 `weights.npy`만 재계산 |
| 원본과 동일한 값 | 후보, energy, 물체 기준 이동 goals, actor, 입력, 학습 설정; `row_index`, `zhat`, `mprev`, `goals`, `energy`, `candidate_ids`는 byte-identical |

원본 라벨 입력의 SHA-256:

| 파일 | SHA-256 |
|---|---|
| `labels_cmd_obj.done.json` | `79642d69ac562a2907a4ca444cba52216adfebc77f2c699e8f782a59ff2f4ee3` |
| `row_index.npy` | `6447f378ea80fe2fae2f01379e57459123e3840ac802e65d37ee141c57c29cee` |
| `zhat.npy` | `06f1e48a40fb6ddea2400aaff66b23966cea53e237cd6154e064027e14434c11` |
| `mprev.npy` | `32273935c6a23c1ebb2b361c7571065f4d7b195cf23e5c4c3c10a31b029a92df` |
| `goals.npy` | `d9d459015804eafc4ecbf4fe43c97f1f594f4f34541d3a677207197af51cb3a5` |
| `weights.npy` | `0c710b356cced25d7d5829ecffc8684e4c380112e7eeb53c49cadbe97af340be` |
| `energy.npy` | `601af5afe3fa6d3ff29d8244aa957bbe3e99e241e04531be8bd6d28d8d6ddd85` |
| `candidate_ids.npy` | `482249b9a1ad98e75c716d82977b0bbe6355601be4bf035f4f55a5c81340768f` |
| `map_slot.npy` | `6df2f08e42ca45f224cb099285fabb5e67d0dda588df8652e6dd2f83d108403a` |
| `summary.json` | `525869393deb93761ac7e1eff8844b5696b1cb43096d5e27b3dcadaa4eb125c9` |

### `labels_cmd_obj_nomap`

| 검사 | 결과 |
|---|---|
| 행 수 | 40,416 |
| N1: 유한·비음수, 행 합, MAP weight | 통과; 최대 행 합 오차 `4.7373e−8`; 최대 MAP weight `0` |
| N2: finite 후보가 없는 행 | 통과; 0 |
| N3: 원본 후보 가중치 재정규화와 차이 | 통과; 40,416행 비교, 저질량 제외 0행, max abs diff `6.4014e−6` (한도 `1e−4`) |
| N4: `map_slot=false` 행 유지 | 통과; 10,019행 비교, max abs diff `2.3246e−6` (한도 `1e−5`) |
| 원본 `map_slot` 행 비율 | 0.752103 (30,397행) |
| 원본 MAP weight (`map_slot=true`) p50 / p90 / max | 0.599803 / 0.884584 / 0.999995 |

| 지표 | 원본 | NoMAP |
|---|---:|---:|
| 유효 후보 수 `1/Σw²`, p50 / p90 | 1.877286 / 3.231183 | 1.684789 / 5.351832 |
| 최대 가중치 p50 | 0.691986 | 0.744793 |
| 다른 trial 후보 가중 질량 평균 (slots 0–63) | 0.441139 | 0.887738 |

| phase | 행 수 | 가중 첫 waypoint 위치 차 p50 / p90 (mm) |
|---:|---:|---:|
| 0 | 17,338 | 5.056 / 22.330 |
| 1 | 13,391 | 3.621 / 21.153 |
| 2 | 9,687 | 5.364 / 18.781 |

### `gc_obj_nomap` 학습

| 항목 | 값 |
|---|---|
| 실행 명령 | `BOOST_DATASET=gray BOOST_GRAY_VARIANT=combined bash scripts/run_boost_bc_gc_v2.sh gc_obj_nomap` |
| 설정 | GC-obj와 동일: condition 228, action 50 (5×10), batch 256, 100k step, seed 0; labels 디렉터리만 NoMAP으로 교체 |
| MemoryMax / PSS limit | 20,977,038,131 B / 16,781,630,504 B |
| token 적재 | `memmap_fp16`, 10,487,887,872 B |
| 평균 step 시간 | 0.061325 s/step (`summary.seconds / 100,000`) |
| training / wrapper wall time | 6,132.547 s / 6,146.858 s |
| 최대 PSS | 11,880,792,064 B; 초과 없음 |
| stage exit | 0; 100,000 step 완료 |
| `sampled_map_slot_fraction`, GC-obj 원본과 비교 | 0.0 / 0.4702932422 |

| 지점 | step | NoMAP MSE | GC-obj MSE |
|---|---:|---:|---:|
| 1k | 1,000 | 0.4163976610 | 0.3882337213 |
| 100k | 100,000 | 0.1076788753 | 0.0945960060 |
| NoMAP 최소 | 100,000 | 0.1076788753 | 0.0945960060 |
| GC-obj 최소 | 80,000 | 0.1088458300 | 0.0701535568 |

### Checkpoints

네 checkpoint 모두 저장 직후와 독립 검증에서 `torch.load(map_location='cpu', weights_only=True)` 재읽기에 통과했다. 파일은 각각 20,000,593 B이며 `flow`, `pool` key를 읽었다.

| step | 경로 | 크기 (B) | SHA-256 | 재읽기 |
|---:|---|---:|---|---|
| 25,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gc_obj_nomap/ema_25000.pt` | 20,000,593 | `4cf1345be2529d896747b54965fbcd9201607cd0220001c55083b16dc88a74c7` | 통과 |
| 50,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gc_obj_nomap/ema_50000.pt` | 20,000,593 | `be284436c0e04e622c0988bbbc5fbce4297d3e7b769b3827140bb28997c4aca3` | 통과 |
| 75,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gc_obj_nomap/ema_75000.pt` | 20,000,593 | `937fd635bd315875de89cc09eefb64f37e2322204332446f50b6da0e4647d509` | 통과 |
| 100,000 | `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gc_obj_nomap/ema_100000.pt` | 20,000,593 | `3cf174ffd8e2341ae2777e1b88f786f453870651a853ad5dd89b7fb3bbced7ca` | 통과 |

`labels_cmd_obj_nomap.done.json` 및 `gc_obj_nomap.done.json` 생성됨. `gc_obj_nomap.done.json`의 `sampled_map_slot_fraction`은 정확히 0. 이번 실행에는 원본 라벨 stage 재계산, graph·labels_cmd·GC-obj·BC·GSR 재실행, 평가, simulation, bundle 또는 readout 단계가 포함되지 않았다.
