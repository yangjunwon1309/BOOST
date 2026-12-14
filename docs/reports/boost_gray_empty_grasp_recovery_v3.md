# BOOST gray 파지 복구 v3

2026-12-14 Thor 실기 run `20261214_171509_492948`의 닫힘 54건을 기록된 Dex1 값으로 다시 판정했습니다. v2에서 영상 지지가 없어 거부된 48건 중 **34건이 `held`**로 바뀌었고, v2에서 승인된 6건 중 **3건이 `below_hold_band`**로 바뀌었습니다. 이 수치는 동일한 기록의 판정 변화입니다. 새 판정이 물체 접촉, 복구 후 궤적, 실제 놓기 성공률에 미치는 영향은 실기 확인이 필요합니다.

## 보유 범위와 실행 경로

| 항목 | 값 |
|---|---:|
| 데모 보유 행 | 6,268 |
| 기본 `hold_q_pct` | 5.0 |
| 데모 보유 q p5 | 3.370488214493 rad |
| `summary.json` p5와 차이 | 0 rad |
| 데모 보유 q 최대 | 4.232483386993 rad |
| `grip_eps` | 0.24 rad |
| 기본 허용 구간 | [3.130488214493, 4.472483386993] rad |
| `--grasp-hold-q-pct 10` 허용 구간 | [3.283536300659, 4.472483386993] rad |

실측 `q_s`가 허용 구간에 포함되면 정착한 tick에 `held`로 전환합니다. 범위 아래와 위는 각각 `below_hold_band`, `above_hold_band`로 기록합니다. head·wrist 영상 지지는 판정 후 기록하고, 접근 지지는 이전과 같이 BACK 후보를 고르는 데 사용합니다. Dex1 닫힘 응답, 정착 조건, 개방·BACK·재시도 전이, 운반 중 `drop` 기준을 유지했습니다.

가드가 켜진 발행 세션은 각 판정의 head·wrist 영상 쌍을 원해상도 JPEG로 `guard_frames/`에 기록합니다. `held`인 경우 판정 1초 후에 가장 가까운 영상 쌍도 저장합니다. 분류 기록에 실제 캡처 시각과 저장 경로를 함께 남깁니다. 종료 시까지 쓸 수 있는 영상이 없으면 해당 경로는 빈 값으로 기록합니다. 영상 지지 계산과 JPEG 저장은 해당 tick의 제어 발행 뒤에 수행합니다.

## 최신 실기 54건 요약

| v2 판정 | v3 `held` | v3 `below_hold_band` | v3 `above_hold_band` | 합계 |
|---|---:|---:|---:|---:|
| `no_view_support` | 34 | 14 | 0 | 48 |
| `held` | 3 | 3 | 0 | 6 |
| 합계 | 37 | 17 | 0 | 54 |

영상 미지지에서 `held`로 바뀐 34건의 `q_s` 최솟값, p25, 중앙값, p75, 최댓값은 각각 3.389, 3.594, 3.667, 4.081, 4.224 rad입니다. v2에서 승인된 `q_s` 0.019, 0.169, 1.245 rad는 v3에서 모두 범위 아래입니다. v2 실기 로그에서 앞의 두 손 패드는 각각 164.6, 232.7 mm 상승한 뒤 정책 개방으로 갔으며, 1.245 rad 건은 190.4 mm 상승하고 1.40 s 뒤 `drop`으로 전환했습니다. 팔 패드 상승은 물체 동행이나 박스 안 도달 여부를 증명하지 않습니다.

[54건 점도표](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/v3/latest_run_hold_q.png) · [54건 CSV](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/v3/latest_run_54.csv)

## 기존 v2 재생 83건 요약

| 기존 v2 판정 | v3 `held` | v3 `below_hold_band` | 정착 q 없음 | 합계 |
|---|---:|---:|---:|---:|
| `held` | 14 | 4 | 0 | 18 |
| `no_view_support` | 2 | 11 | 0 | 13 |
| `no_grip_support` | 0 | 1 | 0 | 1 |
| CLOSE 중 기록 종료 | 1 | 0 | 31 | 32 |
| 닫힘 무응답 STOP | 0 | 0 | 19 | 19 |
| 합계 | 17 | 16 | 50 | 83 |

기존 `events.json`에서 관측된 정착 q가 있는 33건에만 새 기준을 적용했습니다. CLOSE 중 기록 종료 32건 중 1건은 v2 최종 판정 없이 정착 q가 남아 있었습니다. 기존 재생 자체는 다시 실행하지 않았습니다. [83건 비교 CSV](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/v3/v2_replay_83_reclassified.csv)

## 데모 보유 행

보유 6,268행 중 `q_lo`보다 낮은 행은 **252개(4.02%), 11개 trial**이며, 상한보다 높은 행은 0개입니다. trial별 저범위 행 수와 해당 trial 보유 q 중앙값은 하단 표에 기록했습니다. [보유 q 히스토그램](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/v3/demo_hold_q_histogram.png) · [11개 trial CSV](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/v3/demo_trials_below_band.csv)

## 검증

| 검사 | 결과 |
|---|---|
| §0 브랜치 및 필수 조상 | `gray-abs-v1`에서 원격과 동기화 후 `35c3e371`, `a15d935`, `bee9cd5` 조상 확인 |
| §0 지지 팩 manifest | `rows_grip.npz`, `config.json` SHA256 일치 |
| §3-1 파지 가드·raw 정책 테스트 | 32개 통과 |
| §3-3 `--check-artifacts --empty-grasp-recovery` | p5 검증 및 콘솔 범위 출력, features `(192,)`, 정책 출력 `(5, 10)` 유한 |
| §3-3 `--readout-selftest --empty-grasp-recovery` | 4개 기준 행 통과, readout p50 37.23 ms / p90 53.89 ms |
| CLI `--grasp-hold-q-pct 10` 아티팩트 검사 | 하한 3.283536 rad로 변경, 정책 출력 `(5, 10)` 유한 |

[기본 아티팩트 검사](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/v3/check_artifacts.log) · [readout 셀프테스트](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/v3/readout_selftest.log) · [p10 아티팩트 검사](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/v3/check_artifacts_p10.log) · [분석 요약과 입력 해시](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/v3/summary.json)

## 부록 · 시작 상태와 구현 보정

```text
 m boost/control/hand_mppi/upstream
 M docs/reports/boost_gray_empty_grasp_recovery_v2.md
?? MUJOCO_LOG.TXT
```

기존 v2 보고서 수정은 `7691c91`에 보존했습니다. 서브모듈은 gitlink 변경 없이 내부 작업 트리만 수정된 상태였습니다. `MUJOCO_LOG.TXT`와 함께 기존 상태로 두었습니다. v3 구현은 `26ee82d`, 지연된 판정 영상 수집 보정은 `097bcdb`입니다.

- 정착한 tick에 복구 명령이 새 정책 chunk 계산을 기다리지 않도록 가드의 OPEN·BACK 명령을 먼저 발행합니다.
- 기존 v2 재생 도구는 영상 기반 판정 규칙을 내부에 유지했습니다. v3 재분류에서는 저장된 83건의 q만 사용했습니다.
- 진단 영상에 적용했던 0.4 s 수집 제한을 제거했습니다. 합성 카메라 쌍으로 0.55 s 뒤 들어온 첫 영상의 지지 채움, 1초에 가장 가까운 프레임 선택, 저장 해상도를 확인했습니다.
- 학습과 실기 정책 발행은 실행 범위에서 제외했습니다.

## 사건별 표 읽는 법

최신 실기 표의 경과는 세션의 첫 닫힘 명령 이후 시간입니다. 패드 상승은 정착 판정 시점부터 v2의 실제 닫힘 관측이 이어진 구간에서 pelvis 기준 실측 관절 FK로 계산했습니다. 개방 또는 `drop` 시간은 정착 판정이 기준입니다. v2가 판정 즉시 `OPEN` 또는 `STOP`한 건은 이후 닫힌 상태의 비교 구간이 없어 상승량과 정책 개방 시간을 비웠습니다.

## 최신 실기 54건

| 세션 | 경과 (s) | q_s (rad) | v2 | d_min | v3 | 닫힘 중 패드 상승 (mm) | v2 후속 | 개방 / drop까지 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 03a97095 | 0.68 | 3.523 | no_view_support | 0.5302 | held | — | guard_open | — |
| 03a97095 | 10.48 | 0.017 | no_view_support | 0.9468 | below_hold_band | — | guard_open | — |
| 03a97095 | 15.16 | 1.245 | held | 0.3040 | below_hold_band | 190.4 | drop | 1.40 |
| 03a97095 | 23.32 | 3.610 | no_view_support | 0.5542 | held | — | guard_open | — |
| 03a97095 | 25.72 | 3.641 | no_view_support | 0.8280 | held | — | guard_open | — |
| 03a97095 | 27.88 | 3.607 | no_view_support | 0.4270 | held | — | guard_open | — |
| 03a97095 | 28.96 | 3.599 | no_view_support | 0.4729 | held | — | guard_open | — |
| 03a97095 | 30.04 | 3.572 | held | 0.3332 | held | 154.8 | policy_open | 1.76 |
| 03a97095 | 42.88 | 0.436 | no_view_support | 0.9634 | below_hold_band | — | guard_open | — |
| 03a97095 | 50.28 | 0.010 | no_view_support | 0.7205 | below_hold_band | — | guard_open | — |
| 03a97095 | 53.52 | 3.575 | no_view_support | 0.9311 | held | — | guard_open | — |
| 03a97095 | 54.72 | 3.543 | no_view_support | 0.8150 | held | — | guard_open | — |
| 03a97095 | 55.80 | 3.577 | no_view_support | 0.9070 | held | — | guard_open | — |
| 03a97095 | 57.12 | 4.129 | no_view_support | 1.0659 | held | — | guard_open | — |
| 03a97095 | 59.12 | 0.015 | no_view_support | 0.7558 | below_hold_band | — | guard_open | — |
| 03a97095 | 64.04 | 0.348 | no_view_support | 0.9816 | below_hold_band | — | guard_open | — |
| 03a97095 | 67.28 | 3.668 | no_view_support | 0.7614 | held | — | guard_open | — |
| 03a97095 | 71.36 | 3.415 | no_view_support | 0.6936 | held | — | guard_open | — |
| 03a97095 | 73.04 | 3.389 | no_view_support | 1.1286 | held | — | guard_open | — |
| 03a97095 | 75.88 | 0.019 | held | 0.3211 | below_hold_band | 164.6 | policy_open | 15.48 |
| 16324fbc | 0.68 | 3.597 | no_view_support | 0.7391 | held | — | guard_open | — |
| 16324fbc | 3.88 | 3.671 | no_view_support | 0.6452 | held | — | guard_open | — |
| 16324fbc | 6.84 | 3.606 | no_view_support | 0.4575 | held | — | guard_open | — |
| 16324fbc | 8.52 | 3.607 | held | 0.3563 | held | 183.7 | policy_open | 2.08 |
| 16324fbc | 17.72 | 3.911 | no_view_support | 0.8235 | held | — | guard_open | — |
| 16324fbc | 22.36 | 3.666 | no_view_support | 0.8326 | held | — | guard_open | — |
| 16324fbc | 26.04 | 0.019 | no_view_support | 0.7095 | below_hold_band | — | guard_open | — |
| 16324fbc | 27.96 | 3.998 | no_view_support | 0.6807 | held | — | guard_open | — |
| 16324fbc | 37.56 | 0.015 | no_view_support | 0.7188 | below_hold_band | — | guard_open | — |
| 16324fbc | 48.28 | 3.669 | no_view_support | 0.5592 | held | — | guard_open | — |
| 16324fbc | 52.56 | 0.158 | no_view_support | 0.4797 | below_hold_band | — | guard_open | — |
| 16324fbc | 55.60 | 4.114 | no_view_support | 0.9711 | held | — | guard_open | — |
| 16324fbc | 58.92 | 4.133 | no_view_support | 0.8956 | held | — | guard_open | — |
| 16324fbc | 62.20 | 4.011 | no_view_support | 1.0457 | held | — | guard_open | — |
| 16324fbc | 63.92 | 3.585 | no_view_support | 1.0027 | held | — | guard_open | — |
| 16324fbc | 66.00 | 3.914 | no_view_support | 1.0665 | held | — | guard_open | — |
| 16324fbc | 68.52 | 4.092 | no_view_support | 1.0713 | held | — | guard_open | — |
| 16324fbc | 71.28 | 0.169 | held | 0.3540 | below_hold_band | 232.7 | policy_open | 7.12 |
| 16324fbc | 105.32 | 3.593 | no_view_support | 0.6997 | held | — | guard_open | — |
| 16324fbc | 109.52 | 0.011 | no_view_support | 0.7098 | below_hold_band | — | guard_open | — |
| 16324fbc | 112.00 | 1.957 | no_view_support | 1.0369 | below_hold_band | — | guard_open | — |
| 16324fbc | 115.80 | 3.606 | held | 0.2749 | held | 198.6 | policy_open | 1.48 |
| 16324fbc | 143.56 | 1.198 | no_view_support | 0.6482 | below_hold_band | — | guard_open | — |
| 16324fbc | 146.84 | 0.104 | no_view_support | 0.4179 | below_hold_band | — | guard_open | — |
| 16324fbc | 149.72 | 4.094 | no_view_support | 1.1512 | held | — | guard_open | — |
| 16324fbc | 151.96 | 3.605 | no_view_support | 0.4468 | held | — | guard_open | — |
| 16324fbc | 153.08 | 3.475 | no_view_support | 0.5723 | held | — | guard_open | — |
| 16324fbc | 156.16 | 4.224 | no_view_support | 0.7289 | held | — | guard_open | — |
| 16324fbc | 157.00 | 4.180 | no_view_support | 0.8376 | held | — | guard_open | — |
| 16324fbc | 158.48 | 4.163 | no_view_support | 1.0342 | held | — | guard_open | — |
| 16324fbc | 159.84 | 4.152 | no_view_support | 0.9483 | held | — | guard_open | — |
| 16324fbc | 162.80 | 1.245 | no_view_support | 0.5262 | below_hold_band | — | guard_open | — |
| 16324fbc | 165.56 | 4.049 | no_view_support | 0.8196 | held | — | guard_open | — |
| 16324fbc | 168.44 | 0.083 | no_view_support | 0.6943 | below_hold_band | — | guard_stop | — |

## 기존 v2 재생 83건

| run | 세션 | 결정 | q_s (rad) | v2 재생 | v3 |
| --- | --- | --- | --- | --- | --- |
| 20261214_155658_824993 | 597daeba | 267 | 3.612 | held | held |
| 20261214_155658_824993 | 597daeba | 368 | 3.567 | held | held |
| 20261214_155658_824993 | 597daeba | 414 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 597daeba | 416 | 0.016 | no_view_support | below_hold_band |
| 20261214_155658_824993 | 597daeba | 525 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 597daeba | 579 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 597daeba | 586 | 0.015 | no_view_support | below_hold_band |
| 20261214_155658_824993 | 597daeba | 612 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 597daeba | 634 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 597daeba | 636 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 597daeba | 643 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 597daeba | 648 | 0.015 | no_view_support | below_hold_band |
| 20261214_155658_824993 | 5a5f1f62 | 766 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 803 | 4.154 | held | held |
| 20261214_155658_824993 | 5a5f1f62 | 829 | 4.054 | held | held |
| 20261214_155658_824993 | 5a5f1f62 | 904 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 906 | 0.015 | no_view_support | below_hold_band |
| 20261214_155658_824993 | 5a5f1f62 | 952 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 954 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 957 | 0.394 | no_view_support | below_hold_band |
| 20261214_155658_824993 | 5a5f1f62 | 992 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 1011 | 0.166 | held | below_hold_band |
| 20261214_155658_824993 | 5a5f1f62 | 1063 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 1066 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_155658_824993 | 5a5f1f62 | 1072 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 1075 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 1077 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 1080 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_155658_824993 | 5a5f1f62 | 1087 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_155658_824993 | 5a5f1f62 | 1095 | 1.134 | no_view_support | below_hold_band |
| 20261214_155658_824993 | 5a5f1f62 | 1145 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 1148 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_155658_824993 | 5a5f1f62 | 1156 | 0.016 | no_view_support | below_hold_band |
| 20261214_155658_824993 | 5a5f1f62 | 1178 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 1181 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 1185 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_155658_824993 | 5a5f1f62 | 1232 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 1234 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_155658_824993 | 5a5f1f62 | 1240 | — | censored · CLOSE | — |
| 20261214_155658_824993 | 5a5f1f62 | 1243 | 0.202 | held | below_hold_band |
| 20261214_160146_489549 | 3ab0971c | 89 | 0.291 | no_view_support | below_hold_band |
| 20261214_160146_489549 | 3ab0971c | 192 | — | censored · CLOSE | — |
| 20261214_160146_489549 | 3ab0971c | 201 | — | censored · CLOSE | — |
| 20261214_160146_489549 | 3ab0971c | 207 | — | censored · CLOSE | — |
| 20261214_160146_489549 | 3ab0971c | 211 | — | censored · CLOSE | — |
| 20261214_160146_489549 | 3ab0971c | 213 | — | censored · CLOSE | — |
| 20261214_160146_489549 | 3ab0971c | 216 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 233 | — | censored · CLOSE | — |
| 20261214_160146_489549 | 3ab0971c | 236 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 257 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 265 | 3.510 | held | held |
| 20261214_160146_489549 | 3ab0971c | 334 | 0.820 | no_grip_support | below_hold_band |
| 20261214_160146_489549 | 3ab0971c | 407 | 4.051 | no_view_support | held |
| 20261214_160146_489549 | 3ab0971c | 450 | 0.194 | no_view_support | below_hold_band |
| 20261214_160146_489549 | 3ab0971c | 560 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 572 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 577 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 585 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 592 | — | censored · CLOSE | — |
| 20261214_160146_489549 | 3ab0971c | 594 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 604 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 611 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 618 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 627 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_160146_489549 | 3ab0971c | 666 | 3.652 | held | held |
| 20261214_160146_489549 | 3ab0971c | 709 | 4.068 | no_view_support | held |
| 20261214_160146_489549 | 3ab0971c | 743 | 3.661 | held | held |
| 20261214_160146_489549 | 3ab0971c | 950 | 3.661 | held | held |
| 20261214_160146_489549 | 3ab0971c | 1020 | 4.045 | held | held |
| 20261214_160146_489549 | 3ab0971c | 1047 | 0.014 | no_view_support | below_hold_band |
| 20261214_160146_489549 | 3ab0971c | 1083 | 3.610 | held | held |
| 20261214_160146_489549 | 3ab0971c | 1116 | 3.596 | held | held |
| 20261214_160146_489549 | 3ab0971c | 1155 | 0.014 | held | below_hold_band |
| 20261214_160146_489549 | 3ab0971c | 1212 | 0.221 | held | below_hold_band |
| 20261214_160146_489549 | 3ab0971c | 1267 | 3.593 | held | held |
| 20261214_160146_489549 | 3ab0971c | 1310 | 4.200 | held | held |
| 20261214_160146_489549 | 3ab0971c | 1343 | 0.015 | no_view_support | below_hold_band |
| 20261214_160146_489549 | 3ab0971c | 1427 | — | censored · CLOSE | — |
| 20261214_160146_489549 | 3ab0971c | 1432 | — | censored · CLOSE | — |
| 20261214_160146_489549 | 3ab0971c | 1470 | — | STOP ·  grasp_guard: close not delivered | — |
| 20261214_162206_409934 | 40ee1a1a | 397 | — | censored · CLOSE | — |
| 20261214_162206_409934 | c4d403a5 | 402 | 3.911 | held | held |
| 20261214_162206_409934 | c4d403a5 | 438 | 3.615 | censored · CLOSE | held |

## q_lo 아래 데모 보유 행

| trial | q_lo 미만 행 | 전체 보유 행 | trial 보유 q 중앙값 (rad) |
| --- | --- | --- | --- |
| path_wrist_experiment_005 | 33 | 33 | 0.186 |
| path_wrist_experiment_039 | 4 | 15 | 3.317 |
| path_wrist_experiment_059 | 10 | 10 | 1.999 |
| path_wrist_experiment_066 | 45 | 45 | 1.343 |
| path_wrist_experiment_077 | 37 | 37 | 0.171 |
| path_wrist_experiment_082 | 23 | 23 | 0.120 |
| path_wrist_experiment_091 | 29 | 29 | 0.223 |
| path_wrist_experiment_092 | 17 | 17 | 2.133 |
| path_wrist_experiment_097 | 18 | 18 | 1.343 |
| path_wrist_experiment_100 | 20 | 20 | 1.306 |
| path_wrist_experiment_106 | 16 | 16 | 0.016 |
