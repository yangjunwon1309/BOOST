# Gray parcel 그래프 지지 복구 v2

Thor에서 학습 없이 지지 팩, 상태 머신, 로그 재생을 만들고 검증했다. 실기 정책 발행은 실행하지 않았다. v1에서 막힌 두 실기 사건은 모두 닫힘 응답을 확인하고 CLOSE에 남았다. 두 기록이 v1 차단으로 끝나 v2의 최종 파지·복구 결과는 확인할 수 없었다.

**q만으로는 빈손을 가르기 어렵다.** 보유 행의 2.20%가 0.24 rad 미만이고, 합성 빈손 q=0을 쓴 질의 100%에서 다른 시연의 q 범위 후보가 있었다. 영상이 없을 때 명세의 q-only HELD는 빈손도 보유로 분류할 수 있다. 영상 지지를 포함한 실기 파지 성공률은 이번 검증 범위 밖이다.

## 시작 상태와 입력

Thor `gray-abs-v1`을 원격과 동기화했고 `35c3e371`이 HEAD의 조상임을 확인했다. 명세의 경로 범위에 포함된 기존 변경은 `3238c2a`에 WIP로 보존했다. v2 구현은 `a15d935`, 후속 보정은 `bee9cd5`다. 노트북에서는 지정된 rsync 원본과 SHA256만 읽었다.

```text
 M boost/control/hand_mppi/upstream
 M boost/teleop/path_streaming/gc_v2_policy_source.py
?? MUJOCO_LOG.TXT
?? boost/teleop/path_streaming/empty_grasp_recovery.py
?? configs/perception/apriltag.yaml.20261204-173056-999372.bak
?? configs/perception/apriltag.yaml.20261204-173224-597951.bak
?? configs/perception/apriltag.yaml.20261207-164959-753530.bak
?? docs/g1_gray_empty_grasp_recovery.md
?? docs/reports/boost_gray_gc_empty_grasp_run.md
?? docs/reports/boost_gray_gc_empty_grasp_run.svg
?? docs/reports/boost_gray_v3_real_progress.md
?? docs/reports/boost_gray_v3_real_progress.svg
?? tests/test_empty_grasp_recovery.py
```

노트북과 Thor의 세 파일 SHA256이 일치했다. 판독 팩과 policy_v2의 22,435행에서 trial 이름, row ID, phase, 행 순서가 모두 맞았다. `state_raw[145:147]`의 열은 `dex1_right_q`, `dex1_right_dq`이며 q 범위는 −0.06525–5.37370 rad였다. 명세의 H/A 정의를 적용했고 train split으로 추가 필터링하지 않았다.

## 지지 팩과 오프라인 검증

지지 팩은 `/home/url/data/boost/boost_gray_v3_extra/grasp_support`에 저장했다. 질의 배치는 256행, BLAS/OMP/MKL은 스레드 1개다. 주소 공간을 2 GiB로 제한한 재생성에서도 구성 파일과 manifest가 바이트 단위로 같았다.

| 항목 | 결과 |
|---|---:|
| H / A | 6,268 / 8,318행 |
| τ / τ_hold | 0.214812 / 0.364245 |
| θ / 열린 q p50 / q_open_ok | 4.602489 / 5.347035 / 4.974762 rad |
| 다른 시연 H까지 d_min p50 / p90 / p99 | 0.096450 / 0.165907 / 0.364245 |
| d_min 유한 표본 / 전체 | 6,268 / 6,268 |
| τ / τ_hold 통과율 | 95.61% / 98.99% |
| 접근 마지막 1 s의 A 지지 | 99.40%, 2,682행 |
| 합성 빈손 q=0의 다른 시연 q 지지 | 100.00% |
| 데모 phase-1 시작 패드 오차 중앙값 | 63.92 mm, 103 trial |
| 데모 q < 보유 p50+0.24 도달 시각 − t_close | −0.0402 s, 103 trial |

| 보유 q · rad | min | p0.5 | p1 | p5 | p50 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 행 | 0.016 | 0.120 | 0.171 | 3.370 | 4.053 | 4.188 | 4.209 | 4.232 |
| trial별 중앙값 | 0.016 | 0.066 | 0.117 | 1.144 | 4.015 | 4.176 | 4.198 | 4.209 |

[보유 q 히스토그램](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/hold_q.png) · [d_min 히스토그램](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/hold_d_min.png) · [trial별 중앙값 및 입력 해시](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/summary.json)

**테스트 26개 통과.** 명세의 a–i, 오래된 손 상태와 영상 대기, 기존 chunk/raw 동작과 STOP 이유 래치를 검사했다. BACK 후보가 없을 때도 OPEN 이후 새 시도를 하므로 재시도 예산을 1회 사용한다. 세션당 추가 집기 시도는 최대 2회다.

| 번들 기록 행 | phase | Dex1 q | hold rows / trials | approach rows / trials |
|---|---:|---:|---:|---:|
| 024 / 93 | 0 | 5.308 | 0 / 0 | 26 / 9 |
| 039 / 132 | 1 | 2.106 | 9 / 2 | 0 / 0 |
| 076 / 14 | 0 | 5.347 | 0 / 0 | 193 / 63 |
| 106 / 203 | 2 | 5.347 | 0 / 0 | 0 / 0 |

셀프테스트의 네 행은 자기 trial을 제외하고 지지를 계산했다. 아티팩트 검사는 팩 SHA256, 행 순서, 유한한 `(5, 10)` 출력을 확인했다. [셀프테스트 로그](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/readout_selftest.log) · [아티팩트 검사](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/check_artifacts.log)

## 실기 기록 재생

성긴 로그는 연속 표본의 간격 합과 모든 표본의 `|dq| ≤ 0.12`로 정착을 근사했다. 정착 뒤 0.4 s 이내 판독에서 기록된 top-20 이웃을 사용했다. 이웃 목록에 없는 지지는 전체 그래프에 없다고 볼 수 없다. q 지지는 전체 H에서 정확히 계산했다. `미확정`은 원래 기록의 차단·열림·종료 때문에 v2 최종 판정에 필요한 관측이 더 없었다는 뜻이다. 재생은 새 복구 동작이 실제로 만들 미래를 생성하지 않는다. 표의 상승 여부도 실측 패드 움직임이다.

| run | 사건 | HELD | 그래프 미지지 | 응답 STOP | 미확정 | 관측된 50 mm 초과 상승 |
|---|---:|---:|---:|---:|---:|---:|
| 155658_824993 | 40 | 6 | 7 | 6 | 21 | 15 |
| 160146_489549 | 40 | 11 | 7 | 13 | 9 | 21 |
| 161245_118256 | 0 | 0 | 0 | 0 | 0 | 0 |
| 162206_409934 | 3 | 1 | 0 | 0 | 2 | 1 |

- **결정 397.** v1은 0.800 s에 차단했다. v2는 0.080 s에 응답을 확인했고 마지막 표본 0.760 s에도 닫히는 중이라 CLOSE였다. 닫힘 시 패드 오차 26.60 mm는 데모 중앙값 63.92 mm보다 작았다.
- **결정 438.** v1은 0.840 s에 차단했다. v2는 0.080 s에 응답, 0.600 s에 q=3.615 rad 정착을 확인했다. q로 지지되는 행은 1,005개/20시연이다. 0.800 s에 관측이 끝나 영상 대기 종료를 확인하지 못했다. 닫힘 시 패드 오차는 40.02 mm, 정착 시는 28.20 mm였다.
- **결정 402.** v1 검증에는 진입하지 않았다. v2 재생은 q=3.911 rad, top-20 지지로 HELD를 기록했다. 손 패드는 닫힌 상태에서 50 mm 이상 상승했다. 닫힘 시 패드 오차 81.25 mm는 데모 중앙값보다 컸다.

[83건 전체 CSV](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/events.csv) · [전체 JSON](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/events.json). CSV에는 chunk grip 5개, 응답·정착 시간, q/영상 지지, 패드 오차, 이후 상승·첫 개방 위치, 사건별 그림 경로가 들어 있다.

## 부록 · 검증 중 보정

- 재생에서 v1 차단 이벤트는 마지막 관절·손 표본 뒤에 올 수 있다. 해당 이벤트를 같은 닫힘 구간에 연결했고, 활성 세션의 후속 닫힘을 첫 plan 특례와 분리했다.
- 비전이 일시적으로 없을 때도 신선한 로봇·손 상태로 이미 시작된 guard를 이어가고, 새 정책 추론은 카메라 쌍이 있을 때 실행한다. STOP의 기존 이유는 freshness watchdog가 대신 기록하지 않고, 새 plan으로 해제되는 동작은 유지했다.
- 이 호스트에 `/usr/bin/time`이 없어 셸의 내장 `time`으로 재생 시간을 확인했다. 제한을 둔 팩 재생성은 기존 팩 경로와 다른 임시 경로에서 수행했다.

## 사건별 대조

| run 시각 / 결정 | v1 차단 / v2 기록 | 닫힘 시 패드 오차 및 데모 중앙값과의 차이 | 그림 |
|---|---|---:|---|
| 155658 / 267 | 미기록 / HELD | 18.9 mm (-45.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_267.png) |
| 155658 / 368 | 미기록 / HELD | 60.2 mm (-3.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_368.png) |
| 155658 / 414 | 미기록 / CLOSE 관측 종료 | 80.2 mm (+16.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_414.png) |
| 155658 / 416 | 미기록 / top-20 영상 지지 없음 | 125.8 mm (+61.9) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_416.png) |
| 155658 / 525 | 미기록 / CLOSE 관측 종료 | 87.4 mm (+23.5) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_525.png) |
| 155658 / 579 | 미기록 / CLOSE 관측 종료 | 85.4 mm (+21.5) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_579.png) |
| 155658 / 586 | 미기록 / top-20 영상 지지 없음 | 60.5 mm (-3.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_586.png) |
| 155658 / 612 | 미기록 / CLOSE 관측 종료 | 45.7 mm (-18.2) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_612.png) |
| 155658 / 634 | 미기록 / CLOSE 관측 종료 | 31.6 mm (-32.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_634.png) |
| 155658 / 636 | 미기록 / CLOSE 관측 종료 | 60.2 mm (-3.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_636.png) |
| 155658 / 643 | 미기록 / CLOSE 관측 종료 | 50.6 mm (-13.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_643.png) |
| 155658 / 648 | 미기록 / top-20 영상 지지 없음 | 63.2 mm (-0.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_597daeb_648.png) |
| 155658 / 766 | 미기록 / CLOSE 관측 종료 | 55.9 mm (-8.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_766.png) |
| 155658 / 803 | 미기록 / HELD | 43.5 mm (-20.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_803.png) |
| 155658 / 829 | 미기록 / HELD | 78.2 mm (+14.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_829.png) |
| 155658 / 904 | 미기록 / CLOSE 관측 종료 | 100.3 mm (+36.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_904.png) |
| 155658 / 906 | 미기록 / top-20 영상 지지 없음 | 55.5 mm (-8.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_906.png) |
| 155658 / 952 | 미기록 / CLOSE 관측 종료 | 65.4 mm (+1.5) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_952.png) |
| 155658 / 954 | 미기록 / CLOSE 관측 종료 | 100.9 mm (+37.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_954.png) |
| 155658 / 957 | 미기록 / top-20 영상 지지 없음 | 38.6 mm (-25.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_957.png) |
| 155658 / 992 | 미기록 / CLOSE 관측 종료 | 59.2 mm (-4.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_992.png) |
| 155658 / 1011 | 미기록 / HELD | 93.1 mm (+29.2) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1011.png) |
| 155658 / 1063 | 미기록 / CLOSE 관측 종료 | 54.0 mm (-9.9) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1063.png) |
| 155658 / 1066 | 미기록 / 닫힘 응답 시간 제한 | 55.9 mm (-8.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1066.png) |
| 155658 / 1072 | 미기록 / CLOSE 관측 종료 | 98.6 mm (+34.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1072.png) |
| 155658 / 1075 | 미기록 / CLOSE 관측 종료 | 44.1 mm (-19.8) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1075.png) |
| 155658 / 1077 | 미기록 / CLOSE 관측 종료 | 93.9 mm (+30.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1077.png) |
| 155658 / 1080 | 미기록 / 닫힘 응답 시간 제한 | 41.3 mm (-22.6) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1080.png) |
| 155658 / 1087 | 미기록 / 닫힘 응답 시간 제한 | 70.9 mm (+7.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1087.png) |
| 155658 / 1095 | 미기록 / top-20 영상 지지 없음 | 75.3 mm (+11.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1095.png) |
| 155658 / 1145 | 미기록 / CLOSE 관측 종료 | 55.7 mm (-8.2) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1145.png) |
| 155658 / 1148 | 미기록 / 닫힘 응답 시간 제한 | 10.2 mm (-53.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1148.png) |
| 155658 / 1156 | 미기록 / top-20 영상 지지 없음 | 64.4 mm (+0.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1156.png) |
| 155658 / 1178 | 미기록 / CLOSE 관측 종료 | 85.7 mm (+21.8) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1178.png) |
| 155658 / 1181 | 미기록 / CLOSE 관측 종료 | 35.3 mm (-28.6) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1181.png) |
| 155658 / 1185 | 미기록 / 닫힘 응답 시간 제한 | 75.9 mm (+12.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1185.png) |
| 155658 / 1232 | 미기록 / CLOSE 관측 종료 | 24.9 mm (-39.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1232.png) |
| 155658 / 1234 | 미기록 / 닫힘 응답 시간 제한 | 71.1 mm (+7.2) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1234.png) |
| 155658 / 1240 | 미기록 / CLOSE 관측 종료 | 53.7 mm (-10.2) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1240.png) |
| 155658 / 1243 | 미기록 / HELD | 106.3 mm (+42.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_155658_824993_5a5f1f6_1243.png) |
| 160146 / 89 | 미기록 / top-20 영상 지지 없음 | 71.2 mm (+7.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_89.png) |
| 160146 / 192 | 미기록 / CLOSE 관측 종료 | 64.3 mm (+0.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_192.png) |
| 160146 / 201 | 미기록 / CLOSE 관측 종료 | 28.6 mm (-35.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_201.png) |
| 160146 / 207 | 미기록 / CLOSE 관측 종료 | 46.4 mm (-17.5) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_207.png) |
| 160146 / 211 | 미기록 / CLOSE 관측 종료 | 51.7 mm (-12.2) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_211.png) |
| 160146 / 213 | 미기록 / CLOSE 관측 종료 | 96.6 mm (+32.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_213.png) |
| 160146 / 216 | 미기록 / 닫힘 응답 시간 제한 | 68.4 mm (+4.5) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_216.png) |
| 160146 / 233 | 미기록 / CLOSE 관측 종료 | 116.7 mm (+52.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_233.png) |
| 160146 / 236 | 미기록 / 닫힘 응답 시간 제한 | 10.6 mm (-53.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_236.png) |
| 160146 / 257 | 미기록 / 닫힘 응답 시간 제한 | 31.6 mm (-32.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_257.png) |
| 160146 / 265 | 미기록 / HELD | 36.4 mm (-27.5) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_265.png) |
| 160146 / 334 | 미기록 / q 지지 없음 | 60.5 mm (-3.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_334.png) |
| 160146 / 407 | 미기록 / top-20 영상 지지 없음 | 76.5 mm (+12.6) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_407.png) |
| 160146 / 450 | 미기록 / top-20 영상 지지 없음 | 86.3 mm (+22.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_450.png) |
| 160146 / 560 | 미기록 / 닫힘 응답 시간 제한 | 68.9 mm (+4.9) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_560.png) |
| 160146 / 572 | 미기록 / 닫힘 응답 시간 제한 | 16.2 mm (-47.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_572.png) |
| 160146 / 577 | 미기록 / 닫힘 응답 시간 제한 | 35.1 mm (-28.8) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_577.png) |
| 160146 / 585 | 미기록 / 닫힘 응답 시간 제한 | 19.2 mm (-44.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_585.png) |
| 160146 / 592 | 미기록 / CLOSE 관측 종료 | 111.5 mm (+47.5) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_592.png) |
| 160146 / 594 | 미기록 / 닫힘 응답 시간 제한 | 72.4 mm (+8.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_594.png) |
| 160146 / 604 | 미기록 / 닫힘 응답 시간 제한 | 66.3 mm (+2.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_604.png) |
| 160146 / 611 | 미기록 / 닫힘 응답 시간 제한 | 71.9 mm (+8.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_611.png) |
| 160146 / 618 | 미기록 / 닫힘 응답 시간 제한 | 55.0 mm (-9.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_618.png) |
| 160146 / 627 | 미기록 / 닫힘 응답 시간 제한 | 107.2 mm (+43.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_627.png) |
| 160146 / 666 | 미기록 / HELD | 66.2 mm (+2.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_666.png) |
| 160146 / 709 | 미기록 / top-20 영상 지지 없음 | 52.7 mm (-11.2) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_709.png) |
| 160146 / 743 | 미기록 / HELD | 41.1 mm (-22.8) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_743.png) |
| 160146 / 950 | 미기록 / HELD | 53.4 mm (-10.5) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_950.png) |
| 160146 / 1020 | 미기록 / HELD | 48.5 mm (-15.4) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1020.png) |
| 160146 / 1047 | 미기록 / top-20 영상 지지 없음 | 41.6 mm (-22.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1047.png) |
| 160146 / 1083 | 미기록 / HELD | 35.3 mm (-28.6) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1083.png) |
| 160146 / 1116 | 미기록 / HELD | 40.9 mm (-23.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1116.png) |
| 160146 / 1155 | 미기록 / HELD | 56.5 mm (-7.5) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1155.png) |
| 160146 / 1212 | 미기록 / HELD | 67.4 mm (+3.5) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1212.png) |
| 160146 / 1267 | 미기록 / HELD | 71.7 mm (+7.7) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1267.png) |
| 160146 / 1310 | 미기록 / HELD | 66.7 mm (+2.8) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1310.png) |
| 160146 / 1343 | 미기록 / top-20 영상 지지 없음 | 16.1 mm (-47.8) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1343.png) |
| 160146 / 1427 | 미기록 / CLOSE 관측 종료 | 38.9 mm (-25.0) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1427.png) |
| 160146 / 1432 | 미기록 / CLOSE 관측 종료 | 27.1 mm (-36.8) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1432.png) |
| 160146 / 1470 | 미기록 / 닫힘 응답 시간 제한 | 56.0 mm (-7.9) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_160146_489549_3ab0971_1470.png) |
| 162206 / 397 | 0.800 s / CLOSE 관측 종료 | 26.6 mm (-37.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_162206_409934_40ee1a1_397.png) |
| 162206 / 402 | 미기록 / HELD | 81.3 mm (+17.3) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_162206_409934_c4d403a_402.png) |
| 162206 / 438 | 0.840 s / CLOSE 관측 종료 | 40.0 mm (-23.9) | [PNG](/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_support/replay/20261214_162206_409934_c4d403a_438.png) |
