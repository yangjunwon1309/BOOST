# BOOST gray 실기 로그 지표

2026-12-14의 최신 실기 로그 세 개를 집계했습니다. BC v3 100k와 GC-obj v3 100k의 6.25 Hz·8.33 Hz 실행입니다. 두 GC 실행은 같은 체크포인트, 50 Hz waypoint 설정, 17 mm 도달 허용치, 80 ms LPF 시정수를 사용했습니다. 8.33 Hz 시작부에 남아 있던 이전 PATH 세션은 초기 상태가 `waiting for a fresh policy target`이었고, 새로 활성화된 세션부터 집계했습니다.

## 집계 결과

| 지표 | BC v3 | GC 6.25 Hz 전체 | GC 6.25 Hz 마지막 세션 | GC 8.33 Hz |
| --- | ---: | ---: | ---: | ---: |
| PATH 세션 수 | 10 | 2 | 1 | 1 |
| 관측된 우측 Dex1 닫힘→열림 명령 사이클 | 12 | 62 | 24 | 25 |
| Grip guard의 `held` 판정 / 닫힘 판정 | — | 16/63 (25.4%) | 7/24 (29.2%) | 11/26 (42.3%) |
| `held` → 그리퍼 패드 50 mm 상승 → 정책 개방 및 DDS 개방 | — | 14 | 7 | 9 |
| 위 조건 충족 건의 닫힘→열림 p50 | — | 1.96 s | 1.94 s | 1.80 s |
| 위 구간의 시연 대비 속도비 | — | 1.74× | 1.76× | 1.90× |
| Guard 재접근 시작 / `drop` 경보 / `STOP` | — | 30 / 1 / 1 | 10 / 0 / 0 | 13 / 1 / 0 |
| `held` 판정까지 닫힘 후 시간 p50 | — | 0.57 s | 0.56 s | 0.58 s |
| 관측부터 정책 명령 발행 직전까지 p50 / p95 | 46.9 / 68.1 ms | 79.2 / 79.4 ms | 79.2 / 79.5 ms | 66.5 / 66.7 ms |
| 과도한 반전으로 waypoint 갱신 보류 | — | 3 | 0 | 4 |
| 물체 적재 성공률 / 전체 태스크 정규화 효율 | — / — | — / — | — / — | — / — |

8.33 Hz의 발행 직전 지연은 6.25 Hz 대비 p50에서 12.7 ms 짧았습니다. 8.33 Hz의 적합 판정 비율이 높았고, 6.25 Hz 마지막 세션은 `drop` 경보와 반전 보류가 0회였습니다. 실행마다 시작 조건과 물체 재배치 횟수가 달라 어느 주기가 실기 성공률이나 추종 안정성에서 우세한지는 확인할 수 없습니다.

### 측정 기준과 해석 범위

- `held`는 그리퍼 인코더가 시연의 파지 범위에 들어왔다는 판정입니다. `drop`도 추가 닫힘을 기준으로 한 Guard 경보입니다. 물체 파지·낙하를 영상으로 확정한 결과는 없습니다. BC는 Guard를 사용하지 않았고, 명령 사이클 집계에만 포함했습니다.
- 상승은 실제 우측 팔 관절값을 Pinocchio FK와 그리퍼 패드 오프셋에 넣어 계산한 **pelvis 좌표계의 패드 높이 변화**입니다. `held` 판정 후부터 실제 적용된 DDS 열림 명령 직전까지 50 mm 이상 상승하고, 같은 닫힘 구간에서 정상 정책이 열림을 제안한 경우만 집계했습니다. 재시도·중단에 따른 개방을 제외했습니다. 300 ms를 넘는 명령 표본 공백을 가로질러 사이클을 연결하지 않았습니다. 이 판정에는 물체의 실제 이동 거리와 박스 내부 착지를 확인하는 센서가 포함되지 않습니다.
- 속도비는 `box_parcel_gray_2`의 닫힘 명령이 한 번인 시연 50개에서 오른손 DDS 명령이 4.60249 rad 기준을 지나 닫혔다가 열릴 때까지의 p50 **3.42 s**를 사용했습니다. `3.42 s ÷ 각 실행의 조건 충족 건 p50`입니다. 접근, 이전 재시도, 실제 착지 확인 시간은 이 구간에 포함되지 않습니다. 사례 선택과 명령 판독 주기의 영향이 있으므로 구간 진단에 사용합니다.
- 발행 직전 지연은 `elapsed_ms`입니다. PATH 수신과 G1 명령 적용 시각은 이 값의 범위 밖입니다. BC는 명시적인 `published` 필드가 없는 로그 버전이라 활성 PATH 세션의 `eligible` 명령 기록을 사용했습니다.
- 한 PATH 세션에 닫힘 사이클이 여러 개 들어 있습니다. 물체 재배치, 사람 개입, 실제 적재 완료를 나타내는 시도별 라벨이 없습니다. GC의 보조 이미지는 파지 판정 및 일부 판정 후 약 1초의 프레임이고, BC의 입력 프리뷰는 연속 영상이 아닙니다. 따라서 세 실행 모두 공식 성공률과 태스크 정규화 효율을 `null`로 저장했습니다.

## 재현

```bash
cd /home/url/BOOST
data=/home/url/data/boost
real="$data/gc_v2_real"
BOOST_EVAL_INPUT="$data/boost_eval_in_gray_v3" bash scripts/run_grasp_support.sh metrics \
  --runs "$real/20261214_213001_048878" "$real/20261214_220209_541946" "$real/20261214_221537_935872" \
  --readout-dir "$data/boost_gray_v3_extra/readout" \
  --demo-root "$data/path_wrist_experiments/box_parcel_gray_2" \
  --out "$data/boost_gray_analysis/real_policy_metrics_20261214"
```

출력은 [실행·세션별 summary.json](/home/url/data/boost/boost_gray_analysis/real_policy_metrics_20261214/summary.json)과 [닫힘 판정 89건의 grasp_attempts.csv](/home/url/data/boost/boost_gray_analysis/real_policy_metrics_20261214/grasp_attempts.csv)에 있습니다.

## 공식 태스크 지표를 채우는 입력

### 신규 실기 실행의 기록

Thor의 PATH와 추론 서버를 새 코드로 다시 실행합니다. 기존 추론 명령의 `--publish` 모드에 기록이 포함됩니다. PATH 터미널에서 다음 순서로 여러 시도를 이어갈 수 있습니다.

1. 물체를 시작 위치에 배치하고 `g`를 누릅니다. PATH가 정책 활성화를 수락한 시각이 시작입니다.
2. 성공을 판정할 때는 물체가 박스 안에 1초간 그대로 있는 것을 확인한 뒤 `z`를 누릅니다. 실패나 제한 시간에 도달한 경우에도 `z`로 종료 경계를 남깁니다. 이 시각부터 팔은 기존 Q_READY 복귀 동작을 합니다.
3. 물체를 다시 배치하고 복귀가 완료되면 `g`로 다음 시도를 시작합니다. 한 추론 로그 디렉터리 안에 각 시도가 별도로 저장됩니다.

추론 서버에 출력되는 `[EPISODE] start/end <ID> 2/2 images`로 저장을 확인할 수 있습니다. 각 경계 **직전 250 ms**의 가장 가까운 카메라 이미지를 가져와 `episodes/<session>/`에 Head와 오른손목 JPEG를 저장합니다. Head 전체 스테레오에 실행 시 지정한 `--head-rotation`을 적용합니다. `episodes.jsonl`에는 두 경계 시각, 저장 경로, 프레임 시퀀스, 카메라 시계 보정과 경계로부터의 시간 차이가 들어갑니다. 카메라가 잠깐 끊기면 해당 프레임을 누락으로 기록합니다. 수락되지 않은 `g`나 `z`는 시도를 시작하거나 종료하지 않습니다.

이미지에서 박스 내부와 parcel이 보이면 시작 상태와 종료 상태를 판독할 수 있습니다. 최종 프레임에서 가려지거나 1초 유지 여부가 불명확하면 현장 관찰이나 연속 영상으로 판정합니다. 판정할 근거가 부족하면 `unknown`을 사용합니다. 손으로 물체를 옮기거나 시간 초과한 경우를 실패로 포함할지는 동일한 실험 규칙으로 정합니다. 기록된 성공 시간에는 운전자의 종료 확인·키 입력 시간이 포함되므로 비교 평가와 사람 기준에 같은 종료 규칙을 적용합니다.

### 검토와 집계

```bash
cd /home/url/BOOST
run=/home/url/data/boost/gc_v2_real/실행_디렉터리
out=/home/url/data/boost/boost_gray_analysis/gray_trial_metrics
bash scripts/run_grasp_support.sh metrics --runs "$run" --out "$out"
```

`episode_review.csv`에 시도별 시작·종료 이미지 경로와 경과 시간이 채워집니다. 이미지와 현장 관찰을 대조한 뒤 `outcome` 열만 `success`, `failure`, `unknown` 중 하나로 표시합니다. 같은 CLI를 다시 실행하면 기존 판정을 읽어 `summary.json`을 갱신합니다. 다른 판정 파일은 `--episodes`로 지정할 수 있습니다. 검토하지 않은 행을 분모에서 빼지 않고, 정답 미확인 행이 남으면 단일 성공률 대신 가능한 범위를 출력합니다.

경계 기록 기능이 없던 과거 로그는 `--episodes`에 해당 실험의 전체 시도 CSV를 전달할 수 있습니다. 헤더는 `run,session,episode_id,start_ns,end_ns,outcome`입니다. 시작·종료는 해당 PATH 구간에서 기록한 monotonic ns입니다.

공식 보고에는 성공률(Wilson 95% CI), 성공한 시도의 소요 시간, 재시도 수를 함께 제시합니다. `--human-tts-sec BEST_MEAN WORST_MEAN`에 동일한 태스크에서 얻은 최고·최저 시연자별 평균 성공 시간을 제공하면 GSR의 정규화 방식으로 `(최저 숙련 시연자 평균 시간 − 정책의 성공 평균 시간) ÷ (최저 숙련 시연자 평균 시간 − 최고 숙련 시연자 평균 시간)`도 계산합니다. GSR 논문은 실기 표에는 SR과 평균 TTS를, 시뮬레이션에는 SR과 NP를 제시했습니다. [Yin & Abbeel, RSS 2024, §V-A.3 및 표 II](https://www.roboticsproceedings.org/rss20/p054.pdf)
