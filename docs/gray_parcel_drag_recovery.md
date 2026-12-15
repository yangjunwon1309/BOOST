# Gray parcel 끌기와 재파지 복구

## 범위

현재 Gray Combined GC-obj 체크포인트의 실기 복구에 Head 영상 기반 이동 확인을 추가합니다. `--parcel-drag-recovery`로 활성화합니다. 런타임은 `gc_v3`, `track`, `raw`, 50 Hz waypoint 실행기와 `--empty-grasp-recovery`를 사용합니다. 파지 밴드와 일반 복구의 재시도 한도는 기존 설정을 따릅니다.

## 상태 전이

1. 일반 닫힘을 확인합니다. 정상 파지 밴드에 들어오면 정책에 제어권을 돌려줍니다. 밴드보다 높거나 닫힘 응답이 없거나 정착 시간이 초과되면 기존 경로를 따릅니다.
2. 밴드 아래에서 정착한 경우에는 새 Flow chunk 하나를 확인합니다. 손이 닫힌 채로 테이블 높이 부근에서 수평 이동을 계속하라는 waypoint가 있을 때 짧게 확인합니다. 초기 구현의 손끝 목표는 수평 4 cm 이내, 최대 약 6 cm/s이며, 높이와 방향은 정책의 수평 이동 방향과 측정한 시작 자세를 기준으로 제한합니다. 원래 파지 목표에서 멀거나 역기구학과 관절 범위를 통과하지 못하거나 영상 기준을 잡지 못하면 기존 복구에 넘깁니다.
3. 시험 이동 중 Head 영상에서 parcel 후보를 추적합니다. 카메라 배경 움직임을 보정하고, 손끝의 투영 이동과 같은 방향으로 충분히 움직인 후보가 연속된 새 영상에서 확인되어야 합니다. 정지한 물체, 애매한 후보, 오래된 영상이나 시야 상실을 이동 증거로 사용하지 않습니다. 손끝의 실측 이동과 높이 이탈도 별도로 검사합니다.
4. 이동을 확인하면 현재 팔 자세에서 그리퍼를 열고, 새 위치에서 새 chunk로 재파지를 시작합니다. 그전 접근 이력은 폐기합니다. 이 개방은 재시도 횟수를 소모하지 않습니다. 뒤이은 파지에 실패하면 물체를 옮긴 뒤 기록한 위치를 복구 기준으로 사용합니다.
5. 확인에 실패하면 기존 열기·복귀·재시도 경로를 사용합니다. 한 파지 작업에서 시험 이동은 한 번 허용하며, 정상 파지 이후 정책이 열거나 새 PATH 세션을 시작할 때 다시 허용합니다.

## 영상과 로그

Head의 좌안부터 기준 영상을 잡습니다. 좌안에서 parcel을 특정할 수 없으면 우안을 확인하고, 일단 선택한 눈에서 같은 후보를 추적합니다. ChArUco 내부 파라미터, Dex1 FK, torso 기준 카메라 외부 파라미터로 손끝을 투영합니다. Gray parcel 후보의 크기·모양·명도·국소 특징과 그리퍼 몸체 쪽 제외 영역을 사용합니다. 화면 가장자리, 로봇 가림, 물체 색이나 조명이 다른 환경에서는 이동 확인이 제한될 수 있습니다.

영상 판독은 별도 CPU 작업자로 실행합니다. PATH 상태, 정책 시각, 영상 시퀀스, 손끝 이동, parcel 영상 이동 및 판정 사유를 `grasp_guard_drag` 이벤트에 남깁니다. JPEG는 이미 수신하는 TIM2 프레임을 사용합니다. 실기 지표 집계기는 확인 시도, 이동 확인, 재파지 재개를 집계하고, 적재 성공률은 시도별 판독 결과에서 계산합니다.

## 실행

현재 Thor 실기 추론 명령의 `--empty-grasp-recovery`와 함께 다음 옵션을 사용합니다.

```bash
--parcel-drag-recovery
```

실행 예시는 다음과 같습니다.

```bash
cd /home/url/BOOST
data=/home/url/data/boost
bundle="$data/boost_eval_in_gray_combined_v3"
extra="$data/boost_gray_combined_v3_extra"
BOOST_EVAL_INPUT="$bundle" bash scripts/run_gc_v2_real.sh \
  --dataset gray --policy gc_v3 -ckpt "$bundle/policy_v3/gc/ema_100000.pt" \
  --readout-dir "$extra/readout" --grasp-support-dir "$extra/grasp_support" \
  --executor track --flow-hz 6.25 --track-hz 50 --empty-grasp-recovery \
  --parcel-drag-recovery --grasp-retries 30 --grasp-hold-q-pct 10 \
  --arm-smoothing-tau 0.12 --approach-arm-smoothing-tau 0.18 \
  --head-rotation 180 --motion-profile raw --publish
```

위 LPF 설정은 그리퍼가 열린 접근에서 0.18 s, 닫힘 명령부터 운반·놓기와 Guard 복구 동작에서 0.12 s를 사용합니다. 복구가 끝나 열린 손으로 다시 접근하거나 다음 파지가 chunk에 나타나면 0.18 s가 다시 적용됩니다. `--approach-arm-smoothing-tau`를 생략하면 `--arm-smoothing-tau`가 모든 구간에 적용됩니다. 발행 로그의 `arm_lpf_phase`와 `arm_smoothing_tau`에서 선택 결과를 확인할 수 있습니다.

끌기 진입과 재파지 개방은 다음 값으로 따로 조정합니다.

| 옵션 | 기본값 | 적용 |
| --- | ---: | --- |
| `--grasp-hold-q-pct` | 코드 기본 5, 위 Combined CLI는 10 | 파지 시연의 그리퍼 각도 백분위에서 0.24 rad를 빼 하한을 설정합니다. Combined 팩에서 10은 3.195 rad, 9는 3.077 rad입니다. |
| `--parcel-drag-min-planar-mm` | 25 mm | 끌기 진입에 필요한 최소 수평 waypoint 이동입니다. 20 mm로 낮추면 짧은 수평 계획도 검사합니다. |
| `--parcel-drag-release-fraction` | 0 | 개방 전에 필요한 실측 손끝 이동을 `max(18 mm, 계획 거리 × 비율)`로 설정합니다. 0.85를 쓰면 40 mm 계획에서 34 mm를 요구합니다. 이 옵션을 쓰면 같은 방향으로 이어지는 유효한 폐쇄 waypoint 중 더 긴 목표를 우선 검사합니다. |

이동 선별과 개방 모두에 Head 영상 확인 조건을 적용합니다. `grasp_guard_drag`의 `plan_detail`에는 가까운 waypoint의 개방, 수평 거리 부족, 상승 계획, IK·관절 범위 등 계획 거절 이유가 기록됩니다.

PATH 터미널에서 `g`를 누른 뒤 `DRAG_WAIT`, `DRAG_MOVE`, `REGRASP_OPEN` 상태와 `grasp_guard_drag` 이벤트를 확인합니다. 적재 성공 여부는 기존 `g`→`z` 시도 판독에 기록합니다.

## 검증

- 보관 시연 `140`, `142`, `145`, `165`의 끌기 영상에서 실제 parcel 이동을 확인했습니다. 영상 재생에는 시연의 실제 손끝 FK를 사용했습니다. 이 결과는 영상 판정의 구간 재생이며 새 정책의 폐루프 성공률은 아직 측정하지 않았습니다.
- 시연 `106`의 빈손 이동에서 그리퍼의 밝은 스티커가 처음에는 움직이는 후보로 잡혔습니다. 최소 밝은 면적과 폭 조건을 추가한 뒤 해당 구간에서 이동 확인은 0건이었습니다. `140`의 중간 개방 후 재접근 영상에서도 확인은 0건이었습니다.
- `145`와 `165`의 일부 초기 프레임은 parcel이 화면 밖에 가까워 기준 후보를 만들 수 없었습니다. 이런 위치에서 영상이 확보되기 전에는 기존 복구 경로를 사용합니다.
- 합성 카메라 영상, 실제 시연의 영상 재생, 모의 PATH를 통한 닫힘→끌기 확인→재파지 전이, 기존 실행기와 복구 상태의 회귀 테스트를 검증했습니다.
