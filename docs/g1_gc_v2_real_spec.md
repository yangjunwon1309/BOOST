# G1 실기 Graph Critic Flow v2 개발 명세

기준 브랜치는 `sim-eval-v1`이다. 대상은 수집 때와 같은 G1 29 DoF, 오른손 Dex1-1, Thor의 head stereo 카메라, G1의 오른손목 카메라, box·parcel 배치다. Thumbstick/VR은 초기 위치 이동과 수동 개입에 사용할 수 있다. 정책이 활성화된 동안에는 DreamWaQ standing이 다리와 허리를 맡고 GC v2가 오른팔 7관절과 오른손에만 목표를 제공한다. 왼팔은 인계 시점 자세를 유지하고 왼손은 기존 그립 상태를 유지한다.

## 1. 연동 방식

기존 VR 제어는 `wrist pose → PATH IK → 팔 관절 목표`를 사용한다. GC는 `이미지와 실측 상태 → 손끝 상대 이동 Δ와 그립 g → v2 Pinocchio IK → 오른팔 관절 목표`를 사용한다. **PATH에서 이미 IK를 거친 관절 목표와 그립 상태를 선택하는 지점**에 정책 입력을 추가한다. 정책의 관절 벡터를 VR wrist pose 메시지에 넣으면 PATH가 다시 IK를 수행하며 XR 좌표 변환과 필터가 적용된다. 정책 경로는 이 과정을 거치지 않는다. 손의 `g`는 GC의 별도 출력이며 IK의 결과와 독립적이다.

```text
Head TIM2 + 오른손목 TIM2 ──→ Theia-T → PCA → v2 상태 s(156) ─┐
G1 GST1 + 오른손 Dex1 DDS ──→ 실측 q/dq, FK, 지난 5틱 FK 이력 ─┤
                                                               ↓
                            GC EMA → Δ, g → 오른팔 IK → 5틱 계획
                                                               ↓
수동 VR → 기존 PATH IK ───────────────────────→ PATH 명령 소스 선택
                                                               ↓
                       단일 PDU1 발행 → G1 C++ 브리지 → rt/arm_sdk → DreamWaQ
                                                       └→ Dex1 DDS cmd
```

| 구성 | 역할 |
| --- | --- |
| Thor 추론 프로세스 | TIM2, GST1, Dex1 상태를 구독한다. Theia·GC·Pinocchio 모델을 시작 시 한 번 적재하고, 타임스탬프가 붙은 계획을 PATH에 보낸다. |
| Thor PATH | `manual`과 `gc_v2` 중 하나가 명령권을 가진다. 기존 50 Hz 직접 발행 루프, 중력 보상, G1 준비 상태와 수동 정지 경로를 재사용한다. GC 계획은 25 Hz 기준으로 보간한다. |
| G1 PC2 | 기존 `boost/io/g1_bridge`가 PDU1을 받아 팔의 `rt/arm_sdk`와 Dex1 명령을 발행한다. DreamWaQ가 `rt/lowcmd`를 단독 발행한다. |

기본 구현은 PATH에 정책 전용 로컬 입력을 추가하는 방식이다. PDU1 채널에는 PATH 한 프로세스만 쓴다. 기존 XR 실행 경로도 같은 PATH 안에서 선택한다. 연결된 VR 입력 없이도 준비 상태와 명시적 활성화로 GC를 사용할 수 있게 하고, 모드가 바뀔 때 직전 계획과 그립 판정 이력을 폐기한다.

## 2. 실기 영상과 latent 계약

1. Head는 Thor의 `head_camera` TIM2(기본 `127.0.0.1:55558`), 오른손목은 G1의 `right_wrist_camera` TIM2(기본 `192.168.123.164:55560`)를 구독한다. 실제 포트와 입력 회전은 실행 중인 Teleimager YAML 및 CLI로 확인한다. 카메라 서버 한 인스턴스에 구독자를 붙인다.
2. **학습 head는 1280×480 스테레오 전체 프레임을 180° 바로 세운 상태에서 `x=[640,1280), y=[0,480)`을 사용했다.** 전체 회전 중 두 패널의 좌우 위치가 뒤바뀐다. live 서버가 전체 회전을 이미 적용했다면 그 상태에서 같은 crop을 사용한다. 카메라를 각각 회전하거나 crop을 먼저 하면 다른 눈이 선택될 수 있다. 적용 위치와 눈의 대응은 학습 JPEG와 가림 테스트로 고정한다. MuJoCo 카메라 이름 `head_camera_left`만 보고 실기 패널을 정하지 않는다. 오른손목은 학습과 같은 640×480 프레임 전체를 쓴다.
3. 기존 `embedding._prepare_image`와 `_forward_batch`를 재사용한다. 224×224 `INTER_AREA`, BGR→RGB, uint8 입력, CUDA fp16 autocast, 196×192 토큰의 기존 2×2 공간 풀링을 적용한다. 카메라당 pooled 768개다. 학습 아티팩트의 fp16 반올림을 거친 뒤 float32로 PCA를 적용한다. 새 색상 변환, ChArUco 기반 리맵, 패치 마스킹은 입력 동등성이 확인된 이후 별도 실험으로 다룬다.
4. **실기 입력은 `raw`다.** `mean_shift`와 `hybrid`는 MuJoCo pooled 특징을 real 통계로 옮기는 보정이다. 실기 `raw`에서도 아래의 학습 표준화는 그대로 적용한다.

```text
camera64 = ((pooled768 − pca.mean) / pca.std) × pca.components.T − center64
raw156   = [head64, right_wrist64, proprio28]
state156 = (raw156 − norm.state_mean) / norm.state_std
```

`center64`는 학습 그래프의 PCA 투영 평균이다. Thor로 이관한 `features_mu_sigma.npz`에서 `component_dims`로 나눈 head 블록 2, right_wrist 블록 4(0부터 계산)를 사용하고, 기존 v2 런타임의 center 산출과 대조한다. 그래프의 PCA 이후 거리 계산용 표준편차를 여기서 추가로 적용하지 않는다. 체크포인트는 그래프가 만든 목표 분포로 이미 학습돼 있으므로 최초 실기 버전에서 그래프 검색, AprilTag pose, 좌손목 영상은 필수 추론 입력이 아니다. AprilTag는 박스·parcel 배치 확인과 실기 판정에 별도로 쓸 수 있다.

## 3. 로봇 상태, GC 이력, IK

- 상태는 `G1_ROBOT_STATE`의 GST1 실측 q/dq와 `rt/dex1/right/state`의 실측 motor q/dq를 사용한다. 로봇 29관절은 이름 기준으로 매핑을 검증한다. 28차원 순서는 오른팔 q 7, dq 7, 허리 q 3(yaw, roll, pitch), Dex1 q/dq 2, `right_dex1_base_link` FK 위치 3, 회전행렬 첫 두 열을 열 순서로 펼친 R6 6이다. 관절은 rad/rad·s⁻¹, FK 위치는 m다. Dex1 motor rad는 MuJoCo의 jaw slide m로 변환하지 않는다.
- Thor의 monotonic 25 Hz 관측 틱마다 각 스트림에서 그 시각 이전의 최신 샘플을 고른다. Head와 G1 손목 카메라의 monotonic 기준은 다르다. 기존 기록기의 capture/receive, sequence 정보를 재사용하고 손목 등 원격 샘플을 Thor 시간축에 매핑한다. 시간축 매핑이 끊기거나 오차를 추정할 수 없으면 활성화하지 않는다. 영상 나이는 각각 최대 100 ms, 로봇·그리퍼 상태 나이는 각각 최대 40 ms다. 최근 영상에서 카메라 간 skew 40 ms 이내 조합을 우선 선택하고, 클록 오차를 포함해 최대 60 ms까지 허용한다. 두 스트림은 신선하지만 영상 조합이 잠깐 맞지 않으면 그 관측만 건너뛴다. 새 계획이 계속 없으면 PATH가 기존 계획 만료 후 명령권을 해제한다. 중복 프레임은 나이 제한 안에서만 사용할 수 있고 신규 추론 요청은 큐에 쌓지 않는다.
- 25 Hz 상태 및 실제 발행 명령 이력을 유지하고, 5틱(약 200 ms)마다 GC를 실행한다. `zhat=[translation(T_ee(t−5)⁻¹·T_ee(t)), rotvec(T_ee(t−5)⁻¹·T_ee(t)), g_cmd(t)]`다. 앞의 6개는 두 **실측 FK** 사이의 이동이며 마지막은 그 틱까지 실제 적용한 그리퍼 지령이다. PDU1 모드에서는 선택된 open/close의 motor rad 목표값을 기록한다. 실측 그리퍼 q는 별도로 proprio에 들어간다. 새 세션, 누락 구간, 인계 직후에는 `mprev=0`과 7차원 영벡터로 시작한다.
- GC 입력은 `[state156, mprev × ((zhat − z_mean)/z_std), mprev]`의 164차원이다. 결정론적 Euler 10 step, 시작 ε=0. 출력은 `z_norm × z_std + z_mean`으로 복원한 `[Δp_m(3), Δrotvec_rad(3), g_motor_rad]`다. 설정에서 체크포인트를 선택하고 최초 후보는 `gc/ema_100000.pt`로 둔다. 실기 폐루프 성공률로 고른 값은 아니다.
- FK/IK는 `G1Dex1Model`과 `assets/robot/g1_29dof_with_dex1.urdf`를 쓴다. pelvis에서 본 현재 오른손 Dex1 base pose를 `T_ee`로 두고 `T_goal = T_ee · Δ`로 합성한다. 이동 방향은 현재 EE 좌표계다. 최신 실측 `q29`를 seed로 삼고 오른팔 7관절만 푼다. 실패 플래그 및 position/rotation residual을 기록한다. 성공한 해까지 마지막으로 발행한 제한 적용 명령에서 25 Hz로 다섯 점을 보간한다. PATH 50 Hz 송신 시에는 그 시간 궤적을 샘플링한다. 실측 추종 오차가 큰 상태에서 새 보간 계획으로 점프하지 않는다.

## 4. 관절 및 Dex1 명령

- PDU1은 오른팔만 담는 패킷이 아니라 **양팔 14관절**(왼팔 7 → 오른팔 7)을 담는다. 왼팔 유지 참조와 오른팔 계획을 넣고 기존 송신 규약에 따라 `dq_arm=0`, `tau_arm`은 PATH의 중력 보상값을 사용한다. 기존 PATH가 중력 보상에 사용하는 설정은 유지하고 v2 Pinocchio 모델은 FK/IK에 쓴다. 실제 측정으로 명령 부호·인덱스·토크 경로를 대조한다.
- 현재 G1 브리지는 grip bit에서 Dex1의 닫힘 0 rad 또는 열림 5.4 rad를 선택한다. Sim은 연속 `g`를 actuator 목표로 쓴다. 따라서 첫 실기 버전은 `g`를 [0, 5.4]로 제한하고, MuJoCo 판정의 2.7 rad를 기준으로 양쪽 히스테리시스와 연속 결정 확인을 설정해서 오른손 bit로 변환한다. 시작 예시는 **2.4 rad 이하에서 닫힘, 3.0 rad 이상에서 열림**, 중간에서는 이전 상태 유지다. Shadow 로그에 원본 g와 변환된 bit를 모두 남겨 잡기와 놓기 전환을 검토한다. 왼손 bit는 마지막으로 적용된 값을 유지한다.
- 중간 폭이 실제 태스크에 필요하면 다음 단계에서 버전이 명시된 연속 위치 명령을 브리지에 추가한다. 기존 Dex1 writer의 ramp, 상태 유효성, 힘/토크 한계는 유지한다. 동시에 같은 DDS 명령 토픽을 쓰는 별도 publisher를 띄우지 않는다.
- IK 후보와 보간 경로는 관절 위치·속도·가속도, 실측 추종 오차, 자기 충돌 검사를 통과해야 한다. 작업 공간 범위나 외부 물체의 충돌 영역을 설정한 경우 그 조건도 적용한다. 기본 실행에서는 외부 물체의 충돌 검사가 없으므로 실제 팔의 이동 구간을 확보한 뒤 시작한다. 최종 발행 직전 최신 로봇 상태와 계획 만료도 다시 확인한다. 타임아웃, 불량 IK, 추종 오차에서는 해당 계획을 폐기하고 유효한 실측 자세를 유지한다. 새 관측과 유효한 목표가 들어오면 활성 세션 안에서 재개한다. G1 상태가 오래됐거나 standing 자세가 불안정하면 팔 명령 송신을 보류한다. 그립은 기존 상태를 유지하며, 세션은 운전자가 종료한다.
- 수동 정지 입력은 추론보다 우선하며 엔코더나 GPU가 멎어도 처리돼야 한다. 현재 G1 브리지의 **수신 150 ms watchdog**은 보조 경로다. Thor가 오래된 계획을 계속 재발행하면 이 watchdog이 감지하지 못하므로 PATH에서 관측/계획 만료를 독립 검사한다. G1의 arm-SDK 권한 해제와 Dex1 유지 동작은 실기 쓰기 전 절차에서 검증한다.

## 5. 구현 단위와 인터페이스

| 추가 또는 변경 제안 | 내용 |
| --- | --- |
| `boost/perception/policy_learning/gc_v2_inference.py` | pooled/상태 변환과 flow 추론을 공통 모듈로 분리한다. 실기 및 MuJoCo가 동일한 수치 코드를 사용하며 모드와 체크포인트는 명시한다. |
| `boost/teleop/path_streaming/gc_v2_policy_source.py` | TIM2/GST1/Dex1 수신, 25 Hz 관측 및 이력, 5 Hz GC+IK, 로컬 계획 발행. DDS 상태 수신은 `record_wrist_experiment_v11.py`의 observer를 참고한다. |
| `path_state_machine_bridge.py` | 로컬 GC 입력 구독, 수동/정책 명령권 선택, 계획 만료 및 경로 검사, PDU1 재사용. 정책 계획에는 `session_id`, `sequence`, `obs_time_ns`, `valid_until_ns`, `q_right_rad[5,7]`, `grip_rad`, IK residual을 담는다. 이전 세션, 역순·중복 계획, 누락된 항목은 거부한다. |
| `configs/teleop/gc_v2_real.yaml` 및 Thor 런처 | 기본 shadow 모드. 카메라·회전·클록 설정, 아티팩트 위치와 SHA-256, 정책 주기, 제한, 기록 경로를 읽는다. 실기 명령 발행은 별도의 활성화와 운전자 인계를 요구한다. |

Thor 아티팩트는 `/home/url/data/boost/theia_sim_real_check/model`, `/home/url/data/boost/boost_eval_in/pca/{pca_head,pca_right_wrist,features_mu_sigma}.npz`, `boost_eval_in/policy_v2/norm.npz`, `boost_eval_in/policy_v2/gc/ema_<step>.pt`, Dex1 URDF, 전처리 설정이다. 기록 행과 모델은 동등성 검사에 쓴다. 학습용 graph/labels 전체를 실기 런처에 복사할 필요는 없다. Thor에서 CUDA를 한 프로세스에 두고, 영상 페어가 바뀔 때만 특징을 갱신하며 로컬 송신 루프는 GPU 호출과 분리한다.

## 6. 인수 기준

1. **기록 데이터 동등성.** Thor에 저장된 동일성 검사 4행을 시작으로 기존 저장 행과 비교한다. 실기와 같은 프레임 페어 배치 크기 2를 사용한다. `max abs(Δstate156) ≤ 0.05`, GC 목표 차이 ≤1 mm / ≤0.5°. 카메라별 블록과 proprio 차이, `mprev=0/1`, grip 방향, FK/IK의 손끝 좌표계와 joint order를 개별 검사한다. MuJoCo와 동일한 joint mapping 기준(1 mm / 0.5°)을 사용한다.
2. **라이브 shadow.** 실기 카메라와 상태로 계획을 계산하고 저장한다. 명령 송신은 비활성 상태다. 실제 영상에서 올바른 눈을 골랐는지, 손목 영상이 대응하는지, `q_now`와 IK 방향이 맞는지 확인한다. 영상 나이/스큐, encoder/flow/IK 및 전체 지연 p50/p95/p99, 프레임 누락, 입력 범위 이탈, IK 실패, 계획 만료를 기록한다. 정상 구간에서 5 Hz 결정을 지속한다. 관측→계획 지연은 우선 p95 ≤100 ms를 목표로 하고, 계획의 첫 적용 전에 관측 시점 기준 200 ms가 지나면 폐기한다. 이후 보간 계획의 유효 기간은 별도로 검사한다.
3. **명령 경로 검사.** 격리된 loopback 또는 브리지 dry-run에서 PDU1 인덱스, grip bit, 중복 publisher 방지, 카메라·관절 상태 stale, 추론 프로세스 종료, 명령권 전환 및 수동 정지를 재현한다. 팔이 움직여도 되는 실기 단계는 운전자가 standing·작업 구역·정지를 확인하고 직접 활성화한다. 첫 단계는 parcel 없이 제한된 오른팔 이동과 그리퍼 한 사이클이다.
4. **태스크 실기 폐루프.** 학습 배치와 유사하게 박스·parcel 및 G1 초기 자세를 잡고 카메라와 상태를 매 결정마다 갱신한다. 초기에 제한된 시작 자세에서 grasp·transport·release를 따로 기록한다. 기록은 설정/해시 JSON, 타임스탬프·상태·제한 전후 명령 JSONL 또는 NPZ, 선택한 두 카메라 MP4로 남긴다. held-out 실기 로그 보고서는 정책 예측과 IK에 관한 결과다. 실기에서의 grasp와 release 성공은 이 단계의 별도 성과로 집계한다.

## 코드 근거

- [v2 상태·정책·IK 호출](../boost/perception/policy_learning/v2_runtime.py), [학습 상태·이력 열](../boost/perception/policy_learning/dataset.py), [v2 학습 및 held-out 보고서](reports/boost_bc_gc_v2.md)
- [Theia 전처리](../boost/perception/image_graph_theia_t/embedding.py), [Thor 학습 입력 재현](../boost/sim/mujoco/closed_loop_eval/inputs.py), [MuJoCo의 GC 계획](../boost/sim/mujoco/closed_loop_eval/run.py)
- [PATH 직접 송신](../boost/teleop/path_streaming/path_state_machine_bridge.py), [PDU1/GST1](../boost/io/path_transport/g1_direct_protocol.py), [실기 제어권](control_ownership.md), [G1 브리지](../boost/io/g1_bridge/src/g1_lowlevel_bridge.cpp)

## 7. 실기 실행 순서

명령은 해당 서비스가 꺼져 있을 때만 실행한다. G1에서 Dex1 서버, wrist Teleimager, DreamWaQ/PATH adapter 순서로 준비한다. DreamWaQ는 standing으로 두고 먼저 수동 제어로 로봇을 학습과 비슷한 작업 위치에 둔다. 로봇을 원하는 시작 위치로 옮긴 뒤 팔 자세를 잡는다. PATH는 `g`를 누른 시점의 실측 관절값을 시작 참조로 잡는다.

1. **G1 PC2**에서 [기존 실기 구동 가이드의 G1-A~C](g1_thor_galaxy_xr_apriltag_runbook.md#3-g1-프로세스-시작) 순서로 Dex1, wrist TIM2, DreamWaQ를 준비한다. 오른손 TIM2는 기본 55560이고, G1 Teleimager의 60000에서 `GET_CLOCK`을 지원해야 한다. Thor에서 `ip route get 192.168.123.164`로 실제 G1 유선 인터페이스를 확인하고 필요하면 그 이름을 `DEX1_DDS_INTERFACE`로 설정한다.
2. **Thor Head** 서버의 180° 회전을 켠 경우는 아래와 같다. 해당 서버가 원래 방향으로 실행 중이면 기존 서버의 영상을 그대로 구독하고 GC에 `--head-rotation 180`을 준다.

   ```bash
   cd /home/url/BOOST
   source configs/teleop/local.env
   "$BOOST_TELEIMAGER_BIN" --no-affinity \
     --config "$BOOST_TELEIMAGER_ROOT/config/dex1_cam_nature_head_stereo.yaml" --rotation 180
   ```

3. **Thor shadow**에서 카메라 두 대와 실측 상태를 읽어 `decisions.jsonl`을 만든다. `-ckpt 25000`, `50000`, `75000`, `100000` 또는 GC 파일의 전체 경로를 받는다. 첫 이미지 페어는 `policy_input_head_right_wrist.png`로 저장된다.

   ```bash
   cd /home/url/BOOST
   bash scripts/run_gc_v2_real.sh -ckpt 100000 --head-rotation 0
   ```

   Thor에 아티팩트와 Theia 의존성이 이미 있을 때 사용하는 런처다. pin/lcm 런타임 의존성 설치가 필요하면 `bash scripts/run_gc_v2_real.sh --bootstrap`을 실행한다. 기록 데이터 검사에서는 다음 명령을 쓴다.

   ```bash
   bash scripts/run_gc_v2_real.sh -ckpt 100000 \
     --verify-recorded /home/url/data/boost/contact_v0/identity.json
   ```

4. **Thor 정책 공급자**와 **PATH**를 별도 터미널에서 실행한다. 기존 PATH 세션을 종료한 상태에서 새 PATH를 시작한다.

   ```bash
   # Thor 정책 터미널
   cd /home/url/BOOST
   bash scripts/run_gc_v2_real.sh -ckpt 100000 --head-rotation 0 --publish
   ```

   ```bash
   # Thor PATH 터미널
   cd /home/url/BOOST
   BOOST_ALLOW_HARDWARE_CONTROL=1 PATH_END_EFFECTOR_MODEL=dex1 \
     PATH_ARM_IK_URDF=/home/url/BOOST/assets/robot/g1_29dof_with_dex1.urdf \
     PIXI_FROZEN=true pixi run -e thor-teleop bash scripts/run_state_machine_bridge.sh \
       --gc-v2
   ```

   PATH는 명령권을 해제한 상태로 시작한다. 기존 Dex1 열림·닫힘 상태는 인계 시 유지한다. 준비가 확인되면 **PATH 터미널에서 `g`**를 눌러 정책을 활성화한다. `x`는 정책을 중단하고 팔 명령권을 회수한다. XR manager를 따로 실행한 경우 `x` 뒤 `r`로 수동 제어한다. `q`는 PATH를 종료한다. 상태가 끊기거나 IK가 거부되면 `[PATH-state] Policy target held`가 나온다. 유효한 목표를 다시 받으면 `Policy targets resumed`가 나온다.

선택적으로 동일한 사용자 YAML을 양쪽 런처에 `--config`와 `--gc-v2-config`로 전달할 수 있다. `workspace.ee_bounds_m`과 `workspace.keepouts`는 pelvis 좌표계에서 `[[xmin, ymin, zmin], [xmax, ymax, zmax]]`를 쓴다. 로봇 자체의 충돌 검사는 기본 실기 모드에서도 실행한다.

## 8. BC v2 비교 및 실기 속도 설정

GC는 5 Hz로 손끝 목표를 만들고 IK를 푼다. BC는 같은 영상과 실측 상태로 최대 25 Hz로 관절 목표 7개와 Dex1 목표 1개를 바로 예측한다. PATH는 양쪽 모두 200 ms 보간 구간과 관절·추종·자기 충돌 검사를 사용한다. BC는 매 보간 구간에 도착한 유효 후보 중 최신 후보를 이어서 사용한다. MuJoCo 평가의 BC는 25 Hz마다 actuator 목표를 바로 갱신하므로 실기 BC와 명령 속도가 다를 수 있다.

```bash
# BC shadow
bash scripts/run_gc_v2_real.sh --policy bc -ckpt 100000 --head-rotation 180
```

실기에서 BC를 선택하려면 추론 명령에 `--publish`를 붙인다. PATH 명령의 `--gc-v2`는 이 정책 입력을 켜는 기존 옵션 이름이다. 실행 중인 정책의 종류는 공급자가 전달하며 PATH 로그의 `source=bc_v2` 또는 `source=gc_v2`로 확인한다.

실기 기본 `conservative` 프로필은 속도 0.35 rad/s와 가속도 2.0 rad/s²로 200 ms당 관절별 최대 목표 변화를 약 0.014 rad로 제한한다. `--motion-profile responsive`는 각각 0.60 rad/s와 6.0 rad/s²를 적용하여 한 구간에서 약 0.042 rad까지 허용한다. 프로필을 선택할 때는 같은 옵션을 추론 서버와 PATH에 준다. 실제 정책이 작게 예측한 목표는 그대로 작다. 로그의 `target_q`, `limited_q`, `motion_scale`로 모델 출력과 후처리 후 지령을 대조한다.

### 직접 목표 갱신과 그리퍼 확인

200 ms 보간을 사용하지 않으려면 추론 서버와 PATH 양쪽에 `--motion-profile direct`를 준다. 유효한 목표가 도착하면 다음 PATH 틱에 적용한다. 기본 직접 프로필의 1회 관절 목표 변화 한도는 BC 0.024 rad, GC 0.06 rad다. 관절 위치 한계, 자기 충돌, 상태 신선도와 추종 오차 검사는 계속 적용한다.

PATH가 활성화된 동안 `c`는 오른손 닫힘, `o`는 열림, `p`는 정책 그립으로 복귀한다. 이 키들은 오른손 그립 소스만 전환한다. 추론 터미널에서 `right_grip`은 PATH가 선택한 명령, `dex1_cmd`는 G1 브리지가 DDS에 발행한 motor q, `dex1_q`는 Dex1 서버가 돌려준 실측 q다. 유효한 로봇 상태가 있을 때 이 값을 함께 읽어 명령과 응답을 확인한다.
