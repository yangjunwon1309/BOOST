# Thor + G1 Pico / Dex1-1 / AprilTag 실기 구동 가이드

이 가이드는 실제 G1에서 Pico controller teleop과 Dex1-1 그리퍼를 사용하고,
AprilTag pose를 PATH trial에 기록하는 실행 순서다. 기존
[Revo2 runbook](g1_thor_galaxy_xr_revo2_runbook.md)은 BrainCo/Revo2 경로를
설명하므로, 이 가이드에서는 Revo2 MPPI를 실행하지 않는다.

## 터미널 역할

| 호스트 | 터미널 | 프로세스 | 역할 |
| --- | --- | --- | --- |
| G1 PC2 | G1-A | `dex1_1_gripper_server` | Dex1-1 USB 그리퍼 서버와 DDS 상태/명령 |
| G1 PC2 | G1-B | `scripts/run_g1_teleimager.sh` | G1 wrist TIM2 이미지 서버 |
| G1 PC2 | G1-C | `scripts/run_g1_dreamwaq_controller.sh` | DreamWaQ, PATH arm bridge, Dex1 DDS writer |
| Thor | T-A | Teleimager `image_server` | Thor에 연결된 head stereo 카메라, TIM2 port 55558 |
| Thor | T-B | `apriltag-dry-run` 또는 `apriltag-track` | TIM2 프레임 처리, pose 확인 또는 port 5568 발행 |
| Thor | T-C | `path-teleop` | Pico (default) 또는 Galaxy XR manager, PATH bridge, trial recorder |

T-A부터 T-C까지 각각 별도 터미널을 사용한다. `path-teleop`은 선택된 XR
manager와 recorder를 자체적으로 시작하므로 이 둘을 별도로 실행하지 않는다.

## 1. 호스트와 코드 준비

아래 IP와 인터페이스는 현재 구성의 기본값이다. 실제 주소가 다르면 각
명령의 주소와 `eth0`을 해당 호스트의 `ip -brief -4 addr` 결과에 맞춘다.

| 호스트 | 유선 주소 | 용도 |
| --- | --- | --- |
| Thor | `192.168.123.2` (`eth0`) | G1 DDS, PATH LCM |
| G1 | `192.168.123.164` (`eth0`) | Thor DDS, PATH LCM |
| Thor Wi-Fi | `192.168.0.16` | Galaxy XR headset 접속 |

Thor와 G1의 BOOST checkout에서 AprilTag branch를 사용한다.

```bash
cd ~/BOOST
git status --short --branch
git checkout apriltag
git pull --ff-only origin apriltag
```

branch를 바꾸기 전에 작업 트리가 깨끗한지 확인한다.

Thor에 필요한 환경이 아직 설치되지 않았다면:

```bash
cd ~/BOOST
pixi install -e thor-teleop
pixi run -e thor-teleop verify-thor-teleop
bash scripts/setup_teleimager_runtime.sh
```

G1에는 DreamWaQ와 Teleimager 환경, PATH arm bridge가 준비되어 있어야 한다.
Teleimager runtime이 없으면 G1에서 `bash scripts/setup_teleimager_runtime.sh`를
한 번 실행한다. PATH arm bridge가 아직 빌드되지 않았다면 G1에서 Unitree
SDK2 C++ 경로를 지정해 빌드한다.

```bash
cd ~/BOOST
UNITREE_SDK2_ROOT=/usr/local bash ./boost/io/g1_bridge/build.sh
```

Thor의 `configs/perception/apriltag.yaml`에서 사용할 모든 카메라의
`fx`, `fy`, `cx`, `cy`를 채운다. 기본값은 `null`이라 설정하지 않은
카메라가 하나라도 있으면 tracker가 종료된다. `head_camera` intrinsic은
1280x480 입력 프레임 기준으로 작성하고, crop offset은 tracker가 적용한다.
왼쪽 wrist stream은 G1 Teleimager에서 180도 회전된 프레임이므로 센서
intrinsic을 쓸 때 `cx' = W - 1 - cx`, `cy' = H - 1 - cy`로 변환한다.
Head 기본 crop은 `[0, 0, 640, 480]`으로 첫 번째 640x480 영역을 사용한다.
물리 USB stereo camera의 어느 쪽 눈인지 설정과 OpenCV 입력 코드만으로
확정되지 않으므로, 왼쪽 눈으로 해석하기 전에 실제 stream에서 눈 순서를 확인한다.

## 2. Thor와 G1의 PATH multicast route

각 호스트에서 실행한다. route는 재부팅 후 유지되지 않는다.

Thor:

```bash
sudo ip route replace 239.255.76.67/32 dev eth0 src 192.168.123.2
sudo ip route replace 239.255.77.67/32 dev wlP1p1s0 src 192.168.0.16
ip route get 239.255.76.67
ip route get 239.255.77.67
```

`wlP1p1s0`은 기본 Wi-Fi 인터페이스 이름이다. 다르면 실제 이름과 주소로
바꾼다.

G1:

```bash
sudo ip route replace 239.255.76.67/32 dev eth0 src 192.168.123.164
ip route get 239.255.76.67
```

출력의 device와 source address가 각 호스트에 맞는지 확인한다.

G1 state가 PATH에 도착하지 않으면, DreamWaQ launcher가 실행 중인 상태에서
Thor에서 read-only link 진단을 확인한다.

```bash
cd ~/BOOST
PIXI_FROZEN=true pixi run -e thor-teleop bash scripts/diagnose_g1_teleop_links.sh 192.168.123.164
```

## 3. G1 프로세스 시작

### G1-A — Dex1-1 gripper server

G1 PC2의 Dex1-1 server 바이너리가 있는 디렉터리에서 한 번만 실행한다.

```bash
cd /home/unitree/dex1_1_service/bin
sudo ./dex1_1_gripper_server --network eth0
```

그리퍼가 닫힌 상태에서 calibration이 필요할 때만 `-c`를 추가한다.
명령/state topic은 `rt/dex1/{left,right}/{cmd,state}`다. 이 터미널은
trial이 끝날 때까지 유지한다.

### G1-B — G1 wrist Teleimager

```bash
# cd ~/BOOST
# bash scripts/run_g1_teleimager.sh
systemctl --user stop teleimager-nature.service

cd ~/BOOST
BOOST_TELEIMAGER_G1_CONFIG=/home/unitree/00_workspace/url_lerobot_nature/g1_deploy/thirdparty/teleimager/config/dex1_cam_nature.yaml \
  bash scripts/run_g1_teleimager.sh
```

기본 preset `hbvcam_4m2214hd_g1.yaml`의 TIM2 wrist stream은 왼쪽 port
55559, 오른쪽 port 55560이다. 현재 Thor recorder는 relay 설정에 따라
head를 Thor의 `127.0.0.1:55558`에서 받고 wrist 둘을 G1에서 받는다.

### G1-C — DreamWaQ와 PATH arm bridge

다른 G1 터미널에서 실행한다. 이 launcher가 PATH arm/state bridge도 시작하므로
bridge를 별도로 띄우지 않는다. G1-A Dex1 server를 먼저 켜 둔다. bridge는
기본 `G1_HAND_BACKEND=dex1`으로 시작하며, `[dex1] Initialized left/right`를
확인한다. 서버가 없으면 bridge와 DreamWaQ 시작이 중단된다. Dex1 없이
기동할 때만 `G1_HAND_BACKEND=none`을 지정한다.

```bash
cd ~/BOOST
CYCLONEDDS_HOME="$(conda run -n boost-py310 python -c 'import sys; print(sys.prefix)')" BOOST_ALLOW_HARDWARE_CONTROL=1 G1_NETWORK_INTERFACE=eth0 bash scripts/run_g1_dreamwaq_controller.sh
```

G1 리모컨에서 `START`로 자세 램프를 시작하고 자세가 잡힌 뒤 `A`로
DreamWaQ 정책을 시작한다. 이 터미널을 계속 실행해 둔다.

## 4. Thor head Teleimager 시작

T-A에서는 Thor에 직접 연결된 stereo head camera용 Teleimager server를
실행한다. G1 wrist server와 별도의 프로세스다.

```bash
cd ~/BOOST
source configs/teleop/local.env
"$BOOST_TELEIMAGER_BIN" --no-affinity --config "$BOOST_TELEIMAGER_ROOT/config/dex1_cam_nature_head_stereo.yaml"
```

이 server가 head TIM2 stream을 Thor local port 55558에 제공한다. `path-teleop`
recorder는 `head_host: 127.0.0.1`을 사용한다. Head server가 다른 host에
있다면 Thor에서 `BOOST_HEAD_TELEIMAGER_HOST`를 설정한다.

## 5. AprilTag 확인 후 발행

### Thor 단위 테스트

Thor에서 실행한다.

```bash
cd ~/BOOST
git switch apriltag
pixi run -e thor-teleop python -m pytest -q tests/test_apriltag_tracker.py tests/test_pico_xr_manager.py tests/test_bridge_pico_grip.py tests/test_xr_source_v15.py tests/test_wrist_experiment_recording.py
pixi run -e thor-teleop verify-thor-teleop
```

### T-B — AprilTag dry-run

T-B에서 카메라와 태그가 준비된 상태로 실행한다.

```bash
cd ~/BOOST
APRILTAG_CONFIG=configs/perception/apriltag_wrist.yaml \
  PIXI_FROZEN=true pixi run -e thor-teleop apriltag-dry-run
```

카메라별 `fps`, detection 수, tag id, `|p|`, `reproj_px`, latency가 나온다.
약 30 cm 거리에 둔 태그의 `|p|`가 약 0.3 m인지와 reprojection error가
대략 1 px 안팎인지 확인한다. 확인 후 `Ctrl+C`로 dry-run을 종료한다.

### T-B — pose 발행

dry-run을 종료한 뒤 같은 터미널에서 tracker publisher로 시작한다.

```bash
cd ~/BOOST
APRILTAG_CONFIG=configs/perception/apriltag_wrist.yaml \
  PIXI_FROZEN=true pixi run -e thor-teleop apriltag-track
```

tracker는 `tcp://*:5568`에서 multipart topic `apriltag_poses`를 발행한다.
검출이 없는 프레임도 빈 `detections` 메시지로 발행한다. tracker는
`path-teleop`과 별개로 실행되며 자동으로 시작되지 않는다.

## 6. XR 기기 선택과 PATH 기록

### T-C — Pico manager 단독 확인

이 확인 단계에서는 manager와 inspector만 실행한다. 두 프로세스를 `Ctrl+C`로
종료한 뒤 전체 stack을 시작한다. `path-teleop`도 같은 port 5566을 사용한다.

터미널 A:

```bash
cd ~/BOOST
PIXI_FROZEN=true pixi run -e thor-teleop pico-xr
```

터미널 B:

```bash
cd ~/BOOST
PIXI_FROZEN=true pixi run -e thor-teleop inspect-xr-stream
```

`targets_valid=1`과 wrist 값을 확인한다. 머리를 움직일 때 wrist pose가
따라가지 않는지, trigger를 눌렀다 놓을 때 inspector의 trigger 값이
변하는지도 확인한다.

### T-C — 전체 teleop과 trial 기록

```bash
cd ~/BOOST
PIXI_FROZEN=true pixi run -e thor-teleop path-teleop --xr-device pico
```

Pico의 XRoboToolkit 앱으로 Thor의 XRoboToolkit PC service에 연결한다.
`path-teleop`은 기본으로 Pico manager를 선택한다. Galaxy XR은 이렇게 시작한다.

```bash
cd ~/BOOST
PIXI_FROZEN=true pixi run -e thor-teleop path-teleop --xr-device galaxy --xr-input controller
```

Galaxy XR 브라우저에서 Thor의 `https://<Thor Wi-Fi IP>:8012/`를 열고 XR 세션에
들어간다. 양쪽 컨트롤러를 활성화한다. 컨트롤러 위치·자세가 팔 목표가 되고 왼쪽/오른쪽
트리거를 0.5 이상 누르면 해당 Dex1이 닫힌다. 트리거를 놓으면 열린다.
컨트롤러 모드는 별도 손목 roll 보정 없이 시작한다.

Galaxy XR 손 추적을 선택하려면 `--xr-input hand`를 지정한다. 손 추적 모드에서는
엄지와 검지를 맞대면 Dex1이 닫히고 떼면 열린다. 이미 같은 기기와 입력 방식의 XR manager를
따로 실행했다면 명령에 `--reuse-xr`를 붙인다. 입력 방식을 바꿀 때는 실행 중인 trial을 저장하고
PATH와 기존 XR manager를 종료한 뒤 새 모드로 시작한다. 저장된 trial의 `summary.json`에는
`xr_device`와 `xr_input`이 남는다.

Pico controller trigger 또는 grip을 누르는 동안 해당 Dex1 gripper가 닫히고,
놓으면 열린다. grip bit는 PATH PDU1 packet을 거쳐 G1 C++ bridge에서 Dex1 DDS
command가 된다. 이 실행 중에는 같은 command topic을 쓰는 `dex1-publish`를
실행하지 않는다. Thor recorder는 G1 bridge의 `cmd`와 server의 `state`를
읽기 전용으로 기록한다. recorder CSV schema는 바뀌지 않는다.

PATH terminal에서 manager의 `targets_valid`, trigger/grip 상태와 최신 XR
frame을 확인한다. Galaxy XR 컨트롤러 모드에서는 `input=controller`와 양쪽
`wrist_valid=1`을 확인한 뒤 각 트리거를 누를 때 그쪽 값이 바뀌는지 확인한다.

**T-C의 PATH 터미널에서** 아래 순서로 한 trial을 기록한다.

1. `r` — 팔 tracking 시작 또는 재개. G1 팔 관절의 최대 준비 자세 오차가
   0.150 rad 미만이고 양쪽 XR pose가 최신이면 `xr_session=…/teleop_tracking`으로 바뀐다.
   `xr_arm_pending=True`이면 `r`을 다시 눌러 대기 원인을 확인할 수 있다.
2. `s` — 새 trial 기록 시작.
3. 약 30초 동안 원하는 동작을 수행한다. `30 sec`는 대기 시간이지 키 입력이 아니다.
4. `s` — 현재 trial 기록을 닫고 파일을 저장한다.
5. `q` — PATH session을 종료한다.

`s` trial은 기본적으로
`$HOME/data/boost/path_wrist_experiments/path_wrist_experiment_NNN/`에
기록된다. `data.csv`, `summary.json`, 이미지 파일과 `images_index.csv`에
더해 `apriltag.csv`에 pose 이벤트가 저장된다. tracker가 꺼져 있거나
`APRILTAG_ENDPOINT=""`로 구독을 끄면 `apriltag.csv`는 헤더만 포함한다.

## 7. Trial 결과 확인

T-C에서 `q`로 종료한 뒤 Thor에서 가장 최근 trial을 확인한다.

```bash
data_root="${BOOST_PATH_EXPERIMENT_DATA_ROOT:-$HOME/data/boost/path_wrist_experiments}"
d=$(ls -dt "$data_root"/path_wrist_experiment_* | head -1)
python - "$d" <<'PY'
import csv
import json
import sys

directory = sys.argv[1]
with open(f"{directory}/apriltag.csv", newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
print(len(rows), "AprilTag rows")
print(json.load(open(f"{directory}/summary.json", encoding="utf-8"))["apriltag"])
PY
```

`apriltag.csv`는 검출마다 한 행이며, 검출 0개 메시지도 빈 `tag_id` 행으로
남는다. 시간 정렬에는 `capture_wall_time_us`와
`capture_monotonic_time_ns`를 쓴다.

## 종료 순서

1. PATH trial이 열려 있으면 T-C에서 `s`로 닫고, `q`로 PATH session을 끝낸다.
2. T-B AprilTag tracker에서 `Ctrl+C`.
3. T-A head Teleimager에서 `Ctrl+C`.
4. G1-B Teleimager, G1-C DreamWaQ/bridge, G1-A Dex1 server를 각각 `Ctrl+C`.

BrainCo/Revo2 hand server나 Revo2 MPPI는 Dex1-1 run에 필요하지 않다.
