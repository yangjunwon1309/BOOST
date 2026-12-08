# BOOST 물체 6D pose 전처리 + Graph Critic 그래프 구성 (v0.3 — 데이터: 외장 SSD, 물체: box·parcel_orange)

## 0. 장치 · 경로 · 저장소

| 항목 | 값 |
|---|---|
| 실행 기기 | **노트북**. BOOST repo `/home/yjw/BOOST` (없으면 clone), graphcritic repo `/home/yjw/graphcritic`(참조만, 수정하지 않음) |
| 작업 브랜치 | BOOST 새 브랜치 `graph-prep` (`origin/apriltag`에서 분기) **[Claude 추가: 이름]** |
| 원본 데이터 | 외장 SSD `DATA_ROOT="/media/yjw/Extreme SSD/box_parcel_orange"`(노트북에 USB로 연결, 경로에 공백 있음). 복사하지 않고 그 자리에서 읽기만 한다. **SSD에는 아무것도 쓰지 않는다** |
| 산출물 | 노트북 내장 디스크 `/home/yjw/data/boost/derived/prep_v1/` (trial별 폴더 + `graph/` + `report/`) |
| 입력 설정 | `configs/perception/objects.yaml`(box·parcel_orange의 CAD, T_obj_tag, 대칭), `configs/perception/camera_extrinsics.yaml`(head 카메라, torso_link 기준) — §2에 값 확정 |
| 실행 환경 | BOOST pixi 새 환경 `prep` (linux-64). 패키지: `pin`, `opencv-python-headless==4.11.0.86`, `scipy`, `numpy==1.26.4`, `pandas`, `pyyaml`, `trimesh`, `imageio-ffmpeg` **[Claude 추가: 환경 이름·trimesh]** |

**Codex 진행 방식**
- 구현하고 commit한 뒤, §12 순서대로 실행하고 보고서까지 직접 만든다.
- push는 하지 않는다. 사용자가 실행할 push 명령을 보고서 끝에 적는다.
- 이미 끝난 단계는 다시 돌리지 않는다(§12 resume 규칙).

**메모리 규칙 (노트북)**
- 단계마다 별도 프로세스로 실행한다: `systemd-run --user --scope -p MemoryMax=<가용 RAM의 80%>`. 상한은 단계 직전에 다시 계산한다.
- 1초 간격 psutil로 프로세스 트리 PSS 합을 본다. 상한의 80%를 넘으면 중단하고 JSON으로 기록한다.
- 이미지는 한 장씩 decode해서 처리하고 메모리에 쌓지 않는다.
- trial은 하나씩 순차 처리한다. 프로세스 병렬은 최대 4개로 하고, 각 프로세스가 trial 하나를 맡는다.

---

## 1. 동기화와 데이터 위치 확인 (Codex 수행, 여러 번 실행해도 결과가 같게)

```bash
# 노트북
cd /home/yjw && [ -d BOOST ] || git clone https://github.com/yangjunwon1309/BOOST
cd /home/yjw/BOOST && git fetch origin --prune
git status --porcelain            # 비어 있어야 함. 아니면 중단하고 보고
git switch graph-prep 2>/dev/null || git switch -c graph-prep origin/apriltag
git merge-base --is-ancestor origin/apriltag HEAD && echo OK
git submodule update --init --recursive && git submodule status    # '+'/'-' 접두가 있으면 중단
DATA_ROOT="/media/yjw/Extreme SSD/box_parcel_orange"
findmnt -T "$DATA_ROOT" -o TARGET,SOURCE,FSTYPE,OPTIONS   # 마운트·파일시스템 기록
test -r "$DATA_ROOT" && ls -la "$DATA_ROOT" | head -50
mkdir -p /home/yjw/data/boost/derived/prep_v1
```

**SSD 사용 규칙**
- **경로 공백:** `DATA_ROOT`에 공백이 있다. 셸에서는 항상 `"$DATA_ROOT"`로 따옴표를 붙이고, Python에서는 `pathlib.Path`로만 다룬다. 문자열 split이나 `os.system`으로 경로를 조립하지 않는다.
- **읽기 전용:** SSD 아래에는 어떤 파일도 만들거나 고치지 않는다. 임시 파일, 캐시, done 파일도 쓰지 않는다. 모든 산출물은 내장 디스크 `derived/prep_v1/`에 쓴다. 메모리 매핑은 SSD 파일을 읽기 모드로 열 때만 쓴다.
- **연결 확인:** 각 단계 시작 때 `DATA_ROOT`가 마운트돼 있고 읽히는지 확인한다. 아니면 그 단계를 실패로 기록하고 멈춘다.
  - 실행 중 USB가 끊겨 I/O 오류가 나면 해당 trial을 실패로 기록하고 멈춘다.
  - 다시 연결한 뒤 재실행하면 §12 resume 규칙에 따라 끝난 trial은 건너뛴다.
- **절전 방지:** 전체 실행은 `systemd-inhibit --what=sleep:idle --why=boost-prep`으로 감싼다. 절전으로 USB가 끊기지 않게 하려는 것이다.
- **읽기 병렬:** 최대 4 프로세스. USB SSD 읽기 속도로 충분하다. trial마다 head 이미지 읽기 처리량(MB/s)을 기록한다.

**데이터 확인 (hard)**
- **trial 찾기:** `DATA_ROOT` 아래에서 `summary.json`이 있고 `schema_version`이 4인 폴더를 재귀적으로 찾는다. 폴더 이름 규칙은 가정하지 않는다.
- **trial 수:** 기대값은 101이다. 실제 수와 상대 경로 목록을 보고한다. 101이 아니어도 멈추지 않고 진행하되 보고서 맨 앞에 적는다.
- **필수 파일:** 각 trial에 `data.csv`, `summary.json`, `apriltag.csv`, `apriltag_head_offline.csv`, `images_index.csv`, `images/`가 있어야 한다. 빠진 trial은 제외하고 목록을 적는다.
- **입력 목록 `derived/prep_v1/inputs_manifest.json`:**
  - `data.csv`, `summary.json`, `apriltag.csv`, `apriltag_head_offline.csv`, `images_index.csv`는 sha256을 기록한다.
  - 이미지는 sha256을 계산하지 않는다. 이미지 수와 바이트 합만 적는다(수 GB를 USB에서 해싱하지 않기 위해).
  - resume 판정(§12)도 이 목록을 기준으로 한다.
- **설정·CAD 파일:** SSD 최상위 목록을 보고서에 적는다. CAD나 설정 파일이 SSD에 있으면 `objects.yaml`의 `cad_path`에 SSD 절대 경로를 써도 된다(읽기 전용).

---

## 2. 입력 설정 파일 (사용자가 준 값, Codex가 그대로 작성하고 commit)

**`configs/perception/objects.yaml`**

```yaml
object_pairs:                          # 물체–물체 상대 component (§10.1 11–12). [기준 물체, 대상 물체]
  - [box, parcel_orange]               # [Claude 추가: 쌍 선택 — 상자 좌표계에서 본 parcel]
objects:
  box:
    tag_id: 0
    tag_size_m: 0.050
    cad_path: boost/sim/mujoco/assets/box_parcel_room/photo_texture/box_cardboard.obj
    T_obj_tag:
      xyz_m: [-0.006740448, 0.003598938, 0.023850000]
      quat_wxyz: [1.0, 0.0, 0.0, 0.0]  # 이전 값 [0.0, 1.0, 0.0, 0.0] · Rx(pi) 보정
    symmetry: {type: none}
  parcel_orange:
    tag_id: 1
    tag_size_m: 0.050
    cad_path: /media/yjw/Extreme SSD/parcel_orange/parcel_orange.obj
    T_obj_tag: {xyz_m: [0.0003, 0.0054, 0.0536], quat_wxyz: [-0.7073, 0.0046, -0.0076, -0.7069]}  # 이전 값 [0.0046, 0.7073, 0.7069, -0.0076] · Rx(pi) 보정
    symmetry: {type: none}
```

- 태그 좌표계는 `stages.py`의 `tag_corners` 및 tracker `IPPE_SQUARE` 입력 순서를 따른다: 중심이 원점, x 오른쪽, y 위, +z는 태그 앞면 바깥(카메라 쪽) 방향.
- 쿼터니언 순서는 wxyz다. 읽을 때 단위 노름인지 확인하고, 1e-3 안에서 벗어나면 정규화한다. 그 값을 보고한다.
- `T_obj_tag` quaternion은 기존 yaml 값을 `Rx(π)`와 오른쪽 곱해 코드의 태그 좌표계에 맞춘다. 평행이동은 기존 값을 유지한다. 현재 보정 후 두 태그의 +z는 물체 +z와 같은 방향(위)을 향하는지 확인하고 보고한다.

**`configs/perception/camera_extrinsics.yaml`**

```yaml
head_camera:
  parent_link: torso_link
  T_parent_cam:              # torso_link에서 본 카메라 광학 좌표계(OpenCV: x 오른쪽, y 아래, z 앞)
    xyz_m: [0.092978839059, 0.017530000000, 0.465225339059]
    quat_wxyz: [0.255707185749, -0.659252482101, 0.659252482101, -0.255707185749]
  image_crop: [0, 0, 640, 480]   # apriltag.yaml head_camera crop과 같아야 함 (왼쪽 눈)
```

- 확인값(보고만): 이 회전에서 광학 z축은 torso 기준 (0.674, 0, −0.739)이다. 즉 앞쪽으로 약 47.6° 내려다본다. 광학 x축은 −y_torso(로봇 오른쪽)다.

**입력 확인 (hard — 실패하면 §3 이후로 가지 않고 멈추고 보고)**
- **이름 일치:** `objects.yaml`의 물체 이름과 tag_id가 데이터 `summary.json`의 `apriltag.per_tag`(tag 0 = box, tag 1 = parcel_orange)와 일치하는지 trial 전체에서 확인한다. `tag_size_m`도 `apriltag.yaml`과 같은지 확인한다.
- **CAD 파일 위치:** `cad_path`를 BOOST repo 루트 기준으로 찾고, 없으면 `DATA_ROOT` 기준으로 찾는다.
  - 둘 다 없으면 멈추고 보고한다.
  - 다른 mesh로 대체하지 않는다. 특히 `boost/sim/mujoco/assets/parcel_orange/meshes/parcel_orange_visual.obj`는 크기(약 0.71 × 0.64 × 0.21 m)가 달라 같은 CAD가 아니다.
  - 찾은 실제 경로와 sha256을 기록한다.
- **단위:** 각 mesh의 bounding box 크기(m)를 보고한다. 한 변이라도 1 m를 넘으면 단위 오류로 보고 멈춘다. 참고로 box_cardboard.obj는 0.20 × 0.237 × 0.099 m다.
- **태그가 표면에 붙어 있는지:**
  - T_obj_tag 중심에서 CAD 표면까지의 최소 거리를 구한다(trimesh `closest_point`).
  - 그 표면점의 면 법선과 태그 면 법선(−z_tag) 사이 각도를 구한다.
  - 기록만 하는 값: 태그 중심과 CAD 표면 사이 거리(mm), 태그 면 법선과 표면 법선 사이 각도(°), 최근접 표면점 좌표.
  - 거리 > 30 mm 또는 각도 > 45°이면 단위·좌표계 오류 가능성으로 멈추고 보고한다. 그 이하는 기록하고 계속한다.
  - CAD는 잡은 폭·지지면·overlay 진단에만 쓴다. pose 피팅은 `T_obj_tag`만 사용한다.

- **intrinsic:** `configs/perception/apriltag.yaml`의 `head_camera` 값(crop 좌표 기준 fx, fy, cx, cy, 5계수 왜곡)을 그대로 쓴다.
- **손목 카메라:** 이번 버전에서는 쓰지 않는다 (§15 C3). 검출 수만 보고한다.

---

## 3. P0 데이터 구조 확인 (trial마다, 보고만)

- `data.csv`
  - 행 수와 행 간격 `recorded_monotonic_ns` 차이의 p50·p90·max
  - `robot_state_valid`, `dex1_*_valid`, `dex1_*_cmd_valid`, `*_wrist_valid` 비율
- `images_index.csv`
  - head 프레임 수
  - `capture_monotonic_time_ns` 간격의 p50·max
  - sequence gap 수
- `apriltag.csv`: 카메라별·태그별 검출 수(실시간 tracker 기록)
- `apriltag_head_offline.csv`: head frame별 오프라인 검출 수, `detection_pass`와 `reproj_px` 통계
- **사용할 행 정의:** `robot_state_valid=1`이고 `dex1_left_valid=dex1_right_valid=1`인 행만 쓴다. 그 밖의 행은 출력에서 `row_valid=0`으로 두고 그래프 노드에서 뺀다.

---

## 4. P1 시간축

- **행 시각 (Thor monotonic, ns):** `t_row = recorded_monotonic_ns − robot_state_age_ms·1e6`
- **head 이미지 시각:** `t_img = capture_monotonic_time_ns`
  - head Teleimager는 Thor에서 돌기 때문에 같은 시계다(`teleimager_relay.yaml` `head_host: 127.0.0.1`).
  - Codex는 이것을 `images_index.csv`의 receive − capture 분포(p50, p90)로 확인해 보고한다. 값은 0–100 ms여야 한다. 벗어나면 멈추고 보고한다.
- **관절 보간:** 이미지 시각의 관절값 q(t_img)는 바로 앞뒤 두 행의 (q, dq)로 3차 Hermite 보간한다.
  - 두 행 간격이 100 ms를 넘으면 그 이미지는 관측에서 뺀다.
- **카메라–로봇 시간 오프셋 δ (전체 trial 공통 상수 1개):**
  - 정의: `t_img ← capture_monotonic_time_ns − δ`
  - 탐색 범위: δ ∈ [−80, 80] ms, 5 ms 간격 grid
  - 각 δ에서 §7 held 구간 피팅(손 속도 > 5 cm/s인 관측만)의 robust 비용 합을 계산하고, 최소가 되는 δ를 쓴다.
  - 비용–δ 곡선을 보고서에 그린다.
  - **[Claude 추가]** 이미지 캡처 시각과 robot state 시각 사이의 지연을 데이터에서 맞춘다.

---

## 5. P2 Forward kinematics

- **모델:** `assets/robot/g1_29dof_with_dex1.urdf`를 pinocchio로 읽는다. base는 `pelvis`에 고정하고 floating base는 쓰지 않는다.
- **입력:** `data.csv`의 `q_<joint>` 29개(이름이 URDF joint 이름과 같다). Dex1 손가락 prismatic joint는 아래 행정 사상으로 넣는다.
- **기준 좌표계 F:** `pelvis`. `summary.json`의 `wrist_pose_frame`과 같다.
- **손 좌표계 H_a:** `<side>_dex1_base_link`. 물체와의 상대 pose와 grasp는 모두 이 좌표계 기준이다.
- **그리퍼 중심 c_a:** 두 손가락 링크(`<side>_dex1_finger_link_1/2`) 원점의 중점이다. 연관 판정 거리와 CAD 폭 진단에만 쓴다.
- **Dex1 행정 사상:** 모터 q(rad) → 손가락 prismatic(m)
  - 식: `s = s_closed + (s_open − s_closed)·q/5.4`
  - 값: `configs/sim/mujoco_dex1.yaml`의 `dex1_stroke`(closed −0.020, open 0.0245)
  - 이 사상은 sim 값이다. 진단에만 쓰고 pose 추정에는 쓰지 않는다 (§15 C5).
- **검증 (hard):**
  - FK로 구한 `<side>_wrist_yaw_link`와 `<side>_dex1_base_link`의 pose를 `data.csv`의 `<side>_wrist_pos_*`, `<side>_wrist_rot_*`와 비교한다.
  - 둘 중 일치하는 링크를 찾는다. 기준은 전체 행 median 오차 ≤ 1 mm, ≤ 0.5°이다.
  - 둘 다 맞지 않으면 멈추고 오차를 보고한다. 일치한 링크 이름을 보고한다.

---

## 6. P3 태그 관측 입력 (`apriltag_head_offline.csv`)

P3 이미지 재검출은 실행하지 않는다. 각 trial의 `apriltag_head_offline.csv`가 오프라인 태그 관측 입력이다. 이 파일은 SSD에서 읽기만 한다.

- 파일은 head frame마다 한 행이며 열은 `camera, frame_sequence, capture_wall_time_us, capture_monotonic_time_ns, image_file, detection_count, detections_json`이다.
- `detections_json`의 각 항목은 `tag_id, object_id, size_m, p, q_wxyz, reproj_px, corners_px(4×2), detection_pass`를 가진다.
- 관측 시각은 `capture_monotonic_time_ns`이며 §4의 `t_img`와 같다.
- `corners_px`는 왼쪽 눈 head crop 640×480 기준이다. 2배 확대 검출의 좌표도 원래 crop 좌표로 복원되어 있다.
- corner 잔차는 `corners_px`를 관측값으로 쓴다. intrinsic과 왜곡은 `configs/perception/apriltag.yaml`의 `head_camera` 값을 쓴다.
- 단일 프레임 초기 pose는 기록된 `p`, `q_wxyz`(T_cam_tag, IPPE 해 1개)를 쓴다. 두 번째 해가 필요하면 저장된 corners로 `cv2.solvePnPGeneric(..., SOLVEPNP_IPPE_SQUARE)`를 푼다. 이 단계에서는 JPEG를 읽지 않는다.
- 보고: trial·물체별 검출 수, `detection_pass`별 비율, `reproj_px` p50·p90·max, `apriltag.csv`와 정확한 캡처 시각에서 짝지은 위치·회전 차 p50·p90.
- 실시간 `apriltag.csv`는 비교 통계만을 위해 유지한다. 이미지는 §9의 overlay 영상 3개를 만들 때만 읽는다.
- 기대 확인값: 101 trials, box 8,862건, parcel_orange 11,605건, tag 크기 0.050 m.

---

## 7. P4 grip 구간 분할 (팔마다)

Dex1 명령은 G1 bridge가 0.18 rad/tick로 ramp한 값이다(PDU1 grip bit: 닫기 목표 0, 열기 목표 5.4).

- **닫기 phase c_a(t):**
  - `dex1_<side>_cmd_q < 2.7`이면 닫기다.
  - 직전 5행이 모두 같은 판정일 때만 바꾼다(hysteresis). Graph Critic phase 규칙과 같다.
- **잡음 (held) 판정:**
  - `c_a = 1`이고, `dex1_<side>_q − dex1_<side>_cmd_q > 0.12` rad가 0.10 s 이상 지속된 구간이다(물체가 막아서 손가락이 멈춤).
  - 임계값은 `configs/hands/dex1_1.yaml` `contact_detection`과 같다.
  - `hand_json`의 `contact`와 일치율을 보고한다.
- **시점 정의**
  - 닫기 시작 `t_c`: c_a가 1로 바뀐 행
  - 잡기 확립 `t_e`: held 시작 + 0.20 s (손가락이 다 닫히는 정착 시간) **[Claude 추가: 0.20 s]**
  - 놓기 `t_r`: c_a가 0으로 바뀐 행
  - 놓기 종료 `t_s`: `t_r` + 0.50 s (물체가 내려앉는 시간) **[Claude 추가: 0.50 s]**
- **물체 연관**
  - `t_e`에서, §8 정적 추정으로 그리퍼 중심 c_a와 물체 CAD 표면 사이 최소 거리가 ≤ 0.03 m인 물체를 고른다. CAD 정점 기준이고, 여러 개면 가장 가까운 것을 고른다.
  - 해당 물체가 없으면 "빈 잡기"로 기록한다.
  - **[Claude 추가: 0.03 m]**
- **출력:** `<trial>/grasp_segments.json`. 팔, `t_c`, `t_e`, `t_r`, `t_s`, 연관 물체, 빈 잡기 여부를 담는다.

---

## 8. P5 물체 궤적 추정 (trial × 물체마다 하나의 최소제곱 문제)

### 8.1 구간 모델

물체 o의 시간축을 다음 구간으로 나눈다.

| 구간 | 기간 | 모델 | 미지수 |
|---|---|---|---|
| held(a, k) | [t_e, t_r] | T_F_obj(t) = T_F_Ha(q(t)) · Y_k (손과 강체) | Y_k ∈ SE(3) (손 좌표계에서 본 물체) |
| static(m) | 잡히지 않은 구간 | T_F_obj(t) = W_m (F에서 정지) | W_m ∈ SE(3) |
| transient | [t_c, t_e) 닫는 중, (t_r, t_s] 놓는 중 | 모델 없음. §8.4 보간 | — |
| motion | static 구간 안에서 §8.3으로 감지된 움직임 | 프레임별 관측으로 추정. §8.4 | 프레임별 |

- 같은 trial에서 물체가 여러 번 잡히면 held 구간이 여러 개(k = 1, 2, …)가 된다.
- static 구간은 held 구간과 transient 구간으로 나뉜다.
- **가정:** 정적 물체는 pelvis 좌표계 F에서 정지해 있다. 즉 서 있는 동안 pelvis가 world에서 움직이지 않는다고 본다.
  - 이 가정을 확인하기 위해 trial마다 IMU `base_quat`의 roll·pitch·yaw 변화 범위(max − min, °)를 보고한다.
  - 정적 구간 잔차가 큰 trial을 이 값과 나란히 적는다.

### 8.2 관측 잔차 (corner 재투영, pixel)

head 이미지 관측 i(시각 t, tag of o)에 대해 다음을 계산한다.

$$\hat x_{i,k}=\pi_{K,d}\Big(T_{cam\,F}(t)\;T_{F\,obj}(t)\;T_{obj\,tag}\;X_k\Big),\qquad r_{i,k}=\hat x_{i,k}-x^{obs}_{i,k},\quad k=1..4$$

- 카메라 pose: T_F_cam(t) = FK_F_parent(q(t)) · T_parent_cam (§2)
- X_k: 태그 corner 4개(±s/2, IPPE 순서), π는 OpenCV `projectPoints`(왜곡 포함)
- corner 잔차를 쓰기 때문에 IPPE 평면 모호성이 비용에서 자동으로 해소된다.
- **robust loss:** Cauchy, f_scale = 1.5 px **[Claude 추가]**
- **연속성 prior (soft):**
  - 잡기 확립: W_prev ≈ T_F_Ha(t_e)·Y_k. 위치 σ 5 mm, 회전 σ 3°
  - 놓기 종료: W_next ≈ T_F_Ha(t_r)·Y_k. 위치 σ 10 mm, 회전 σ 5°. 놓을 때 물체가 내려앉는 것을 허용하기 위해 더 넓다.
  - 이 prior로 관측이 없는 구간도 앞뒤 구간과 이어진다.
  - **[Claude 추가: σ 값]**
- **매개변수화와 풀이**
  - 각 SE(3) 미지수는 초기값 T₀에 대한 국소 섭동 ξ ∈ R⁶으로 둔다: T = T₀·exp(ξ^).
  - 풀이는 `scipy.optimize.least_squares(method="trf", loss="cauchy", f_scale=1.5, x_scale="jac")`이다.
- **초기값**
  - static: 구간 안 단일 프레임 IPPE pose(두 해 중 재투영이 낮은 쪽)를 F로 옮긴 값의 robust 평균(위치는 median, 회전은 chordal L1 평균)
  - held: 같은 방식으로 T_F_Ha(t)⁻¹·T_F_obj,ippe(t)의 robust 평균
  - 관측이 없는 구간은 연속성 prior가 가리키는 값에서 시작한다.
- **outlier:** 1차 풀이 후 재투영 RMS > 4 px인 관측을 outlier로 표시하고 빼서 한 번 다시 푼다. outlier 비율을 보고한다.

### 8.3 정적 구간 안의 움직임 감지 (밀리거나 넘어짐)

- static 구간 피팅 후, 프레임별 IPPE pose와 W_m의 차이(위치·회전)를 시간순으로 본다.
- 연속 5개 이상의 관측이 8 mm 또는 4°를 넘으면 그 구간을 motion으로 떼어낸다. 앞뒤는 별도의 static 구간(W_m, W_m+1)으로 나누고 다시 푼다.
- **[Claude 추가: 5개, 8 mm, 4°]**
- trial별 motion 구간 수와 길이를 보고한다.

### 8.4 프레임별 pose 생성 (data.csv 행 시각마다)

- **held:** T_F_Ha(q(t_row))·Y_k
- **static:** W_m
- **motion:** 그 구간의 관측 프레임마다 corner 재투영 최소화로 단일 프레임 pose를 구한다(IPPE 두 해에서 출발해 낮은 쪽). 그 뒤 행 시각으로 SE(3) 측지 보간한다(위치 선형, 회전 slerp).
- **transient:** 앞 구간 끝 pose와 뒤 구간 시작 pose 사이를 시간에 비례해 SE(3) 측지 보간한다.
  - 닫는 중이면 앞은 static, 뒤는 held(t_e)다.
  - 놓는 중이면 앞은 held(t_r), 뒤는 static이다.
- **불확실도**
  - 피팅의 (JᵀJ)⁻¹ × (잔차 분산)으로 각 미지수의 공분산을 구한다.
  - 프레임별로 위치 std(mm)와 회전 std(°)를 전파한다. FK 오차는 포함하지 않는다.
  - motion·transient 구간은 가장 가까운 관측까지의 시간 `gap_s`도 적는다.
- **물체가 trial 전체에서 한 번도 관측되지 않으면** 그 trial의 그 물체는 `valid=0`이다. 그 trial은 그래프에서 빠진다(§11). 목록을 보고한다.

### 8.5 출력 `<trial>/objects_pose.csv` (data.csv와 행 수·순서 같음)

```
row, t_row_ns, row_valid,
<side>_hand_px, py, pz, qw, qx, qy, qz          # T_F_Ha, side ∈ {left, right}
<side>_grip_q, <side>_grip_cmd_q, <side>_phase, <side>_held_object   # 빈 문자열 = 없음
<o>_valid, <o>_px, py, pz, qw, qx, qy, qz,     # T_F_obj
<o>_source,                                     # held_left | held_right | static | motion | transient
<o>_segment_id, <o>_pos_std_mm, <o>_rot_std_deg, <o>_gap_s
```

- 쿼터니언 순서는 wxyz이고 w ≥ 0이다. 좌표계는 F = pelvis, 단위는 m다.
- 별도로 `<trial>/object_fit.json`을 둔다: 구간 목록, Y_k·W_m 값과 공분산, 구간별 관측 수·inlier 수·재투영 RMS.

---

## 9. P6 정확도 검증 (보고만)

1. **블록 hold-out**
   - 각 trial·물체의 관측을 1 s 블록으로 나누고, 5번째 블록마다 하나씩 빼고 §8을 다시 푼다.
   - 뺀 관측에 대한 예측 corner 재투영 오차 p50·p90(px)을 구한다.
   - 단일 프레임 IPPE pose와의 위치 차 p50·p90(mm)과 회전 차 p50·p90(°)도 구한다.
   - 출처별(held, static, motion)로 나눈다.
   - 최종 결과는 전체 관측으로 푼 값이다.
2. **CAD 진단**
   - 잡은 폭: held 구간마다 Y_k로 둔 CAD에서, 그리퍼 중심을 지나고 손가락 닫힘 축(URDF finger prismatic 축) 방향인 직선이 mesh와 만나는 두 점 사이 거리를 구한다(trimesh ray). 측정 손가락 간격(§5 사상)과의 차(mm)를 보고한다.
   - 지지면 일관성: static 구간마다 CAD 최저점의 F z 높이를 구한다. 물체별로 trial 내·trial 간 분포를 보고한다.
3. **overlay 영상 3개**
   - 대상 trial: 길이 최소·중앙·최대인 trial 각 1개
   - head 왼쪽 눈 이미지에 다음을 그린다.
     - 추정 pose로 투영한 CAD 정점(물체별 색)
     - 물체 좌표축
     - 검출 corner
     - `<o>_source` 글자
   - 10 fps mp4로 `report/overlay_<trial>.mp4`에 저장한다.
4. **요약 표 (trial별 한 줄)**
   - 길이(s), head 관측 수(물체별), outlier 비율, 재투영 RMS
   - 출처별 프레임 비율
   - 위치 std p90, `gap_s` 최대
   - held 구간 수, 빈 잡기 수, motion 구간 수
   - IMU 회전 변화 범위

---

## 10. P7 그래프 상태 (행마다, objects_pose.csv에서)

물체 o ∈ {box, parcel_orange}, 팔 a ∈ {left, right}. 물체–물체 쌍은 `object_pairs`의 [box, parcel_orange] 하나다.

### 10.1 component (사용자 BOOST 설계: 물체→손, 물체–물체 상대 좌표계)

| # | component | 값 | 거리 d_c |
|---|---|---|---|
| 1–2 | 그리퍼 a | Dex1 측정 q (rad) | \|Δq\| |
| 3–10 | 물체 o 좌표계에서 본 손 a (4쌍 × 위치·회전) | p = R_oᵀ(p_Ha − p_o), R = R_oᵀR_Ha | 위치 L2(m), 회전 측지각(rad) |
| 11–12 | box 좌표계에서 본 parcel_orange (위치·회전) | p = R_boxᵀ(p_parcel − p_box), R = R_boxᵀR_parcel | 위치 L2, 회전 측지각 |

- F(pelvis) 기준 절대 손 pose와 절대 물체 pose는 component에서 뺀다. 같은 손–물체 관계면 물체가 다른 곳에 있어도 이어지게 하려는 것이다 (§15 C1).
- **축대칭 물체 정규화 (`symmetry.type = axial`):**
  - 기준 물체 o가 축 k를 가지면, 상대 위치 p를 k 축 둘레로 −φ 회전해 k에 수직인 성분이 기준 x축 위에 오게 한다. 이때 φ = atan2(e₂·p, e₁·p)이고, (e₁, e₂)는 k에 수직인 고정 정규직교 기저다.
  - 같은 회전을 상대 회전 R에도 앞에서 곱한다.
  - 대상 물체가 축대칭이면, 회전 거리는 그 물체 대칭축 방향 사이의 각으로 계산한다.
  - 이번 두 물체는 모두 `symmetry: none`이므로 이 정규화는 실행되지 않는다. 코드와 단위 테스트만 둔다.
- **이웃 공간 특징 ō:**
  - 이어 붙이는 값: 위 component의 [위치 3, 회전 r6(행렬 앞 두 열) 6, 그리퍼 1]
  - 그 뒤 전체 노드에서 구한 차원별 μ, σ로 표준화한다. 차원은 2 + 9·(2·물체 수 + 물체 쌍 수) = 2 + 9·(4 + 1) = 47이다.
- **속도:** ō는 이웃 판정용이라 자세만 쓴다. 정책 입력에 필요한 1행 차분 속도(손, 물체, 그리퍼)는 이번 범위 밖이다. `objects_pose.csv`에서 바로 만들 수 있다.
- **phase:** c_a는 §7 값을 쓴다. 노드에 저장하고 보고에 쓴다. 간선 조건에는 넣지 않는다(그리퍼 q component가 구분한다).

### 10.2 노드, 반경, 브릿지, 비용 (Graph Critic v3 레시피 그대로)

구현 참조:
- `/home/yjw/graphcritic/experiments/v21b_local_rate_graph.py`: 블록 판정, 조기 기각, CSR, Dijkstra
- 로컬 `v2.1gf` 브랜치의 `experiments/v21gf_*`: 행 비용, 후보표, τ, κ. 없으면 아래 식대로 새로 구현한다.
- graphcritic repo는 수정하지 않는다. 필요한 함수는 BOOST `boost/graph/`에 옮겨 쓴다.

- **노드:** 각 trial의 `row_valid` 행 중 0, 5, 10, … 번째 행과 마지막 행. 마지막 행은 goal 노드다.
- **goal:** 모든 trial을 성공으로 보고 마지막 유효 행을 goal로 둔다(사용자 결정).
- **국소 이동량:** δ_{i,c} = d_c(x_i, x_{i⁺}). i⁺는 같은 trial의 다음 노드(5행 뒤)다. 끝 노드는 이전 노드를 쓴다.
- **반경**

$$r_{i,c}=\max\Big(\varepsilon_c,\ \tfrac1M\sum_{k\in N_M(i)}\delta_{k,c}\Big),\quad M=16$$

  - N_M(i)는 ō 공간에서 자기 자신을 뺀 최근접 16 노드다(KD-tree).
  - ε: 위치 3 mm, 회전 3°, 그리퍼 0.24 rad
  - 그리퍼 ε 0.24 rad는 §5 행정 사상으로 약 2 mm에 해당한다 **[Claude 추가]**.
- **브릿지:** 같은 trial의 연속 노드 쌍을 제외한 모든 쌍 (i, j)에 대해, ∀c: d_c(x_i, x_j) ≤ min(r_{i,c}, r_{j,c})이면 브릿지다.
  - 모든 쌍을 정확히 판정한다. 512노드 블록 × 전체, 상삼각만 본다.
  - 조기 기각 순서: 11 → 3, 5, 7, 9(손–물체 위치) → 1–2 → 12 → 4, 6, 8, 10
  - 블록당 메모리는 1 GB 이하로 둔다.
- **간선:** 시간 간선 i → i⁺ (가중치 5)와 브릿지 양방향(가중치 5)
- **비용**
  - 노드 비용 C(v): 모든 goal 노드를 비용 0 super-goal에 묶고, 역방향 그래프에서 Dijkstra를 한 번 돌린다(scipy.sparse.csgraph).
  - 행 비용: C(t) = min(g_d − t, C(v⁺(t)) + f(v⁺(t)) − t). v⁺(t)는 t 이후 첫 노드, f는 노드의 행 번호다. goal 이후 행은 0이다.
- **후보표·τ·κ (v3 §3 그대로)**
  - 후보 𝒥 = { j : j+5가 같은 trial에 있고 C(j+5) < ∞ }
  - τ = (표본 5,000행의 "다른 trial 중 16번째 이웃 거리"의 p90). 표본은 seed 0이다.
  - κ = median_t 5 / ‖ō_{t+5} − ō_t‖

### 10.3 검사 (hard)

- seed 0으로 고른 노드 500개 부분집합에서, 블록 판정 결과와 단순 이중 루프 결과의 간선 집합이 같아야 한다.
- 모든 브릿지에서 ρ = max_c d_c / min(r_i, r_j) ≤ 1을 다시 계산해 확인한다.
- 모든 행에서 C ≤ C_own(= g_d − t)이고 유한해야 한다.

### 10.4 비교용 그래프 B (보고만, 학습에 쓰지 않음) — [Claude 추가]

- 10.1에 F 기준 절대 component를 더한 것이다(Graph Critic v3 원형과 같은 구성).
  - 손 a: 위치, 회전
  - 물체 o: 위치, 회전(축대칭이면 축 각)
- 같은 규칙으로 브릿지 수와 C 통계만 계산해, 상대 좌표계가 브릿지를 얼마나 늘리는지 보인다.

### 10.5 출력 `derived/prep_v1/graph/`

- `nodes.npz`: trial, 행, ō, phase, held_object
- `radii.npy`, `edges_csr.npz`
- `cost_rows.npy`: trial별 행 비용, `row_valid`와 정렬
- `candidates.npz`, `tau_kappa.json`
- `features_mu_sigma.npz`
- `graph_B_stats.json`

---

## 11. 그래프 보고 항목

- 노드 수, trial 수(제외된 trial과 이유)
- 브릿지 수: 같은 trial 대 다른 trial
- 기각된 쌍이 처음 걸린 component 분포, 채택된 브릿지에서 ρ를 정한 component 분포
- 성분별 r 분포 p10·p50·p90, ε 바닥에 걸린 비율
- C < C_own 노드 비율, 단축량 p50·p90(행), C_start / trial 길이 중앙값
- phase가 다른 노드를 잇는 브릿지 수, held_object가 다른 노드를 잇는 브릿지 수
- **다른 trial을 잇는 브릿지 양 끝의 F 기준 물체 위치 차 p50·p90(mm), 물체별**
  - 물체 pose가 달라도 이어지는지 보여 주는 BOOST 핵심 수치다.
- 그래프 B와 나란히: 브릿지 수, C < C_own 비율, 단축량
- τ, κ 값

---

## 12. 실행 순서와 resume 규칙

1. §1 동기화·SSD 데이터 확인
2. §2 입력 설정 작성과 입력 확인
3. `prep` 환경 추가와 구현
4. 단위 테스트
   - IPPE·투영: 합성 태그 이미지로 corner 재투영 피팅이 위치 1 mm, 회전 0.5° 안에 들어오는지
   - FK 검증 함수
   - 축대칭 정규화 불변성: 축 둘레로 임의 회전해도 d_c가 같은지
   - 그래프 정확성(소규모 합성)
5. commit
6. P0 → P1(δ 탐색 포함) → P2 → P4 → P5 → P6 → P7(그래프 A, B) → 보고서. P3 이미지 재검출은 건너뛰고 §6의 offline CSV 관측을 사용한다.

**resume 규칙**
- 각 단계는 내장 디스크 산출물과 `<stage>.done.json`을 남긴다. done 기록에는 `inputs_manifest.json`의 trial 입력 SHA-256, 설정 hash, 코드 commit을 기록한다.
- 완료 판정은 `<stage>.done.json`과 해당 단계 산출물이 모두 있고, manifest의 trial 입력 파일 SHA-256(특히 `apriltag_head_offline.csv`) 및 설정 hash가 현재 입력과 일치하는 것이다.
- done 기록의 코드 commit은 이력용이며 완료 판정에서 비교하지 않는다. 코드가 바뀌어도 입력 파일 hash와 설정 hash가 같고 산출물이 있으면 끝난 단계는 건너뛴다.
- 이미 끝난 단계와 산출물을 지우거나 덮어쓰지 않는다. 입력 파일 hash 또는 설정 hash가 바뀌어 재계산해야 하면 `prep_v2/`처럼 새 폴더에 쓴다.
- δ(§4)는 전체 trial에 한 번 정하고 `delta.json`에 고정한다. 이후 단계는 이 값을 읽는다.

**보고서**
- 위치: `derived/prep_v1/report/report.md`와 repo `docs/reports/boost_object_pose_graph_v1.md`(같은 내용)
- 내용: §3·§6·§9·§11 표, δ 곡선, overlay 영상 경로, 단계별 wall time·최대 PSS·종료 코드, commit 목록, push 명령
- 해석 없이 수치만 적는다. 통계 검정은 하지 않는다.

---

## 13. Commit / push

- 의미 단위로 commit한다. 예:
  1. 입력 설정·prep 환경
  2. 태그 재검출·FK
  3. 궤적 추정
  4. 검증
  5. 그래프
  6. 보고서
- push하지 않는다. 산출물 데이터는 commit하지 않는다.

```bash
# 노트북
cd /home/yjw/BOOST && git status -sb && git log --oneline origin/apriltag..graph-prep && git push -u origin graph-prep
```

---

## 14. 실행 규모

- 전처리: SSD의 trial 전체(기대 101) × 1회 (P0–P6). head 전 프레임 재검출과 trial별 최소제곱이다.
- δ 탐색: 33개 값. held 구간만 다시 피팅한다.
- hold-out 검증: trial·물체마다 1회 추가 피팅
- 그래프: A 1개(학습용), B 1개(통계만)
- overlay 영상: 3개

---

## 15. 확인 필요 (Claude가 정한 기본값)

| # | 항목 | 기본값 | 대안 |
|---|---|---|---|
| C1 | 그래프 component | BOOST 상대 좌표계(물체→손, 물체–물체, 그리퍼)만. 절대 손·물체 pose 제외. v3 원형 구성은 그래프 B로 통계만 | v3 원형(절대 + 상대)을 학습용으로 |
| C2 | 정적 물체 기준 | pelvis 좌표계에서 정지로 가정. IMU 변화와 잔차로 확인 | world 추정(odometry 없음) |
| C3 | 손목 카메라 | 이번에는 쓰지 않음 (검출 수만 보고) | 손목 extrinsic과 G1–Thor 시계 동기를 주면 관측에 추가 |
| C4 | 시간 오프셋 δ | 전체 공통 상수 1개를 held 구간 잔차로 grid 탐색 | 0으로 고정, trial별 추정 |
| C5 | Dex1 행정 사상 | sim `dex1_stroke` 선형 사상. 진단과 그리퍼 ε 환산에만 사용 | 실측 사상 |
| C6 | 구간 상수 | 확립 +0.20 s, 놓기 +0.50 s, 연관 3 cm, 연속성 σ 5 mm/3°·10 mm/5°, Cauchy 1.5 px, outlier 4 px, 움직임 감지 5개·8 mm·4° | 값 조정 |
| C7 | 그리퍼 ε | 0.24 rad | 다른 값 |
| C8 | 이름 | 브랜치 `graph-prep`, 환경 `prep`, 산출물 `prep_v1` | — |
| C9 | CAD 사용 범위 | T_obj_tag(물체 좌표계), 축대칭 정의, 연관 거리, 잡은 폭·지지면 진단, overlay. 테이블 접촉 같은 물리 제약은 최적화에 넣지 않음 | 지지면 제약을 피팅에 추가 |
