# BOOST gray sim — head camera calibration

## 결과

| 항목 | 값 |
|---|---:|
| 선택 프레임 | 60 (fit 45, validation 15) |
| 시작점 9개 중 최종 해 채택에 사용 | 완료된 시작점 1개만 사용 (사용자 지시, 시작점 2 단독 재실행) |
| 선택된 시작점 | 2 |
| `J_native` (px) | 6.263639 |
| `J_remap0` (px) | 6.382636 |
| `J_fit` (px) | 4.492074 |
| `J_val` (px) | 4.745123 |
| `map_outside_count` | 0 |

### 시작점별 최종 J

| 시도 | 시작점 | 종료 J (px) | 평가 수 | 종료 θ |
|---|---:|---:|---:|---|
| 이전 실행 기록 | 1 | 4.63727 | 444 | 로그 미출력 |
| 이전 실행 기록 | 2 | 4.49207 | 1539 | 로그 미출력 |
| 사용자 지시 재실행 | 2 | 4.4920737 | 1539 | `[-0.0097687132, -0.0461480774, -0.0555438356, -0.0182762299, -0.0486088616, -0.0364755982]` |

이전 두 완료 시작점은 종료 θ가 로그에 없어 직접 해로 사용할 수 없었다. 시작점 2의 seed 0 초기값을 복원해 Powell을 한 번 실행했고, 새 J는 이전 기록의 4.49207 px와 일치했다. 따라서 시작점 9개 중 시작점 2의 재실행 해 1개만 최종 해로 채택했다. 이전 실행은 시작점 1·2가 완료됐고 시작점 3은 미완료 상태로 중단됐다.

### 채택된 카메라 오프셋

| 표현 | x | y | z |
|---|---:|---:|---:|
| Δp (m) | -0.0097687 | -0.0461481 | -0.0555438 |
| Δp (mm) | -9.7687 | -46.1481 | -55.5438 |
| Δr rotvec (rad) | -0.0182762 | -0.0486089 | -0.0364756 |
| Δr (°) | -1.0472 | -2.7851 | -2.0899 |

저장 파일: `/home/yjw/data/boost/derived/prep_gray_v1/policy_v3/head_cam_calib.json`

시작점별 즉시 기록: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/head_cam_calib/starts.json`

### Overlay 미리보기

빨강은 원래 pose, 초록은 보정 pose의 로봇 윤곽이다. 전체 검증 overlay 15장은 아래 경로에 있다.

- phase 0: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/head_cam_calib/overlay_path_wrist_experiment_008_16.png`
- phase 1: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/head_cam_calib/overlay_path_wrist_experiment_015_196.png`
- phase 2: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/head_cam_calib/overlay_path_wrist_experiment_011_395.png`

![phase 0 overlay](</media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/head_cam_calib/overlay_path_wrist_experiment_008_16.png>)

![phase 1 overlay](</media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/head_cam_calib/overlay_path_wrist_experiment_015_196.png>)

![phase 2 overlay](</media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/head_cam_calib/overlay_path_wrist_experiment_011_395.png>)

## 확인 결과

| 검사 | 결과 | 세부값 |
|---|---|---|
| C0 remap 투영 | pass | 예상 `[438.0253, 244.4332]` px; 렌더 centroid `[438.0000, 244.7083]` px; 최대 축 오차 0.2752 px (허용 1 px); remap 밖 픽셀 0 |
| C1 `none` 경로 | pass | 변경 전 대비 최대 byte 차 0 (허용 0) |
| C2 calibration 경로 | pass | `path_wrist_experiment_008`, row 16; 재계산 J 4.500629 px, stage J 4.500629 px, 차 0 px (허용 0.5 px); remap 밖 픽셀 0 |

## 변경 사항

- `head_camera_model.py`: 명세의 ChArUco K/dist, 넓은 pinhole 카메라, remap, signature 확인, calibrated/none renderer를 추가했다.
- `head_cam_calib.py`: 정지 프레임 선택, 실측 윤곽 거리변환, robot-only segmentation, Powell 보정, C0, overlay 생성과 C1/C2를 추가했다. 시작점 완료 때마다 θ/J/nfev를 `starts.json`에 원자적으로 기록한다.
- `sim_eval_v2_common.py`: gray compile model에만 넓은 카메라를 임시 XML로 추가하고 offscreen buffer를 확장한다.
- `gc_walk_gray_client.py`, `gc_walk_client.py`: gray client의 `--head-cam-calib {auto,none,PATH}`를 연결하고 v3 condition, diag, diag-phase, phase panel과 결과 metadata에 적용한다.
- `v3_gap_diag.py`: 독립 진단도 같은 calibrated head frame과 metadata를 사용한다.

## 재개 기록 및 부록

- 최적화 시작 전 stdout에는 완료된 시작점 1·2의 J/nfev만 있었고 종료 θ는 없었다. 시작점 3은 미완료였다. 과거 기록은 시작점 1: J=4.63727, nfev=444; 시작점 2: J=4.49207, nfev=1539이다.
- 60개 프레임 선택 결과는 이전 프로세스 메모리에만 있었고 파일로 저장되지 않았다. 같은 입력과 seed 0으로 결정적 선택을 복원해 이번 보정을 진행했다. 현재 선택 목록은 calibration JSON에 보존했다. C1/C2는 그 저장된 목록을 읽어 검증 프레임을 직접 불러오며 선택 단계를 재실행하지 않는다.
- 첫 구현에서 Powell 목적함수 평가마다 wide camera pose를 적용하지 않아 J가 θ에 반응하지 않았다. objective에 pose 업데이트를 연결한 뒤 재실행했다.
- 최초 C0에서 K 비교 허용오차가 명세의 소수점 반올림 값과 맞지 않았다. yaml 원값과 명세 값 비교에 `1e-4` 허용오차를 적용해 통과했다.
- C2에서 client의 segmentation renderer 활성화를 보완했다. 추가로 검증 입력은 저장된 선택 결과에서 직접 읽도록 변경했다.
- 문법 확인: `py_compile` 통과. 별도 테스트 suite는 실행하지 않았다.
- 보정 프로세스는 프로세스 1개, thread 제한 1, 실행 시점 `MemAvailable`의 80% MemoryMax로 실행했다. 실행 중이던 사용자 sim에는 연결하거나 신호를 보내지 않았다.

## Commit

이 보고서와 구현은 `gray-abs-v1`에 commit한다. Push는 하지 않는다.

## CLI

```bash
# 노트북 (/home/yjw/BOOST) — push
cd /home/yjw/BOOST && git push origin gray-abs-v1
```

```bash
# 노트북 (/home/yjw/BOOST) — sim과 client 모두 다시 띄움 (카메라 추가로 모델이 바뀜)
bash scripts/run_gc_walk_eval.sh sim-gray --seed 0 --parcel-ref median --table-dz <권장값> --grasp-assist on
bash scripts/run_gc_walk_eval.sh client-gray --policy gc_v3 --head-cam-calib auto
#   시작 자세에서 F5 → 콘솔: diag-phase --label headcal → run
```
