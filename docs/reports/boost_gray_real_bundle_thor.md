# BOOST gray real 번들 및 Thor 검증

2026-12-11 KST · `gray-abs-v1` · BC 및 GC abs EMA 100k

## 입력과 번들

- `transfer.sha256` 검사 통과. 학습 산출물 14개와 임베딩 104개, 총 118개가 일치했다.
- `grip_close_threshold_rad`는 **4.60248959064 rad**다. `/home/url/data/boost/boost_gray_analysis/prep_gray_v1/grasp_rule/summary.json`의 trial별 오른손 Dex1 θ 중앙값을 사용했다.
- 번들은 `/home/url/data/boost/boost_eval_in_gray`에 저장했다. manifest 대상 파일 14개의 SHA256 재검증을 통과했다.
- `jpegtran`은 `/home/url/data/boost/boost_eval_in/preflight_tools/local/usr/bin/jpegtran`을 사용했다.

## R1·R2 학습 행 검증

캐시된 Theia pooled feature로 상태를 다시 만들었다. 통과 기준은 상태 최대 차이 1e-5, BC 출력 최대 차이 1e-5, GC abs `T_goal` 원소 최대 차이 1e-6이다.

| Trial | Global row | 상태 최대 차이 | BC 출력 최대 차이 (rad) | GC abs T_goal 최대 차이 |
| --- | ---: | ---: | ---: | ---: |
| `path_wrist_experiment_012` | 2712 | 2.98023224e-06 | 3.7252903e-08 | 3.89336858e-08 |
| `path_wrist_experiment_029` | 8107 | 2.86102295e-06 | 5.96046448e-08 | 3.12513195e-08 |
| `path_wrist_experiment_059` | 13824 | 1.54972076e-06 | 4.47034836e-08 | 7.35528921e-08 |
| `path_wrist_experiment_092` | 19427 | 1.66893005e-06 | 2.98023224e-08 | 1.13543262e-08 |

## R7 체크포인트 검증

| 정책 | 카메라 특징 shape | 출력 shape | 출력 전부 유한 | 결과 |
| --- | --- | --- | --- | --- |
| BC | `(128,)` | `(8,)` | 예 | 통과 |
| GC abs | `(128,)` | `(10,)` | 예 | 통과 |

## B3 held-out 기록 데이터 검증

상태 차이 기준은 0.05다. BC 기준은 팔 0.005 rad와 그립 0.01 rad다. GC abs 기준은 목표 위치 1 mm와 회전 0.5°다. GC abs 그립 차이는 수치만 기록했다.

### BC

| Trial | Global row | max_state | Head PCA 최대 | Right wrist PCA 최대 | 고유수용 최대 | 팔 차이 (rad) | 그립 차이 (rad) | training_jpeg_sha256_match (head / wrist) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `path_wrist_experiment_024` | 6540 | 0.00998574495 | 0.00998574495 | 0.00546562672 | 0 | 0.000126719475 | 1.90734863e-06 | true / true |
| `path_wrist_experiment_039` | 10168 | 0.0113223195 | 0.0113223195 | 0.00884151459 | 0 | 0.000100374222 | 1.28746033e-05 | true / true |
| `path_wrist_experiment_076` | 16654 | 0.00900194049 | 0.00900194049 | 0.00801044703 | 0 | 5.08725643e-05 | 4.76837158e-07 | true / true |
| `path_wrist_experiment_106` | 21736 | 0.0101828277 | 0.0101828277 | 0.00647544861 | 0 | 6.03795052e-05 | 3.09944153e-05 | true / true |

### GC abs

| Trial | Global row | max_state | Head PCA 최대 | Right wrist PCA 최대 | 고유수용 최대 | 목표 위치 (mm) | 목표 회전 (°) | 그립 차이 (rad) | training_jpeg_sha256_match (head / wrist) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `path_wrist_experiment_024` | 6540 | 0.00998574495 | 0.00998574495 | 0.00546562672 | 0 | 0.0202626221 | 0.00611639932 | 0.00138044357 | true / true |
| `path_wrist_experiment_039` | 10168 | 0.0113223195 | 0.0113223195 | 0.00884151459 | 0 | 0.0616983317 | 0.00974734614 | 0.000702142715 | true / true |
| `path_wrist_experiment_076` | 16654 | 0.00900194049 | 0.00900194049 | 0.00801044703 | 0 | 0.0998539253 | 0.0213619351 | 7.15255737e-05 | true / true |
| `path_wrist_experiment_106` | 21736 | 0.0101828277 | 0.0101828277 | 0.00647544861 | 0 | 0.137823886 | 0.0173877179 | 0.00119447708 | true / true |

BC와 GC abs 모두 4행이 통과했다.

## 코드 수정과 패키지

- 번들 생성기가 Thor의 미회전 head JPEG를 `jpegtran -rotate 180 -perfect -copy all`로 변환한 바이트에서 학습 이미지 해시를 계산하도록 수정했다. 기록 검증에서 head와 right wrist JPEG 해시가 4행 모두 일치했다.
- 번들 생성·검증에는 Thor의 기존 Python 패키지를 사용했다.
- 원본 로그와 행별 JSON은 `/home/url/data/boost/gray_real_bundle_validation.tUufG6`에 저장했다.
