# BOOST gray policy 진단 v1

## 요약

| 데이터셋 | 정책 | 닫힘 발생 trial 비율 | 첫 닫힘−t_c p50 (s) | 접근 하강 부호 일치율 | 놓은 뒤 방향 cosine p50 | 이미지 128 제거 변화 | parcel 유무 변화 p50 | 변화/실측 5행 기준 p50 |
|---|---|---|---|---|---|---|---|---|
| gray | bc | 1.0000 | -0.0602 | 0.3611 | 0.8524 | 0.0272 | 0.0287 | 0.5169 |
| gray | gc_abs | 1.0000 | -0.2299 | 0.7361 | 0.7884 | 25.0131 | 11.2463 | 1.3941 |
| orange | bc | 1.0000 | -0.0894 | 0.6848 | 0.8303 | — | — | — |
| orange | gc_v2 | 1.0000 | -0.2615 | 0.8000 | 0.8736 | — | — | — |

## D0 데이터 통계

### gray · 104 trials

| 지표 | p10 | p50 | p90 | trial 수 |
|---|---|---|---|---|
| pre_grasp_duration_s | 1.5641 | 2.3401 | 3.8284 | 103 |
| grasp_duration_s | 1.4600 | 1.8201 | 4.4119 | 103 |
| post_release_duration_s | 0.9399 | 1.4001 | 2.6600 | 103 |
| o | 5.4000 | 5.4000 | 5.4000 | 104 |
| m | 1.1316 | 3.8122 | 3.9781 | 104 |
| s | 1.4219 | 1.5878 | 4.2684 | 104 |
| theta | 3.2636 | 4.6025 | 4.6848 | 103 |
| closed_ratio | 0.2828 | 0.3448 | 0.4218 | 103 |
| return_ratio | 0.3538 | 0.5340 | 0.7899 | 103 |
| post_release_path_mm | 170.3456 | 237.1306 | 293.6940 | 103 |
| pre_grasp_z_change_mm | -37.2976 | -21.3157 | -1.3296 | 103 |

학습 grip 정규화 분포: {"count": 20474, "p10": -1.0417153596878048, "p50": 0.6878882050514221, "p90": 0.6878882050514221}

학습 grip 모드 비율/미정 θ 행 수: {"closed": 0.361983964941985, "intermediate": 0.05437976196404561, "open": 0.5836362730939694, "undefined_theta": 393}

### orange · 101 trials

| 지표 | p10 | p50 | p90 | trial 수 |
|---|---|---|---|---|
| pre_grasp_duration_s | 3.5794 | 4.4392 | 6.0998 | 101 |
| grasp_duration_s | 2.7997 | 3.8798 | 5.3207 | 101 |
| post_release_duration_s | 1.0599 | 1.4600 | 2.5801 | 101 |
| o | 5.4000 | 5.4000 | 5.4000 | 101 |
| m | 0.0000 | 0.2478 | 1.6839 | 101 |
| s | 3.7161 | 5.1522 | 5.4000 | 101 |
| theta | 2.7000 | 2.7000 | 2.7000 | 101 |
| closed_ratio | 0.3248 | 0.3935 | 0.4735 | 101 |
| return_ratio | 0.4041 | 0.7106 | 1.1673 | 101 |
| post_release_path_mm | 234.5435 | 313.0171 | 524.7955 | 101 |
| pre_grasp_z_change_mm | -38.6798 | -20.7277 | -1.2516 | 101 |

학습 grip 정규화 분포: {"count": 31464, "p10": -1.5026684284210206, "p50": 0.8678638339042664, "p90": 0.8678638339042664}

학습 grip 모드 비율/미정 θ 행 수: {"closed": 0.4012840071192474, "intermediate": 0.0863208746503941, "open": 0.5123951182303585, "undefined_theta": 0}

평균 xyz/grip 곡선: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/d0_mean_curves.svg`

## D1 Teacher-forced 재현

| 데이터셋 | subset | 정책 | 행 | 닫힘 trial 비율 | 닫힘−t_c p50 s | 열림−t_r p50 s | 접근 하강 일치율 | 하강 판정 행 | 놓은 뒤 cosine p50 | IK 실패 |
|---|---|---|---|---|---|---|---|---|---|---|
| gray | held-out | bc | 378 | 1.0000 | -0.0602 | -0.0399 | 0.3611 | 72 | 0.8524 | 0 |
| gray | held-out | gc_abs | 378 | 1.0000 | -0.2299 | -0.1802 | 0.7361 | 72 | 0.7884 | 0 |
| gray | train | bc | 134 | 1.0000 | -0.0600 | -0.0299 | 0.2424 | 33 | 0.8814 | 0 |
| gray | train | gc_abs | 134 | 1.0000 | -0.2799 | -0.2397 | 0.6970 | 33 | 0.9024 | 0 |
| orange | held-out | bc | 710 | 1.0000 | -0.0894 | -0.0404 | 0.6848 | 165 | 0.8303 | 0 |
| orange | held-out | gc_v2 | 710 | 1.0000 | -0.2615 | -0.2103 | 0.8000 | 165 | 0.8736 | 35 |

### phase별 손 이동 방향 cosine

| 데이터셋 | subset | 정책 | phase | 행 | p50 | p90 |
|---|---|---|---|---|---|---|
| gray | held-out | bc | 0 | 148 | 0.4033 | 0.9369 |
| gray | held-out | bc | 1 | 128 | 0.7495 | 0.9815 |
| gray | held-out | bc | 2 | 102 | 0.8524 | 0.9892 |
| gray | held-out | gc_abs | 0 | 148 | 0.5477 | 0.9547 |
| gray | held-out | gc_abs | 1 | 128 | 0.8764 | 0.9855 |
| gray | held-out | gc_abs | 2 | 102 | 0.7884 | 0.9765 |
| gray | train | bc | 0 | 61 | 0.4751 | 0.8868 |
| gray | train | bc | 1 | 44 | 0.8767 | 0.9803 |
| gray | train | bc | 2 | 29 | 0.8814 | 0.9793 |
| gray | train | gc_abs | 0 | 61 | 0.6706 | 0.9643 |
| gray | train | gc_abs | 1 | 44 | 0.9163 | 0.9926 |
| gray | train | gc_abs | 2 | 29 | 0.9024 | 0.9758 |
| orange | held-out | bc | 0 | 282 | 0.8676 | 0.9823 |
| orange | held-out | bc | 1 | 308 | 0.7217 | 0.9716 |
| orange | held-out | bc | 2 | 120 | 0.8303 | 0.9872 |
| orange | held-out | gc_v2 | 0 | 282 | 0.8871 | 0.9849 |
| orange | held-out | gc_v2 | 1 | 308 | 0.8748 | 0.9915 |
| orange | held-out | gc_v2 | 2 | 120 | 0.8736 | 0.9818 |

### gray held-out bc 혼동 행렬

| phase | open→open | open→closed | closed→open | closed→closed | θ 미정 |
|---|---|---|---|---|---|
| 0 | 129 | 0 | 11 | 8 | 0 |
| 1 | 8 | 10 | 0 | 110 | 0 |
| 2 | 102 | 0 | 0 | 0 | 0 |

`path_wrist_experiment_005` close=1, first−t_c=-0.0997 s, reopen−t_r=-0.1600 s.

`path_wrist_experiment_024` close=1, first−t_c=-0.0200 s, reopen−t_r=0.0399 s.

`path_wrist_experiment_036` close=1, first−t_c=-0.0603 s, reopen−t_r=-0.0400 s.

`path_wrist_experiment_039` close=1, first−t_c=0.0201 s, reopen−t_r=-0.0398 s.

`path_wrist_experiment_047` close=1, first−t_c=-0.0601 s, reopen−t_r=-0.0399 s.

`path_wrist_experiment_067` close=1, first−t_c=-0.1399 s, reopen−t_r=-0.0600 s.

`path_wrist_experiment_076` close=1, first−t_c=-0.1000 s, reopen−t_r=-0.0203 s.

`path_wrist_experiment_087` close=1, first−t_c=0.0000 s, reopen−t_r=0.0000 s.

`path_wrist_experiment_106` close=1, first−t_c=-0.1399 s, reopen−t_r=-0.0799 s.

`path_wrist_experiment_109` close=1, first−t_c=-0.0601 s, reopen−t_r=-0.0799 s.

### gray held-out gc_abs 혼동 행렬

| phase | open→open | open→closed | closed→open | closed→closed | θ 미정 |
|---|---|---|---|---|---|
| 0 | 126 | 3 | 5 | 14 | 0 |
| 1 | 17 | 1 | 3 | 107 | 0 |
| 2 | 102 | 0 | 0 | 0 | 0 |

`path_wrist_experiment_005` close=1, first−t_c=0.0600 s, reopen−t_r=-0.3201 s.

`path_wrist_experiment_024` close=1, first−t_c=-0.4400 s, reopen−t_r=-0.1402 s.

`path_wrist_experiment_036` close=1, first−t_c=-0.2399 s, reopen−t_r=-0.1803 s.

`path_wrist_experiment_039` close=1, first−t_c=0.2000 s, reopen−t_r=-0.1800 s.

`path_wrist_experiment_047` close=1, first−t_c=-0.3797 s, reopen−t_r=-0.1799 s.

`path_wrist_experiment_067` close=1, first−t_c=-0.2602 s, reopen−t_r=-0.3601 s.

`path_wrist_experiment_076` close=1, first−t_c=-0.2401 s, reopen−t_r=-0.1797 s.

`path_wrist_experiment_087` close=1, first−t_c=-0.1402 s, reopen−t_r=-0.1603 s.

`path_wrist_experiment_106` close=1, first−t_c=-0.1399 s, reopen−t_r=-0.2202 s.

`path_wrist_experiment_109` close=1, first−t_c=-0.2198 s, reopen−t_r=-0.2000 s.

### gray train bc 혼동 행렬

| phase | open→open | open→closed | closed→open | closed→closed | θ 미정 |
|---|---|---|---|---|---|
| 0 | 53 | 0 | 4 | 4 | 0 |
| 1 | 2 | 4 | 0 | 38 | 0 |
| 2 | 29 | 0 | 0 | 0 | 0 |

`path_wrist_experiment_050` close=1, first−t_c=-0.0600 s, reopen−t_r=-0.0598 s.

`path_wrist_experiment_051` close=1, first−t_c=-0.0202 s, reopen−t_r=0.0000 s.

`path_wrist_experiment_062` close=1, first−t_c=-0.0600 s, reopen−t_r=0.0000 s.

`path_wrist_experiment_078` close=1, first−t_c=-0.0599 s, reopen−t_r=-0.1000 s.

### gray train gc_abs 혼동 행렬

| phase | open→open | open→closed | closed→open | closed→closed | θ 미정 |
|---|---|---|---|---|---|
| 0 | 51 | 2 | 0 | 8 | 0 |
| 1 | 6 | 0 | 1 | 37 | 0 |
| 2 | 29 | 0 | 0 | 0 | 0 |

`path_wrist_experiment_050` close=1, first−t_c=-0.3199 s, reopen−t_r=-0.2198 s.

`path_wrist_experiment_051` close=1, first−t_c=-0.1799 s, reopen−t_r=-0.3000 s.

`path_wrist_experiment_062` close=1, first−t_c=-0.3801 s, reopen−t_r=-0.1600 s.

`path_wrist_experiment_078` close=1, first−t_c=-0.2400 s, reopen−t_r=-0.2596 s.

### orange held-out bc 혼동 행렬

| phase | open→open | open→closed | closed→open | closed→closed | θ 미정 |
|---|---|---|---|---|---|
| 0 | 263 | 0 | 10 | 9 | 0 |
| 1 | 9 | 13 | 0 | 286 | 0 |
| 2 | 117 | 0 | 2 | 1 | 0 |

`path_wrist_experiment_002` close=1, first−t_c=-0.1000 s, reopen−t_r=-0.0201 s.

`path_wrist_experiment_004` close=1, first−t_c=-0.1000 s, reopen−t_r=-8.2809 s.

`path_wrist_experiment_008` close=1, first−t_c=-0.0999 s, reopen−t_r=-0.0400 s.

`path_wrist_experiment_018` close=1, first−t_c=0.0599 s, reopen−t_r=-0.0796 s.

`path_wrist_experiment_026` close=1, first−t_c=-0.0793 s, reopen−t_r=0.0604 s.

`path_wrist_experiment_030` close=1, first−t_c=-0.0398 s, reopen−t_r=-0.0407 s.

`path_wrist_experiment_049` close=1, first−t_c=-0.0994 s, reopen−t_r=-5.7197 s.

`path_wrist_experiment_060` close=1, first−t_c=-0.1597 s, reopen−t_r=-0.0398 s.

`path_wrist_experiment_079` close=1, first−t_c=-0.0394 s, reopen−t_r=-0.0797 s.

`path_wrist_experiment_083` close=1, first−t_c=0.0000 s, reopen−t_r=0.0396 s.

### orange held-out gc_v2 혼동 행렬

| phase | open→open | open→closed | closed→open | closed→closed | θ 미정 |
|---|---|---|---|---|---|
| 0 | 259 | 4 | 1 | 18 | 0 |
| 1 | 20 | 2 | 0 | 286 | 0 |
| 2 | 117 | 0 | 1 | 2 | 0 |

`path_wrist_experiment_002` close=1, first−t_c=-0.2631 s, reopen−t_r=-0.1795 s.

`path_wrist_experiment_004` close=1, first−t_c=-0.1000 s, reopen−t_r=-8.2809 s.

`path_wrist_experiment_008` close=1, first−t_c=-0.2600 s, reopen−t_r=-0.1999 s.

`path_wrist_experiment_018` close=1, first−t_c=-0.5802 s, reopen−t_r=-3.2794 s.

`path_wrist_experiment_026` close=1, first−t_c=-0.2397 s, reopen−t_r=-0.2799 s.

`path_wrist_experiment_030` close=1, first−t_c=-0.1603 s, reopen−t_r=-0.2005 s.

`path_wrist_experiment_049` close=1, first−t_c=-0.2596 s, reopen−t_r=-5.8598 s.

`path_wrist_experiment_060` close=1, first−t_c=-0.2999 s, reopen−t_r=-0.1800 s.

`path_wrist_experiment_079` close=1, first−t_c=-0.3201 s, reopen−t_r=-0.2201 s.

`path_wrist_experiment_083` close=1, first−t_c=-0.2808 s, reopen−t_r=-0.1401 s.

그림: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_005.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_024.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_036.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_039.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_047.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_050.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_051.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_062.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_067.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_076.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_078.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_087.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_106.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_gray_path_wrist_experiment_109.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_orange_path_wrist_experiment_002.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_orange_path_wrist_experiment_004.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_orange_path_wrist_experiment_008.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_orange_path_wrist_experiment_018.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_orange_path_wrist_experiment_026.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_orange_path_wrist_experiment_030.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_orange_path_wrist_experiment_049.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_orange_path_wrist_experiment_060.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_orange_path_wrist_experiment_079.svg`, `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1/plots/d1_orange_path_wrist_experiment_083.svg`

## D2 ε=0 / Gaussian source 샘플링

### gray bc · K=16 · seed=0

| phase | 행 | sample close fraction p50 | ε=0 close fraction | 실제 closed 재현율: 과반 | 실제 closed 재현율: ε=0 | ε=0 샘플 분위 p50 | p90 |
|---|---|---|---|---|---|---|---|
| 0 | 148 | 0.0000 | 0.0541 | 0.4211 | 0.4211 | 50.0000 | 68.7500 |
| 1 | 128 | 1.0000 | 0.9375 | 1.0000 | 1.0000 | 50.0000 | 62.5000 |
| 2 | 102 | 0.0000 | 0.0000 | — | — | 50.0000 | 74.3750 |

### gray gc_abs · K=16 · seed=0

| phase | 행 | sample close fraction p50 | ε=0 close fraction | 실제 closed 재현율: 과반 | 실제 closed 재현율: ε=0 | ε=0 샘플 분위 p50 | p90 |
|---|---|---|---|---|---|---|---|
| 0 | 148 | 0.0000 | 0.1149 | 0.7368 | 0.7368 | 50.0000 | 75.0000 |
| 1 | 128 | 1.0000 | 0.8438 | 0.9727 | 0.9727 | 50.0000 | 62.5000 |
| 2 | 102 | 0.0000 | 0.0000 | — | — | 50.0000 | 68.7500 |

### orange bc · K=16 · seed=0

| phase | 행 | sample close fraction p50 | ε=0 close fraction | 실제 closed 재현율: 과반 | 실제 closed 재현율: ε=0 | ε=0 샘플 분위 p50 | p90 |
|---|---|---|---|---|---|---|---|
| 0 | 282 | 0.0000 | 0.0319 | 0.4737 | 0.4737 | 50.0000 | 68.7500 |
| 1 | 308 | 1.0000 | 0.9708 | 1.0000 | 1.0000 | 50.0000 | 62.5000 |
| 2 | 120 | 0.0000 | 0.0083 | 0.3333 | 0.3333 | 50.0000 | 65.6250 |

### orange gc_v2 · K=16 · seed=0

| phase | 행 | sample close fraction p50 | ε=0 close fraction | 실제 closed 재현율: 과반 | 실제 closed 재현율: ε=0 | ε=0 샘플 분위 p50 | p90 |
|---|---|---|---|---|---|---|---|
| 0 | 282 | 0.0000 | 0.0780 | 0.9474 | 0.9474 | 50.0000 | 68.7500 |
| 1 | 308 | 1.0000 | 0.9351 | 1.0000 | 1.0000 | 50.0000 | 68.7500 |
| 2 | 120 | 0.0000 | 0.0167 | 0.6667 | 0.6667 | 50.0000 | 68.7500 |

## D3 입력 ablation

| 조건 | BC arm RMSE rad | BC grip RMSE rad | GC goal Δp p50 mm | p90 mm | GC goal ΔR p50 ° | GC grip RMSE rad |
|---|---|---|---|---|---|---|
| full | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| head64_to_0 | 0.0182 | 0.0430 | 13.4537 | 24.6423 | 3.3446 | 0.1500 |
| image128_to_0 | 0.0272 | 0.0955 | 25.0131 | 39.4218 | 5.5766 | 0.2319 |
| proprio28_to_0 | 0.1986 | 1.2193 | 44.1966 | 83.8722 | 9.3314 | 0.6136 |
| right_wrist64_to_0 | 0.0194 | 0.0822 | 11.8136 | 22.6213 | 3.7238 | 0.1773 |
| zhat_mprev_to_0 | 0.0000 | 0.0000 | 5.8919 | 21.0801 | 1.7461 | 0.4365 |

## D5 labels_abs

| 행 집합 | 행 | weighted grip error p50 | p90 | MAP grip error p50 | p90 | closed candidate weight p50 |
|---|---|---|---|---|---|---|
| phase1 | 7269 | 4.7065 | 4.7677 | 4.7065 | 4.7683 | 1.0000 |
| tc_minus_1s | 2977 | 4.7002 | 4.9787 | 4.7002 | 4.9730 | 1.0000 |

| phase | MAP goal/current cosine p50 | p90 |
|---|---|---|
| 0 | 0.0235 | 0.7471 |
| 1 | 0.2519 | 0.7994 |
| 2 | -0.3989 | 0.5983 |

## D4 parcel present/absent 반사실

pairs=73, open=62, start_open=41, approach_open=21

### present vs absent 행동 차이와 실데이터 5행 기준

| phase | 쌍 | 정책 | 지표 | Δ p50 | Δ p90 | 실데이터 5행 p50 | p50 비율 |
|---|---|---|---|---|---|---|---|
| approach_open | 21 | BC | arm_l2_rad | 0.0534 | 0.0779 | 0.0817 | 0.6527 |
| approach_open | 21 | BC | grip_abs_rad | 0.0166 | 0.0583 | 0.0000 | — |
| approach_open | 21 | BC | hand_goal_position_mm | 10.1137 | 21.6019 | 7.1768 | 1.4092 |
| approach_open | 21 | BC | hand_goal_rotation_deg | 3.2095 | 5.0625 | 2.7116 | 1.1836 |
| approach_open | 21 | GC abs | goal_position_mm | 22.9255 | 51.2173 | 7.1768 | 3.1944 |
| approach_open | 21 | GC abs | goal_rotation_deg | 4.6359 | 7.5649 | 2.7116 | 1.7097 |
| approach_open | 21 | GC abs | grip_abs_rad | 0.0589 | 0.3209 | 0.0000 | — |
| start_open | 41 | BC | arm_l2_rad | 0.0287 | 0.0531 | 0.0555 | 0.5169 |
| start_open | 41 | BC | grip_abs_rad | 0.0107 | 0.0352 | 0.0000 | — |
| start_open | 41 | BC | hand_goal_position_mm | 4.5283 | 8.7237 | 8.0672 | 0.5613 |
| start_open | 41 | BC | hand_goal_rotation_deg | 1.4257 | 2.9425 | 1.8470 | 0.7719 |
| start_open | 41 | GC abs | goal_position_mm | 11.2463 | 21.0002 | 8.0672 | 1.3941 |
| start_open | 41 | GC abs | goal_rotation_deg | 2.4952 | 4.0662 | 1.8470 | 1.3510 |
| start_open | 41 | GC abs | grip_abs_rad | 0.0192 | 0.0686 | 0.0000 | — |

### 손 목표–parcel 중심 거리

| phase | 정책·입력 | p50 mm | p90 mm |
|---|---|---|---|
| approach_open | bc_absent | 170.3656 | 185.2434 |
| approach_open | bc_present | 169.9379 | 183.2803 |
| approach_open | gc_absent | 171.9419 | 190.8523 |
| approach_open | gc_present | 161.9987 | 183.4482 |
| start_open | bc_absent | 177.2963 | 207.0007 |
| start_open | bc_present | 176.3057 | 206.8646 |
| start_open | gc_absent | 184.5815 | 202.6688 |
| start_open | gc_present | 179.4402 | 200.7153 |

### sim present 입력 vs 실측 이미지 행동 차이

| phase | 정책 | 지표 | p50 | p90 |
|---|---|---|---|---|
| approach_open | bc | arm_l2_rad | 0.0878 | 0.1305 |
| approach_open | bc | grip_abs_rad | 0.0349 | 0.0817 |
| approach_open | bc | hand_goal_position_mm | 15.3569 | 28.9573 |
| approach_open | bc | hand_goal_rotation_deg | 4.6170 | 7.0914 |
| approach_open | gc_abs | goal_position_mm | 29.1820 | 41.8317 |
| approach_open | gc_abs | goal_rotation_deg | 7.3509 | 11.9532 |
| approach_open | gc_abs | grip_abs_rad | 0.0964 | 0.5143 |
| start_open | bc | arm_l2_rad | 0.0574 | 0.1311 |
| start_open | bc | grip_abs_rad | 0.0099 | 0.0363 |
| start_open | bc | hand_goal_position_mm | 8.2895 | 30.3747 |
| start_open | bc | hand_goal_rotation_deg | 2.7871 | 6.2633 |
| start_open | gc_abs | goal_position_mm | 17.9547 | 36.0042 |
| start_open | gc_abs | goal_rotation_deg | 4.5279 | 8.5451 |
| start_open | gc_abs | grip_abs_rad | 0.0237 | 0.1112 |

재생 pooled 일치도: {"head": {"count": 62, "max": 0.03656678204443198, "p50": 9.302565090307802e-05, "p90": 0.025404996118482737}, "right_wrist": {"count": 62, "max": 0.4963657229239373, "p50": 0.007661490950386152, "p90": 0.13101734658820127}}

D4 세부 pair 행: `policy_diag_v1/d4.json`

## 실행 자원

| 단계 | wall s | 실행 전체 최대 PSS MiB | 최대 CUDA allocated MiB |
|---|---|---|---|
| d0 | 0.1197 | 2624.4844 | — |
| d1 | 0.7771 | 2624.4844 | — |
| d2 | 0.9436 | 2624.4844 | — |
| d3 | 0.2565 | 2624.4844 | — |
| d4 | 11.3220 | 2624.4844 | — |
| d5 | 0.4491 | 2624.4844 | — |
| total | 13.8679 | 2624.4844 | 114.6899 |

MemoryMax bytes: 18248345190; 감시 실행 수: 6; 최대 PSS: 2624.4844 MiB

## 입력·모델

| 입력 | 경로 |
|---|---|
| gray BC | /home/yjw/data/boost/derived/prep_gray_v1/policy_v2/bc/ema_100000.pt |
| gray GC abs | /home/yjw/data/boost/derived/prep_gray_v1/policy_v2/gc_abs/ema_100000.pt |
| orange BC | /home/yjw/data/boost/derived/prep_v1/policy_v2/bc/ema_25000.pt |
| orange GC relative | /home/yjw/data/boost/derived/prep_v1/policy_v2/gc/ema_100000.pt |
| adaptation | /media/yjw/Extreme SSD/theia_sim_real_check/parcel_gray_adaptation |

## 구현 수정 기록

| 회차 | 상태 | 수정 |
|---|---|---|

| 1 | matplotlib 미설치로 그림 생성 실패 | 새 의존성 없이 표준 라이브러리 SVG 생성으로 변경 |

| 2 | prepare_pairs.py의 REC 경로가 노트북 dataset layout과 다름 | 쌍에 저장된 동일 프레임 `paired/*_real_*.png` 사용, row·sequence 확인 |

| 3 | D1 JSON 최상위가 배열 | JSON loader가 object와 array를 모두 읽도록 수정 |

| 4 | OpenCV 4.11에서 저대비 parcel 태그 검출 누락 | 원본 검출 실패 프레임에 한해 histogram equalization 후 재검출 |

| 5 | orange grasp segment가 `t_c_ns`/`t_r_ns`만 제공 | trial 행 시각 중 가장 가까운 행으로 이벤트 인덱스 연결 |
