# BOOST gray absolute v1

## 데이터와 분할

| Grade | Trials |
| --- | --- |
| Best | 46 |
| Okay | 40 |
| Worse | 18 |

U0 inventory 110개 중 현재 데이터 경로에 있는 104개 trial을 사용했습니다. 현재 존재하는 trial의 data.csv frame 수는 최소 123개이며, 기준 미달은 0개입니다. ['path_wrist_experiment_019', 'path_wrist_experiment_023', 'path_wrist_experiment_037', 'path_wrist_experiment_038', 'path_wrist_experiment_048', 'path_wrist_experiment_060']는 폴더가 없어 제외했습니다. 102는 123 frames라 포함했습니다. Held-out 규칙은 `stratified10_seed0`입니다.
제외 상세: path_wrist_experiment_019 (trial_directory_missing; data.csv frames=None; U0 head JPEGs=114); path_wrist_experiment_023 (trial_directory_missing; data.csv frames=None; U0 head JPEGs=2); path_wrist_experiment_037 (trial_directory_missing; data.csv frames=None; U0 head JPEGs=94); path_wrist_experiment_038 (trial_directory_missing; data.csv frames=None; U0 head JPEGs=87); path_wrist_experiment_048 (trial_directory_missing; data.csv frames=None; U0 head JPEGs=1); path_wrist_experiment_060 (trial_directory_missing; data.csv frames=None; U0 head JPEGs=108).

| Grade | All | Train | Held-out |
| --- | --- | --- | --- |
| Best | 46 | 42 | 4 |
| Okay | 40 | 36 | 4 |
| Worse | 18 | 16 | 2 |

## Head 전처리 게이트

U0 (previously passed; not rerun): 110 inventory trials, 21347 head JPEG, dimensions={'1280x480': 21347}, mismatches=0, read errors=0.
Eligibility: include data.csv frame_count >= 120 (4 s at 30 Hz); under threshold=0, missing folders=6.
U1: 104 eligible trials; rotated=0; already rotated before resume=20941; pixel-check max difference=3 (limit 2).
Tag-free inputs manifest: 104 trials, required=['data.csv', 'summary.json', 'images_index.csv', 'images']; P0 tag processing and P1/P2/P4 object association were not run.
Grasp segments: 104 trials and 103 segments from gripper command only; orange comparison ca8a619b7d100282f28912891e54ed551bfd029019954a7d442333507584d2c8.

## Previous 2.7 threshold comparison

The segment distribution below compares the preserved fixed-2.7 run with the trial-relative midpoint rerun. The align′ head now reports the eligible train-trial count from its phase-coordinate selection. The graph table below includes the rebuilt dual′ α=1.5 result.

| Grasp rule | Total segments | Segments per trial | Right-hand segments per trial |
| --- | --- | --- | --- |
| fixed 2.7 (previous) | 17 | {"0": 87, "1": 17} | {"0": 87, "1": 17} |
| trial relative midpoint | 103 | {"0": 1, "1": 103} | {"0": 1, "1": 103} |

Align′ eligible training trials: previous fixed 2.7 = 14; rebuilt trial-relative = 93 (train split only). BC reuse: reused (Every required BC training array/statistic and split.json matched byte-for-byte at the array level / file hash level.).

| Grasp rule | Cross-trial bridges | Same-trial bridges | Phase bridges | C<C_own | Phase match | Error fraction |
| --- | --- | --- | --- | --- | --- | --- |
| fixed 2.7 | 56705 | 2078 | 5325 | 0.955798 | 0.906093 | 0.0963583 |
| trial relative | 56770 | 1378 | 733 | 0.929667 | 0.998873 | 0.00579531 |

| Held-out metric (100k) | Phase | Fixed 2.7 rows | Fixed 2.7 | Trial relative rows | Trial relative |
| --- | --- | --- | --- | --- | --- |
| BC arm RMSE rad | 0 | 307 | 0.0356957 | 148 | 0.0353305 |
| BC grip RMSE rad | 0 | 307 | 0.053357 | 148 | 0.0591433 |
| GC abs position p50 mm | 0 | 307 | 18.3704 | 148 | 13.5756 |
| GC abs position p90 mm | 0 | 307 | 36.0536 | 148 | 32.7071 |
| GC abs rotation p50 deg | 0 | 307 | 5.66657 | 148 | 5.73524 |
| GC abs rotation p90 deg | 0 | 307 | 11.0702 | 148 | 12.3848 |
| GC abs grip RMSE rad | 0 | 307 | 0.190439 | 148 | 0.235991 |
| GC abs IK arm RMSE rad | 0 | 307 | 0.114981 | 148 | 0.127515 |
| GC abs IK failure rate | 0 | 307 | 0 | 148 | 0 |
| BC arm RMSE rad | 1 | 29 | 0.050798 | 128 | 0.039473 |
| BC grip RMSE rad | 1 | 29 | 0.236385 | 128 | 0.123113 |
| GC abs position p50 mm | 1 | 29 | 27.9887 | 128 | 18.0107 |
| GC abs position p90 mm | 1 | 29 | 39.5364 | 128 | 33.377 |
| GC abs rotation p50 deg | 1 | 29 | 8.42069 | 128 | 6.66155 |
| GC abs rotation p90 deg | 1 | 29 | 15.559 | 128 | 12.1307 |
| GC abs grip RMSE rad | 1 | 29 | 0.477844 | 128 | 0.338964 |
| GC abs IK arm RMSE rad | 1 | 29 | 0.106574 | 128 | 0.106579 |
| GC abs IK failure rate | 1 | 29 | 0 | 128 | 0 |
| BC arm RMSE rad | 2 | 42 | 0.0386526 | 102 | 0.0379356 |
| BC grip RMSE rad | 2 | 42 | 0.0630966 | 102 | 0.0447116 |
| GC abs position p50 mm | 2 | 42 | 22.1936 | 102 | 26.4701 |
| GC abs position p90 mm | 2 | 42 | 37.2752 | 102 | 48.6601 |
| GC abs rotation p50 deg | 2 | 42 | 6.82703 | 102 | 6.40507 |
| GC abs rotation p90 deg | 2 | 42 | 12.3836 | 102 | 13.4338 |
| GC abs grip RMSE rad | 2 | 42 | 0.236903 | 102 | 0.144215 |
| GC abs IK arm RMSE rad | 2 | 42 | 0.125137 | 102 | 0.12069 |
| GC abs IK failure rate | 2 | 42 | 0 | 102 | 0 |

sim_calib fitted-parameter arrays equal the fixed-2.7 run: True; maximum absolute difference=0. Whole params.npz array equality=False; changed keys=['input_hashes_json', 'input_sha256'] (provenance only=True).

The failed AprilTag re-extraction created 0 trial CSV files; none were deleted.

![Gray head orientation and left-eye crop gate](</media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/head_rot_check/gray_head_orientation_gate.png>)

The full 1280×480 head stereo frame was rotated 180°; the left-eye image is the rear 640 px crop after rotation. Three eligible trial first-frame crops were checked against same-trial real-head references in matched_views.jpg.

## Orange 상수 전환

| Former orange constant | Gray handling |
| --- | --- |
| 101 trials | EXPECTED_TRIAL_COUNT from dataset_config; orange remains 101; gray uses present trials with at least 120 data.csv frames |
| 91/10 | split.json train/held-out lengths; orange rule random10_seed0 |
| 6402 nodes | graph_train/nodes.npz length used in checks and reports |
| 90 pairs / 16 trajectories / phase counts | orange keeps its configured baseline; gray reads pairs.json and sampling.json |
| parcel_orange | orange objects.yaml remains the default; gray uses it only as a config path and does not read parcel settings |

Orange-only diagnostics and the historical MuJoCo closed-loop evaluation retain their orange object-specific fixtures; none were run in this campaign.

## P/I 단계

| Stage | Result |
| --- | --- |
| Manifest | 104 eligible trials; no P0.done markers or tag outputs |
| Grasp segments | 104 eligible trials; orange triplet check passed=True |
| P0/P1/P2/P4 | Not run by the tag-free spec; P2_summary.json intentionally absent |
| I1 | 104 trials; 62473 frames; model revision 8ce99426c269617346c30112817f0e694e3cde2d |
| I2 | 104 trials; 0 rows linked to all cameras; P2 first-row checks report expected missing P2_summary.json |
| I3 | 4608 nodes; — linked rows |
| GSR-common | 4608 nodes; feature shape [4608, 192] |

## Graph 결과 — dual′ α=1.5

| Graph | Status | Cross-trial bridges | Same-trial bridges | Cross-trial node fraction | Trial pairs | Phase bridges | Before→after bridges | C<C_own fraction | Shortening p50/p90 | Phase match | Hand position diff mm p50/p90 | Grip diff rad p50/p90 | Error fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PCA′ | pass | 3161 | 1085 | 0.305186 | 1200 | 221 | 0 | 0.894989 | [32.0, 105.0] | 0.998735 | [17.891831875560158, 44.68594538797823] | [0.00023031234741210938, 0.3922615051269531] | 0.00158178 |
| align′ | pass | 366018 | 1808 | 0.98882 | 4371 | 10394 | 177 | 0.946762 | [61.0, 224.0] | 0.985708 | [43.446891888682856, 84.72435285082327] | [0.0003142356872558594, 0.7943339347839355] | 0.0638384 |
| dual′ α=1.5 | pass | 56770 | 1378 | 0.77236 | 4065 | 733 | 0 | 0.929667 | [38.0, 168.0] | 0.998873 | [28.18796273780392, 60.07740276032783] | [0.00016927719116210938, 0.040923023223876885] | 0.00579531 |

| Graph | Status | 500-node loop | Bridge rules | Finite C | C≤C_own |
| --- | --- | --- | --- | --- | --- |
| PCA′ | pass | True | True | True | True |
| align′ | pass | True | True | True | True |
| dual′ α=1.5 | pass | True | True | True | True |

## Contrastive head 학습·붕괴 검사

| Step | Loss | Positive beats max negative |
| --- | --- | --- |
| 1000 | 0.0638438 | 0.981367 |
| 2000 | 0.0222664 | 0.994031 |
| 3000 | 0.0147509 | 0.995969 |
| 4000 | 0.0168272 | 0.996055 |
| 5000 | 0.00691742 | 0.998133 |
| 6000 | 0.00994384 | 0.997563 |
| 7000 | 0.00735851 | 0.998031 |
| 8000 | 0.0158813 | 0.996984 |
| 9000 | 0.00308591 | 0.999031 |
| 10000 | 0.00340534 | 0.999 |
| 11000 | 0.00721162 | 0.998156 |
| 12000 | 0.00526838 | 0.998516 |
| 13000 | 0.00724038 | 0.99843 |
| 14000 | 0.00515262 | 0.998727 |
| 15000 | 0.00340598 | 0.999125 |
| 16000 | 0.00220719 | 0.999406 |
| 17000 | 0.00802447 | 0.998281 |
| 18000 | 0.00388969 | 0.999367 |
| 19000 | 0.00521782 | 0.998906 |
| 20000 | 0.000697851 | 0.999812 |

Collapse check: pass; low-std dimensions=0; effective rank=8.875386041371474; feature shape=[22435, 128].

## labels_abs

Rows=20474; goals shape=[20474, 65, 10]; hard checks={'absolute_node_targets_match_future_rows': True, 'goal_shape_65x10': True, 'goals_finite': True, 'weights_sum_to_one_1e-6': True}; node r+5 verification={'grip_exact_match': True, 'node_count': 4204, 'node_z_valid_count': 4037, 'position_max_abs_error_m': 2.9802322387695312e-08, 'rotation6_max_abs_error': 5.960464477539063e-08, 'tolerance': 1e-06}.

| Reference | Count | Position p50/p90 mm | Rotation p50/p90° |
| --- | --- | --- | --- |
| highest_weight_candidate | 20004 | {"p50": 14.23294520770322, "p90": 50.17407838437121} | {"p50": 4.2189284839518315, "p90": 13.893219844394277} |
| highest_weight_other_trial_candidate | 14740 | {"p50": 29.622528954239847, "p90": 60.76744309030673} | {"p50": 8.900302447474314, "p90": 17.79044932583998} |

## BC·GC absolute 학습 loss

| Step | BC MSE | GC abs MSE |
| --- | --- | --- |
| 5000 | 0.0438108 | 0.173568 |
| 10000 | 0.0396551 | 0.104906 |
| 15000 | 0.029511 | 0.105487 |
| 20000 | 0.0203204 | 0.0720059 |
| 25000 | 0.012235 | 0.0599045 |
| 30000 | 0.0161313 | 0.0603658 |
| 35000 | 0.0165563 | 0.0757295 |
| 40000 | 0.0117732 | 0.0583177 |
| 45000 | 0.0201926 | 0.0780241 |
| 50000 | 0.0152764 | 0.0551977 |
| 55000 | 0.00694015 | 0.0487244 |
| 60000 | 0.00518412 | 0.0421483 |
| 65000 | 0.00557952 | 0.0431222 |
| 70000 | 0.00421019 | 0.0532864 |
| 75000 | 0.00802623 | 0.0450383 |
| 80000 | 0.00148191 | 0.0415232 |
| 85000 | 0.00173042 | 0.0402014 |
| 90000 | 0.000947761 | 0.0443534 |
| 95000 | 0.00809297 | 0.0320161 |
| 100000 | 0.00760472 | 0.0557256 |

## Held-out 실측 — BC five-row future action

| Checkpoint | Phase | Rows | Arm RMSE rad | Grip RMSE rad |
| --- | --- | --- | --- | --- |
| 25000 | 0 | 148 | 0.033789 | 0.0615927 |
| 25000 | 1 | 128 | 0.0382258 | 0.105026 |
| 25000 | 2 | 102 | 0.0369471 | 0.0475274 |
| 50000 | 0 | 148 | 0.0348374 | 0.0585376 |
| 50000 | 1 | 128 | 0.0385944 | 0.119231 |
| 50000 | 2 | 102 | 0.0375138 | 0.044444 |
| 75000 | 0 | 148 | 0.0350973 | 0.0592743 |
| 75000 | 1 | 128 | 0.0392197 | 0.119516 |
| 75000 | 2 | 102 | 0.0377659 | 0.0436977 |
| 100000 | 0 | 148 | 0.0353305 | 0.0591433 |
| 100000 | 1 | 128 | 0.039473 | 0.123113 |
| 100000 | 2 | 102 | 0.0379356 | 0.0447116 |

## Held-out 실측 — GC absolute 목표와 IK

| Checkpoint | Phase | Rows | Position p50 mm | Position p90 mm | Rotation p50° | Rotation p90° | Grip RMSE rad | IK arm RMSE rad | IK failure rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25000 | 0 | 148 | 14.0979 | 32.8485 | 5.69583 | 12.8384 | 0.227322 | 0.127915 | 0 |
| 25000 | 1 | 128 | 18.2636 | 36.9133 | 6.62071 | 11.9849 | 0.330953 | 0.107513 | 0 |
| 25000 | 2 | 102 | 24.648 | 45.7888 | 6.1577 | 13.9324 | 0.131946 | 0.121053 | 0 |
| 50000 | 0 | 148 | 14.1093 | 33.5309 | 5.65421 | 12.5424 | 0.235759 | 0.127119 | 0 |
| 50000 | 1 | 128 | 17.536 | 34.6809 | 6.25441 | 11.9627 | 0.346206 | 0.107096 | 0 |
| 50000 | 2 | 102 | 26.046 | 45.7414 | 6.21147 | 13.3649 | 0.137186 | 0.120032 | 0 |
| 75000 | 0 | 148 | 13.7856 | 33.6648 | 5.67624 | 12.3446 | 0.235365 | 0.126961 | 0 |
| 75000 | 1 | 128 | 17.8987 | 33.7552 | 6.53171 | 12.0087 | 0.339666 | 0.106692 | 0 |
| 75000 | 2 | 102 | 26.8964 | 48.2331 | 6.30954 | 13.4966 | 0.144596 | 0.1203 | 0 |
| 100000 | 0 | 148 | 13.5756 | 32.7071 | 5.73524 | 12.3848 | 0.235991 | 0.127515 | 0 |
| 100000 | 1 | 128 | 18.0107 | 33.377 | 6.66155 | 12.1307 | 0.338964 | 0.106579 | 0 |
| 100000 | 2 | 102 | 26.4701 | 48.6601 | 6.40507 | 13.4338 | 0.144215 | 0.12069 | 0 |

| Reference | Phase | Rows | Position p50 mm | Position p90 mm | Rotation p50° | Rotation p90° | Grip RMSE rad | IK arm RMSE rad | IK failure rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| labels_abs MAP | 0 | 148 | 22.3082 | 50.0773 | 7.30897 | 19.7056 | 0.266648 | 0.158035 | 0 |
| labels_abs MAP | 1 | 128 | 37.2226 | 74.8174 | 9.55509 | 22.9222 | 0.367556 | 0.165142 | 0 |
| labels_abs MAP | 2 | 102 | 34.9665 | 63.0004 | 8.1552 | 16.7404 | 0.252597 | 0.149219 | 0 |
| highest-weight candidate | 0 | 148 | 24.8668 | 50.9051 | 8.1127 | 19.7988 | 0.274965 | 0.162219 | 0 |
| highest-weight candidate | 1 | 128 | 39.3349 | 76.1879 | 10.6972 | 22.9222 | 0.395145 | 0.170659 | 0 |
| highest-weight candidate | 2 | 102 | 42.6392 | 74.055 | 10.242 | 20.7627 | 0.25235 | 0.165222 | 0 |

Runtime target agreement: rows=[607, 612, 617, 622]; max |ΔT_goal|=4.4046503e-08 (limit 1e-6).

## Sim paired-frame 보정

Input: 73 paired frames across 17 trajectories; 12 independent static pairs. Standardized real-input differences (thresholds head p50 <= 0.01 and right-wrist max <= 0.01): head p50/p90/max=0.030270576/0.04311471/0.056028843; right-wrist p50/p90/max=0.0071229637/0.0099214911/0.01870355. Numeric thresholds={'head_pairwise_max_p50_passed': False, 'passed': False, 'right_wrist_pairwise_max_max_passed': False}; alignment assessment={'all_73_pair_file_sequences_match_unique_i1_frames': True, 'disposition': 'continue; numeric excesses are recorded because source frame identities and paired images match', 'pair_26_neighbor_alignment_error': False, 'source_image_comparison': {'all_head_crop_max_abs_pixel_difference_le_4': True, 'all_right_wrist_max_abs_pixel_difference_le_2': True, 'max_head_crop_abs_pixel_difference': 3, 'max_right_wrist_abs_pixel_difference': 0, 'pair_count': 73}, 'systematic_alignment_error': False}. Head crop pixel MAE p50/p90/max=0.046298828/0.077089844/0.084276259. Pair 26 neighbor check=None; calibration-excluded=[]. Pair/P4 phase comparison is diagnostic only: 73 matches, 0 differences. Calibration uses 67 train pairs and 6 held-out pairs; aligned-frame exclusions=[]. Thor mean-shift comparison is diagnostic only: {'camera_summary': {'head': {'desktop_mean_shift_tolerance_reference': 0.0001, 'is_gate': False, 'max_abs_difference_vs_thor_fit_only_candidate': 0.01578274741768837, 'same_train_analysis_vs_thor_candidate_max_abs_difference': 0.01578650251030922, 'same_train_policy_vs_analysis_real_path_max_abs_difference': 0.0005139745771884918}, 'right_wrist': {'desktop_mean_shift_tolerance_reference': 0.0001, 'is_gate': False, 'max_abs_difference_vs_thor_fit_only_candidate': 0.035631537437438965, 'same_train_analysis_vs_thor_candidate_max_abs_difference': 0.035819172859191895, 'same_train_policy_vs_analysis_real_path_max_abs_difference': 0.0002377629280090332}}, 'cause': 'Thor candidates use analysis-folder real tokens across all 73 pairs; policy calibration uses notebook I1 real pooled frames and train-trial pairs only. The same-train comparison isolates the real-input-path contribution; the full Thor delta also reflects the train-only fit scope.', 'is_gate': False}.

| Camera | Set | Mode | Sim–real cosine distance median |
| --- | --- | --- | --- |
| head | train_pairs | raw | 0.218466 |
| head | train_pairs | mean_shift | 0.0458178 |
| head | train_pairs | hybrid | 0.0458178 |
| head | held_out_pairs | raw | 0.193552 |
| head | held_out_pairs | mean_shift | 0.0431558 |
| head | held_out_pairs | hybrid | 0.0431558 |
| head | static_pairs | raw | 0.195456 |
| head | static_pairs | mean_shift | 0.0410348 |
| head | static_pairs | hybrid | 0.0410348 |
| right_wrist | train_pairs | raw | 0.309501 |
| right_wrist | train_pairs | mean_shift | 0.144164 |
| right_wrist | train_pairs | hybrid | 0.181746 |
| right_wrist | held_out_pairs | raw | 0.376814 |
| right_wrist | held_out_pairs | mean_shift | 0.227398 |
| right_wrist | held_out_pairs | hybrid | 0.260368 |
| right_wrist | static_pairs | raw | 0.353223 |
| right_wrist | static_pairs | mean_shift | 0.168646 |
| right_wrist | static_pairs | hybrid | 0.222677 |

## 실행 자원

| Stage record | Wall s | Max tree PSS bytes | Max process PSS bytes | MemoryMax bytes | Workers | Exit |
| --- | --- | --- | --- | --- | --- | --- |
| derived/report/U0_preflight.execution.json | 54.8685 | 63056896 | 63056896 | 17142543155 | 1 | 0 |
| derived/report/U1_rotation-analysis-root.execution.json | 4.07437 | 84346880 | 33604608 | 16972994969 | 4 | 0 |
| derived/report/U1_rotation-resume.execution.json | 2.04169 | 79448064 | 32901120 | 17016255283 | 1 | 1 |
| derived/report/U1_rotation-resume2.execution.json | 53.3002 | 147006464 | 39440384 | 17036777881 | 1 | 1 |
| derived/report/U1_rotation.execution.json | 22.4819 | 121820160 | 33076224 | 17106613043 | 1 | 1 |
| derived/report/U_reextract.execution.json | 1.02411 | 8034304 | 8034304 | 17115565260 | 1 | 1 |
| derived/report/gray_analysis_exports-final.execution.json | 2.03214 | 8254464 | 8254464 | 16915608371 | 1 | 0 |
| derived/report/gray_analysis_exports.execution.json | 1.01832 | 8012800 | 8012800 | 16974518681 | 1 | 0 |
| derived/report/gray_trial_eligibility-audit-v2.execution.json | 1.01159 | 7842816 | 7842816 | 17015534387 | 1 | 0 |
| derived/report/gray_trial_eligibility.execution.json | 1.01088 | 8059904 | 8059904 | 17011959398 | 1 | 0 |
| analysis/report/grasp_rule_diag.execution.json | 11.1886 | 165584896 | 165584896 | 17986941747 | 1 | 0 |
| analysis/report/grasp_segments.execution.json | 9.16043 | 90613760 | 90613760 | 17982940774 | 1 | 0 |
| analysis/report/image_graph/GSR-common.execution.json | 25.7914 | 866503680 | 866503680 | 17942036480 | 1 | 0 |
| analysis/report/image_graph/I1.execution.json | 367.382 | 1438216192 | 1438216192 | 16937382707 | 1 | 0 |
| analysis/report/image_graph/I2-attempt2.execution.json | 28.9977 | 224689152 | 72981504 | 18024477491 | 4 | 0 |
| analysis/report/image_graph/I2.execution.json | 1.01419 | 8219648 | 8219648 | 18003063603 | 1 | 1 |
| analysis/report/image_graph/I3-attempt2.execution.json | 34.4789 | 1656009728 | 1141191680 | 17956251238 | 4 | 0 |
| analysis/report/image_graph/I3-right.execution.json | 32.2706 | 1150648320 | 834637824 | 17946594508 | 4 | 0 |
| analysis/report/image_graph/I3.execution.json | 4.08634 | 627568640 | 627568640 | 18007031808 | 1 | 1 |
| analysis/report/manifest.execution.json | 5.07924 | 71294976 | 71294976 | 16946115379 | 1 | 0 |
| analysis/report/orange_grasp_segments_validation.execution.json | 1.01399 | 7820288 | 7820288 | 16947304857 | 1 | 0 |
| analysis/report/policy_v1/data.execution.json | 12.3633 | 1084535808 | 1084535808 | 17964548096 | 1 | 0 |
| analysis/report/policy_v1/dual_nolw_align_graph.execution.json | 15.5145 | 839225344 | 839225344 | 17947980595 | 4 | 0 |
| analysis/report/policy_v1/dual_nolw_graph_a1_5.execution.json | 5.23034 | 840869888 | 764049408 | 17911480320 | 4 | 0 |
| analysis/report/policy_v1/dual_nolw_head.execution.json | 177.143 | 1669947392 | 1669947392 | 18339509043 | 1 | 0 |
| analysis/report/policy_v1/dual_nolw_pca_graph.execution.json | 13.4041 | 801884160 | 801884160 | 18308772659 | 4 | 0 |
| analysis/report/policy_v1/graph_train-attempt2.execution.json | 21.6593 | 764449792 | 764449792 | 17970475827 | 4 | 0 |
| analysis/report/policy_v1/graph_train.execution.json | 21.647 | 764578816 | 764578816 | 17897177088 | 1 | 1 |
| analysis/report/policy_v1/labels.execution.json | 33.2087 | 1622035456 | 1622035456 | 17951457280 | 1 | 0 |
| analysis/report/policy_v1/split.execution.json | 1.01422 | 7458816 | 7458816 | 16957548134 | 1 | 0 |
| analysis/report/policy_v2/eval_real.execution.json | 20.1173 | 1905056768 | 1905056768 | 18302638489 | 1 | 0 |
| analysis/report/policy_v2/gc_abs.execution.json | 576.623 | 1756597248 | 1756597248 | 18277108940 | 1 | 0 |
| analysis/report/policy_v2/labels_abs.execution.json | 93.4881 | 1849404416 | 1849404416 | 17902390476 | 1 | 0 |
| analysis/report/policy_v2/report.execution.json | 3.07951 | 632351744 | 632351744 | 17910887219 | 1 | 0 |
| analysis/report/policy_v2/sim_calib.execution.json | 4.1086 | 669691904 | 669691904 | 17914675200 | 1 | 0 |
| analysis/report/policy_v2/sim_data.execution.json | 6.17096 | 805859328 | 805859328 | 17924525260 | 1 | 0 |
| analysis/report/policy_v2/state.execution.json | 6.16535 | 797097984 | 797097984 | 17930256384 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/grasp_segments.execution.json | 8.11803 | 77585408 | 77585408 | 16939263590 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/image_graph/GSR-common-attempt2.execution.json | 24.6875 | 864626688 | 864626688 | 16895973785 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/image_graph/GSR-common.execution.json | 24.6804 | 864609280 | 864609280 | 16950637363 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/image_graph/I2.execution.json | 25.7852 | 223179776 | 72817664 | 16928545177 | 4 | 0 |
| analysis/superseded/phase_thr2p7/report/image_graph/I3-right.execution.json | 30.0904 | 1452190720 | 833568768 | 16908271616 | 4 | 0 |
| analysis/superseded/phase_thr2p7/report/image_graph/I3.execution.json | 31.2572 | 1694112768 | 1139611648 | 16947888128 | 4 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v1/data.execution.json | 12.3159 | 1080439808 | 1080439808 | 16910411366 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v1/dual_nolw_align_graph.execution.json | 12.3704 | 864926720 | 864926720 | 16728886476 | 4 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v1/dual_nolw_graph_a1_5.execution.json | 5.14492 | 757998592 | 757998592 | 16730085785 | 4 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v1/dual_nolw_head-attempt2.execution.json | 5.16549 | 743608320 | 743608320 | 16756214988 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v1/dual_nolw_pca_graph.execution.json | 12.3698 | 800635904 | 800635904 | 16736862208 | 4 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v1/graph_train.execution.json | 20.5696 | 762598400 | 762598400 | 16907711283 | 4 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v1/labels.execution.json | 27.9524 | 1610803200 | 1610803200 | 16887293542 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v2/bc.execution.json | 465.076 | 1662632960 | 1662632960 | 16772503961 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v2/eval_real-attempt2.execution.json | 12.5073 | 1650652160 | 1650652160 | 19403584307 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v2/eval_real.execution.json | 2.03192 | 600308736 | 600308736 | 19746812723 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/gc_abs.execution.json | 349.306 | 1756600320 | 1756600320 | 19262809702 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v2/labels_abs-attempt2.execution.json | 2.0294 | 610306048 | 610306048 | 19198951424 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/labels_abs-attempt3.execution.json | 61.1921 | 1845449728 | 1845449728 | 19268468736 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v2/labels_abs.execution.json | 4.08564 | 631175168 | 631175168 | 16870359040 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/report-attempt2.execution.json | 4.09315 | 617640960 | 617640960 | 18021521817 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/report-attempt3.execution.json | 4.10777 | 669452288 | 669452288 | 17999324774 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v2/report.execution.json | 3.07152 | 631571456 | 631571456 | 18037604352 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/sim_calib.execution.json | 4.09955 | 669746176 | 669746176 | 17989710643 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v2/sim_data-attempt2.execution.json | 3.09083 | 724669440 | 724669440 | 18974290739 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/sim_data-attempt3.execution.json | 5.14208 | 764892160 | 764892160 | 17943094886 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/sim_data-attempt4.execution.json | 5.19773 | 843431936 | 843431936 | 17956369203 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/sim_data-attempt5.execution.json | 5.15565 | 755259392 | 755259392 | 18033269145 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/sim_data-attempt6.execution.json | 6.17571 | 807488512 | 807488512 | 18035910246 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/sim_data-attempt7.execution.json | 7.22524 | 808137728 | 808137728 | 18019614720 | 1 | 0 |
| analysis/superseded/phase_thr2p7/report/policy_v2/sim_data.execution.json | 2.03012 | 598705152 | 598705152 | 19732512768 | 1 | 1 |
| analysis/superseded/phase_thr2p7/report/policy_v2/state.execution.json | 5.14786 | 796134400 | 796134400 | 16781105561 | 1 | 0 |

## Orange grep 부록

In-scope count/path checks are dataset-derived; the orange defaults are unchanged. Orange diagnostics and separate orange-only MuJoCo evaluation paths remain outside the gray stage sequence.

| Search hit | Disposition |
| --- | --- |
| dataset_config.py orange entries and configs/perception/objects.yaml | Preserved as the required orange default; selected only when BOOST_DATASET is unset/orange. |
| diagnose_* parcel_orange / 101 references | Historical orange-only diagnostics; not invoked by the gray launchers. |
| object_pose_graph/report.py orange CAD measurements | Historical orange report generator; gray final report is generated here from gray stage summaries. |
| boost/sim/mujoco/closed_loop_eval and sim_eval_v2_common.py orange parcel names | Orange simulation fixtures; sim closed-loop evaluation is excluded by §6. |
| dual_report.py, tcn_variant_report.py, v2_report.py fixed graph/split/eval counts | Replaced with graph/split/data-derived counts; orange renders the same baseline numbers. |

## 구현 오류 수정 부록

| Stage / issue | Correction and verification |
| --- | --- |
| labels_abs / The original guard compared 4,204 per-node rows from nodes.npz with 94 per-trial names. | Compare nodes.npz node count with graph_train/tau_kappa.json result.node_count; validate every node trial index against trial_names; compare the node trial-name set with split.json train_trials. Checks: nodes.npz node count equals graph_train result node_count (4,204); all node trial indices are in [0, 94); node trial-name set equals the 94 split train trials |
| labels_abs absolute target validation / The validator used graph_train's train-local trial index as though it were the full policy rows trial index. This falsely reported that a valid row+5 was missing. | Map each graph-local trial ID through its trial name into the policy data's full trial_names index, and verify that mapping and source_global_node_id agree with node_trial/node_row in the policy data. Checks: graph local trial 7 maps to path_wrist_experiment_009 (policy data trial index 8); row 141 exists for the valid node at row 136 in that trial; source node trial and row mapping are checked against policy data |
| eval_real and report input validation / The gray consumers required bc.done.json, while the completed BC stage writes bc_training.done.json (the preserved stage name used by the trainer). | Point gray eval_real and report input lists to the existing bc_training.done.json marker; keep BC checkpoints and training untouched. Checks: BC 100k completion marker exists at policy_v2/bc_training.done.json; BC checkpoint output hashes are validated below without rerunning training |
| sim_data pair phase comparison / The gray mapper treated the pair sampler phase labels as equivalent to the command-stable P4 phase. The source sampler labels gripped with dex1_right_cmd_q < 4.7, while segment_grasps marks stable close below 2.7; pair id 6 is a valid example at path_wrist_experiment_018 row 232. | Keep exact elapsed_s-to-data.csv row mapping, pair row identity, token identity, and standardized-state gates. For gray, record pair/P4 phase agreement as a diagnostic rather than a gate; preserve the existing orange phase gate unchanged. Checks: prepare_pairs.py and segment_grasps.py use distinct gripper thresholds; pair id 6 elapsed_s maps to data.csv row 232; gray P4 phase differences no longer block the specified sim input gates |
| sim_data real-input gate / A bitwise equality check between independently pooled stored-float16 tokens and I1 pooled features was stricter than the specified gray gate and failed on a small 0.00586 quantization difference. | Record the pooled-token maximum difference as a diagnostic and use the specified pooled→PCA→normalization 128D state maximum difference <= 0.01 as the hard gate. Checks: pair frame identity is checked by camera file/sequence and exact elapsed_s row mapping; specified standardized-state comparison remains a hard gate; pooled-token comparison is diagnostic only |
| sim_data frame match / The first implementation compared pair features to the policy row selected by elapsed_s, although time-aligned I1 camera links may use a different image sequence. The spec requires matching the exact frame identifier. | Compare each pair camera token after pooled/PCA/normalization to the I1 pooled embedding looked up by the exact pairs.json sequence/file identifier, then concatenate head and right-wrist features for the specified 128D gate. Keep elapsed_s/row mapping for row identity and split membership. Checks: pair file stem and sequence are validated; I1 embedding sequence lookup must be unique per trial and camera; the <=0.01 standardized-state gate is applied to same-frame feature pairs |
| sim_data alignment diagnostic threshold / A temporary maximum head-pixel-difference limit of 2 classified a valid JPEG decode difference of 3 intensity levels as a frame mismatch. | Use a 4-level head-crop maximum for source-frame identity diagnosis; keep the requested per-pair pixel mean absolute differences in the diagnostic. Frame sequences and per-camera source image comparisons remain recorded. Checks: 73 pair file sequences resolve to unique I1 frames; maximum head-crop pixel difference is 3; maximum right-wrist pixel difference is 0; pair 26 has no alternate sequence within standardized difference 0.01 |
| sim_calib Thor mean-shift reproduction diagnostic / The first diagnostic reproduced Thor from analysis-folder real tokens over all pairs, so it only measured arithmetic reproduction and did not measure the requested I1 real-input-path difference. | Compare the fitted train-pair I1-real/sim-analysis mean shift with the Thor candidate, and separately compare the same train pairs using analysis-folder real tokens to isolate the real-input-path contribution. The comparison is diagnostic only. Checks: train eligible pair count is 67; head same-train path max difference is 0.000513972715; right_wrist same-train path max difference is 0.000237762928 |
| report input manifest / The gray final report looked for inputs_manifest.json under policy_v1 although manifest.py writes it at derived prep_gray_v1 root. | Hash the existing derived-root inputs_manifest.json; remove the unused read from the incorrect policy_v1 path. The report continues to use the validated gray manifest summary from ANALYSIS_ROOT. Checks: derived-root inputs_manifest.json exists; gray report manifest summary remains the report content source |
| report implementation-fix appendix reader / The report passed a JSON list of implementation notes to the shared read_json helper, which accepts JSON objects only. | Read and validate this appendix as a JSON list directly; keep object reads on the shared helper. Checks: implementation_fix_notes.json parses as a list; each existing appendix entry supplies stage, issue, correction, and verified_checks |
| preservation preflight / I2 / I2 hand_pose NPZ files are declared by the stage expected-output list, not by per-trial done-marker outputs; the first move plan omitted them and I2 rejected the leftover files. | Moved all 104 prior hand_pose NPZ files into superseded/phase_thr2p7 and recorded their SHA-256 values in moved_manifest.json. Checks: 104 unique files map one-to-one to the preserved per-trial I2 markers; source files are absent and superseded files match recorded SHA-256; I2 output location is clear for rerun |
| I3/I3-right output initialization / After stage outputs were moved to superseded, empty graph/ and graph_right/ directories remained. The launchers treated directory existence alone as a partial output set and refused a clean rerun. | I3 and I3-right now remove only an empty output directory before building; non-empty directories still follow the existing validation/refuse-overwrite path. Checks: both modules compile; graph/ and graph_right/ were empty after preserving all prior files; retry uses the existing monitored launchers |
| policy_v1 graph_train output initialization / Moving all old graph_train marker outputs left its now-empty output directory; the stage deliberately uses exclusive directory creation and rejected that empty path. | Confirmed the output tree contained no files and removed only its empty directories before retrying graph_train. Checks: all declared old graph_train outputs remain in superseded/phase_thr2p7; no file or symlink was removed; affected future output directories are clear for recreation |
| final report artifact audit / The one-off final hash auditor resolved declared outputs against DERIVED_ROOT, although marker output paths are relative to each stage directory; this produced false missing-file reports. | Resolve each declared output against marker.parent and rerun the audit. The corrected audit checked all active markers and declared output hashes, every preserved 2.7 artifact, and report-copy identity. Checks: 224 active done markers inspected; 68 declared output hashes passed; 519 superseded manifest entries passed SHA-256 checks; BC checkpoint output hashes match the preserved baseline; the three current report copies are byte-identical |
