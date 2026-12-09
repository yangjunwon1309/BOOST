# BOOST 정책 학습 v1 — BC(flow) 대 Graph Critic

## 데이터·분할

| 항목 | 값 |
| --- | --- |
| trial_count | 101 |
| train_trials | 91 |
| held_out_trials | 10 |
| seed | 0 |
| held_out_trial_names | path_wrist_experiment_079, path_wrist_experiment_083, path_wrist_experiment_060, path_wrist_experiment_049, path_wrist_experiment_026, path_wrist_experiment_004, path_wrist_experiment_002, path_wrist_experiment_030, path_wrist_experiment_018, path_wrist_experiment_008 |
| train_rows | 31464 |
| held_out_rows | 3618 |
| all_rows | 35082 |
| row_interval_p50_ms | 39.51 |
| node_target_count | 6237 |
| node_feature_max_abs_diff | 0 |
| state_dim | 220 |
| action_dim | 8 |

### 상태 열

| state index | state column |
| --- | --- |
| 0–63 | head PCA feature 0–63 |
| 64–127 | left_wrist PCA feature 0–63 |
| 128–191 | right_wrist PCA feature 0–63 |
| 192 | q_right_shoulder_pitch_joint |
| 193 | q_right_shoulder_roll_joint |
| 194 | q_right_shoulder_yaw_joint |
| 195 | q_right_elbow_joint |
| 196 | q_right_wrist_roll_joint |
| 197 | q_right_wrist_pitch_joint |
| 198 | q_right_wrist_yaw_joint |
| 199 | dq_right_shoulder_pitch_joint |
| 200 | dq_right_shoulder_roll_joint |
| 201 | dq_right_shoulder_yaw_joint |
| 202 | dq_right_elbow_joint |
| 203 | dq_right_wrist_roll_joint |
| 204 | dq_right_wrist_pitch_joint |
| 205 | dq_right_wrist_yaw_joint |
| 206 | q_waist_yaw_joint |
| 207 | q_waist_roll_joint |
| 208 | q_waist_pitch_joint |
| 209 | dex1_right_q |
| 210 | dex1_right_dq |
| 211 | right_hand_p_x |
| 212 | right_hand_p_y |
| 213 | right_hand_p_z |
| 214 | right_hand_R6_0 |
| 215 | right_hand_R6_1 |
| 216 | right_hand_R6_2 |
| 217 | right_hand_R6_3 |
| 218 | right_hand_R6_4 |
| 219 | right_hand_R6_5 |

### action 열

| index | action column |
| --- | --- |
| 0 | cmd_q_right_shoulder_pitch_joint |
| 1 | cmd_q_right_shoulder_roll_joint |
| 2 | cmd_q_right_shoulder_yaw_joint |
| 3 | cmd_q_right_elbow_joint |
| 4 | cmd_q_right_wrist_roll_joint |
| 5 | cmd_q_right_wrist_pitch_joint |
| 6 | cmd_q_right_wrist_yaw_joint |
| 7 | dex1_right_cmd_q |

## Flow 설정

| 항목 | 값 |
| --- | --- |
| BC / GC condition dimensions | 220 / 228 |
| BC / GC target dimensions | 8 / 7 |
| hidden / condition hidden | 512 / 256 |
| AdaLN-Zero residual blocks | 4 |
| time Fourier features | sin/cos × 64; phase scale 1000 |
| activations / LayerNorm ε | SiLU; GELU(tanh); 1e-6 |
| linear initialization | LeCun normal; AdaLN-Zero scale/bias/gate = 0 |
| batch / steps / seed | 256 / 100000 / 0 |
| optimizer | Adam beta=(0.9,0.999) eps=1e-8 no weight decay |
| learning rate | peak 0.0003; warmup 500; linear warmup then cosine to zero |
| EMA | power 0.75; max decay 0.9999 |
| time distribution | 0.999 * (1 - Beta(1.5,1)) |
| sampling | Euler 10 steps, evaluation epsilon=0 |
| loss | mean((v(c,(1-t)epsilon+t*y,t) - (y-epsilon))**2) |

## Graph train

| 항목 | 값 |
| --- | --- |
| train trials | 91 |
| nodes / rows | 6402 / 31464 |
| τ | 40.14 |
| κ | 0.2164 |
| bridges total / same-trial / cross-trial | 1998 / 1191 / 807 |
| cross-trial phase crossings | 0 |
| pre-grasp ↔ post-release bridges | 0 |
| C < C_own fraction | 0.9138 |
| shortening p50 / p90 (rows) | 32 / 81 |
| C_start / trial length median | 0.7641 |
| hard checks | all pass |

## 라벨

| 항목 | 값 |
| --- | --- |
| rows / state / zhat / goals / weights | 31464 / [31464, 220] / [31464, 7] / [31464, 17, 7] / [31464, 17] |
| τ / κ / κ_z | 40.14 / 0.2164 / 3.217 |
| candidate count p50 / p90 | 2 / 5 |
| nearest replacement count | 1863 |
| MAP slot fraction | 0.3783 |
| exp weight entropy p50 | 1.17 |
| max-weight slot is MAP fraction | 0.3763 |
| same-trial candidate fraction | 0.9781 |
| solver fallback / not converged | 2500 / 2195 |
| hard checks | all pass |

## IK 검사

LOCAL DLS, λ=1e-3, ‖dq‖≤0.2 rad, 최대 100회, 종료 1 mm·0.5°. 위치 오차 p50/p99/max (mm), 회전 오차 p50/p99/max (°). 임의 국소 검사는 p50/p99.

| 검사 | 개수 | 위치 오차 | 회전 오차 | 판정/기록 |
| --- | --- | --- | --- | --- |
| FK consistency | 35181 | 0 / 0 / 0 | 0 / 0 / 0 | pass |
| train local round-trip | 2000 | 0.4237 / 0.9912 | 0.008557 / 0.3674 | pass |
| random local round-trip | 1000 | 0.5245 / 0.9917 | 0.005077 / 0.369 | success 1; failed 0 |

## 학습 손실

| step | BC MSE | GC MSE |
| --- | --- | --- |
| 5000 | 0.0435948 | 0.212567 |
| 10000 | 0.0430492 | 0.129145 |
| 15000 | 0.0359679 | 0.109618 |
| 20000 | 0.0209054 | 0.081079 |
| 25000 | 0.0179798 | 0.0780056 |
| 30000 | 0.0151266 | 0.121124 |
| 35000 | 0.0194236 | 0.0897206 |
| 40000 | 0.0122134 | 0.0947318 |
| 45000 | 0.0237334 | 0.0912717 |
| 50000 | 0.0147891 | 0.0747403 |
| 55000 | 0.00761613 | 0.0382238 |
| 60000 | 0.00552462 | 0.0492809 |
| 65000 | 0.00514418 | 0.0730841 |
| 70000 | 0.00627805 | 0.0599705 |
| 75000 | 0.00743113 | 0.0423786 |
| 80000 | 0.00192885 | 0.0448106 |
| 85000 | 0.00319773 | 0.0561099 |
| 90000 | 0.00148192 | 0.0341868 |
| 95000 | 0.00804917 | 0.0539598 |
| 100000 | 0.00723887 | 0.0624865 |

## Held-out action 평가

팔 오차는 7관절 RMSE 평균(rad), 그리퍼 오차는 RMSE(rad). IK 하한은 실제 다음 EE pose를 IK로 풀어 기록 명령과 비교.

| 출처 | checkpoint | phase | count | 팔 관절 RMSE (7) | 팔 RMSE 평균 | 그리퍼 RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| IK lower bound | — | pre-grasp | 1430 | [0.08877, 0.103, 0.08454, 0.132, 0.0642, 0.07938, 0.09135] | 0.0919 | — |
| IK lower bound | — | grasping | 1535 | [0.115, 0.05596, 0.1092, 0.1752, 0.1271, 0.12, 0.1422] | 0.1207 | — |
| IK lower bound | — | post-release | 603 | [0.1042, 0.0763, 0.09525, 0.123, 0.1273, 0.1482, 0.126] | 0.1143 | — |
| BC row | 25000 | pre-grasp | 1430 | [0.03897, 0.03637, 0.0312, 0.05202, 0.03625, 0.03348, 0.0339] | 0.03746 | 0.06051 |
| BC row | 25000 | grasping | 1535 | [0.06303, 0.03674, 0.04127, 0.07314, 0.05122, 0.05357, 0.04427] | 0.05189 | 0.127 |
| BC row | 25000 | post-release | 653 | [0.05476, 0.04048, 0.04486, 0.05975, 0.04915, 0.05822, 0.04238] | 0.04994 | 0.09696 |
| BC t+5 | 25000 | pre-grasp | 282 | [0.03922, 0.03725, 0.03195, 0.05356, 0.03536, 0.03399, 0.03429] | 0.03795 | 0.06132 |
| BC t+5 | 25000 | grasping | 308 | [0.06264, 0.03792, 0.04337, 0.07386, 0.05288, 0.05397, 0.04537] | 0.05286 | 0.1271 |
| BC t+5 | 25000 | post-release | 120 | [0.05555, 0.03845, 0.04387, 0.05962, 0.0464, 0.05707, 0.04201] | 0.049 | 0.08905 |
| BC row | 50000 | pre-grasp | 1430 | [0.0391, 0.03787, 0.03171, 0.05306, 0.03753, 0.03425, 0.03608] | 0.03851 | 0.0571 |
| BC row | 50000 | grasping | 1535 | [0.06625, 0.03659, 0.04213, 0.07525, 0.05325, 0.05438, 0.04605] | 0.05342 | 0.1195 |
| BC row | 50000 | post-release | 653 | [0.05443, 0.04072, 0.04554, 0.06258, 0.0501, 0.05979, 0.04455] | 0.0511 | 0.09264 |
| BC t+5 | 50000 | pre-grasp | 282 | [0.03933, 0.03834, 0.03224, 0.05434, 0.03722, 0.03512, 0.03688] | 0.03907 | 0.05885 |
| BC t+5 | 50000 | grasping | 308 | [0.06579, 0.03794, 0.0446, 0.07588, 0.05538, 0.0549, 0.04757] | 0.05458 | 0.1198 |
| BC t+5 | 50000 | post-release | 120 | [0.05484, 0.03823, 0.04338, 0.06214, 0.04647, 0.05975, 0.04432] | 0.04988 | 0.08258 |
| BC row | 75000 | pre-grasp | 1430 | [0.03931, 0.03858, 0.03248, 0.05397, 0.0384, 0.03525, 0.03767] | 0.03938 | 0.0578 |
| BC row | 75000 | grasping | 1535 | [0.06697, 0.03703, 0.04302, 0.07583, 0.05485, 0.05683, 0.04861] | 0.05473 | 0.1182 |
| BC row | 75000 | post-release | 653 | [0.05442, 0.04078, 0.04588, 0.06261, 0.05067, 0.06148, 0.04585] | 0.05167 | 0.09263 |
| BC t+5 | 75000 | pre-grasp | 282 | [0.03936, 0.03902, 0.03299, 0.0552, 0.03824, 0.03611, 0.0387] | 0.03995 | 0.06044 |
| BC t+5 | 75000 | grasping | 308 | [0.06644, 0.03828, 0.04555, 0.07648, 0.05704, 0.05747, 0.05013] | 0.05591 | 0.1183 |
| BC t+5 | 75000 | post-release | 120 | [0.05459, 0.03857, 0.04346, 0.06187, 0.04677, 0.06126, 0.0459] | 0.05034 | 0.0832 |
| BC row | 100000 | pre-grasp | 1430 | [0.0396, 0.03865, 0.03266, 0.05457, 0.03894, 0.03585, 0.03827] | 0.03979 | 0.05848 |
| BC row | 100000 | grasping | 1535 | [0.06732, 0.03726, 0.04326, 0.0768, 0.05587, 0.05762, 0.04986] | 0.05543 | 0.1185 |
| BC row | 100000 | post-release | 653 | [0.05447, 0.041, 0.04629, 0.06345, 0.0514, 0.06247, 0.0471] | 0.05231 | 0.09248 |
| BC t+5 | 100000 | pre-grasp | 282 | [0.03965, 0.03912, 0.03314, 0.05578, 0.03883, 0.03692, 0.0393] | 0.04039 | 0.06098 |
| BC t+5 | 100000 | grasping | 308 | [0.06674, 0.0386, 0.04583, 0.07733, 0.05819, 0.05824, 0.05138] | 0.05662 | 0.1188 |
| BC t+5 | 100000 | post-release | 120 | [0.05458, 0.03868, 0.04385, 0.06269, 0.04739, 0.06236, 0.04716] | 0.05096 | 0.0833 |

## Held-out GC 목표 평가

EE 위치 p50/p90 (mm), 회전 p50/p90 (°), IK 팔 목표 평균 RMSE(rad), 그리퍼 RMSE(rad), IK 실패율.

| 출처 | checkpoint | phase | count | EE pos p50 | EE pos p90 | EE rot p50 | EE rot p90 | 팔 관절 RMSE (7) | 팔 RMSE 평균 | 그리퍼 RMSE | IK 실패율 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GC | 25000 | pre-grasp | 282 | 8.211 | 21.13 | 3.321 | 6.177 | [0.1083, 0.1158, 0.09638, 0.1645, 0.08167, 0.1073, 0.1184] | 0.1132 | 0.452 | 0.007092 |
| GC | 25000 | grasping | 308 | 10.25 | 21.27 | 3.515 | 6.681 | [0.1255, 0.06648, 0.1223, 0.1991, 0.1572, 0.1525, 0.1749] | 0.1426 | 0.4485 | 0.07792 |
| GC | 25000 | post-release | 120 | 12.11 | 26.7 | 4.946 | 9.03 | [0.1247, 0.08969, 0.1188, 0.157, 0.1478, 0.1997, 0.1623] | 0.1428 | 0.2758 | 0 |
| GC | 50000 | pre-grasp | 282 | 8.416 | 21.69 | 3.256 | 6.203 | [0.1082, 0.1161, 0.09649, 0.1649, 0.08151, 0.1068, 0.1189] | 0.1133 | 0.4393 | 0.007092 |
| GC | 50000 | grasping | 308 | 10.37 | 21.3 | 3.633 | 6.671 | [0.1252, 0.0668, 0.1234, 0.1994, 0.1588, 0.1531, 0.1759] | 0.1432 | 0.45 | 0.07792 |
| GC | 50000 | post-release | 120 | 12.06 | 27.03 | 4.905 | 9.346 | [0.1238, 0.09022, 0.1188, 0.1597, 0.1493, 0.2011, 0.1627] | 0.1437 | 0.2671 | 0 |
| GC | 75000 | pre-grasp | 282 | 8.427 | 21.15 | 3.259 | 6.161 | [0.1082, 0.1161, 0.0969, 0.1649, 0.08189, 0.1071, 0.119] | 0.1134 | 0.432 | 0.007092 |
| GC | 75000 | grasping | 308 | 10.66 | 21.73 | 3.552 | 6.553 | [0.1252, 0.06689, 0.1235, 0.1992, 0.1576, 0.1528, 0.1744] | 0.1428 | 0.4413 | 0.07143 |
| GC | 75000 | post-release | 120 | 12.04 | 27.26 | 4.89 | 9.33 | [0.1239, 0.09007, 0.1188, 0.16, 0.1494, 0.2015, 0.1622] | 0.1437 | 0.2683 | 0 |
| GC | 100000 | pre-grasp | 282 | 8.504 | 21.56 | 3.264 | 6.149 | [0.1081, 0.1161, 0.09688, 0.1649, 0.082, 0.1071, 0.1194] | 0.1135 | 0.4306 | 0.007092 |
| GC | 100000 | grasping | 308 | 10.69 | 21.7 | 3.57 | 6.503 | [0.1251, 0.06697, 0.1235, 0.2001, 0.1579, 0.1535, 0.1747] | 0.1431 | 0.4379 | 0.07468 |
| GC | 100000 | post-release | 120 | 12.01 | 27.11 | 4.868 | 9.219 | [0.1241, 0.09001, 0.1189, 0.1605, 0.1496, 0.2016, 0.162] | 0.1438 | 0.2725 | 0 |
| teacher MAP | — | pre-grasp | 282 | 13.85 | 42.2 | 4.886 | 11.82 | [0.1233, 0.1175, 0.106, 0.183, 0.09649, 0.1289, 0.1364] | 0.1274 | 1.09 | 0.03191 |
| teacher MAP | — | grasping | 308 | 22.71 | 44.42 | 6.849 | 13.45 | [0.1416, 0.07909, 0.1459, 0.2546, 0.2206, 0.1965, 0.2269] | 0.1807 | 1.263 | 0.1136 |
| teacher MAP | — | post-release | 120 | 23.58 | 43.56 | 8.798 | 18.19 | [0.1338, 0.104, 0.1231, 0.2018, 0.1712, 0.228, 0.1601] | 0.1603 | 1.513 | 0.08333 |
| teacher highest-weight node | — | pre-grasp | 282 | 14.04 | 42.2 | 4.915 | 11.82 | [0.1233, 0.1175, 0.106, 0.1829, 0.09654, 0.1289, 0.1364] | 0.1274 | 1.09 | 0.03191 |
| teacher highest-weight node | — | grasping | 308 | 22.71 | 44.42 | 6.849 | 13.45 | [0.1416, 0.07909, 0.1459, 0.2546, 0.2206, 0.1965, 0.2269] | 0.1807 | 1.263 | 0.1136 |
| teacher highest-weight node | — | post-release | 120 | 23.58 | 43.56 | 8.798 | 18.19 | [0.1338, 0.104, 0.1231, 0.2018, 0.1712, 0.228, 0.1601] | 0.1603 | 1.513 | 0.08333 |

### GC graph coverage

| phase | 후보 포함 비율 |
| --- | --- |
| pre-grasp | 0.08112 |
| grasping | 0.01303 |
| post-release | 0.006126 |

## 자원·단계 시간

| stage | wall (s) | 최대 PSS (bytes) | MemoryMax (bytes) | GPU allocated (bytes) | GPU reserved (bytes) |
| --- | --- | --- | --- | --- | --- |
| split | 1.01078 | 7617536 | 18235791769 | — | — |
| tests | 2.02805 | 601865216 | 18176589824 | — | — |
| ik | 8.35268 | 768690176 | 14777840435 | — | — |
| data | 10.2027 | 1197927424 | 18215845888 | — | — |
| graph_train | 22.4273 | 815176704 | 18215341260 | — | — |
| labels | 30.6953 | 1655120896 | 18248197734 | — | — |
| bc | 363.828 | 1684979712 | 18172480716 | 145088000 | 155189248 |
| gc | 400.138 | 1744888832 | 18678680780 | 160763392 | 171966464 |
| eval | 10.5933 | 1652354048 | 17594459750 | 40856576 | 54525952 |

## commit

dfda3fe Fix bc-gc-v1 eval: reuse existing evaluation directory
8746316 Add numeric policy report generator
52489f9 Add held-out BC and GC evaluation
da44ae8 Implement flow model, BC training, and inference
c8b37fb Fix bc-gc-v1 data: source nodes and verify GSR features

오프라인 지표는 시연 재현도이며, GC는 그래프 최적 경로로 시연에서 의도적으로 벗어나므로 성공률을 대신하지 않는다.
