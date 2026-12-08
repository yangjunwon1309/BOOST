# BOOST object pose graph v1 report

## §2 recorded CAD values and requested changes

Change 1, CAD stop gate: distance > 30 mm or normal angle > 45°
Change 2, observations: `apriltag_head_offline.csv`; P3 image re-detection: 0 trials
Offline CSV totals: 101 trials; box: 8862 detections; parcel_orange: 11605 detections; tag size: 0.050 m
Resume rule: code commit is provenance only; P0 reused 101/101 done records and results because trial input SHA-256 (including offline CSV) and configuration hash match `inputs_manifest.json` (e287ac14f65077e330259148c9517d99e4b8d60156145f2022b9d6416c8e0b4a); recorded P0 code commit(s): 42a4b451861acf343de26763dcb8327fdb0f540a; P0 input parsing, FK, and time-alignment code unchanged in `git diff 42a4b45..HEAD`.

| object | CAD path | sha256 | bbox (m) | tag center to surface (mm) | normal angle (°) | nearest surface point in object frame (m) | quaternion norm | tag z · object z |
|---|---|---|---|---:|---:|---|---:|---:|
| box | boost/sim/mujoco/assets/box_parcel_room/photo_texture/box_cardboard.obj | 177eec17897af2b2f7b1eddcad1807ea929932c2174c698c89dcff79c973b921 | 0.200 × 0.237 × 0.099 | 10.350 | 0.000 | [-0.006740448, 0.003598938, 0.013500000] | 1.000000 | -1.000000 |
| parcel_orange | /media/yjw/Extreme SSD/parcel_orange/parcel_orange.obj | ae97d611b25c073daa4c3421bfea4430fe53b2d97ff45ccf78d04707f6287b75 | 0.199618 × 0.180704 × 0.058997 | 0.586 | 19.869 | [0.000194376, 0.005568060, 0.054151884] | 1.000030 | -0.999842 |

head_camera parent: torso_link; crop: [0, 0, 640, 480]
T_parent_cam xyz m: [0.092978839059, 0.01753, 0.465225339059]; quat wxyz: [0.255707185749, -0.659252482101, 0.659252482101, -0.255707185749]
optical x in torso: [0.0, -1.0, 0.0]; optical z in torso: [0.6743023875843549, 0.0, -0.7384553406253072]
head intrinsics fx/fy/cx/cy: [481.5342051, 497.6123241, 350.6096702, 268.8452522]; distortion: [0.4664939317, -0.02582157506, -0.09551809725, 0.09222191365, 0.1217519067]

Report build monotonic duration s: 18.076

DATA_ROOT: /media/yjw/Extreme SSD/box_parcel_orange
Schema v4 trials: 101 / expected 101
Top-level SSD entries: path_wrist_experiment_001, path_wrist_experiment_002, path_wrist_experiment_003, path_wrist_experiment_004, path_wrist_experiment_005, path_wrist_experiment_006, path_wrist_experiment_007, path_wrist_experiment_008, path_wrist_experiment_009, path_wrist_experiment_010, path_wrist_experiment_011, path_wrist_experiment_012, path_wrist_experiment_013, path_wrist_experiment_014, path_wrist_experiment_015, path_wrist_experiment_016, path_wrist_experiment_017, path_wrist_experiment_018, path_wrist_experiment_019, path_wrist_experiment_020, path_wrist_experiment_021, path_wrist_experiment_022, path_wrist_experiment_023, path_wrist_experiment_024, path_wrist_experiment_025, path_wrist_experiment_026, path_wrist_experiment_027, path_wrist_experiment_028, path_wrist_experiment_029, path_wrist_experiment_030, path_wrist_experiment_031, path_wrist_experiment_032, path_wrist_experiment_033, path_wrist_experiment_034, path_wrist_experiment_035, path_wrist_experiment_036, path_wrist_experiment_037, path_wrist_experiment_038, path_wrist_experiment_039, path_wrist_experiment_040, path_wrist_experiment_041, path_wrist_experiment_042, path_wrist_experiment_043, path_wrist_experiment_044, path_wrist_experiment_045, path_wrist_experiment_046, path_wrist_experiment_047, path_wrist_experiment_048, path_wrist_experiment_049, path_wrist_experiment_050, path_wrist_experiment_051, path_wrist_experiment_052, path_wrist_experiment_053, path_wrist_experiment_054, path_wrist_experiment_055, path_wrist_experiment_056, path_wrist_experiment_057, path_wrist_experiment_058, path_wrist_experiment_059, path_wrist_experiment_060, path_wrist_experiment_061, path_wrist_experiment_062, path_wrist_experiment_063, path_wrist_experiment_064, path_wrist_experiment_065, path_wrist_experiment_066, path_wrist_experiment_067, path_wrist_experiment_068, path_wrist_experiment_069, path_wrist_experiment_070, path_wrist_experiment_071, path_wrist_experiment_072, path_wrist_experiment_073, path_wrist_experiment_074, path_wrist_experiment_075, path_wrist_experiment_076, path_wrist_experiment_077, path_wrist_experiment_078, path_wrist_experiment_079, path_wrist_experiment_080, path_wrist_experiment_081, path_wrist_experiment_082, path_wrist_experiment_083, path_wrist_experiment_084, path_wrist_experiment_085, path_wrist_experiment_086, path_wrist_experiment_087, path_wrist_experiment_088, path_wrist_experiment_089, path_wrist_experiment_090, path_wrist_experiment_091, path_wrist_experiment_092, path_wrist_experiment_093, path_wrist_experiment_094, path_wrist_experiment_095, path_wrist_experiment_096, path_wrist_experiment_097, path_wrist_experiment_098, path_wrist_experiment_099, path_wrist_experiment_100, path_wrist_experiment_101, trial_quality_metadata.csv
Incomplete trial count: 0

## P0 data and offline AprilTag observations

| trial | rows | row Δ ms p50/p90/max | row_valid fraction | valid fractions | head frames | head Δ ms p50/max | sequence gaps | receive-capture ms p50/p90/max | images count/bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| path_wrist_experiment_001 | 270 | 39.5591/40.2000/43.6455 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 266 | 33.3464/38.7934 | 0 | 29.6802/30.3088/31.3745 | 796/59534779 |
| path_wrist_experiment_002 | 373 | 39.2381/40.1645/42.4070 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 0.9946380697050938, "right_wrist_valid": 0.9946380697050938, "robot_state_valid": 1.0} | 358 | 33.3421/66.6234 | 1 | 29.7263/30.3918/38.0556 | 1076/81165788 |
| path_wrist_experiment_003 | 289 | 39.2360/40.1776/40.7542 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 278 | 33.3507/38.2055 | 0 | 29.6575/30.3473/30.8338 | 834/61933638 |
| path_wrist_experiment_004 | 458 | 39.4197/40.1289/40.7636 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 445 | 33.3503/36.4569 | 0 | 29.9013/30.3888/31.2495 | 1335/103645755 |
| path_wrist_experiment_005 | 297 | 39.4775/40.1264/40.7990 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 290 | 33.3484/35.6072 | 0 | 29.9905/30.3542/31.1063 | 870/63837071 |
| path_wrist_experiment_006 | 340 | 39.4380/40.1302/40.9303 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 331 | 33.3434/36.2590 | 0 | 29.7173/30.4041/33.8559 | 995/74004533 |
| path_wrist_experiment_007 | 437 | 39.3831/40.0618/41.7772 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 417 | 33.3512/37.3379 | 0 | 29.8501/30.3637/31.7345 | 1251/93879250 |
| path_wrist_experiment_008 | 360 | 39.3836/40.1486/40.9235 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 355 | 33.3517/34.8985 | 0 | 29.7804/30.2181/31.6149 | 1065/76994340 |
| path_wrist_experiment_009 | 378 | 39.3829/40.1001/40.7913 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 362 | 33.3398/37.2566 | 0 | 29.8306/30.4469/31.2966 | 1086/76554854 |
| path_wrist_experiment_010 | 525 | 39.5198/40.1385/43.4142 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 519 | 33.3507/37.0246 | 0 | 29.8827/30.4253/32.0879 | 1557/119682526 |
| path_wrist_experiment_011 | 390 | 39.4822/40.1778/41.1204 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 381 | 33.3493/39.7022 | 0 | 29.6426/30.3287/31.0016 | 1143/85808009 |
| path_wrist_experiment_012 | 425 | 39.4733/40.1068/42.5488 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 413 | 33.3505/36.3061 | 0 | 29.8840/30.3847/31.2825 | 1239/92988774 |
| path_wrist_experiment_013 | 328 | 39.2651/40.1321/42.9143 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 313 | 33.3519/35.2839 | 0 | 30.0219/30.4178/31.0724 | 939/70839454 |
| path_wrist_experiment_014 | 289 | 39.3698/40.1454/40.9265 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 277 | 33.3545/34.7213 | 0 | 29.8066/30.4551/32.0715 | 830/62224590 |
| path_wrist_experiment_015 | 406 | 39.2740/40.1064/40.8171 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 389 | 33.3543/38.5591 | 0 | 29.8471/30.4124/32.5973 | 1167/88377532 |
| path_wrist_experiment_016 | 289 | 39.2561/40.1630/40.9271 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 278 | 33.3370/39.5611 | 0 | 29.6830/30.3905/31.1102 | 834/63355804 |
| path_wrist_experiment_017 | 392 | 39.2984/40.1505/40.7400 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 372 | 33.3453/37.3385 | 0 | 29.8497/30.3848/31.5104 | 1116/85852755 |
| path_wrist_experiment_018 | 317 | 39.6132/40.1049/40.6943 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 307 | 33.3502/39.2846 | 0 | 29.7276/30.3144/31.1698 | 922/69402108 |
| path_wrist_experiment_019 | 322 | 39.5211/40.1908/40.8652 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 319 | 33.3391/36.7619 | 0 | 29.8033/30.3024/31.1404 | 957/71515423 |
| path_wrist_experiment_020 | 340 | 39.5104/40.0394/40.7746 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 319 | 33.3563/37.2502 | 0 | 29.8326/30.2874/30.9544 | 957/68853941 |
| path_wrist_experiment_021 | 278 | 39.7320/40.0759/41.3542 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 274 | 33.3565/35.7985 | 0 | 29.9130/30.3883/31.4973 | 822/59930924 |
| path_wrist_experiment_022 | 564 | 39.5591/40.1511/40.8977 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 547 | 33.3541/36.8276 | 0 | 29.8376/30.3295/33.6919 | 1642/119286876 |
| path_wrist_experiment_023 | 523 | 39.4907/40.0824/41.1361 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 0.9980879541108987, "right_wrist_valid": 0.9980879541108987, "robot_state_valid": 1.0} | 493 | 33.3531/36.3977 | 0 | 29.7655/30.3983/32.0898 | 1480/111613259 |
| path_wrist_experiment_024 | 294 | 39.5668/40.1043/41.0075 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 284 | 33.3558/37.2402 | 0 | 29.6798/30.2343/31.2606 | 852/63832354 |
| path_wrist_experiment_025 | 279 | 39.5270/40.0488/42.2809 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 267 | 33.3365/38.5648 | 0 | 29.6340/30.3814/30.8758 | 802/58130290 |
| path_wrist_experiment_026 | 277 | 39.5952/40.1208/41.2661 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 270 | 33.3245/39.3996 | 0 | 29.5070/30.3346/31.2510 | 810/59612106 |
| path_wrist_experiment_027 | 274 | 39.6176/40.1015/41.1353 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 266 | 33.3513/38.4716 | 0 | 29.6933/30.3244/30.8607 | 798/58781835 |
| path_wrist_experiment_028 | 274 | 39.2160/40.0521/42.0495 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 255 | 33.3402/36.8630 | 0 | 29.4260/30.3450/34.3072 | 766/55124497 |
| path_wrist_experiment_029 | 914 | 39.6220/40.1006/42.1156 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 886 | 33.3457/39.2962 | 0 | 29.8107/30.3738/31.2515 | 2656/206759147 |
| path_wrist_experiment_030 | 282 | 39.6371/40.1392/41.2220 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 276 | 33.3380/37.5600 | 0 | 29.6676/30.3810/30.8546 | 828/62086842 |
| path_wrist_experiment_031 | 276 | 39.6015/40.1101/41.2387 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 268 | 33.3570/35.2225 | 0 | 29.8554/30.3203/30.8783 | 804/58347212 |
| path_wrist_experiment_032 | 288 | 39.4869/40.0585/40.6758 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 272 | 33.3574/35.0046 | 0 | 29.9823/30.4468/31.3468 | 817/60320411 |
| path_wrist_experiment_033 | 247 | 39.3864/40.1132/41.2198 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 236 | 33.3486/35.3223 | 0 | 29.8936/30.4138/31.4663 | 709/50876056 |
| path_wrist_experiment_034 | 286 | 39.4164/40.1314/41.3657 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 273 | 33.3516/36.1164 | 0 | 29.8159/30.3389/30.9377 | 819/60041423 |
| path_wrist_experiment_035 | 261 | 39.5510/40.1113/41.2093 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 256 | 33.3542/37.1894 | 0 | 29.8105/30.3589/31.2714 | 768/57383618 |
| path_wrist_experiment_036 | 267 | 39.3262/40.1001/41.8646 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 253 | 33.3579/35.0417 | 0 | 29.9288/30.3812/32.1127 | 759/54056566 |
| path_wrist_experiment_037 | 263 | 39.6018/40.1105/41.4332 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 253 | 33.3499/35.0657 | 0 | 29.9425/30.3831/30.9828 | 759/54446466 |
| path_wrist_experiment_038 | 251 | 39.6134/40.1452/40.6198 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 247 | 33.3456/35.1072 | 0 | 29.9644/30.4479/31.6581 | 741/53668442 |
| path_wrist_experiment_039 | 216 | 39.6664/40.2520/41.1630 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 216 | 33.3518/34.8109 | 0 | 29.9146/30.4454/31.0438 | 648/46687078 |
| path_wrist_experiment_040 | 301 | 39.6912/40.0675/40.9869 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 293 | 33.3360/36.2019 | 0 | 29.6819/30.3035/30.9304 | 879/64375594 |
| path_wrist_experiment_041 | 256 | 39.7364/40.0535/40.5599 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 248 | 33.3508/37.3657 | 0 | 29.5143/30.1550/30.6593 | 744/56356671 |
| path_wrist_experiment_042 | 254 | 39.6903/40.1461/40.9652 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 248 | 33.3258/36.1735 | 0 | 29.6007/30.3382/31.3203 | 744/55314397 |
| path_wrist_experiment_043 | 265 | 39.5518/40.1188/40.7636 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 254 | 33.3411/36.9605 | 0 | 29.8593/30.4424/31.2746 | 762/58770253 |
| path_wrist_experiment_044 | 286 | 39.6603/40.0667/40.8987 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 272 | 33.3422/39.7308 | 0 | 29.6243/30.2926/31.1107 | 816/60293111 |
| path_wrist_experiment_045 | 254 | 39.6688/40.0072/40.5738 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 240 | 33.3533/36.2209 | 0 | 29.7679/30.3356/31.1894 | 719/52201103 |
| path_wrist_experiment_046 | 494 | 39.7062/40.0722/41.8572 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 476 | 33.3548/36.2143 | 0 | 29.6655/30.3017/31.1489 | 1428/110367061 |
| path_wrist_experiment_047 | 320 | 39.7368/40.0507/40.7238 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 310 | 33.3572/36.3880 | 0 | 29.8153/30.3690/31.4487 | 930/73247552 |
| path_wrist_experiment_048 | 298 | 39.6560/40.0456/41.0152 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 285 | 33.3521/36.8947 | 0 | 29.8578/30.4475/31.5573 | 855/65660999 |
| path_wrist_experiment_049 | 433 | 39.5178/40.1703/41.5077 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 420 | 33.3510/38.6704 | 0 | 29.7726/30.3102/31.2930 | 1260/97733777 |
| path_wrist_experiment_050 | 312 | 39.3423/40.1244/40.6092 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 299 | 33.3430/37.3901 | 0 | 29.7440/30.3998/31.2956 | 897/67023446 |
| path_wrist_experiment_051 | 246 | 39.3933/40.1302/41.0474 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 240 | 33.3457/36.4762 | 0 | 29.6404/30.3207/31.2984 | 720/51832864 |
| path_wrist_experiment_052 | 276 | 39.6206/40.1235/40.6839 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 269 | 33.3432/37.5659 | 0 | 29.7657/30.3447/31.7368 | 807/59403357 |
| path_wrist_experiment_053 | 248 | 39.7014/40.1097/41.0836 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 247 | 33.3431/40.1120 | 0 | 29.5789/30.3419/30.9501 | 741/54509349 |
| path_wrist_experiment_054 | 257 | 39.6721/40.0680/40.5047 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 247 | 33.3485/37.4126 | 0 | 29.6576/30.3424/30.9334 | 741/54667118 |
| path_wrist_experiment_055 | 399 | 39.5918/40.1747/41.8129 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 393 | 33.3400/38.7659 | 0 | 29.6957/30.3285/31.2949 | 1179/88745467 |
| path_wrist_experiment_056 | 265 | 39.7239/40.0453/41.8073 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 254 | 33.3345/37.3236 | 0 | 29.5465/30.1724/30.6541 | 762/56531784 |
| path_wrist_experiment_057 | 402 | 39.6544/40.0827/41.0787 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 391 | 33.3419/36.4236 | 0 | 29.9379/30.3951/31.0859 | 1173/89065801 |
| path_wrist_experiment_058 | 637 | 39.5428/40.0899/41.0942 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 610 | 33.3464/37.3428 | 0 | 29.9180/30.3898/35.0658 | 1831/147564001 |
| path_wrist_experiment_059 | 276 | 39.6503/40.0600/40.8413 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 269 | 33.3552/35.6292 | 0 | 29.9749/30.4846/31.3472 | 806/59188077 |
| path_wrist_experiment_060 | 301 | 39.2277/40.0214/40.7288 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 277 | 33.3402/38.5020 | 0 | 29.7014/30.3672/30.8817 | 831/59593884 |
| path_wrist_experiment_061 | 342 | 39.3042/40.1677/40.9401 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 334 | 33.3512/36.6056 | 0 | 29.8513/30.4591/31.2975 | 1003/77777241 |
| path_wrist_experiment_062 | 377 | 39.4804/40.1175/40.8278 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 368 | 33.3400/37.3644 | 0 | 29.6889/30.2499/31.0883 | 1106/84197971 |
| path_wrist_experiment_063 | 358 | 39.5700/40.0845/40.7040 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 352 | 33.3473/36.4788 | 0 | 29.8911/30.4012/31.2944 | 1055/82658334 |
| path_wrist_experiment_064 | 374 | 39.6774/40.1207/42.1796 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 366 | 33.3519/39.0885 | 0 | 29.9082/30.4005/31.2599 | 1096/83952090 |
| path_wrist_experiment_065 | 429 | 39.4436/40.1485/42.2078 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 420 | 33.3521/37.0195 | 0 | 29.6915/30.2998/34.4761 | 1258/98793471 |
| path_wrist_experiment_066 | 398 | 39.4444/40.1687/41.1713 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 389 | 33.3433/36.8362 | 0 | 29.6763/30.3358/31.2171 | 1166/90747048 |
| path_wrist_experiment_067 | 312 | 39.4657/40.1096/40.6967 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 297 | 33.3466/37.3589 | 0 | 29.8676/30.4049/31.3664 | 893/68049202 |
| path_wrist_experiment_068 | 351 | 39.4284/40.1456/40.8432 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 340 | 33.3534/36.3808 | 0 | 29.9274/30.4159/30.9964 | 1022/79748218 |
| path_wrist_experiment_069 | 386 | 39.5885/40.0760/40.6631 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 369 | 33.3461/36.8309 | 0 | 29.8101/30.3883/31.2469 | 1107/84692974 |
| path_wrist_experiment_070 | 386 | 39.5365/40.1323/40.7295 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 372 | 33.3544/37.5299 | 0 | 29.7788/30.3407/34.2551 | 1117/84889247 |
| path_wrist_experiment_071 | 363 | 39.5707/40.0839/40.6518 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 347 | 33.3547/37.1998 | 0 | 29.8649/30.3329/31.0203 | 1040/81227944 |
| path_wrist_experiment_072 | 337 | 39.3559/40.0639/40.9219 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 318 | 33.3500/38.2555 | 0 | 29.8800/30.3959/31.4277 | 954/72149099 |
| path_wrist_experiment_073 | 356 | 39.3050/40.0602/40.8356 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 334 | 33.3477/37.3031 | 0 | 29.8777/30.3802/31.0736 | 1002/75783271 |
| path_wrist_experiment_074 | 473 | 39.4883/40.1654/41.4645 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 462 | 33.3460/39.2973 | 0 | 29.7033/30.2981/31.2808 | 1384/109131154 |
| path_wrist_experiment_075 | 326 | 39.6177/40.1079/40.6128 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 323 | 33.3542/39.3010 | 0 | 29.8493/30.3746/31.9709 | 969/74979268 |
| path_wrist_experiment_076 | 450 | 39.5907/40.1151/40.8354 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 430 | 33.3484/37.0204 | 0 | 29.8873/30.4456/31.3070 | 1290/103656840 |
| path_wrist_experiment_077 | 427 | 39.4504/40.0954/40.7057 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 406 | 33.3445/36.3541 | 0 | 29.7629/30.3591/31.5864 | 1217/93582329 |
| path_wrist_experiment_078 | 340 | 39.5004/40.1349/40.5618 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 333 | 33.3576/37.6760 | 0 | 29.8726/30.4487/31.7136 | 994/77340009 |
| path_wrist_experiment_079 | 477 | 39.4332/40.0479/40.7779 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 446 | 33.3430/37.1220 | 0 | 29.9473/30.3779/31.4876 | 1338/106050650 |
| path_wrist_experiment_080 | 329 | 39.1648/40.0450/41.4816 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 299 | 33.3404/39.4681 | 0 | 29.5730/30.3630/30.6993 | 898/71082701 |
| path_wrist_experiment_081 | 437 | 39.5583/40.0940/40.4698 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 429 | 33.3564/37.4890 | 0 | 29.8200/30.3828/31.4147 | 1285/98981135 |
| path_wrist_experiment_082 | 404 | 39.5700/40.0728/40.9571 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 384 | 33.3502/36.5356 | 0 | 29.6074/30.3494/31.1980 | 1152/87753628 |
| path_wrist_experiment_083 | 350 | 39.5211/40.1736/40.7431 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 335 | 33.3428/37.6002 | 0 | 29.8427/30.3909/31.1995 | 994/74734634 |
| path_wrist_experiment_084 | 346 | 39.4531/40.0452/41.2062 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 324 | 33.3556/36.5051 | 0 | 29.9345/30.4251/31.2773 | 972/75296546 |
| path_wrist_experiment_085 | 328 | 39.4185/40.0922/41.0376 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 310 | 33.3568/35.0701 | 0 | 29.9422/30.4674/32.2098 | 930/70892595 |
| path_wrist_experiment_086 | 284 | 39.3470/40.1300/42.5956 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 273 | 33.3559/34.7890 | 0 | 30.0093/30.4515/32.9788 | 817/61126676 |
| path_wrist_experiment_087 | 275 | 39.6298/40.0536/40.3349 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 260 | 33.3498/35.0079 | 0 | 29.8928/30.3462/30.9255 | 782/59398212 |
| path_wrist_experiment_088 | 274 | 39.7110/40.1880/40.6204 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 273 | 33.3551/35.2802 | 0 | 29.8403/30.3196/31.0909 | 816/62047975 |
| path_wrist_experiment_089 | 396 | 39.5771/40.1710/41.0089 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 388 | 33.3616/35.9330 | 0 | 29.8623/30.4173/31.2874 | 1163/91691578 |
| path_wrist_experiment_090 | 283 | 37.8040/40.8986/44.7565 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 277 | 33.3615/37.4235 | 0 | 29.1552/30.5141/33.9114 | 829/61272568 |
| path_wrist_experiment_091 | 303 | 39.6737/40.1026/41.0055 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 295 | 33.3528/34.7742 | 0 | 29.8847/30.3641/31.2751 | 885/64032612 |
| path_wrist_experiment_092 | 304 | 39.3773/40.1491/43.6098 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 291 | 33.3582/37.1960 | 0 | 29.7998/30.4668/36.7354 | 873/65520564 |
| path_wrist_experiment_093 | 370 | 39.6637/40.0827/40.7080 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 356 | 33.3419/39.3657 | 0 | 29.9526/30.4108/31.4598 | 1068/79392028 |
| path_wrist_experiment_094 | 323 | 39.6185/40.1608/41.3609 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 319 | 33.3471/36.7915 | 0 | 29.7674/30.3712/33.1359 | 959/71002975 |
| path_wrist_experiment_095 | 489 | 39.5788/40.2249/40.7778 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 481 | 33.3434/39.4387 | 0 | 29.7779/30.3356/31.3218 | 1441/109685318 |
| path_wrist_experiment_096 | 396 | 39.4415/40.0677/41.4367 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 369 | 33.3500/35.9089 | 0 | 29.8841/30.3879/30.8987 | 1107/82698320 |
| path_wrist_experiment_097 | 351 | 39.5699/40.1374/40.8342 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 341 | 33.3584/35.7776 | 0 | 30.0257/30.4553/31.1156 | 1023/78531882 |
| path_wrist_experiment_098 | 342 | 39.5831/40.1835/40.9073 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 339 | 33.3485/39.4094 | 0 | 29.8183/30.3987/32.4032 | 1019/76338814 |
| path_wrist_experiment_099 | 333 | 39.4799/40.0780/41.2184 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 316 | 33.3435/37.3434 | 0 | 29.8615/30.4335/31.6721 | 947/70973800 |
| path_wrist_experiment_100 | 334 | 39.6418/40.1292/40.8910 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 329 | 33.3453/36.1332 | 0 | 29.7738/30.4484/31.9531 | 989/74318890 |
| path_wrist_experiment_101 | 349 | 39.5021/40.0966/40.7717 | 1.0000 | {"dex1_left_cmd_valid": 1.0, "dex1_left_valid": 1.0, "dex1_right_cmd_valid": 1.0, "dex1_right_valid": 1.0, "left_wrist_valid": 1.0, "right_wrist_valid": 1.0, "robot_state_valid": 1.0} | 337 | 33.3427/36.9859 | 0 | 29.8320/30.4218/31.1261 | 1010/75366739 |

### offline detections by trial and object

Offline detection_pass fractions, all trials: {"box": {"apriltag": 0.015684946964567816, "clahe_upscaled": 0.007786052809749492, "standard": 0.9730309185285488, "upscaled": 0.00349808169713383}, "parcel_orange": {"apriltag": 0.34286945282205944, "clahe_upscaled": 0.03869021973287376, "standard": 0.5757862990090479, "upscaled": 0.04265402843601896}}
Offline reproj px p50/p90/max, all trials: {"box": [0.2622719990253023, 0.37722505520251803, 1.5300431992867045], "parcel_orange": [0.3919067270900033, 0.6908792004201939, 1.977329211157731]}

| trial | object | detections | detection_pass counts | detection_pass fractions | reproj px p50/p90/max |
| --- | --- | --- | --- | --- | --- |
| path_wrist_experiment_001 | box | 129 | {"apriltag": 15, "clahe_upscaled": 6, "standard": 107, "upscaled": 1} | {"apriltag": 0.11627906976744186, "clahe_upscaled": 0.046511627906976744, "standard": 0.8294573643410853, "upscaled": 0.007751937984496124} | 0.2813/0.6066/1.5025 |
| path_wrist_experiment_001 | parcel_orange | 120 | {"apriltag": 67, "clahe_upscaled": 1, "standard": 51, "upscaled": 1} | {"apriltag": 0.5583333333333333, "clahe_upscaled": 0.008333333333333333, "standard": 0.425, "upscaled": 0.008333333333333333} | 0.3842/0.6519/0.8264 |
| path_wrist_experiment_002 | box | 117 | {"clahe_upscaled": 3, "standard": 114} | {"clahe_upscaled": 0.02564102564102564, "standard": 0.9743589743589743} | 0.2582/0.3395/0.3989 |
| path_wrist_experiment_002 | parcel_orange | 85 | {"apriltag": 53, "standard": 30, "upscaled": 2} | {"apriltag": 0.6235294117647059, "standard": 0.35294117647058826, "upscaled": 0.023529411764705882} | 0.3972/0.5772/0.6787 |
| path_wrist_experiment_003 | box | 50 | {"standard": 50} | {"standard": 1.0} | 0.2604/0.3214/0.5421 |
| path_wrist_experiment_003 | parcel_orange | 7 | {"apriltag": 1, "standard": 6} | {"apriltag": 0.14285714285714285, "standard": 0.8571428571428571} | 0.3485/0.4908/0.5653 |
| path_wrist_experiment_004 | box | 103 | {"standard": 102, "upscaled": 1} | {"standard": 0.9902912621359223, "upscaled": 0.009708737864077669} | 0.2867/0.4645/0.7032 |
| path_wrist_experiment_004 | parcel_orange | 55 | {"apriltag": 16, "standard": 39} | {"apriltag": 0.2909090909090909, "standard": 0.7090909090909091} | 0.1710/0.3695/0.5915 |
| path_wrist_experiment_005 | box | 85 | {"apriltag": 2, "standard": 83} | {"apriltag": 0.023529411764705882, "standard": 0.9764705882352941} | 0.2603/0.4061/0.9553 |
| path_wrist_experiment_005 | parcel_orange | 67 | {"apriltag": 26, "clahe_upscaled": 3, "standard": 37, "upscaled": 1} | {"apriltag": 0.3880597014925373, "clahe_upscaled": 0.04477611940298507, "standard": 0.5522388059701493, "upscaled": 0.014925373134328358} | 0.3695/0.5781/0.8111 |
| path_wrist_experiment_006 | box | 35 | {"clahe_upscaled": 2, "standard": 33} | {"clahe_upscaled": 0.05714285714285714, "standard": 0.9428571428571428} | 0.2529/0.4451/0.8278 |
| path_wrist_experiment_006 | parcel_orange | 3 | {"apriltag": 3} | {"apriltag": 1.0} | 0.3319/0.4507/0.4804 |
| path_wrist_experiment_007 | box | 288 | {"apriltag": 3, "standard": 285} | {"apriltag": 0.010416666666666666, "standard": 0.9895833333333334} | 0.2605/0.3568/0.7499 |
| path_wrist_experiment_007 | parcel_orange | 116 | {"apriltag": 49, "standard": 66, "upscaled": 1} | {"apriltag": 0.4224137931034483, "standard": 0.5689655172413793, "upscaled": 0.008620689655172414} | 0.3012/0.5124/0.7611 |
| path_wrist_experiment_008 | box | 269 | {"apriltag": 1, "standard": 267, "upscaled": 1} | {"apriltag": 0.0037174721189591076, "standard": 0.9925650557620818, "upscaled": 0.0037174721189591076} | 0.2790/0.3666/0.8811 |
| path_wrist_experiment_008 | parcel_orange | 143 | {"apriltag": 82, "clahe_upscaled": 5, "standard": 47, "upscaled": 9} | {"apriltag": 0.5734265734265734, "clahe_upscaled": 0.03496503496503497, "standard": 0.32867132867132864, "upscaled": 0.06293706293706294} | 0.2754/0.4627/0.7569 |
| path_wrist_experiment_009 | box | 169 | {"clahe_upscaled": 1, "standard": 168} | {"clahe_upscaled": 0.005917159763313609, "standard": 0.9940828402366864} | 0.2407/0.3349/0.5672 |
| path_wrist_experiment_009 | parcel_orange | 129 | {"apriltag": 68, "clahe_upscaled": 5, "standard": 54, "upscaled": 2} | {"apriltag": 0.5271317829457365, "clahe_upscaled": 0.03875968992248062, "standard": 0.4186046511627907, "upscaled": 0.015503875968992248} | 0.2474/0.3814/0.5904 |
| path_wrist_experiment_010 | box | 95 | {"standard": 91, "upscaled": 4} | {"standard": 0.9578947368421052, "upscaled": 0.042105263157894736} | 0.2497/0.3567/0.6510 |
| path_wrist_experiment_010 | parcel_orange | 221 | {"apriltag": 106, "clahe_upscaled": 46, "standard": 51, "upscaled": 18} | {"apriltag": 0.4796380090497738, "clahe_upscaled": 0.2081447963800905, "standard": 0.23076923076923078, "upscaled": 0.08144796380090498} | 0.2536/0.4039/0.8373 |
| path_wrist_experiment_011 | box | 16 | {"apriltag": 1, "standard": 14, "upscaled": 1} | {"apriltag": 0.0625, "standard": 0.875, "upscaled": 0.0625} | 0.2619/0.5284/0.5420 |
| path_wrist_experiment_011 | parcel_orange | 148 | {"apriltag": 34, "clahe_upscaled": 5, "standard": 105, "upscaled": 4} | {"apriltag": 0.22972972972972974, "clahe_upscaled": 0.033783783783783786, "standard": 0.7094594594594594, "upscaled": 0.02702702702702703} | 0.2483/0.4588/0.8550 |
| path_wrist_experiment_012 | box | 90 | {"clahe_upscaled": 2, "standard": 88} | {"clahe_upscaled": 0.022222222222222223, "standard": 0.9777777777777777} | 0.2635/0.3456/0.8237 |
| path_wrist_experiment_012 | parcel_orange | 116 | {"apriltag": 54, "clahe_upscaled": 2, "standard": 58, "upscaled": 2} | {"apriltag": 0.46551724137931033, "clahe_upscaled": 0.017241379310344827, "standard": 0.5, "upscaled": 0.017241379310344827} | 0.3432/0.4965/0.5950 |
| path_wrist_experiment_013 | box | 49 | {"apriltag": 1, "standard": 48} | {"apriltag": 0.02040816326530612, "standard": 0.9795918367346939} | 0.2790/0.5099/1.0126 |
| path_wrist_experiment_013 | parcel_orange | 151 | {"apriltag": 37, "clahe_upscaled": 16, "standard": 87, "upscaled": 11} | {"apriltag": 0.24503311258278146, "clahe_upscaled": 0.10596026490066225, "standard": 0.5761589403973509, "upscaled": 0.0728476821192053} | 0.4757/0.7105/0.7572 |
| path_wrist_experiment_014 | box | 56 | {"apriltag": 2, "standard": 54} | {"apriltag": 0.03571428571428571, "standard": 0.9642857142857143} | 0.2652/0.3701/0.7278 |
| path_wrist_experiment_014 | parcel_orange | 50 | {"apriltag": 18, "clahe_upscaled": 4, "standard": 25, "upscaled": 3} | {"apriltag": 0.36, "clahe_upscaled": 0.08, "standard": 0.5, "upscaled": 0.06} | 0.3164/0.7516/1.3482 |
| path_wrist_experiment_015 | box | 59 | {"standard": 59} | {"standard": 1.0} | 0.2675/0.3731/0.5475 |
| path_wrist_experiment_015 | parcel_orange | 125 | {"apriltag": 18, "clahe_upscaled": 1, "standard": 102, "upscaled": 4} | {"apriltag": 0.144, "clahe_upscaled": 0.008, "standard": 0.816, "upscaled": 0.032} | 0.3375/0.6353/0.8062 |
| path_wrist_experiment_016 | box | 18 | {"clahe_upscaled": 2, "standard": 16} | {"clahe_upscaled": 0.1111111111111111, "standard": 0.8888888888888888} | 0.2176/0.4762/0.5573 |
| path_wrist_experiment_016 | parcel_orange | 102 | {"apriltag": 21, "clahe_upscaled": 3, "standard": 69, "upscaled": 9} | {"apriltag": 0.20588235294117646, "clahe_upscaled": 0.029411764705882353, "standard": 0.6764705882352942, "upscaled": 0.08823529411764706} | 0.4505/0.7123/0.8118 |
| path_wrist_experiment_017 | box | 69 | {"apriltag": 2, "standard": 66, "upscaled": 1} | {"apriltag": 0.028985507246376812, "standard": 0.9565217391304348, "upscaled": 0.014492753623188406} | 0.2608/0.4120/0.9963 |
| path_wrist_experiment_017 | parcel_orange | 49 | {"apriltag": 1, "clahe_upscaled": 4, "standard": 43, "upscaled": 1} | {"apriltag": 0.02040816326530612, "clahe_upscaled": 0.08163265306122448, "standard": 0.8775510204081632, "upscaled": 0.02040816326530612} | 0.5216/0.7754/0.9764 |
| path_wrist_experiment_018 | box | 50 | {"apriltag": 1, "clahe_upscaled": 1, "standard": 48} | {"apriltag": 0.02, "clahe_upscaled": 0.02, "standard": 0.96} | 0.2499/0.3332/0.5403 |
| path_wrist_experiment_018 | parcel_orange | 103 | {"apriltag": 6, "clahe_upscaled": 1, "standard": 95, "upscaled": 1} | {"apriltag": 0.05825242718446602, "clahe_upscaled": 0.009708737864077669, "standard": 0.9223300970873787, "upscaled": 0.009708737864077669} | 0.3920/0.6383/0.7752 |
| path_wrist_experiment_019 | box | 70 | {"apriltag": 5, "standard": 65} | {"apriltag": 0.07142857142857142, "standard": 0.9285714285714286} | 0.2836/0.5062/0.8313 |
| path_wrist_experiment_019 | parcel_orange | 152 | {"apriltag": 9, "clahe_upscaled": 5, "standard": 132, "upscaled": 6} | {"apriltag": 0.05921052631578947, "clahe_upscaled": 0.03289473684210526, "standard": 0.868421052631579, "upscaled": 0.039473684210526314} | 0.2291/0.4060/0.6707 |
| path_wrist_experiment_020 | box | 227 | {"clahe_upscaled": 1, "standard": 226} | {"clahe_upscaled": 0.004405286343612335, "standard": 0.9955947136563876} | 0.2882/0.4187/0.5847 |
| path_wrist_experiment_020 | parcel_orange | 133 | {"apriltag": 78, "clahe_upscaled": 2, "standard": 50, "upscaled": 3} | {"apriltag": 0.5864661654135338, "clahe_upscaled": 0.015037593984962405, "standard": 0.37593984962406013, "upscaled": 0.022556390977443608} | 0.5622/0.8408/1.1818 |
| path_wrist_experiment_021 | box | 188 | {"standard": 188} | {"standard": 1.0} | 0.2302/0.3302/0.8688 |
| path_wrist_experiment_021 | parcel_orange | 149 | {"apriltag": 106, "clahe_upscaled": 2, "standard": 39, "upscaled": 2} | {"apriltag": 0.7114093959731543, "clahe_upscaled": 0.013422818791946308, "standard": 0.26174496644295303, "upscaled": 0.013422818791946308} | 0.3705/0.5256/0.9720 |
| path_wrist_experiment_022 | box | 459 | {"apriltag": 1, "clahe_upscaled": 1, "standard": 457} | {"apriltag": 0.002178649237472767, "clahe_upscaled": 0.002178649237472767, "standard": 0.9956427015250545} | 0.2580/0.3976/0.9351 |
| path_wrist_experiment_022 | parcel_orange | 357 | {"apriltag": 290, "clahe_upscaled": 12, "standard": 54, "upscaled": 1} | {"apriltag": 0.8123249299719888, "clahe_upscaled": 0.03361344537815126, "standard": 0.15126050420168066, "upscaled": 0.0028011204481792717} | 0.3108/0.4669/0.8753 |
| path_wrist_experiment_023 | box | 33 | {"apriltag": 3, "clahe_upscaled": 2, "standard": 28} | {"apriltag": 0.09090909090909091, "clahe_upscaled": 0.06060606060606061, "standard": 0.8484848484848485} | 0.3061/0.5521/1.1348 |
| path_wrist_experiment_023 | parcel_orange | 119 | {"apriltag": 83, "clahe_upscaled": 3, "standard": 30, "upscaled": 3} | {"apriltag": 0.6974789915966386, "clahe_upscaled": 0.025210084033613446, "standard": 0.25210084033613445, "upscaled": 0.025210084033613446} | 0.3092/0.4772/0.7623 |
| path_wrist_experiment_024 | box | 184 | {"apriltag": 1, "standard": 183} | {"apriltag": 0.005434782608695652, "standard": 0.9945652173913043} | 0.2684/0.3235/0.6362 |
| path_wrist_experiment_024 | parcel_orange | 139 | {"apriltag": 68, "clahe_upscaled": 2, "standard": 68, "upscaled": 1} | {"apriltag": 0.4892086330935252, "clahe_upscaled": 0.014388489208633094, "standard": 0.4892086330935252, "upscaled": 0.007194244604316547} | 0.5459/0.6875/0.8580 |
| path_wrist_experiment_025 | box | 182 | {"apriltag": 6, "standard": 175, "upscaled": 1} | {"apriltag": 0.03296703296703297, "standard": 0.9615384615384616, "upscaled": 0.005494505494505495} | 0.2569/0.3186/0.4724 |
| path_wrist_experiment_025 | parcel_orange | 112 | {"apriltag": 44, "clahe_upscaled": 4, "standard": 60, "upscaled": 4} | {"apriltag": 0.39285714285714285, "clahe_upscaled": 0.03571428571428571, "standard": 0.5357142857142857, "upscaled": 0.03571428571428571} | 0.5172/0.6984/0.8927 |
| path_wrist_experiment_026 | box | 209 | {"apriltag": 2, "standard": 207} | {"apriltag": 0.009569377990430622, "standard": 0.9904306220095693} | 0.3113/0.3932/0.6120 |
| path_wrist_experiment_026 | parcel_orange | 121 | {"apriltag": 76, "clahe_upscaled": 5, "standard": 37, "upscaled": 3} | {"apriltag": 0.628099173553719, "clahe_upscaled": 0.04132231404958678, "standard": 0.30578512396694213, "upscaled": 0.024793388429752067} | 0.6883/0.9204/1.2638 |
| path_wrist_experiment_027 | box | 187 | {"standard": 187} | {"standard": 1.0} | 0.2649/0.3949/0.7124 |
| path_wrist_experiment_027 | parcel_orange | 82 | {"apriltag": 59, "clahe_upscaled": 1, "standard": 16, "upscaled": 6} | {"apriltag": 0.7195121951219512, "clahe_upscaled": 0.012195121951219513, "standard": 0.1951219512195122, "upscaled": 0.07317073170731707} | 0.4774/0.6391/1.0189 |
| path_wrist_experiment_028 | box | 191 | {"apriltag": 3, "standard": 188} | {"apriltag": 0.015706806282722512, "standard": 0.9842931937172775} | 0.2569/0.3245/0.7101 |
| path_wrist_experiment_028 | parcel_orange | 149 | {"apriltag": 65, "clahe_upscaled": 1, "standard": 79, "upscaled": 4} | {"apriltag": 0.436241610738255, "clahe_upscaled": 0.006711409395973154, "standard": 0.5302013422818792, "upscaled": 0.026845637583892617} | 0.5166/0.6649/0.8181 |
| path_wrist_experiment_029 | box | 97 | {"apriltag": 6, "clahe_upscaled": 2, "standard": 87, "upscaled": 2} | {"apriltag": 0.061855670103092786, "clahe_upscaled": 0.020618556701030927, "standard": 0.8969072164948454, "upscaled": 0.020618556701030927} | 0.3089/0.6596/1.1062 |
| path_wrist_experiment_029 | parcel_orange | 140 | {"apriltag": 32, "clahe_upscaled": 25, "standard": 76, "upscaled": 7} | {"apriltag": 0.22857142857142856, "clahe_upscaled": 0.17857142857142858, "standard": 0.5428571428571428, "upscaled": 0.05} | 0.3641/0.6966/1.7148 |
| path_wrist_experiment_030 | box | 40 | {"apriltag": 1, "standard": 38, "upscaled": 1} | {"apriltag": 0.025, "standard": 0.95, "upscaled": 0.025} | 0.2541/0.3298/0.5396 |
| path_wrist_experiment_030 | parcel_orange | 109 | {"apriltag": 39, "clahe_upscaled": 8, "standard": 58, "upscaled": 4} | {"apriltag": 0.3577981651376147, "clahe_upscaled": 0.07339449541284404, "standard": 0.5321100917431193, "upscaled": 0.03669724770642202} | 0.4784/0.9167/0.9996 |
| path_wrist_experiment_031 | box | 200 | {"apriltag": 1, "standard": 199} | {"apriltag": 0.005, "standard": 0.995} | 0.2609/0.3210/0.5752 |
| path_wrist_experiment_031 | parcel_orange | 111 | {"apriltag": 54, "clahe_upscaled": 7, "standard": 45, "upscaled": 5} | {"apriltag": 0.4864864864864865, "clahe_upscaled": 0.06306306306306306, "standard": 0.40540540540540543, "upscaled": 0.04504504504504504} | 0.6200/0.7488/1.0085 |
| path_wrist_experiment_032 | box | 182 | {"apriltag": 1, "standard": 180, "upscaled": 1} | {"apriltag": 0.005494505494505495, "standard": 0.989010989010989, "upscaled": 0.005494505494505495} | 0.2605/0.3520/0.8174 |
| path_wrist_experiment_032 | parcel_orange | 117 | {"apriltag": 41, "clahe_upscaled": 7, "standard": 61, "upscaled": 8} | {"apriltag": 0.3504273504273504, "clahe_upscaled": 0.05982905982905983, "standard": 0.5213675213675214, "upscaled": 0.06837606837606838} | 0.5936/0.7959/0.9392 |
| path_wrist_experiment_033 | box | 177 | {"standard": 177} | {"standard": 1.0} | 0.2663/0.3474/0.9902 |
| path_wrist_experiment_033 | parcel_orange | 85 | {"apriltag": 36, "clahe_upscaled": 1, "standard": 48} | {"apriltag": 0.4235294117647059, "clahe_upscaled": 0.011764705882352941, "standard": 0.5647058823529412} | 0.4045/0.6256/0.7136 |
| path_wrist_experiment_034 | box | 199 | {"apriltag": 6, "standard": 193} | {"apriltag": 0.03015075376884422, "standard": 0.9698492462311558} | 0.2623/0.3490/1.3557 |
| path_wrist_experiment_034 | parcel_orange | 107 | {"apriltag": 51, "clahe_upscaled": 6, "standard": 48, "upscaled": 2} | {"apriltag": 0.4766355140186916, "clahe_upscaled": 0.056074766355140186, "standard": 0.4485981308411215, "upscaled": 0.018691588785046728} | 0.5386/0.8022/0.9829 |
| path_wrist_experiment_035 | box | 192 | {"standard": 191, "upscaled": 1} | {"standard": 0.9947916666666666, "upscaled": 0.005208333333333333} | 0.2661/0.3386/0.6689 |
| path_wrist_experiment_035 | parcel_orange | 77 | {"apriltag": 42, "clahe_upscaled": 6, "standard": 27, "upscaled": 2} | {"apriltag": 0.5454545454545454, "clahe_upscaled": 0.07792207792207792, "standard": 0.35064935064935066, "upscaled": 0.025974025974025976} | 0.3801/0.6977/0.8835 |
| path_wrist_experiment_036 | box | 177 | {"apriltag": 2, "standard": 175} | {"apriltag": 0.011299435028248588, "standard": 0.9887005649717514} | 0.2656/0.3241/0.6689 |
| path_wrist_experiment_036 | parcel_orange | 175 | {"apriltag": 71, "clahe_upscaled": 3, "standard": 99, "upscaled": 2} | {"apriltag": 0.4057142857142857, "clahe_upscaled": 0.017142857142857144, "standard": 0.5657142857142857, "upscaled": 0.011428571428571429} | 0.6720/0.8450/1.0647 |
| path_wrist_experiment_037 | box | 169 | {"standard": 169} | {"standard": 1.0} | 0.2684/0.3941/0.6087 |
| path_wrist_experiment_037 | parcel_orange | 161 | {"apriltag": 75, "clahe_upscaled": 2, "standard": 82, "upscaled": 2} | {"apriltag": 0.4658385093167702, "clahe_upscaled": 0.012422360248447204, "standard": 0.5093167701863354, "upscaled": 0.012422360248447204} | 0.5636/0.7478/1.7517 |
| path_wrist_experiment_038 | box | 74 | {"apriltag": 1, "standard": 73} | {"apriltag": 0.013513513513513514, "standard": 0.9864864864864865} | 0.2777/0.3218/0.5117 |
| path_wrist_experiment_038 | parcel_orange | 129 | {"apriltag": 58, "clahe_upscaled": 5, "standard": 59, "upscaled": 7} | {"apriltag": 0.4496124031007752, "clahe_upscaled": 0.03875968992248062, "standard": 0.4573643410852713, "upscaled": 0.05426356589147287} | 0.5069/0.7946/1.1345 |
| path_wrist_experiment_039 | box | 147 | {"apriltag": 3, "clahe_upscaled": 1, "standard": 143} | {"apriltag": 0.02040816326530612, "clahe_upscaled": 0.006802721088435374, "standard": 0.9727891156462585} | 0.2623/0.3278/0.9423 |
| path_wrist_experiment_039 | parcel_orange | 97 | {"apriltag": 60, "clahe_upscaled": 1, "standard": 36} | {"apriltag": 0.6185567010309279, "clahe_upscaled": 0.010309278350515464, "standard": 0.3711340206185567} | 0.5308/0.6172/0.8029 |
| path_wrist_experiment_040 | box | 230 | {"standard": 230} | {"standard": 1.0} | 0.2651/0.3329/0.5749 |
| path_wrist_experiment_040 | parcel_orange | 161 | {"apriltag": 65, "clahe_upscaled": 3, "standard": 91, "upscaled": 2} | {"apriltag": 0.40372670807453415, "clahe_upscaled": 0.018633540372670808, "standard": 0.5652173913043478, "upscaled": 0.012422360248447204} | 0.6500/0.8766/1.1682 |
| path_wrist_experiment_041 | box | 191 | {"standard": 191} | {"standard": 1.0} | 0.2605/0.3280/0.6107 |
| path_wrist_experiment_041 | parcel_orange | 62 | {"apriltag": 26, "clahe_upscaled": 16, "standard": 16, "upscaled": 4} | {"apriltag": 0.41935483870967744, "clahe_upscaled": 0.25806451612903225, "standard": 0.25806451612903225, "upscaled": 0.06451612903225806} | 0.6712/0.8032/1.0360 |
| path_wrist_experiment_042 | box | 162 | {"apriltag": 1, "clahe_upscaled": 2, "standard": 159} | {"apriltag": 0.006172839506172839, "clahe_upscaled": 0.012345679012345678, "standard": 0.9814814814814815} | 0.2564/0.3237/0.9378 |
| path_wrist_experiment_042 | parcel_orange | 46 | {"apriltag": 6, "clahe_upscaled": 3, "standard": 35, "upscaled": 2} | {"apriltag": 0.13043478260869565, "clahe_upscaled": 0.06521739130434782, "standard": 0.7608695652173914, "upscaled": 0.043478260869565216} | 0.2582/0.6636/1.0472 |
| path_wrist_experiment_043 | box | 13 | {"clahe_upscaled": 1, "standard": 12} | {"clahe_upscaled": 0.07692307692307693, "standard": 0.9230769230769231} | 0.2578/0.4887/0.5892 |
| path_wrist_experiment_043 | parcel_orange | 37 | {"apriltag": 3, "clahe_upscaled": 2, "standard": 32} | {"apriltag": 0.08108108108108109, "clahe_upscaled": 0.05405405405405406, "standard": 0.8648648648648649} | 0.3519/0.5035/0.6543 |
| path_wrist_experiment_044 | box | 37 | {"standard": 37} | {"standard": 1.0} | 0.3018/0.3949/0.5028 |
| path_wrist_experiment_044 | parcel_orange | 32 | {"apriltag": 15, "standard": 16, "upscaled": 1} | {"apriltag": 0.46875, "standard": 0.5, "upscaled": 0.03125} | 0.3149/0.4027/0.6141 |
| path_wrist_experiment_045 | box | 99 | {"clahe_upscaled": 2, "standard": 96, "upscaled": 1} | {"clahe_upscaled": 0.020202020202020204, "standard": 0.9696969696969697, "upscaled": 0.010101010101010102} | 0.2532/0.3233/0.5567 |
| path_wrist_experiment_045 | parcel_orange | 129 | {"apriltag": 79, "clahe_upscaled": 1, "standard": 47, "upscaled": 2} | {"apriltag": 0.6124031007751938, "clahe_upscaled": 0.007751937984496124, "standard": 0.3643410852713178, "upscaled": 0.015503875968992248} | 0.4435/0.5694/0.7596 |
| path_wrist_experiment_046 | box | 107 | {"apriltag": 4, "clahe_upscaled": 4, "standard": 99} | {"apriltag": 0.037383177570093455, "clahe_upscaled": 0.037383177570093455, "standard": 0.9252336448598131} | 0.2601/0.3864/0.8631 |
| path_wrist_experiment_046 | parcel_orange | 102 | {"apriltag": 52, "clahe_upscaled": 5, "standard": 43, "upscaled": 2} | {"apriltag": 0.5098039215686274, "clahe_upscaled": 0.049019607843137254, "standard": 0.4215686274509804, "upscaled": 0.0196078431372549} | 0.4064/0.5334/0.9398 |
| path_wrist_experiment_047 | box | 31 | {"apriltag": 1, "standard": 30} | {"apriltag": 0.03225806451612903, "standard": 0.967741935483871} | 0.0505/0.3807/0.5225 |
| path_wrist_experiment_047 | parcel_orange | 130 | {"apriltag": 73, "clahe_upscaled": 2, "standard": 53, "upscaled": 2} | {"apriltag": 0.5615384615384615, "clahe_upscaled": 0.015384615384615385, "standard": 0.4076923076923077, "upscaled": 0.015384615384615385} | 0.4628/0.6435/1.0729 |
| path_wrist_experiment_048 | box | 18 | {"apriltag": 1, "standard": 17} | {"apriltag": 0.05555555555555555, "standard": 0.9444444444444444} | 0.2043/0.3363/0.3973 |
| path_wrist_experiment_048 | parcel_orange | 60 | {"apriltag": 47, "clahe_upscaled": 1, "standard": 12} | {"apriltag": 0.7833333333333333, "clahe_upscaled": 0.016666666666666666, "standard": 0.2} | 0.5110/0.6442/0.7983 |
| path_wrist_experiment_049 | box | 36 | {"standard": 35, "upscaled": 1} | {"standard": 0.9722222222222222, "upscaled": 0.027777777777777776} | 0.1318/0.2994/0.5200 |
| path_wrist_experiment_049 | parcel_orange | 42 | {"apriltag": 18, "clahe_upscaled": 4, "standard": 16, "upscaled": 4} | {"apriltag": 0.42857142857142855, "clahe_upscaled": 0.09523809523809523, "standard": 0.38095238095238093, "upscaled": 0.09523809523809523} | 0.4379/0.6406/0.6676 |
| path_wrist_experiment_050 | box | 48 | {"standard": 48} | {"standard": 1.0} | 0.2036/0.3058/0.4905 |
| path_wrist_experiment_050 | parcel_orange | 102 | {"apriltag": 46, "clahe_upscaled": 5, "standard": 48, "upscaled": 3} | {"apriltag": 0.45098039215686275, "clahe_upscaled": 0.049019607843137254, "standard": 0.47058823529411764, "upscaled": 0.029411764705882353} | 0.3948/0.5645/0.8635 |
| path_wrist_experiment_051 | box | 76 | {"apriltag": 7, "standard": 67, "upscaled": 2} | {"apriltag": 0.09210526315789473, "standard": 0.881578947368421, "upscaled": 0.02631578947368421} | 0.2909/0.5160/0.7805 |
| path_wrist_experiment_051 | parcel_orange | 135 | {"apriltag": 62, "clahe_upscaled": 3, "standard": 68, "upscaled": 2} | {"apriltag": 0.45925925925925926, "clahe_upscaled": 0.022222222222222223, "standard": 0.5037037037037037, "upscaled": 0.014814814814814815} | 0.4350/0.6197/0.8982 |
| path_wrist_experiment_052 | box | 64 | {"apriltag": 1, "standard": 63} | {"apriltag": 0.015625, "standard": 0.984375} | 0.2568/0.3124/1.3903 |
| path_wrist_experiment_052 | parcel_orange | 97 | {"apriltag": 54, "clahe_upscaled": 2, "standard": 34, "upscaled": 7} | {"apriltag": 0.5567010309278351, "clahe_upscaled": 0.020618556701030927, "standard": 0.35051546391752575, "upscaled": 0.07216494845360824} | 0.4157/0.5729/0.8471 |
| path_wrist_experiment_053 | box | 157 | {"apriltag": 7, "standard": 150} | {"apriltag": 0.044585987261146494, "standard": 0.9554140127388535} | 0.2893/0.3917/0.7022 |
| path_wrist_experiment_053 | parcel_orange | 123 | {"apriltag": 82, "clahe_upscaled": 6, "standard": 33, "upscaled": 2} | {"apriltag": 0.6666666666666666, "clahe_upscaled": 0.04878048780487805, "standard": 0.2682926829268293, "upscaled": 0.016260162601626018} | 0.3342/0.5462/0.8992 |
| path_wrist_experiment_054 | box | 48 | {"clahe_upscaled": 3, "standard": 44, "upscaled": 1} | {"clahe_upscaled": 0.0625, "standard": 0.9166666666666666, "upscaled": 0.020833333333333332} | 0.2617/0.4316/0.7414 |
| path_wrist_experiment_054 | parcel_orange | 111 | {"apriltag": 86, "clahe_upscaled": 2, "standard": 22, "upscaled": 1} | {"apriltag": 0.7747747747747747, "clahe_upscaled": 0.018018018018018018, "standard": 0.1981981981981982, "upscaled": 0.009009009009009009} | 0.4058/0.5392/0.8090 |
| path_wrist_experiment_055 | box | 100 | {"apriltag": 1, "clahe_upscaled": 3, "standard": 96} | {"apriltag": 0.01, "clahe_upscaled": 0.03, "standard": 0.96} | 0.2782/0.3710/0.6263 |
| path_wrist_experiment_055 | parcel_orange | 201 | {"apriltag": 121, "clahe_upscaled": 13, "standard": 58, "upscaled": 9} | {"apriltag": 0.6019900497512438, "clahe_upscaled": 0.06467661691542288, "standard": 0.2885572139303483, "upscaled": 0.04477611940298507} | 0.3547/0.5410/0.9576 |
| path_wrist_experiment_056 | box | 35 | {"clahe_upscaled": 1, "standard": 34} | {"clahe_upscaled": 0.02857142857142857, "standard": 0.9714285714285714} | 0.2606/0.5354/0.8094 |
| path_wrist_experiment_056 | parcel_orange | 101 | {"apriltag": 42, "clahe_upscaled": 8, "standard": 41, "upscaled": 10} | {"apriltag": 0.4158415841584158, "clahe_upscaled": 0.07920792079207921, "standard": 0.40594059405940597, "upscaled": 0.09900990099009901} | 0.4090/0.5433/0.8750 |
| path_wrist_experiment_057 | box | 68 | {"apriltag": 2, "standard": 66} | {"apriltag": 0.029411764705882353, "standard": 0.9705882352941176} | 0.2555/0.3993/1.4050 |
| path_wrist_experiment_057 | parcel_orange | 110 | {"apriltag": 84, "standard": 25, "upscaled": 1} | {"apriltag": 0.7636363636363637, "standard": 0.22727272727272727, "upscaled": 0.00909090909090909} | 0.4074/0.5397/0.8547 |
| path_wrist_experiment_058 | box | 53 | {"apriltag": 2, "clahe_upscaled": 1, "standard": 50} | {"apriltag": 0.03773584905660377, "clahe_upscaled": 0.018867924528301886, "standard": 0.9433962264150944} | 0.2932/0.3567/0.9422 |
| path_wrist_experiment_058 | parcel_orange | 70 | {"apriltag": 36, "clahe_upscaled": 5, "standard": 24, "upscaled": 5} | {"apriltag": 0.5142857142857142, "clahe_upscaled": 0.07142857142857142, "standard": 0.34285714285714286, "upscaled": 0.07142857142857142} | 0.2642/0.4442/0.6474 |
| path_wrist_experiment_059 | box | 143 | {"apriltag": 1, "standard": 142} | {"apriltag": 0.006993006993006993, "standard": 0.993006993006993} | 0.2522/0.3377/0.9385 |
| path_wrist_experiment_059 | parcel_orange | 48 | {"apriltag": 26, "standard": 20, "upscaled": 2} | {"apriltag": 0.5416666666666666, "standard": 0.4166666666666667, "upscaled": 0.041666666666666664} | 0.2702/0.5613/0.7499 |
| path_wrist_experiment_060 | box | 30 | {"apriltag": 1, "clahe_upscaled": 2, "standard": 27} | {"apriltag": 0.03333333333333333, "clahe_upscaled": 0.06666666666666667, "standard": 0.9} | 0.2575/0.5119/0.5410 |
| path_wrist_experiment_060 | parcel_orange | 132 | {"apriltag": 33, "clahe_upscaled": 7, "standard": 76, "upscaled": 16} | {"apriltag": 0.25, "clahe_upscaled": 0.05303030303030303, "standard": 0.5757575757575758, "upscaled": 0.12121212121212122} | 0.4390/0.7007/1.1549 |
| path_wrist_experiment_061 | box | 63 | {"apriltag": 6, "clahe_upscaled": 1, "standard": 56} | {"apriltag": 0.09523809523809523, "clahe_upscaled": 0.015873015873015872, "standard": 0.8888888888888888} | 0.2699/0.3913/1.5300 |
| path_wrist_experiment_061 | parcel_orange | 51 | {"apriltag": 2, "standard": 42, "upscaled": 7} | {"apriltag": 0.0392156862745098, "standard": 0.8235294117647058, "upscaled": 0.13725490196078433} | 0.4186/0.7718/0.9930 |
| path_wrist_experiment_062 | box | 128 | {"apriltag": 2, "clahe_upscaled": 1, "standard": 125} | {"apriltag": 0.015625, "clahe_upscaled": 0.0078125, "standard": 0.9765625} | 0.2726/0.3656/0.4965 |
| path_wrist_experiment_062 | parcel_orange | 129 | {"apriltag": 23, "clahe_upscaled": 2, "standard": 100, "upscaled": 4} | {"apriltag": 0.17829457364341086, "clahe_upscaled": 0.015503875968992248, "standard": 0.7751937984496124, "upscaled": 0.031007751937984496} | 0.2476/0.4871/0.6040 |
| path_wrist_experiment_063 | box | 57 | {"apriltag": 1, "standard": 56} | {"apriltag": 0.017543859649122806, "standard": 0.9824561403508771} | 0.2622/0.4186/0.8642 |
| path_wrist_experiment_063 | parcel_orange | 130 | {"apriltag": 14, "clahe_upscaled": 4, "standard": 105, "upscaled": 7} | {"apriltag": 0.1076923076923077, "clahe_upscaled": 0.03076923076923077, "standard": 0.8076923076923077, "upscaled": 0.05384615384615385} | 0.3539/0.6150/0.8039 |
| path_wrist_experiment_064 | box | 47 | {"apriltag": 1, "clahe_upscaled": 1, "standard": 45} | {"apriltag": 0.02127659574468085, "clahe_upscaled": 0.02127659574468085, "standard": 0.9574468085106383} | 0.2525/0.3488/0.8323 |
| path_wrist_experiment_064 | parcel_orange | 205 | {"apriltag": 17, "clahe_upscaled": 9, "standard": 169, "upscaled": 10} | {"apriltag": 0.08292682926829269, "clahe_upscaled": 0.04390243902439024, "standard": 0.824390243902439, "upscaled": 0.04878048780487805} | 0.4359/0.6839/1.0087 |
| path_wrist_experiment_065 | box | 14 | {"apriltag": 2, "clahe_upscaled": 1, "standard": 11} | {"apriltag": 0.14285714285714285, "clahe_upscaled": 0.07142857142857142, "standard": 0.7857142857142857} | 0.1283/0.3772/0.6998 |
| path_wrist_experiment_065 | parcel_orange | 200 | {"apriltag": 31, "clahe_upscaled": 4, "standard": 158, "upscaled": 7} | {"apriltag": 0.155, "clahe_upscaled": 0.02, "standard": 0.79, "upscaled": 0.035} | 0.3711/0.6617/0.9197 |
| path_wrist_experiment_066 | box | 19 | {"clahe_upscaled": 1, "standard": 18} | {"clahe_upscaled": 0.05263157894736842, "standard": 0.9473684210526315} | 0.2452/0.5425/0.6649 |
| path_wrist_experiment_066 | parcel_orange | 174 | {"apriltag": 14, "clahe_upscaled": 9, "standard": 146, "upscaled": 5} | {"apriltag": 0.08045977011494253, "clahe_upscaled": 0.05172413793103448, "standard": 0.8390804597701149, "upscaled": 0.028735632183908046} | 0.4200/0.6394/0.7892 |
| path_wrist_experiment_067 | box | 34 | {"standard": 34} | {"standard": 1.0} | 0.2433/0.2971/0.3567 |
| path_wrist_experiment_067 | parcel_orange | 103 | {"apriltag": 16, "clahe_upscaled": 1, "standard": 81, "upscaled": 5} | {"apriltag": 0.1553398058252427, "clahe_upscaled": 0.009708737864077669, "standard": 0.7864077669902912, "upscaled": 0.04854368932038835} | 0.3743/0.5606/0.8899 |
| path_wrist_experiment_068 | box | 23 | {"standard": 22, "upscaled": 1} | {"standard": 0.9565217391304348, "upscaled": 0.043478260869565216} | 0.2581/0.3250/0.5648 |
| path_wrist_experiment_068 | parcel_orange | 176 | {"apriltag": 42, "clahe_upscaled": 9, "standard": 104, "upscaled": 21} | {"apriltag": 0.23863636363636365, "clahe_upscaled": 0.05113636363636364, "standard": 0.5909090909090909, "upscaled": 0.11931818181818182} | 0.3686/0.6044/0.9961 |
| path_wrist_experiment_069 | box | 30 | {"apriltag": 1, "standard": 29} | {"apriltag": 0.03333333333333333, "standard": 0.9666666666666667} | 0.2432/0.4991/1.0293 |
| path_wrist_experiment_069 | parcel_orange | 145 | {"apriltag": 27, "standard": 91, "upscaled": 27} | {"apriltag": 0.18620689655172415, "standard": 0.6275862068965518, "upscaled": 0.18620689655172415} | 0.2767/0.4718/0.6845 |
| path_wrist_experiment_070 | box | 87 | {"apriltag": 15, "clahe_upscaled": 2, "standard": 69, "upscaled": 1} | {"apriltag": 0.1724137931034483, "clahe_upscaled": 0.022988505747126436, "standard": 0.7931034482758621, "upscaled": 0.011494252873563218} | 0.2656/0.5527/0.8192 |
| path_wrist_experiment_070 | parcel_orange | 103 | {"apriltag": 30, "clahe_upscaled": 5, "standard": 53, "upscaled": 15} | {"apriltag": 0.2912621359223301, "clahe_upscaled": 0.04854368932038835, "standard": 0.5145631067961165, "upscaled": 0.14563106796116504} | 0.5085/0.6084/0.7739 |
| path_wrist_experiment_071 | box | 45 | {"standard": 45} | {"standard": 1.0} | 0.2448/0.3332/0.4669 |
| path_wrist_experiment_071 | parcel_orange | 166 | {"apriltag": 38, "clahe_upscaled": 3, "standard": 120, "upscaled": 5} | {"apriltag": 0.2289156626506024, "clahe_upscaled": 0.018072289156626505, "standard": 0.7228915662650602, "upscaled": 0.030120481927710843} | 0.3084/0.5366/0.6924 |
| path_wrist_experiment_072 | box | 17 | {"standard": 17} | {"standard": 1.0} | 0.2027/0.2948/0.5305 |
| path_wrist_experiment_072 | parcel_orange | 159 | {"apriltag": 21, "clahe_upscaled": 4, "standard": 127, "upscaled": 7} | {"apriltag": 0.1320754716981132, "clahe_upscaled": 0.025157232704402517, "standard": 0.7987421383647799, "upscaled": 0.0440251572327044} | 0.3963/0.7016/0.9498 |
| path_wrist_experiment_073 | box | 26 | {"clahe_upscaled": 2, "standard": 24} | {"clahe_upscaled": 0.07692307692307693, "standard": 0.9230769230769231} | 0.2934/0.4256/0.6915 |
| path_wrist_experiment_073 | parcel_orange | 111 | {"apriltag": 16, "standard": 95} | {"apriltag": 0.14414414414414414, "standard": 0.8558558558558559} | 0.3551/0.6127/0.8056 |
| path_wrist_experiment_074 | box | 66 | {"standard": 65, "upscaled": 1} | {"standard": 0.9848484848484849, "upscaled": 0.015151515151515152} | 0.2853/0.3727/0.6041 |
| path_wrist_experiment_074 | parcel_orange | 151 | {"apriltag": 25, "clahe_upscaled": 6, "standard": 108, "upscaled": 12} | {"apriltag": 0.16556291390728478, "clahe_upscaled": 0.039735099337748346, "standard": 0.7152317880794702, "upscaled": 0.07947019867549669} | 0.3560/0.6191/1.1964 |
| path_wrist_experiment_075 | box | 70 | {"standard": 70} | {"standard": 1.0} | 0.2579/0.4152/0.9087 |
| path_wrist_experiment_075 | parcel_orange | 119 | {"apriltag": 10, "clahe_upscaled": 2, "standard": 105, "upscaled": 2} | {"apriltag": 0.08403361344537816, "clahe_upscaled": 0.01680672268907563, "standard": 0.8823529411764706, "upscaled": 0.01680672268907563} | 0.4332/0.6161/0.8355 |
| path_wrist_experiment_076 | box | 79 | {"clahe_upscaled": 1, "standard": 78} | {"clahe_upscaled": 0.012658227848101266, "standard": 0.9873417721518988} | 0.2675/0.4351/0.6760 |
| path_wrist_experiment_076 | parcel_orange | 185 | {"apriltag": 9, "clahe_upscaled": 1, "standard": 168, "upscaled": 7} | {"apriltag": 0.04864864864864865, "clahe_upscaled": 0.005405405405405406, "standard": 0.9081081081081082, "upscaled": 0.03783783783783784} | 0.4389/0.6687/1.0024 |
| path_wrist_experiment_077 | box | 90 | {"apriltag": 1, "standard": 89} | {"apriltag": 0.011111111111111112, "standard": 0.9888888888888889} | 0.2721/0.4581/1.1857 |
| path_wrist_experiment_077 | parcel_orange | 124 | {"apriltag": 65, "clahe_upscaled": 1, "standard": 51, "upscaled": 7} | {"apriltag": 0.5241935483870968, "clahe_upscaled": 0.008064516129032258, "standard": 0.4112903225806452, "upscaled": 0.056451612903225805} | 0.4135/0.6023/1.0722 |
| path_wrist_experiment_078 | box | 64 | {"apriltag": 2, "standard": 61, "upscaled": 1} | {"apriltag": 0.03125, "standard": 0.953125, "upscaled": 0.015625} | 0.2700/0.5170/0.9337 |
| path_wrist_experiment_078 | parcel_orange | 115 | {"apriltag": 23, "clahe_upscaled": 3, "standard": 85, "upscaled": 4} | {"apriltag": 0.2, "clahe_upscaled": 0.02608695652173913, "standard": 0.7391304347826086, "upscaled": 0.034782608695652174} | 0.3140/0.5359/0.7971 |
| path_wrist_experiment_079 | box | 40 | {"clahe_upscaled": 2, "standard": 36, "upscaled": 2} | {"clahe_upscaled": 0.05, "standard": 0.9, "upscaled": 0.05} | 0.2586/0.4542/0.8105 |
| path_wrist_experiment_079 | parcel_orange | 165 | {"apriltag": 65, "clahe_upscaled": 12, "standard": 80, "upscaled": 8} | {"apriltag": 0.3939393939393939, "clahe_upscaled": 0.07272727272727272, "standard": 0.48484848484848486, "upscaled": 0.048484848484848485} | 0.4322/0.7809/1.9773 |
| path_wrist_experiment_080 | box | 60 | {"standard": 60} | {"standard": 1.0} | 0.2527/0.3847/0.8320 |
| path_wrist_experiment_080 | parcel_orange | 120 | {"apriltag": 44, "clahe_upscaled": 2, "standard": 69, "upscaled": 5} | {"apriltag": 0.36666666666666664, "clahe_upscaled": 0.016666666666666666, "standard": 0.575, "upscaled": 0.041666666666666664} | 0.3507/0.5818/1.3220 |
| path_wrist_experiment_081 | box | 18 | {"apriltag": 2, "clahe_upscaled": 1, "standard": 14, "upscaled": 1} | {"apriltag": 0.1111111111111111, "clahe_upscaled": 0.05555555555555555, "standard": 0.7777777777777778, "upscaled": 0.05555555555555555} | 0.2525/0.5639/0.6658 |
| path_wrist_experiment_081 | parcel_orange | 114 | {"apriltag": 9, "clahe_upscaled": 10, "standard": 74, "upscaled": 21} | {"apriltag": 0.07894736842105263, "clahe_upscaled": 0.08771929824561403, "standard": 0.6491228070175439, "upscaled": 0.18421052631578946} | 0.3691/0.6342/0.7978 |
| path_wrist_experiment_082 | box | 49 | {"standard": 48, "upscaled": 1} | {"standard": 0.9795918367346939, "upscaled": 0.02040816326530612} | 0.2513/0.2969/0.4786 |
| path_wrist_experiment_082 | parcel_orange | 107 | {"apriltag": 23, "clahe_upscaled": 5, "standard": 64, "upscaled": 15} | {"apriltag": 0.21495327102803738, "clahe_upscaled": 0.04672897196261682, "standard": 0.5981308411214953, "upscaled": 0.14018691588785046} | 0.5028/0.7124/0.8698 |
| path_wrist_experiment_083 | box | 28 | {"clahe_upscaled": 1, "standard": 27} | {"clahe_upscaled": 0.03571428571428571, "standard": 0.9642857142857143} | 0.2561/0.3067/0.3911 |
| path_wrist_experiment_083 | parcel_orange | 76 | {"apriltag": 11, "clahe_upscaled": 16, "standard": 46, "upscaled": 3} | {"apriltag": 0.14473684210526316, "clahe_upscaled": 0.21052631578947367, "standard": 0.6052631578947368, "upscaled": 0.039473684210526314} | 0.4532/0.7589/1.3943 |
| path_wrist_experiment_084 | box | 30 | {"standard": 30} | {"standard": 1.0} | 0.2524/0.3092/0.5413 |
| path_wrist_experiment_084 | parcel_orange | 132 | {"apriltag": 14, "clahe_upscaled": 1, "standard": 109, "upscaled": 8} | {"apriltag": 0.10606060606060606, "clahe_upscaled": 0.007575757575757576, "standard": 0.8257575757575758, "upscaled": 0.06060606060606061} | 0.3616/0.5615/0.8235 |
| path_wrist_experiment_085 | box | 22 | {"standard": 21, "upscaled": 1} | {"standard": 0.9545454545454546, "upscaled": 0.045454545454545456} | 0.2606/0.3026/0.3220 |
| path_wrist_experiment_085 | parcel_orange | 146 | {"apriltag": 22, "clahe_upscaled": 2, "standard": 121, "upscaled": 1} | {"apriltag": 0.1506849315068493, "clahe_upscaled": 0.0136986301369863, "standard": 0.8287671232876712, "upscaled": 0.00684931506849315} | 0.3037/0.4979/0.8371 |
| path_wrist_experiment_086 | box | 58 | {"apriltag": 1, "clahe_upscaled": 1, "standard": 56} | {"apriltag": 0.017241379310344827, "clahe_upscaled": 0.017241379310344827, "standard": 0.9655172413793104} | 0.2769/0.3647/0.6853 |
| path_wrist_experiment_086 | parcel_orange | 85 | {"apriltag": 2, "clahe_upscaled": 6, "standard": 76, "upscaled": 1} | {"apriltag": 0.023529411764705882, "clahe_upscaled": 0.07058823529411765, "standard": 0.8941176470588236, "upscaled": 0.011764705882352941} | 0.3063/0.5106/0.7305 |
| path_wrist_experiment_087 | box | 42 | {"apriltag": 2, "clahe_upscaled": 1, "standard": 39} | {"apriltag": 0.047619047619047616, "clahe_upscaled": 0.023809523809523808, "standard": 0.9285714285714286} | 0.2489/0.3880/0.6220 |
| path_wrist_experiment_087 | parcel_orange | 100 | {"apriltag": 38, "clahe_upscaled": 3, "standard": 55, "upscaled": 4} | {"apriltag": 0.38, "clahe_upscaled": 0.03, "standard": 0.55, "upscaled": 0.04} | 0.3574/0.6216/0.9109 |
| path_wrist_experiment_088 | box | 41 | {"apriltag": 2, "clahe_upscaled": 2, "standard": 37} | {"apriltag": 0.04878048780487805, "clahe_upscaled": 0.04878048780487805, "standard": 0.9024390243902439} | 0.2583/0.4949/0.8653 |
| path_wrist_experiment_088 | parcel_orange | 170 | {"apriltag": 9, "clahe_upscaled": 1, "standard": 152, "upscaled": 8} | {"apriltag": 0.052941176470588235, "clahe_upscaled": 0.0058823529411764705, "standard": 0.8941176470588236, "upscaled": 0.047058823529411764} | 0.3187/0.5101/0.7596 |
| path_wrist_experiment_089 | box | 49 | {"standard": 49} | {"standard": 1.0} | 0.2691/0.3729/0.7473 |
| path_wrist_experiment_089 | parcel_orange | 141 | {"apriltag": 20, "clahe_upscaled": 1, "standard": 115, "upscaled": 5} | {"apriltag": 0.14184397163120568, "clahe_upscaled": 0.0070921985815602835, "standard": 0.8156028368794326, "upscaled": 0.03546099290780142} | 0.4125/1.0260/1.2500 |
| path_wrist_experiment_090 | box | 37 | {"standard": 36, "upscaled": 1} | {"standard": 0.972972972972973, "upscaled": 0.02702702702702703} | 0.2747/0.4309/0.7007 |
| path_wrist_experiment_090 | parcel_orange | 114 | {"apriltag": 12, "standard": 96, "upscaled": 6} | {"apriltag": 0.10526315789473684, "standard": 0.8421052631578947, "upscaled": 0.05263157894736842} | 0.3626/0.6730/0.9554 |
| path_wrist_experiment_091 | box | 26 | {"standard": 26} | {"standard": 1.0} | 0.2538/0.3455/0.6550 |
| path_wrist_experiment_091 | parcel_orange | 139 | {"apriltag": 6, "clahe_upscaled": 3, "standard": 126, "upscaled": 4} | {"apriltag": 0.04316546762589928, "clahe_upscaled": 0.02158273381294964, "standard": 0.9064748201438849, "upscaled": 0.02877697841726619} | 0.4906/0.6535/1.0165 |
| path_wrist_experiment_092 | box | 62 | {"apriltag": 1, "standard": 60, "upscaled": 1} | {"apriltag": 0.016129032258064516, "standard": 0.967741935483871, "upscaled": 0.016129032258064516} | 0.2599/0.3579/0.4783 |
| path_wrist_experiment_092 | parcel_orange | 118 | {"apriltag": 18, "clahe_upscaled": 3, "standard": 88, "upscaled": 9} | {"apriltag": 0.15254237288135594, "clahe_upscaled": 0.025423728813559324, "standard": 0.7457627118644068, "upscaled": 0.07627118644067797} | 0.4051/0.9037/1.7163 |
| path_wrist_experiment_093 | box | 74 | {"apriltag": 1, "clahe_upscaled": 6, "standard": 67} | {"apriltag": 0.013513513513513514, "clahe_upscaled": 0.08108108108108109, "standard": 0.9054054054054054} | 0.2815/0.3738/0.6616 |
| path_wrist_experiment_093 | parcel_orange | 121 | {"apriltag": 22, "clahe_upscaled": 5, "standard": 88, "upscaled": 6} | {"apriltag": 0.18181818181818182, "clahe_upscaled": 0.04132231404958678, "standard": 0.7272727272727273, "upscaled": 0.049586776859504134} | 0.5466/0.8199/1.5548 |
| path_wrist_experiment_094 | box | 7 | {"standard": 7} | {"standard": 1.0} | 0.3059/0.4408/0.5403 |
| path_wrist_experiment_094 | parcel_orange | 74 | {"apriltag": 33, "clahe_upscaled": 2, "standard": 34, "upscaled": 5} | {"apriltag": 0.44594594594594594, "clahe_upscaled": 0.02702702702702703, "standard": 0.4594594594594595, "upscaled": 0.06756756756756757} | 0.5779/0.8668/1.4064 |
| path_wrist_experiment_095 | box | 45 | {"standard": 45} | {"standard": 1.0} | 0.2824/0.3547/0.5269 |
| path_wrist_experiment_095 | parcel_orange | 112 | {"apriltag": 10, "clahe_upscaled": 5, "standard": 96, "upscaled": 1} | {"apriltag": 0.08928571428571429, "clahe_upscaled": 0.044642857142857144, "standard": 0.8571428571428571, "upscaled": 0.008928571428571428} | 0.5641/0.8114/1.0322 |
| path_wrist_experiment_096 | box | 60 | {"standard": 60} | {"standard": 1.0} | 0.2636/0.3183/0.6990 |
| path_wrist_experiment_096 | parcel_orange | 134 | {"apriltag": 10, "clahe_upscaled": 6, "standard": 114, "upscaled": 4} | {"apriltag": 0.07462686567164178, "clahe_upscaled": 0.04477611940298507, "standard": 0.8507462686567164, "upscaled": 0.029850746268656716} | 0.4566/0.7047/0.9416 |
| path_wrist_experiment_097 | box | 35 | {"standard": 35} | {"standard": 1.0} | 0.2528/0.2993/0.8440 |
| path_wrist_experiment_097 | parcel_orange | 113 | {"apriltag": 21, "clahe_upscaled": 1, "standard": 90, "upscaled": 1} | {"apriltag": 0.18584070796460178, "clahe_upscaled": 0.008849557522123894, "standard": 0.7964601769911505, "upscaled": 0.008849557522123894} | 0.5363/0.7955/0.8833 |
| path_wrist_experiment_098 | box | 8 | {"clahe_upscaled": 1, "standard": 7} | {"clahe_upscaled": 0.125, "standard": 0.875} | 0.2105/0.5921/0.7685 |
| path_wrist_experiment_098 | parcel_orange | 29 | {"clahe_upscaled": 6, "standard": 20, "upscaled": 3} | {"clahe_upscaled": 0.20689655172413793, "standard": 0.6896551724137931, "upscaled": 0.10344827586206896} | 0.2384/0.3849/0.4813 |
| path_wrist_experiment_099 | box | 6 | {"standard": 6} | {"standard": 1.0} | 0.1372/0.2549/0.2614 |
| path_wrist_experiment_099 | parcel_orange | 51 | {"apriltag": 9, "clahe_upscaled": 4, "standard": 33, "upscaled": 5} | {"apriltag": 0.17647058823529413, "clahe_upscaled": 0.0784313725490196, "standard": 0.6470588235294118, "upscaled": 0.09803921568627451} | 0.8377/1.2388/1.3270 |
| path_wrist_experiment_100 | box | 20 | {"standard": 20} | {"standard": 1.0} | 0.2691/0.3215/0.3361 |
| path_wrist_experiment_100 | parcel_orange | 39 | {"apriltag": 4, "standard": 33, "upscaled": 2} | {"apriltag": 0.10256410256410256, "standard": 0.8461538461538461, "upscaled": 0.05128205128205128} | 0.2328/0.4348/0.7399 |
| path_wrist_experiment_101 | box | 9 | {"clahe_upscaled": 1, "standard": 8} | {"clahe_upscaled": 0.1111111111111111, "standard": 0.8888888888888888} | 0.3137/0.8466/1.0008 |
| path_wrist_experiment_101 | parcel_orange | 17 | {"apriltag": 1, "standard": 16} | {"apriltag": 0.058823529411764705, "standard": 0.9411764705882353} | 0.2904/0.5320/0.8204 |

### offline versus realtime `apriltag.csv`, exact capture time + tag id

All-trial exact-match count: 7588; position difference mm p50/p90: 0.0000/0.0000; rotation difference ° p50/p90: 0.0000/0.0000

| trial | matches | position difference mm p50/p90/max | rotation difference ° p50/p90/max |
| --- | --- | --- | --- |
| path_wrist_experiment_001 | 84 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_002 | 69 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_003 | 28 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_004 | 70 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_005 | 57 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_006 | 17 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_007 | 178 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_008 | 156 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_009 | 110 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_010 | 73 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_011 | 57 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_012 | 74 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_013 | 72 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_014 | 39 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_015 | 80 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_016 | 40 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_017 | 54 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_018 | 70 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_019 | 98 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_020 | 145 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_021 | 110 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_022 | 255 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_023 | 29 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_024 | 125 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_025 | 118 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_026 | 117 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_027 | 102 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_028 | 133 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_029 | 76 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_030 | 46 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_031 | 122 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_032 | 121 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_033 | 114 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_034 | 119 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_035 | 105 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_036 | 136 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_037 | 124 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_038 | 65 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_039 | 86 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_040 | 163 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_041 | 104 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_042 | 95 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_043 | 20 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_044 | 27 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_045 | 74 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_046 | 70 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_047 | 45 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_048 | 14 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_049 | 25 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_050 | 43 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_051 | 64 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_052 | 46 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_053 | 90 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_054 | 35 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_055 | 78 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_056 | 36 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_057 | 46 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_058 | 37 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_059 | 81 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_060 | 51 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_061 | 50 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_062 | 111 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_063 | 79 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_064 | 109 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_065 | 82 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_066 | 82 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_067 | 58 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_068 | 63 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_069 | 63 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_070 | 63 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_071 | 81 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_072 | 67 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_073 | 55 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_074 | 86 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_075 | 87 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_076 | 121 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_077 | 69 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_078 | 75 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_079 | 57 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_080 | 63 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_081 | 40 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_082 | 57 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_083 | 39 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_084 | 65 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_085 | 68 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_086 | 64 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_087 | 48 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_088 | 94 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_089 | 79 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_090 | 63 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_091 | 74 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_092 | 72 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_093 | 74 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_094 | 19 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_095 | 72 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_096 | 84 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_097 | 64 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_098 | 14 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_099 | 21 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_100 | 27 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |
| path_wrist_experiment_101 | 11 | 0.0000/0.0000/0.0000 | 0.0000/0.0000/0.0000 |

### realtime `apriltag.csv` detections by trial/camera/tag

| trial | camera:tag_id | detections |
| --- | --- | --- |
| path_wrist_experiment_001 | head_camera:0 | 54 |
| path_wrist_experiment_001 | head_camera:1 | 30 |
| path_wrist_experiment_002 | head_camera:0 | 56 |
| path_wrist_experiment_002 | head_camera:1 | 13 |
| path_wrist_experiment_003 | head_camera:0 | 25 |
| path_wrist_experiment_003 | head_camera:1 | 3 |
| path_wrist_experiment_004 | head_camera:0 | 52 |
| path_wrist_experiment_004 | head_camera:1 | 19 |
| path_wrist_experiment_005 | head_camera:0 | 42 |
| path_wrist_experiment_005 | head_camera:1 | 15 |
| path_wrist_experiment_006 | head_camera:0 | 17 |
| path_wrist_experiment_007 | head_camera:0 | 144 |
| path_wrist_experiment_007 | head_camera:1 | 34 |
| path_wrist_experiment_008 | head_camera:0 | 134 |
| path_wrist_experiment_008 | head_camera:1 | 22 |
| path_wrist_experiment_008 | right_wrist_camera:0 | 4 |
| path_wrist_experiment_009 | head_camera:0 | 82 |
| path_wrist_experiment_009 | head_camera:1 | 28 |
| path_wrist_experiment_010 | head_camera:0 | 45 |
| path_wrist_experiment_010 | head_camera:1 | 28 |
| path_wrist_experiment_011 | head_camera:0 | 7 |
| path_wrist_experiment_011 | head_camera:1 | 50 |
| path_wrist_experiment_011 | right_wrist_camera:1 | 1 |
| path_wrist_experiment_012 | head_camera:0 | 44 |
| path_wrist_experiment_012 | head_camera:1 | 31 |
| path_wrist_experiment_013 | head_camera:0 | 25 |
| path_wrist_experiment_013 | head_camera:1 | 48 |
| path_wrist_experiment_013 | right_wrist_camera:0 | 1 |
| path_wrist_experiment_014 | head_camera:0 | 28 |
| path_wrist_experiment_014 | head_camera:1 | 12 |
| path_wrist_experiment_015 | head_camera:0 | 30 |
| path_wrist_experiment_015 | head_camera:1 | 52 |
| path_wrist_experiment_016 | head_camera:0 | 9 |
| path_wrist_experiment_016 | head_camera:1 | 33 |
| path_wrist_experiment_017 | head_camera:0 | 35 |
| path_wrist_experiment_017 | head_camera:1 | 20 |
| path_wrist_experiment_017 | right_wrist_camera:1 | 1 |
| path_wrist_experiment_018 | head_camera:0 | 24 |
| path_wrist_experiment_018 | head_camera:1 | 46 |
| path_wrist_experiment_019 | head_camera:0 | 34 |
| path_wrist_experiment_019 | head_camera:1 | 66 |
| path_wrist_experiment_019 | right_wrist_camera:0 | 3 |
| path_wrist_experiment_020 | head_camera:0 | 113 |
| path_wrist_experiment_020 | head_camera:1 | 34 |
| path_wrist_experiment_021 | head_camera:0 | 94 |
| path_wrist_experiment_021 | head_camera:1 | 16 |
| path_wrist_experiment_022 | head_camera:0 | 229 |
| path_wrist_experiment_022 | head_camera:1 | 27 |
| path_wrist_experiment_023 | head_camera:0 | 14 |
| path_wrist_experiment_023 | head_camera:1 | 15 |
| path_wrist_experiment_023 | right_wrist_camera:0 | 2 |
| path_wrist_experiment_024 | head_camera:0 | 91 |
| path_wrist_experiment_024 | head_camera:1 | 34 |
| path_wrist_experiment_025 | head_camera:0 | 87 |
| path_wrist_experiment_025 | head_camera:1 | 31 |
| path_wrist_experiment_026 | head_camera:0 | 105 |
| path_wrist_experiment_026 | head_camera:1 | 12 |
| path_wrist_experiment_027 | head_camera:0 | 94 |
| path_wrist_experiment_027 | head_camera:1 | 8 |
| path_wrist_experiment_028 | head_camera:0 | 94 |
| path_wrist_experiment_028 | head_camera:1 | 39 |
| path_wrist_experiment_029 | head_camera:0 | 42 |
| path_wrist_experiment_029 | head_camera:1 | 34 |
| path_wrist_experiment_030 | head_camera:0 | 19 |
| path_wrist_experiment_030 | head_camera:1 | 27 |
| path_wrist_experiment_030 | right_wrist_camera:0 | 4 |
| path_wrist_experiment_031 | head_camera:0 | 100 |
| path_wrist_experiment_031 | head_camera:1 | 24 |
| path_wrist_experiment_031 | right_wrist_camera:0 | 1 |
| path_wrist_experiment_032 | head_camera:0 | 91 |
| path_wrist_experiment_032 | head_camera:1 | 31 |
| path_wrist_experiment_032 | right_wrist_camera:0 | 4 |
| path_wrist_experiment_033 | head_camera:0 | 89 |
| path_wrist_experiment_033 | head_camera:1 | 26 |
| path_wrist_experiment_033 | right_wrist_camera:0 | 3 |
| path_wrist_experiment_034 | head_camera:0 | 97 |
| path_wrist_experiment_034 | head_camera:1 | 22 |
| path_wrist_experiment_035 | head_camera:0 | 95 |
| path_wrist_experiment_035 | head_camera:1 | 11 |
| path_wrist_experiment_035 | right_wrist_camera:0 | 4 |
| path_wrist_experiment_036 | head_camera:0 | 88 |
| path_wrist_experiment_036 | head_camera:1 | 49 |
| path_wrist_experiment_037 | head_camera:0 | 85 |
| path_wrist_experiment_037 | head_camera:1 | 40 |
| path_wrist_experiment_038 | head_camera:0 | 36 |
| path_wrist_experiment_038 | head_camera:1 | 29 |
| path_wrist_experiment_039 | head_camera:0 | 72 |
| path_wrist_experiment_039 | head_camera:1 | 14 |
| path_wrist_experiment_040 | head_camera:0 | 115 |
| path_wrist_experiment_040 | head_camera:1 | 48 |
| path_wrist_experiment_041 | head_camera:0 | 96 |
| path_wrist_experiment_041 | head_camera:1 | 8 |
| path_wrist_experiment_042 | head_camera:0 | 79 |
| path_wrist_experiment_042 | head_camera:1 | 17 |
| path_wrist_experiment_043 | head_camera:0 | 6 |
| path_wrist_experiment_043 | head_camera:1 | 15 |
| path_wrist_experiment_044 | head_camera:0 | 20 |
| path_wrist_experiment_044 | head_camera:1 | 8 |
| path_wrist_experiment_044 | right_wrist_camera:0 | 6 |
| path_wrist_experiment_045 | head_camera:0 | 48 |
| path_wrist_experiment_045 | head_camera:1 | 26 |
| path_wrist_experiment_045 | right_wrist_camera:0 | 2 |
| path_wrist_experiment_046 | head_camera:0 | 50 |
| path_wrist_experiment_046 | head_camera:1 | 21 |
| path_wrist_experiment_047 | head_camera:0 | 16 |
| path_wrist_experiment_047 | head_camera:1 | 29 |
| path_wrist_experiment_047 | right_wrist_camera:0 | 3 |
| path_wrist_experiment_047 | right_wrist_camera:1 | 2 |
| path_wrist_experiment_048 | head_camera:0 | 8 |
| path_wrist_experiment_048 | head_camera:1 | 6 |
| path_wrist_experiment_049 | head_camera:0 | 17 |
| path_wrist_experiment_049 | head_camera:1 | 8 |
| path_wrist_experiment_050 | head_camera:0 | 24 |
| path_wrist_experiment_050 | head_camera:1 | 20 |
| path_wrist_experiment_050 | right_wrist_camera:0 | 6 |
| path_wrist_experiment_050 | right_wrist_camera:1 | 1 |
| path_wrist_experiment_051 | head_camera:0 | 34 |
| path_wrist_experiment_051 | head_camera:1 | 30 |
| path_wrist_experiment_051 | right_wrist_camera:0 | 2 |
| path_wrist_experiment_052 | head_camera:0 | 30 |
| path_wrist_experiment_052 | head_camera:1 | 16 |
| path_wrist_experiment_053 | head_camera:0 | 76 |
| path_wrist_experiment_053 | head_camera:1 | 14 |
| path_wrist_experiment_054 | head_camera:0 | 23 |
| path_wrist_experiment_054 | head_camera:1 | 12 |
| path_wrist_experiment_055 | head_camera:0 | 49 |
| path_wrist_experiment_055 | head_camera:1 | 31 |
| path_wrist_experiment_056 | head_camera:0 | 16 |
| path_wrist_experiment_056 | head_camera:1 | 20 |
| path_wrist_experiment_057 | head_camera:0 | 33 |
| path_wrist_experiment_057 | head_camera:1 | 15 |
| path_wrist_experiment_058 | head_camera:0 | 26 |
| path_wrist_experiment_058 | head_camera:1 | 12 |
| path_wrist_experiment_059 | head_camera:0 | 72 |
| path_wrist_experiment_059 | head_camera:1 | 9 |
| path_wrist_experiment_060 | head_camera:0 | 14 |
| path_wrist_experiment_060 | head_camera:1 | 39 |
| path_wrist_experiment_060 | right_wrist_camera:0 | 4 |
| path_wrist_experiment_060 | right_wrist_camera:1 | 3 |
| path_wrist_experiment_061 | head_camera:0 | 29 |
| path_wrist_experiment_061 | head_camera:1 | 21 |
| path_wrist_experiment_061 | right_wrist_camera:0 | 1 |
| path_wrist_experiment_061 | right_wrist_camera:1 | 3 |
| path_wrist_experiment_062 | head_camera:0 | 63 |
| path_wrist_experiment_062 | head_camera:1 | 49 |
| path_wrist_experiment_062 | right_wrist_camera:1 | 11 |
| path_wrist_experiment_063 | head_camera:0 | 28 |
| path_wrist_experiment_063 | head_camera:1 | 51 |
| path_wrist_experiment_063 | right_wrist_camera:0 | 1 |
| path_wrist_experiment_064 | head_camera:0 | 22 |
| path_wrist_experiment_064 | head_camera:1 | 87 |
| path_wrist_experiment_064 | right_wrist_camera:0 | 2 |
| path_wrist_experiment_065 | head_camera:0 | 6 |
| path_wrist_experiment_065 | head_camera:1 | 76 |
| path_wrist_experiment_065 | right_wrist_camera:0 | 5 |
| path_wrist_experiment_066 | head_camera:0 | 9 |
| path_wrist_experiment_066 | head_camera:1 | 73 |
| path_wrist_experiment_067 | head_camera:0 | 17 |
| path_wrist_experiment_067 | head_camera:1 | 43 |
| path_wrist_experiment_067 | left_wrist_camera:0 | 17 |
| path_wrist_experiment_068 | head_camera:0 | 11 |
| path_wrist_experiment_068 | head_camera:1 | 52 |
| path_wrist_experiment_069 | head_camera:0 | 15 |
| path_wrist_experiment_069 | head_camera:1 | 48 |
| path_wrist_experiment_069 | left_wrist_camera:0 | 33 |
| path_wrist_experiment_069 | right_wrist_camera:0 | 3 |
| path_wrist_experiment_070 | head_camera:0 | 35 |
| path_wrist_experiment_070 | head_camera:1 | 30 |
| path_wrist_experiment_070 | right_wrist_camera:0 | 7 |
| path_wrist_experiment_071 | head_camera:0 | 22 |
| path_wrist_experiment_071 | head_camera:1 | 59 |
| path_wrist_experiment_071 | right_wrist_camera:0 | 5 |
| path_wrist_experiment_072 | head_camera:0 | 9 |
| path_wrist_experiment_072 | head_camera:1 | 60 |
| path_wrist_experiment_073 | head_camera:0 | 13 |
| path_wrist_experiment_073 | head_camera:1 | 44 |
| path_wrist_experiment_073 | right_wrist_camera:0 | 9 |
| path_wrist_experiment_074 | head_camera:0 | 33 |
| path_wrist_experiment_074 | head_camera:1 | 53 |
| path_wrist_experiment_074 | right_wrist_camera:0 | 16 |
| path_wrist_experiment_075 | head_camera:0 | 35 |
| path_wrist_experiment_075 | head_camera:1 | 52 |
| path_wrist_experiment_076 | head_camera:0 | 40 |
| path_wrist_experiment_076 | head_camera:1 | 83 |
| path_wrist_experiment_076 | right_wrist_camera:1 | 6 |
| path_wrist_experiment_077 | head_camera:0 | 44 |
| path_wrist_experiment_077 | head_camera:1 | 25 |
| path_wrist_experiment_077 | right_wrist_camera:0 | 9 |
| path_wrist_experiment_078 | head_camera:0 | 30 |
| path_wrist_experiment_078 | head_camera:1 | 45 |
| path_wrist_experiment_079 | head_camera:0 | 19 |
| path_wrist_experiment_079 | head_camera:1 | 40 |
| path_wrist_experiment_079 | right_wrist_camera:0 | 14 |
| path_wrist_experiment_080 | head_camera:0 | 29 |
| path_wrist_experiment_080 | head_camera:1 | 34 |
| path_wrist_experiment_080 | right_wrist_camera:0 | 1 |
| path_wrist_experiment_081 | head_camera:0 | 6 |
| path_wrist_experiment_081 | head_camera:1 | 34 |
| path_wrist_experiment_082 | head_camera:0 | 25 |
| path_wrist_experiment_082 | head_camera:1 | 34 |
| path_wrist_experiment_083 | head_camera:0 | 13 |
| path_wrist_experiment_083 | head_camera:1 | 26 |
| path_wrist_experiment_084 | head_camera:0 | 15 |
| path_wrist_experiment_084 | head_camera:1 | 50 |
| path_wrist_experiment_084 | right_wrist_camera:0 | 2 |
| path_wrist_experiment_085 | head_camera:0 | 10 |
| path_wrist_experiment_085 | head_camera:1 | 58 |
| path_wrist_experiment_086 | head_camera:0 | 28 |
| path_wrist_experiment_086 | head_camera:1 | 36 |
| path_wrist_experiment_087 | head_camera:0 | 21 |
| path_wrist_experiment_087 | head_camera:1 | 27 |
| path_wrist_experiment_087 | right_wrist_camera:0 | 2 |
| path_wrist_experiment_088 | head_camera:0 | 20 |
| path_wrist_experiment_088 | head_camera:1 | 76 |
| path_wrist_experiment_089 | head_camera:0 | 24 |
| path_wrist_experiment_089 | head_camera:1 | 55 |
| path_wrist_experiment_089 | right_wrist_camera:0 | 6 |
| path_wrist_experiment_090 | head_camera:0 | 19 |
| path_wrist_experiment_090 | head_camera:1 | 46 |
| path_wrist_experiment_090 | right_wrist_camera:1 | 2 |
| path_wrist_experiment_091 | head_camera:0 | 14 |
| path_wrist_experiment_091 | head_camera:1 | 62 |
| path_wrist_experiment_091 | right_wrist_camera:0 | 3 |
| path_wrist_experiment_091 | right_wrist_camera:1 | 2 |
| path_wrist_experiment_092 | head_camera:0 | 30 |
| path_wrist_experiment_092 | head_camera:1 | 44 |
| path_wrist_experiment_092 | right_wrist_camera:1 | 2 |
| path_wrist_experiment_093 | head_camera:0 | 34 |
| path_wrist_experiment_093 | head_camera:1 | 42 |
| path_wrist_experiment_094 | head_camera:0 | 4 |
| path_wrist_experiment_094 | head_camera:1 | 17 |
| path_wrist_experiment_095 | head_camera:0 | 23 |
| path_wrist_experiment_095 | head_camera:1 | 49 |
| path_wrist_experiment_095 | right_wrist_camera:1 | 1 |
| path_wrist_experiment_096 | head_camera:0 | 30 |
| path_wrist_experiment_096 | head_camera:1 | 56 |
| path_wrist_experiment_096 | right_wrist_camera:1 | 1 |
| path_wrist_experiment_097 | head_camera:0 | 19 |
| path_wrist_experiment_097 | head_camera:1 | 47 |
| path_wrist_experiment_098 | head_camera:0 | 4 |
| path_wrist_experiment_098 | head_camera:1 | 11 |
| path_wrist_experiment_099 | head_camera:0 | 3 |
| path_wrist_experiment_099 | head_camera:1 | 18 |
| path_wrist_experiment_099 | right_wrist_camera:0 | 15 |
| path_wrist_experiment_100 | head_camera:0 | 11 |
| path_wrist_experiment_100 | head_camera:1 | 17 |
| path_wrist_experiment_100 | left_wrist_camera:0 | 1 |
| path_wrist_experiment_100 | right_wrist_camera:0 | 1 |
| path_wrist_experiment_101 | head_camera:0 | 4 |
| path_wrist_experiment_101 | head_camera:1 | 7 |

## P1 δ search

δ ns: -55000000; δ ms: -55

| δ ms | Cauchy fit cost |
| --- | --- |
| -80 | 89468.6800 |
| -75 | 89801.8886 |
| -70 | 88052.4296 |
| -65 | 91095.0266 |
| -60 | 89099.3705 |
| -55 | 82560.7866 |
| -50 | 82921.5301 |
| -45 | 89840.3117 |
| -40 | 86712.1055 |
| -35 | 85708.2623 |
| -30 | 85512.5152 |
| -25 | 86071.4116 |
| -20 | 86156.1246 |
| -15 | 85664.6897 |
| -10 | 85374.1529 |
| -5 | 85790.9592 |
| 0 | 95334.5215 |
| 5 | 93933.7039 |
| 10 | 98759.6395 |
| 15 | 100173.3252 |
| 20 | 99005.6131 |
| 25 | 98805.9435 |
| 30 | 101785.8788 |
| 35 | 101875.8618 |
| 40 | 101065.5870 |
| 45 | 99652.8497 |
| 50 | 100577.8550 |
| 55 | 101066.3821 |
| 60 | 105454.5159 |
| 65 | 105991.2184 |
| 70 | 102538.0410 |
| 75 | 101697.7983 |
| 80 | 103565.7574 |

<svg xmlns="http://www.w3.org/2000/svg" width="720" height="280" viewBox="0 0 720 280">
<polyline fill="none" stroke="#174ea6" stroke-width="2" points="46.00,178.57 65.62,175.90 85.25,189.94 104.88,165.52 124.50,181.54 144.12,234.00 163.75,231.11 183.38,175.59 203.00,200.69 222.62,208.75 242.25,210.32 261.88,205.83 281.50,205.15 301.12,209.10 320.75,211.43 340.38,208.08 360.00,131.51 379.62,142.75 399.25,104.02 418.88,92.68 438.50,102.05 458.12,103.65 477.75,79.74 497.38,79.02 517.00,85.52 536.62,96.86 556.25,89.44 575.88,85.52 595.50,50.31 615.12,46.00 634.75,73.71 654.38,80.45 674.00,65.46"/></svg>

## P2 FK validation

### (a) Recorded pose vs same-model FK (`q_waist = 0`, wrist_yaw_link)

| side | rows | position error p50/p90/max mm | rotation error p50/p90/max ° | local position mean mm | local position std xyz mm | local rotation mean ° | local rotation std xyz ° |
| --- | --- | --- | --- | --- | --- | --- | --- |
| left | 35178 | 5.0014/5.2953/10.4121 | 0.1207/0.4742/2.6364 | 4.6148,-1.7923,-0.0485 | 0.4609,0.9930,0.4343 | -0.0195,0.0026,-0.0086 | 0.1900,0.1605,0.1765 |
| right | 35178 | 5.0182/6.8049/18.9142 | 0.5445/1.5129/5.7113 | 4.3273,-1.0237,-0.0890 | 1.5776,2.3957,1.5288 | -0.0042,0.0354,0.0294 | 0.5863,0.5009,0.5270 |

### (b) Waist effect: full FK vs `q_waist = 0` FK (wrist_yaw_link)

| side | rows | position difference p50/p90/max mm | rotation difference p50/p90/max ° |
| --- | --- | --- | --- |
| left | 35178 | 3.1772/4.7641/7.8350 | 1.2762/1.5582/1.9631 |
| right | 35178 | 7.9530/10.8549/16.7352 | 1.2762/1.5582/1.9631 |
| waist joint | |q| p50/p90/max ° |
| --- | --- |
| waist_pitch_joint | 0.9565/1.3652/1.9360 |
| waist_roll_joint | 0.7119/1.2056/1.6094 |
| waist_yaw_joint | 0.0752/0.1450/0.5179 |

### (c) Recorded pose × URDF `T_wd` vs `q_waist = 0` FK (`dex1_base_link`)

| side | T_wd translation xyz mm | T_wd rotation ° |
| --- | --- | --- |
| left | 41.5000,0.0000,0.0000 | 0.0000 |
| right | 41.5000,0.0000,0.0000 | 0.0000 |
| side | rows | position error p50/p90/max mm | rotation error p50/p90/max ° | local position mean mm | local position std xyz mm | local rotation mean ° | local rotation std xyz ° |
| --- | --- | --- | --- | --- | --- | --- | --- |
| left | 35178 | 5.0046/5.3427/10.8044 | 0.1207/0.4742/2.6364 | 4.6144,-1.7986,-0.0504 | 0.4610,1.0431,0.5189 | -0.0195,0.0026,-0.0086 | 0.1900,0.1605,0.1765 |
| right | 35178 | 5.0578/7.0698/19.2573 | 0.5445/1.5129/5.7113 | 4.3239,-1.0025,-0.1147 | 1.5769,2.5097,1.8197 | -0.0042,0.0354,0.0294 | 0.5863,0.5009,0.5270 |

### Previous P2 checkpoint: whole FK vs recorded wrist pose

| link | position error p50/p90/max mm | rotation error p50/p90/max ° |
| --- | --- | --- |
| left_dex1_base_link | 47.0995/47.9930/50.8440 | 1.2869/1.6154/3.4515 |
| left_wrist_yaw_link | 7.1113/8.3705/13.0340 | 1.2869/1.6154/3.4515 |
| right_dex1_base_link | 47.7274/51.5411/58.2325 | 1.4046/2.1739/6.8506 |
| right_wrist_yaw_link | 10.2261/13.4805/21.8195 | 1.4046/2.1739/6.8506 |
P2 stop required: False (position p50 > 20 mm or rotation p50 > 5° for either same-model wrist).
`data.csv` wrist values are measured-q arm FK with waist/legs fixed at identity; P4–P7 use full measured-q FK for Dex1 base and torso camera from the same placements, applying `T_torso_cam` to the camera.

## P4 grasp segments

| trial | arm | segments | held segments | empty grasps | hand_json contact agreement |
| --- | --- | --- | --- | --- | --- |
| path_wrist_experiment_001 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_001 | right | 1 | 0 | 1 | 0.9407 |
| path_wrist_experiment_002 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_002 | right | 1 | 0 | 1 | 0.9571 |
| path_wrist_experiment_003 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_003 | right | 1 | 0 | 1 | 0.9377 |
| path_wrist_experiment_004 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_004 | right | 2 | 0 | 2 | 0.9192 |
| path_wrist_experiment_005 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_005 | right | 1 | 0 | 1 | 0.9832 |
| path_wrist_experiment_006 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_006 | right | 1 | 0 | 1 | 0.6559 |
| path_wrist_experiment_007 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_007 | right | 1 | 0 | 1 | 0.9611 |
| path_wrist_experiment_008 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_008 | right | 1 | 0 | 1 | 0.9556 |
| path_wrist_experiment_009 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_009 | right | 1 | 0 | 1 | 0.9524 |
| path_wrist_experiment_010 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_010 | right | 4 | 0 | 4 | 0.9010 |
| path_wrist_experiment_011 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_011 | right | 1 | 0 | 1 | 0.9821 |
| path_wrist_experiment_012 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_012 | right | 1 | 0 | 1 | 0.9624 |
| path_wrist_experiment_013 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_013 | right | 1 | 0 | 1 | 0.9512 |
| path_wrist_experiment_014 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_014 | right | 1 | 0 | 1 | 0.9758 |
| path_wrist_experiment_015 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_015 | right | 1 | 0 | 1 | 0.9581 |
| path_wrist_experiment_016 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_016 | right | 1 | 0 | 1 | 0.9619 |
| path_wrist_experiment_017 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_017 | right | 1 | 0 | 1 | 0.9592 |
| path_wrist_experiment_018 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_018 | right | 1 | 0 | 1 | 0.9085 |
| path_wrist_experiment_019 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_019 | right | 1 | 0 | 1 | 0.9658 |
| path_wrist_experiment_020 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_020 | right | 1 | 0 | 1 | 0.7265 |
| path_wrist_experiment_021 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_021 | right | 1 | 0 | 1 | 0.9388 |
| path_wrist_experiment_022 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_022 | right | 3 | 0 | 3 | 0.9273 |
| path_wrist_experiment_023 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_023 | right | 2 | 0 | 2 | 0.9579 |
| path_wrist_experiment_024 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_024 | right | 1 | 0 | 1 | 0.9830 |
| path_wrist_experiment_025 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_025 | right | 1 | 0 | 1 | 0.9427 |
| path_wrist_experiment_026 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_026 | right | 1 | 0 | 1 | 0.7365 |
| path_wrist_experiment_027 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_027 | right | 1 | 0 | 1 | 0.9380 |
| path_wrist_experiment_028 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_028 | right | 1 | 0 | 1 | 0.9891 |
| path_wrist_experiment_029 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_029 | right | 5 | 0 | 5 | 0.9190 |
| path_wrist_experiment_030 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_030 | right | 1 | 0 | 1 | 0.9397 |
| path_wrist_experiment_031 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_031 | right | 1 | 0 | 1 | 0.9420 |
| path_wrist_experiment_032 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_032 | right | 1 | 0 | 1 | 0.9444 |
| path_wrist_experiment_033 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_033 | right | 1 | 0 | 1 | 0.9757 |
| path_wrist_experiment_034 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_034 | right | 1 | 0 | 1 | 0.9755 |
| path_wrist_experiment_035 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_035 | right | 1 | 0 | 1 | 0.9808 |
| path_wrist_experiment_036 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_036 | right | 1 | 0 | 1 | 0.9775 |
| path_wrist_experiment_037 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_037 | right | 1 | 0 | 1 | 0.9886 |
| path_wrist_experiment_038 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_038 | right | 1 | 0 | 1 | 0.9841 |
| path_wrist_experiment_039 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_039 | right | 1 | 0 | 1 | 0.9259 |
| path_wrist_experiment_040 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_040 | right | 1 | 0 | 1 | 0.9468 |
| path_wrist_experiment_041 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_041 | right | 1 | 0 | 1 | 0.9375 |
| path_wrist_experiment_042 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_042 | right | 1 | 0 | 1 | 0.9331 |
| path_wrist_experiment_043 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_043 | right | 1 | 0 | 1 | 0.8830 |
| path_wrist_experiment_044 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_044 | right | 1 | 0 | 1 | 0.9406 |
| path_wrist_experiment_045 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_045 | right | 1 | 0 | 1 | 0.9803 |
| path_wrist_experiment_046 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_046 | right | 3 | 0 | 3 | 0.9555 |
| path_wrist_experiment_047 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_047 | right | 1 | 0 | 1 | 0.9781 |
| path_wrist_experiment_048 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_048 | right | 1 | 0 | 1 | 0.9832 |
| path_wrist_experiment_049 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_049 | right | 2 | 0 | 2 | 0.9145 |
| path_wrist_experiment_050 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_050 | right | 1 | 0 | 1 | 0.9487 |
| path_wrist_experiment_051 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_051 | right | 1 | 0 | 1 | 0.9350 |
| path_wrist_experiment_052 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_052 | right | 1 | 0 | 1 | 0.9819 |
| path_wrist_experiment_053 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_053 | right | 1 | 0 | 1 | 0.9355 |
| path_wrist_experiment_054 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_054 | right | 1 | 0 | 1 | 0.9300 |
| path_wrist_experiment_055 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_055 | right | 1 | 0 | 1 | 0.9549 |
| path_wrist_experiment_056 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_056 | right | 1 | 0 | 1 | 0.9396 |
| path_wrist_experiment_057 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_057 | right | 1 | 0 | 1 | 0.9900 |
| path_wrist_experiment_058 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_058 | right | 3 | 0 | 3 | 0.9451 |
| path_wrist_experiment_059 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_059 | right | 1 | 0 | 1 | 0.9420 |
| path_wrist_experiment_060 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_060 | right | 1 | 0 | 1 | 0.9369 |
| path_wrist_experiment_061 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_061 | right | 1 | 0 | 1 | 0.9883 |
| path_wrist_experiment_062 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_062 | right | 1 | 0 | 1 | 0.9549 |
| path_wrist_experiment_063 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_063 | right | 1 | 0 | 1 | 0.9497 |
| path_wrist_experiment_064 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_064 | right | 1 | 0 | 1 | 0.9786 |
| path_wrist_experiment_065 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_065 | right | 1 | 0 | 1 | 0.9837 |
| path_wrist_experiment_066 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_066 | right | 1 | 0 | 1 | 0.9573 |
| path_wrist_experiment_067 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_067 | right | 1 | 0 | 1 | 0.9679 |
| path_wrist_experiment_068 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_068 | right | 1 | 0 | 1 | 0.9487 |
| path_wrist_experiment_069 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_069 | right | 1 | 0 | 1 | 0.9560 |
| path_wrist_experiment_070 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_070 | right | 1 | 0 | 1 | 0.9585 |
| path_wrist_experiment_071 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_071 | right | 1 | 0 | 1 | 0.9835 |
| path_wrist_experiment_072 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_072 | right | 1 | 0 | 1 | 0.9496 |
| path_wrist_experiment_073 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_073 | right | 1 | 0 | 1 | 0.6208 |
| path_wrist_experiment_074 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_074 | right | 1 | 0 | 1 | 0.9662 |
| path_wrist_experiment_075 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_075 | right | 1 | 0 | 1 | 0.9847 |
| path_wrist_experiment_076 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_076 | right | 1 | 0 | 1 | 0.9600 |
| path_wrist_experiment_077 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_077 | right | 1 | 0 | 1 | 0.9883 |
| path_wrist_experiment_078 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_078 | right | 1 | 0 | 1 | 0.9500 |
| path_wrist_experiment_079 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_079 | right | 1 | 0 | 1 | 0.9602 |
| path_wrist_experiment_080 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_080 | right | 1 | 0 | 1 | 0.9453 |
| path_wrist_experiment_081 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_081 | right | 1 | 0 | 1 | 0.9611 |
| path_wrist_experiment_082 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_082 | right | 1 | 0 | 1 | 0.9579 |
| path_wrist_experiment_083 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_083 | right | 1 | 0 | 1 | 0.9486 |
| path_wrist_experiment_084 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_084 | right | 1 | 0 | 1 | 0.7052 |
| path_wrist_experiment_085 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_085 | right | 1 | 0 | 1 | 0.9451 |
| path_wrist_experiment_086 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_086 | right | 1 | 0 | 1 | 0.9894 |
| path_wrist_experiment_087 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_087 | right | 1 | 0 | 1 | 0.9418 |
| path_wrist_experiment_088 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_088 | right | 1 | 0 | 1 | 0.9416 |
| path_wrist_experiment_089 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_089 | right | 1 | 0 | 1 | 0.9596 |
| path_wrist_experiment_090 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_090 | right | 1 | 0 | 1 | 0.9399 |
| path_wrist_experiment_091 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_091 | right | 1 | 0 | 1 | 0.6205 |
| path_wrist_experiment_092 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_092 | right | 1 | 0 | 1 | 0.9737 |
| path_wrist_experiment_093 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_093 | right | 1 | 0 | 1 | 0.9784 |
| path_wrist_experiment_094 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_094 | right | 1 | 0 | 1 | 0.5913 |
| path_wrist_experiment_095 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_095 | right | 1 | 0 | 1 | 0.9673 |
| path_wrist_experiment_096 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_096 | right | 1 | 0 | 1 | 0.9470 |
| path_wrist_experiment_097 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_097 | right | 1 | 0 | 1 | 0.9858 |
| path_wrist_experiment_098 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_098 | right | 1 | 0 | 1 | 0.9854 |
| path_wrist_experiment_099 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_099 | right | 1 | 0 | 1 | 0.9730 |
| path_wrist_experiment_100 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_100 | right | 1 | 0 | 1 | 0.9521 |
| path_wrist_experiment_101 | left | 0 | 0 | 0 | 1.0000 |
| path_wrist_experiment_101 | right | 1 | 0 | 1 | 0.9513 |

## P5 / P6 trajectory and hold-out metrics

| trial | duration s | object | offline observations | outlier fraction | reprojection RMS px | source frame fractions | position std p90 mm | gap max s | held segments | empty grasps | motion segments | IMU roll/pitch/yaw range ° | hold-out blocks | hold-out corner px p50/p90 | IPPE position mm p50/p90 | IPPE rotation ° p50/p90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| path_wrist_experiment_001 | 8.7875 | box | 129 | 0.0155 | [2.026843119455814, 1.778291790680463] | {"motion": 0.26666666666666666, "static": 0.7333333333333333} | 11.5327 | 0.0405 | 0 | 1 | 1 | [0.11083700524513973, 0.8653870422850298, 0.5703057107062235] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_001 | 8.7875 | parcel_orange | 120 | 0.0085 | [1.9299221226820091] | {"motion": 0.8629629629629629, "static": 0.13703703703703704} | 21.6852 | 1.5114 | 0 | 1 | 3 | [0.11083700524513973, 0.8653870422850298, 0.5703057107062235] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_002 | 11.9147 | box | 117 | 0.0000 | [1.4063441643401353, 1.2147199951369836] | {"motion": 0.5093833780160858, "static": 0.4906166219839142} | 9.1454 | 1.2594 | 0 | 1 | 1 | [0.26598643623935536, 1.6362776635994258, 1.423706046703915] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_002 | 11.9147 | parcel_orange | 85 | 0.0723 | [1.6634985781642135] | {"motion": 0.8820375335120644, "static": 0.11796246648793565} | 22.5879 | 3.9492 | 0 | 1 | 5 | [0.26598643623935536, 1.6362776635994258, 1.423706046703915] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_003 | 9.1936 | box | 50 | 0.0000 | [1.399345289562243] | {"static": 1.0} | 4.6287 | — | 0 | 1 | 0 | [0.3234829115231308, 0.9483692524519663, 0.798021102026651] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_003 | 9.1936 | parcel_orange | 7 | 0.0000 | [0.5993797483174083] | {"motion": 0.4809688581314879, "static": 0.5190311418685121} | 11.5409 | 2.1555 | 0 | 1 | 1 | [0.3234829115231308, 0.9483692524519663, 0.798021102026651] | 1 | {"held": [null, null], "motion": [null, null], "static": [0.5652929493559031, 0.7246917480495825]} | {"held": [null, null], "motion": [null, null], "static": [24.72787159703893, 41.62563392505415]} | {"held": [null, null], "motion": [null, null], "static": [25.15941926546897, 44.265454788875104]} |
| path_wrist_experiment_004 | 14.7534 | box | 103 | 0.0000 | [0.9018150024625796, 2.209450427401941] | {"motion": 0.07860262008733625, "static": 0.9213973799126638} | 11.4793 | 0.0162 | 0 | 2 | 3 | [0.16447629466437408, 1.0395657058228647, 0.7358183934621563] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_004 | 14.7534 | parcel_orange | 55 | 0.0000 | [1.6835542532778274] | {"motion": 0.75764192139738, "static": 0.2423580786026201} | 21.4719 | 4.7952 | 0 | 2 | 1 | [0.16447629466437408, 1.0395657058228647, 0.7358183934621563] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_005 | 9.6137 | box | 85 | 0.0000 | [1.5712239027321184, 1.8049057058135005] | {"motion": 0.4713804713804714, "static": 0.5286195286195287} | 10.2281 | 1.9365 | 0 | 1 | 3 | [0.2033214795560867, 1.055764793310873, 0.9216679531725087] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_005 | 9.6137 | parcel_orange | 67 | 0.0448 | [1.877616841223362] | {"motion": 0.7609427609427609, "static": 0.23905723905723905} | 21.7336 | 2.3094 | 0 | 1 | 1 | [0.2033214795560867, 1.055764793310873, 0.9216679531725087] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_006 | 10.9555 | box | 35 | 0.0571 | [2.1081896706565906] | {"static": 1.0} | 10.3363 | — | 0 | 1 | 0 | [0.6032732201969351, 1.203925202003847, 2.364110511060958] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_006 | 10.9555 | parcel_orange | 3 | 0.0000 | [0.43400812934969646] | {"static": 1.0} | 3.2722 | — | 0 | 1 | 0 | [0.6032732201969351, 1.203925202003847, 2.364110511060958] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_007 | 13.8144 | box | 288 | 0.0278 | [1.8829357757357053, 1.0446172107805887] | {"motion": 0.34096109839816935, "static": 0.6590389016018307} | 26.5355 | 0.0167 | 0 | 1 | 8 | [0.6471268523869869, 1.8175859233953715, 1.2514247693616332] | 2 | {"held": [null, null], "motion": [null, null], "static": [1.866496902522015, 315.26834991748365]} | {"held": [null, null], "motion": [null, null], "static": [7.593097991555492, 32413.16187034882]} | {"held": [null, null], "motion": [null, null], "static": [1.7927344586737803, 60.05834717602143]} |
| path_wrist_experiment_007 | 13.8144 | parcel_orange | 116 | 0.0179 | [0.9875213150928124] | {"motion": 0.954233409610984, "static": 0.04576659038901602} | 17.1766 | 4.3558 | 0 | 1 | 3 | [0.6471268523869869, 1.8175859233953715, 1.2514247693616332] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_008 | 11.7738 | box | 269 | 0.1152 | [2.277576439772936] | {"motion": 0.34444444444444444, "static": 0.6555555555555556} | 10.4360 | 0.0170 | 0 | 1 | 13 | [0.19368461111161417, 1.6979334660139342, 1.160542634865096] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.1406698957277963, 2.560613340691886]} | {"held": [null, null], "motion": [null, null], "static": [7.114931312011227, 30.794315592611433]} | {"held": [null, null], "motion": [null, null], "static": [2.4198789110476646, 72.17410842909402]} |
| path_wrist_experiment_008 | 11.7738 | parcel_orange | 143 | 0.0070 | [2.098734363667948] | {"motion": 0.8833333333333333, "static": 0.11666666666666667} | 18.9883 | 2.1407 | 0 | 1 | 2 | [0.19368461111161417, 1.6979334660139342, 1.160542634865096] | 2 | {"held": [null, null], "motion": [null, null], "static": [2.573193493207992, 2.732286085546731]} | {"held": [null, null], "motion": [null, null], "static": [9.652034628251409, 13.9728695765965]} | {"held": [null, null], "motion": [null, null], "static": [5.208808749461046, 5.338545602578452]} |
| path_wrist_experiment_009 | 12.0120 | box | 169 | 0.0355 | [2.007253598953777] | {"motion": 0.6402116402116402, "static": 0.35978835978835977} | 9.9871 | 1.5212 | 0 | 1 | 4 | [0.2875766297266511, 2.3769578292008537, 1.9033066289034246] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_009 | 12.0120 | parcel_orange | 129 | 0.0234 | [2.2383249861111674] | {"motion": 0.7857142857142857, "static": 0.21428571428571427} | 12.3375 | 2.8389 | 0 | 1 | 4 | [0.2875766297266511, 2.3769578292008537, 1.9033066289034246] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_010 | 17.2347 | box | 95 | 0.0217 | [1.8162776154997513, 1.8146363617261028] | {"motion": 0.049523809523809526, "static": 0.9504761904761905} | 8.4967 | 0.0137 | 0 | 4 | 4 | [0.25940830328054276, 1.3508856922973744, 0.8760644539901055] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_010 | 17.2347 | parcel_orange | 221 | 0.0000 | [1.3020539061631766] | {"motion": 0.8666666666666667, "static": 0.13333333333333333} | 20.0557 | 0.8976 | 0 | 4 | 4 | [0.25940830328054276, 1.3508856922973744, 0.8760644539901055] | 3 | {"held": [null, null], "motion": [null, null], "static": [1.654674191569677, 1.8631286142905141]} | {"held": [null, null], "motion": [null, null], "static": [13.279345941770897, 26.546599721914752]} | {"held": [null, null], "motion": [null, null], "static": [1.8249588555452791, 4.8475853650483245]} |
| path_wrist_experiment_011 | 12.6329 | box | 16 | 0.0000 | [1.8245721827956927] | {"static": 1.0} | 10.5373 | — | 0 | 1 | 0 | [0.4806114390651248, 1.9091804937451715, 1.1720834930342905] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.6969321346926245, 3.2942794921890437]} | {"held": [null, null], "motion": [null, null], "static": [6.923930830578822, 14.024313088097049]} | {"held": [null, null], "motion": [null, null], "static": [3.7333502928591153, 4.029676682760566]} |
| path_wrist_experiment_011 | 12.6329 | parcel_orange | 148 | 0.0000 | [0.880169950511752] | {"motion": 0.9538461538461539, "static": 0.046153846153846156} | 16.5565 | 2.4080 | 0 | 1 | 3 | [0.4806114390651248, 1.9091804937451715, 1.1720834930342905] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.777137138265458, 1.8313450029250742]} | {"held": [null, null], "motion": [null, null], "static": [4.963115766614548, 5.412881505717297]} | {"held": [null, null], "motion": [null, null], "static": [2.3610821569172984, 2.5095776106943157]} |
| path_wrist_experiment_012 | 13.7150 | box | 90 | 0.0556 | [2.4366366548344423, 0.8852957916818165] | {"motion": 0.611764705882353, "static": 0.38823529411764707} | 13.7420 | 2.1251 | 0 | 1 | 3 | [0.2596533449090843, 2.583256315882187, 1.3636259725073767] | 2 | {"held": [null, null], "motion": [null, null], "static": [5.0352132745940406, 5.810501525439262]} | {"held": [null, null], "motion": [null, null], "static": [9.390224382963254, 20.868626398479872]} | {"held": [null, null], "motion": [null, null], "static": [1.55181093937209, 3.275475557123604]} |
| path_wrist_experiment_012 | 13.7150 | parcel_orange | 116 | 0.0175 | [1.6322637575651728] | {"motion": 0.9223529411764706, "static": 0.07764705882352942} | 25.1641 | 2.5647 | 0 | 1 | 4 | [0.2596533449090843, 2.583256315882187, 1.3636259725073767] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_013 | 10.3733 | box | 49 | 0.0000 | [2.3853259353337384] | {"static": 1.0} | 8.2364 | — | 0 | 1 | 0 | [0.170820609132174, 1.2351937867375145, 0.971826745786843] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_013 | 10.3733 | parcel_orange | 151 | 0.0068 | [1.352789284807049] | {"motion": 0.9085365853658537, "static": 0.09146341463414634} | 40.6198 | 1.7754 | 0 | 1 | 4 | [0.170820609132174, 1.2351937867375145, 0.971826745786843] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_014 | 9.1738 | box | 56 | 0.1071 | [1.6870546918406024, 1.9819122647431886] | {"motion": 0.01384083044982699, "static": 0.986159169550173} | 24.6531 | 0.0157 | 0 | 1 | 1 | [0.11747071446462831, 0.9042288995485536, 0.8599073477662715] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_014 | 9.1738 | parcel_orange | 50 | 0.0000 | [1.3994302096791835] | {"motion": 0.8754325259515571, "static": 0.1245674740484429} | 46.4838 | 1.9254 | 0 | 1 | 1 | [0.11747071446462831, 0.9042288995485536, 0.8599073477662715] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_015 | 12.9146 | box | 59 | 0.1356 | [0.8342292970700057, 1.0667955169133811] | {"motion": 0.009852216748768473, "static": 0.9901477832512315} | 4.4001 | 0.0146 | 0 | 1 | 1 | [0.10728657324380464, 0.4724181482105684, 0.5513085968805349] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.625820508110935, 1.9989834972529017]} | {"held": [null, null], "motion": [null, null], "static": [7.064235689248634, 28.887835480048295]} | {"held": [null, null], "motion": [null, null], "static": [1.8084500807907176, 71.60812188062907]} |
| path_wrist_experiment_015 | 12.9146 | parcel_orange | 125 | 0.0000 | [1.3781271187369049] | {"motion": 0.8374384236453202, "static": 0.1625615763546798} | 30.1092 | 2.0563 | 0 | 1 | 5 | [0.10728657324380464, 0.4724181482105684, 0.5513085968805349] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.244684423840007, 2.244684423840007]} | {"held": [null, null], "motion": [null, null], "static": [6.431204882395082, 6.431204882395082]} | {"held": [null, null], "motion": [null, null], "static": [0.4129720968491975, 0.4129720968491975]} |
| path_wrist_experiment_016 | 9.1938 | box | 18 | 0.0000 | [1.2506033499898797] | {"static": 1.0} | 6.4030 | — | 0 | 1 | 0 | [0.2360645338341214, 1.3465160873323778, 0.653745300820527] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_016 | 9.1938 | parcel_orange | 102 | 0.0000 | [] | {"motion": 0.9896193771626297, "static": 0.010380622837370242} | 39.2796 | 2.2004 | 0 | 1 | 1 | [0.2360645338341214, 1.3465160873323778, 0.653745300820527] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_017 | 12.3349 | box | 69 | 0.0000 | [2.389875845159171, 1.031037579891548] | {"motion": 0.1556122448979592, "static": 0.8443877551020408} | 12.7844 | 0.8822 | 0 | 1 | 1 | [0.1512458377802659, 1.019235127800059, 0.49933567170762583] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.4178759241620162, 1.9246032607880903]} | {"held": [null, null], "motion": [null, null], "static": [4.337515476285423, 6.6464762351329085]} | {"held": [null, null], "motion": [null, null], "static": [1.8992935040609575, 2.685300504072357]} |
| path_wrist_experiment_017 | 12.3349 | parcel_orange | 49 | 0.0000 | [1.24995623123935] | {"motion": 0.11734693877551021, "static": 0.8826530612244898} | 12.6516 | 0.2729 | 0 | 1 | 1 | [0.1512458377802659, 1.019235127800059, 0.49933567170762583] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_018 | 10.1730 | box | 50 | 0.2000 | [2.119147048344399] | {"motion": 0.012618296529968454, "static": 0.9873817034700315} | 8.5453 | 0.0149 | 0 | 1 | 1 | [0.11467079837418237, 0.9635281548022754, 0.4263806845922744] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_018 | 10.1730 | parcel_orange | 103 | 0.0100 | [1.9166749373371303] | {"motion": 0.444794952681388, "static": 0.555205047318612} | 20.8383 | 0.8956 | 0 | 1 | 4 | [0.11467079837418237, 0.9635281548022754, 0.4263806845922744] | 2 | {"held": [null, null], "motion": [null, null], "static": [4.48305264188529, 7.155962433086819]} | {"held": [null, null], "motion": [null, null], "static": [7.236254815077194, 9.538218186971589]} | {"held": [null, null], "motion": [null, null], "static": [2.0261352665211545, 2.084734870933803]} |
| path_wrist_experiment_019 | 10.5748 | box | 70 | 0.0143 | [1.097725763584195] | {"motion": 0.6149068322981367, "static": 0.38509316770186336} | 25.5963 | 2.5244 | 0 | 1 | 4 | [0.1806198705286457, 1.0927089190512271, 0.6301474465144019] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_019 | 10.5748 | parcel_orange | 152 | 0.0067 | [1.5469900740652742] | {"motion": 0.937888198757764, "static": 0.062111801242236024} | 19.7932 | 1.1122 | 0 | 1 | 4 | [0.1806198705286457, 1.0927089190512271, 0.6301474465144019] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_020 | 10.5552 | box | 227 | 0.1410 | [2.211206651006242] | {"motion": 0.4088235294117647, "static": 0.5911764705882353} | 11.2523 | 0.0281 | 0 | 1 | 7 | [0.5741880963845016, 0.8265425939963876, 1.2167293663557768] | 1 | {"held": [null, null], "motion": [null, null], "static": [3.6992097861926654, 4.410556555111088]} | {"held": [null, null], "motion": [null, null], "static": [7.22654065074231, 14.47112534502919]} | {"held": [null, null], "motion": [null, null], "static": [1.4362072314098233, 3.341212718568973]} |
| path_wrist_experiment_020 | 10.5552 | parcel_orange | 133 | 0.0451 | [2.306204826041372] | {"motion": 0.85, "static": 0.15} | 36.5781 | 1.6270 | 0 | 1 | 4 | [0.5741880963845016, 0.8265425939963876, 1.2167293663557768] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_021 | 9.0547 | box | 188 | 0.0266 | [1.574171216792626] | {"motion": 0.16546762589928057, "static": 0.8345323741007195} | 8.1796 | 0.0164 | 0 | 1 | 5 | [0.164936593361807, 0.7147093772211778, 0.8493312022390427] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.2559876529776905, 2.1313686592915726]} | {"held": [null, null], "motion": [null, null], "static": [3.986655105255697, 10.084933324451764]} | {"held": [null, null], "motion": [null, null], "static": [2.4734766676162527, 3.7757431434022157]} |
| path_wrist_experiment_021 | 9.0547 | parcel_orange | 149 | 0.0274 | [1.55533043895878] | {"motion": 0.6690647482014388, "static": 0.33093525179856115} | 16.3158 | 1.5829 | 0 | 1 | 2 | [0.164936593361807, 0.7147093772211778, 0.8493312022390427] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_022 | 18.1751 | box | 459 | 0.0479 | [1.5011763116215129] | {"motion": 0.25, "static": 0.75} | 10.3938 | 0.0595 | 0 | 3 | 15 | [0.15772189144299165, 0.7192884645058157, 0.8314809897410333] | 3 | {"held": [null, null], "motion": [null, null], "static": [1.3131932428247055, 3.067509764431517]} | {"held": [null, null], "motion": [null, null], "static": [2.8538405301103213, 23.10162854842311]} | {"held": [null, null], "motion": [null, null], "static": [1.9714520982051673, 3.586764839838827]} |
| path_wrist_experiment_022 | 18.1751 | parcel_orange | 357 | 0.0141 | [1.8329850169893156] | {"motion": 0.8209219858156028, "static": 0.17907801418439717} | 18.5800 | 1.8470 | 0 | 3 | 4 | [0.15772189144299165, 0.7192884645058157, 0.8314809897410333] | 2 | {"held": [null, null], "motion": [null, null], "static": [4.016436437161741, 4.842744244429807]} | {"held": [null, null], "motion": [null, null], "static": [8.15265985271741, 10.797660532002244]} | {"held": [null, null], "motion": [null, null], "static": [1.0561619577827124, 1.396058792146724]} |
| path_wrist_experiment_023 | 16.3734 | box | 33 | 0.1515 | [1.6749318529234702] | {"motion": 0.022944550669216062, "static": 0.9770554493307839} | 10.3272 | 0.0141 | 0 | 2 | 1 | [0.18949206213138403, 1.0630369087067413, 0.84812328813307] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_023 | 16.3734 | parcel_orange | 119 | 0.0336 | [2.205550586180762] | {"motion": 0.4569789674952199, "static": 0.5430210325047801} | 37.6767 | 1.4112 | 0 | 2 | 3 | [0.18949206213138403, 1.0630369087067413, 0.84812328813307] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_024 | 9.3949 | box | 184 | 0.0435 | [2.5813523533149874, 0.49004185620381807] | {"motion": 0.23129251700680273, "static": 0.7687074829931972} | 15.5483 | 0.0140 | 0 | 1 | 11 | [0.16356298634567468, 0.49084072743109464, 0.85991886020127] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.6749641616422393, 2.9270094516561875]} | {"held": [null, null], "motion": [null, null], "static": [4.853043697814291, 9.061352347161996]} | {"held": [null, null], "motion": [null, null], "static": [1.6200888621770875, 3.1231389719911262]} |
| path_wrist_experiment_024 | 9.3949 | parcel_orange | 139 | 0.0147 | [1.9515949217280746] | {"motion": 0.8537414965986394, "static": 0.14625850340136054} | 29.1077 | 2.0435 | 0 | 1 | 5 | [0.16356298634567468, 0.49084072743109464, 0.85991886020127] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_025 | 8.8727 | box | 182 | 0.0440 | [2.5614905909795374] | {"motion": 0.4767025089605735, "static": 0.5232974910394266} | 12.3201 | 0.2207 | 0 | 1 | 10 | [0.22147261113753358, 0.916065255884142, 0.8883633402787108] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.385061895456629, 4.336785632091582]} | {"held": [null, null], "motion": [null, null], "static": [10.123383616584055, 28.12592777686309]} | {"held": [null, null], "motion": [null, null], "static": [2.2349569176089767, 59.794923423951126]} |
| path_wrist_experiment_025 | 8.8727 | parcel_orange | 112 | 0.0000 | [] | {"motion": 0.989247311827957, "static": 0.010752688172043012} | 32.2204 | 1.6959 | 0 | 1 | 1 | [0.22147261113753358, 0.916065255884142, 0.8883633402787108] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_026 | 8.9343 | box | 209 | 0.0813 | [1.64992382587304] | {"motion": 0.23465703971119134, "static": 0.7653429602888087} | 9.9915 | 0.0454 | 0 | 1 | 5 | [0.17766900620395876, 0.7293160898266101, 0.7985634790358948] | 1 | {"held": [null, null], "motion": [null, null], "static": [0.5813539092919258, 1.9913219457669704]} | {"held": [null, null], "motion": [null, null], "static": [4.383956974532048, 20.96343639518675]} | {"held": [null, null], "motion": [null, null], "static": [0.8687218635835852, 17.364180695754996]} |
| path_wrist_experiment_026 | 8.9343 | parcel_orange | 121 | 0.0000 | [1.7506511325544485] | {"motion": 0.927797833935018, "static": 0.07220216606498195} | 46.2341 | 1.7069 | 0 | 1 | 5 | [0.17766900620395876, 0.7293160898266101, 0.7985634790358948] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_027 | 8.7951 | box | 187 | 0.1230 | [2.2318862709221783] | {"motion": 0.23722627737226276, "static": 0.7627737226277372} | 8.9699 | 0.0164 | 0 | 1 | 2 | [0.13404448694847604, 0.5858687238386991, 0.457471705661861] | 1 | {"held": [null, null], "motion": [null, null], "static": [4.299325292813714, 6.197959004375882]} | {"held": [null, null], "motion": [null, null], "static": [7.3298026029435706, 18.136686762010402]} | {"held": [null, null], "motion": [null, null], "static": [1.5242197145746688, 3.4158185927528146]} |
| path_wrist_experiment_027 | 8.7951 | parcel_orange | 82 | 0.1139 | [1.7508112321050524] | {"motion": 0.6313868613138686, "static": 0.3686131386861314} | 9.3504 | 1.8208 | 0 | 1 | 2 | [0.13404448694847604, 0.5858687238386991, 0.457471705661861] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_028 | 8.4338 | box | 191 | 0.0419 | [1.3008799297992057] | {"motion": 0.36496350364963503, "static": 0.635036496350365} | 10.1469 | 0.0160 | 0 | 1 | 7 | [0.18274725756763122, 0.47770539692216074, 0.507537513436318] | 1 | {"held": [null, null], "motion": [null, null], "static": [0.8912510587433029, 2.0924861752098702]} | {"held": [null, null], "motion": [null, null], "static": [6.171166392832994, 12.805334002651469]} | {"held": [null, null], "motion": [null, null], "static": [2.2434530388883784, 3.4698515362516296]} |
| path_wrist_experiment_028 | 8.4338 | parcel_orange | 149 | 0.0205 | [2.3456545127914605] | {"motion": 0.7262773722627737, "static": 0.2737226277372263} | 28.8083 | 1.0838 | 0 | 1 | 5 | [0.18274725756763122, 0.47770539692216074, 0.507537513436318] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_029 | 29.4546 | box | 97 | 0.0000 | [1.2802898981852988] | {"motion": 0.8369803063457331, "static": 0.16301969365426697} | 16.5694 | 11.2264 | 0 | 5 | 2 | [0.16522463532805554, 0.8688584756459581, 0.7667002939228913] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_029 | 29.4546 | parcel_orange | 140 | 0.0073 | [1.954830855977759] | {"motion": 0.8555798687089715, "static": 0.14442013129102846} | 121.8217 | 1.9992 | 0 | 5 | 3 | [0.16522463532805554, 0.8688584756459581, 0.7667002939228913] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_030 | 9.1144 | box | 40 | 0.0750 | [2.0599639272791634, 0.667049068217519] | {"motion": 0.01773049645390071, "static": 0.9822695035460993} | 24.2688 | 0.0067 | 0 | 1 | 1 | [0.2860044500236256, 0.885757838378565, 0.7596694424181285] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_030 | 9.1144 | parcel_orange | 109 | 0.0000 | [] | {"motion": 0.9858156028368794, "static": 0.014184397163120567} | 47.0444 | 1.4221 | 0 | 1 | 1 | [0.2860044500236256, 0.885757838378565, 0.7596694424181285] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_031 | 8.8340 | box | 200 | 0.0050 | [1.8704623191345766] | {"motion": 0.30434782608695654, "static": 0.6956521739130435} | 9.0441 | 0.0169 | 0 | 1 | 5 | [0.2466122607996144, 0.7047097741596059, 0.6424311222246938] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.6941970257088732, 2.270045446571907]} | {"held": [null, null], "motion": [null, null], "static": [6.539233827647754, 27.944921691258642]} | {"held": [null, null], "motion": [null, null], "static": [1.7492911972669298, 70.78681196851117]} |
| path_wrist_experiment_031 | 8.8340 | parcel_orange | 111 | 0.0374 | [1.642382012491496] | {"motion": 0.7246376811594203, "static": 0.2753623188405797} | 32.4306 | 1.3666 | 0 | 1 | 3 | [0.2466122607996144, 0.7047097741596059, 0.6424311222246938] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_032 | 9.0134 | box | 182 | 0.0385 | [2.116169365926696] | {"motion": 0.3020833333333333, "static": 0.6979166666666666} | 9.5488 | 0.0800 | 0 | 1 | 5 | [0.26164563862138346, 0.6496613765891811, 0.4911624529681283] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.575007714434614, 3.706458433497144]} | {"held": [null, null], "motion": [null, null], "static": [10.48980887336012, 31.689673909159684]} | {"held": [null, null], "motion": [null, null], "static": [1.7726556382408467, 72.49548619678392]} |
| path_wrist_experiment_032 | 9.0134 | parcel_orange | 117 | 0.0000 | [1.3591755545356818] | {"motion": 0.8993055555555556, "static": 0.10069444444444445} | 34.6017 | 1.2421 | 0 | 1 | 4 | [0.26164563862138346, 0.6496613765891811, 0.4911624529681283] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_033 | 7.8118 | box | 177 | 0.0169 | [2.0507692904156496] | {"motion": 0.5060728744939271, "static": 0.4939271255060729} | 11.0713 | 0.0163 | 0 | 1 | 6 | [0.2883823376645669, 0.5600079761950207, 0.4417759567040309] | 1 | {"held": [null, null], "motion": [null, null], "static": [3.140071822538758, 5.555103598933346]} | {"held": [null, null], "motion": [null, null], "static": [6.102745753118346, 15.137720983478694]} | {"held": [null, null], "motion": [null, null], "static": [2.889580415738171, 4.7536298282990215]} |
| path_wrist_experiment_033 | 7.8118 | parcel_orange | 85 | 0.0366 | [2.3653450204264597] | {"motion": 0.8178137651821862, "static": 0.18218623481781376} | 30.5114 | 1.1596 | 0 | 1 | 1 | [0.2883823376645669, 0.5600079761950207, 0.4417759567040309] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_034 | 9.0137 | box | 199 | 0.1859 | [2.194017921715933] | {"motion": 0.3041958041958042, "static": 0.6958041958041958} | 10.5416 | 0.0155 | 0 | 1 | 7 | [0.29418807873418484, 0.8333679620092883, 0.576685945005543] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.5044849085450975, 5.45531427831409]} | {"held": [null, null], "motion": [null, null], "static": [12.314395996129463, 24.096503987574533]} | {"held": [null, null], "motion": [null, null], "static": [3.4072789231503133, 11.655040603222545]} |
| path_wrist_experiment_034 | 9.0137 | parcel_orange | 107 | 0.0000 | [] | {"motion": 0.9895104895104895, "static": 0.01048951048951049} | 36.6033 | 1.3461 | 0 | 1 | 1 | [0.29418807873418484, 0.8333679620092883, 0.576685945005543] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_035 | 8.4551 | box | 192 | 0.0521 | [1.6985386516920191] | {"motion": 0.2413793103448276, "static": 0.7586206896551724} | 8.8837 | 0.0162 | 0 | 1 | 3 | [0.15496739994543218, 0.5985780392910982, 0.42653749466798463] | 1 | {"held": [null, null], "motion": [null, null], "static": [3.0905121918507588, 4.8433642522968885]} | {"held": [null, null], "motion": [null, null], "static": [5.9623701122681645, 19.27561877664146]} | {"held": [null, null], "motion": [null, null], "static": [2.402507467365091, 3.9090383834825464]} |
| path_wrist_experiment_035 | 8.4551 | parcel_orange | 77 | 0.0405 | [1.6343262990298577] | {"motion": 0.7203065134099617, "static": 0.2796934865900383} | 36.8543 | 1.2560 | 0 | 1 | 1 | [0.15496739994543218, 0.5985780392910982, 0.42653749466798463] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_036 | 8.3553 | box | 177 | 0.0282 | [1.949045145872263] | {"motion": 0.352059925093633, "static": 0.6479400749063671} | 10.2285 | 0.0168 | 0 | 1 | 6 | [0.31415761201183634, 0.6997660307226424, 0.7691010541032006] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.8113549553661517, 4.3376403696907895]} | {"held": [null, null], "motion": [null, null], "static": [5.773598915508989, 6.978957643801628]} | {"held": [null, null], "motion": [null, null], "static": [2.1978335386929775, 3.4648532306125075]} |
| path_wrist_experiment_036 | 8.3553 | parcel_orange | 175 | 0.0058 | [1.3737079405213921] | {"motion": 0.898876404494382, "static": 0.10112359550561797} | 34.1972 | 0.7134 | 0 | 1 | 6 | [0.31415761201183634, 0.6997660307226424, 0.7691010541032006] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_037 | 8.3743 | box | 169 | 0.0237 | [1.844835558275811] | {"motion": 0.33840304182509506, "static": 0.6615969581749049} | 10.8943 | 0.0166 | 0 | 1 | 6 | [0.2311692184216425, 1.2026045219080244, 0.8510643857140056] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.581090452115836, 2.8315947797023857]} | {"held": [null, null], "motion": [null, null], "static": [4.99706490673949, 27.48760710204093]} | {"held": [null, null], "motion": [null, null], "static": [1.3443028757188997, 71.81017525402]} |
| path_wrist_experiment_037 | 8.3743 | parcel_orange | 161 | 0.0000 | [1.95841377868182] | {"motion": 0.8669201520912547, "static": 0.13307984790874525} | 148.5463 | 1.0008 | 0 | 1 | 5 | [0.2311692184216425, 1.2026045219080244, 0.8510643857140056] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_038 | 8.1529 | box | 74 | 0.0135 | [1.1562674237896542, 0.5968514057792861] | {"motion": 0.5378486055776892, "static": 0.46215139442231074} | 17.9891 | 1.3414 | 0 | 1 | 4 | [0.33295727366046024, 0.9826131702450964, 0.9324805086792565] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.8259774591743105, 2.8259774591743105]} | {"held": [null, null], "motion": [null, null], "static": [5.710711356285176, 5.710711356285176]} | {"held": [null, null], "motion": [null, null], "static": [1.8596377187911353, 1.8596377187911353]} |
| path_wrist_experiment_038 | 8.1529 | parcel_orange | 129 | 0.0000 | [2.0272894659097345] | {"motion": 0.900398406374502, "static": 0.099601593625498} | 28.8805 | 0.9263 | 0 | 1 | 4 | [0.33295727366046024, 0.9826131702450964, 0.9324805086792565] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_039 | 7.1147 | box | 147 | 0.1156 | [2.0193383782750445, 0.699648036758165] | {"motion": 0.38425925925925924, "static": 0.6157407407407407} | 10.3333 | 0.1806 | 0 | 1 | 7 | [0.318946419581257, 0.8920226879747031, 0.9652226851043922] | 1 | {"held": [null, null], "motion": [null, null], "static": [3.0537459609849362, 5.012970681513767]} | {"held": [null, null], "motion": [null, null], "static": [6.447705182168874, 12.5783763976291]} | {"held": [null, null], "motion": [null, null], "static": [1.9594094883075146, 3.610723676607187]} |
| path_wrist_experiment_039 | 7.1147 | parcel_orange | 97 | 0.0538 | [2.2976351748827555] | {"motion": 0.7361111111111112, "static": 0.2638888888888889} | 26.2455 | 0.7612 | 0 | 1 | 3 | [0.318946419581257, 0.8920226879747031, 0.9652226851043922] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_040 | 9.7342 | box | 230 | 0.0304 | [1.6319961847133382] | {"motion": 0.7242524916943521, "static": 0.2757475083056478} | 13.0511 | 0.0167 | 0 | 1 | 5 | [0.4533751584639456, 0.9086756838881822, 0.5780510471188014] | 1 | {"held": [null, null], "motion": [null, null], "static": [9.759701266627866, 9.759701266627866]} | {"held": [null, null], "motion": [null, null], "static": [12.840015804273584, 12.840015804273584]} | {"held": [null, null], "motion": [null, null], "static": [4.7025825820523055, 4.7025825820523055]} |
| path_wrist_experiment_040 | 9.7342 | parcel_orange | 161 | 0.0000 | [0.9238523242834392] | {"motion": 0.9534883720930233, "static": 0.046511627906976744} | 43.7898 | 0.9875 | 0 | 1 | 2 | [0.4533751584639456, 0.9086756838881822, 0.5780510471188014] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_041 | 8.1939 | box | 191 | 0.0995 | [1.8608600123479306] | {"motion": 0.17578125, "static": 0.82421875} | 8.2244 | 0.0139 | 0 | 1 | 2 | [0.14550031863647517, 0.8491403925118024, 0.4692405364894723] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.4814928432448795, 2.168739571100944]} | {"held": [null, null], "motion": [null, null], "static": [3.1832089324918877, 21.090253744813662]} | {"held": [null, null], "motion": [null, null], "static": [1.0370250842227657, 10.08740276931836]} |
| path_wrist_experiment_041 | 8.1939 | parcel_orange | 62 | 0.0000 | [] | {"motion": 0.984375, "static": 0.015625} | 39.6490 | 1.6793 | 0 | 1 | 1 | [0.14550031863647517, 0.8491403925118024, 0.4692405364894723] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_042 | 8.1948 | box | 162 | 0.0309 | [1.9018838667588713] | {"motion": 0.33858267716535434, "static": 0.6614173228346457} | 10.2435 | 0.1321 | 0 | 1 | 4 | [0.14157580675850379, 0.7816245837316016, 0.5280787462244012] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.9711995304365504, 3.8123606683443616]} | {"held": [null, null], "motion": [null, null], "static": [9.087381572553115, 21.316558149391188]} | {"held": [null, null], "motion": [null, null], "static": [2.41431163987036, 3.8483696826360227]} |
| path_wrist_experiment_042 | 8.1948 | parcel_orange | 46 | 0.0000 | [1.0886190031886065] | {"motion": 0.7440944881889764, "static": 0.2559055118110236} | 62.1791 | 1.2279 | 0 | 1 | 1 | [0.14157580675850379, 0.7816245837316016, 0.5280787462244012] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_043 | 8.3945 | box | 13 | 0.0000 | [1.1159010211521803] | {"static": 1.0} | 7.1520 | — | 0 | 1 | 0 | [0.4147328415125142, 0.9063695768360082, 0.8723763985529456] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_043 | 8.3945 | parcel_orange | 37 | 0.0000 | [] | {"motion": 0.16981132075471697, "static": 0.8301886792452831} | 11.5734 | 0.1801 | 0 | 1 | 1 | [0.4147328415125142, 0.9063695768360082, 0.8723763985529456] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_044 | 9.0132 | box | 37 | 0.0541 | [0.24849617587395983, 1.5354202538167643] | {"motion": 0.04895104895104895, "static": 0.951048951048951} | 7.7655 | 0.0141 | 0 | 1 | 2 | [0.48411346902298624, 1.5832224141887465, 2.373260045202406] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_044 | 9.0132 | parcel_orange | 32 | 0.0000 | [0.6375566694988699] | {"motion": 0.11188811188811189, "static": 0.8881118881118881} | 6.4145 | 0.1205 | 0 | 1 | 2 | [0.48411346902298624, 1.5832224141887465, 2.373260045202406] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_045 | 7.9142 | box | 99 | 0.0404 | [2.1952609501564293] | {"motion": 0.4094488188976378, "static": 0.5905511811023622} | 11.8553 | 0.5003 | 0 | 1 | 5 | [0.11711614159432182, 0.972771232951375, 0.6128397927385865] | 1 | {"held": [null, null], "motion": [null, null], "static": [3.007521405211188, 3.468315597505692]} | {"held": [null, null], "motion": [null, null], "static": [11.46656349411111, 25.459936233477336]} | {"held": [null, null], "motion": [null, null], "static": [1.5526768079188327, 3.044188875847069]} |
| path_wrist_experiment_045 | 7.9142 | parcel_orange | 129 | 0.0155 | [1.9570764814761086] | {"motion": 0.7322834645669292, "static": 0.2677165354330709} | 19.5426 | 1.1733 | 0 | 1 | 4 | [0.11711614159432182, 0.972771232951375, 0.6128397927385865] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_046 | 15.8146 | box | 107 | 0.0280 | [1.6021515108704851, 0.5625719477324694] | {"motion": 0.6032388663967612, "static": 0.3967611336032389} | 27.2549 | 2.4482 | 0 | 3 | 2 | [0.5135410008440437, 0.7116776388262996, 1.1136105327948358] | 2 | {"held": [null, null], "motion": [null, null], "static": [0.9232068534876305, 1.1683303848346367]} | {"held": [null, null], "motion": [null, null], "static": [3.5015911528535133, 29.71758144267091]} | {"held": [null, null], "motion": [null, null], "static": [1.8382214955033875, 72.63756723531493]} |
| path_wrist_experiment_046 | 15.8146 | parcel_orange | 102 | 0.0101 | [0.4597299855147885] | {"motion": 0.9473684210526315, "static": 0.05263157894736842} | 30.9163 | 3.5870 | 0 | 3 | 3 | [0.5135410008440437, 0.7116776388262996, 1.1136105327948358] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_047 | 10.2545 | box | 31 | 0.0000 | [0.5556002806063004] | {"motion": 0.5625, "static": 0.4375} | 14.6629 | 2.7997 | 0 | 1 | 1 | [0.08954678147465067, 0.5344448869835553, 0.4351051974051092] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_047 | 10.2545 | parcel_orange | 130 | 0.0000 | [1.9104614136332474] | {"motion": 0.7375, "static": 0.2625} | 26.6739 | 1.3937 | 0 | 1 | 4 | [0.08954678147465067, 0.5344448869835553, 0.4351051974051092] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_048 | 9.4142 | box | 18 | 0.0000 | [1.4293969482914497] | {"static": 1.0} | 7.6889 | — | 0 | 1 | 0 | [0.5349761468862284, 0.9038289488092348, 0.6677664885581742] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_048 | 9.4142 | parcel_orange | 60 | 0.0000 | [1.8183767000122617, 0.6655251317779657] | {"motion": 0.14429530201342283, "static": 0.8557046979865772} | 22.3086 | 0.0272 | 0 | 1 | 3 | [0.5349761468862284, 0.9038289488092348, 0.6677664885581742] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_049 | 13.9354 | box | 36 | 0.3333 | [1.3139716982306844] | {"static": 1.0} | 6.3221 | — | 0 | 2 | 0 | [0.36562693380109534, 0.9934469209755883, 0.557503272924718] | 1 | {"held": [null, null], "motion": [null, null], "static": [4.493942373133532, 4.896222411882059]} | {"held": [null, null], "motion": [null, null], "static": [6.389609944056106, 9.313506797366493]} | {"held": [null, null], "motion": [null, null], "static": [1.4844153738411197, 3.3461079782217684]} |
| path_wrist_experiment_049 | 13.9354 | parcel_orange | 42 | 0.0000 | [0.518852656008011, 1.6078978407481883] | {"motion": 0.9053117782909931, "static": 0.09468822170900693} | 31.8639 | 2.5659 | 0 | 2 | 2 | [0.36562693380109534, 0.9934469209755883, 0.557503272924718] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_050 | 9.8745 | box | 48 | 0.1458 | [2.1898636294859526] | {"static": 1.0} | 7.8114 | — | 0 | 1 | 0 | [0.3745955455220762, 0.6398884110224716, 0.6673521773902436] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_050 | 9.8745 | parcel_orange | 102 | 0.0000 | [] | {"motion": 0.9743589743589743, "static": 0.02564102564102564} | 27.6274 | 0.9151 | 0 | 1 | 1 | [0.3745955455220762, 0.6398884110224716, 0.6673521773902436] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_051 | 7.9133 | box | 76 | 0.0921 | [2.530459474669162, 1.2154567106221077] | {"motion": 0.044715447154471545, "static": 0.9552845528455285} | 29.6862 | 0.0141 | 0 | 1 | 2 | [0.5177034273511154, 0.889453378438116, 0.8068516733111775] | 1 | {"held": [null, null], "motion": [null, null], "static": [3.3385746669870455, 4.261208969341533]} | {"held": [null, null], "motion": [null, null], "static": [8.524234489717136, 31.722213770846388]} | {"held": [null, null], "motion": [null, null], "static": [2.1339332800381707, 73.24854151240082]} |
| path_wrist_experiment_051 | 7.9133 | parcel_orange | 135 | 0.0000 | [] | {"motion": 0.983739837398374, "static": 0.016260162601626018} | 23.9606 | 1.2331 | 0 | 1 | 1 | [0.5177034273511154, 0.889453378438116, 0.8068516733111775] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_052 | 8.8732 | box | 64 | 0.0938 | [1.9164959803097918] | {"motion": 0.12681159420289856, "static": 0.8731884057971014} | 11.0340 | 0.0163 | 0 | 1 | 3 | [0.34320675711768156, 0.8323083130563392, 0.9063435806000406] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.290549126216176, 2.396178263604635]} | {"held": [null, null], "motion": [null, null], "static": [4.400123551094486, 4.402830037914445]} | {"held": [null, null], "motion": [null, null], "static": [3.0606888389967555, 3.0789999112962083]} |
| path_wrist_experiment_052 | 8.8732 | parcel_orange | 97 | 0.0103 | [1.8232283716937214] | {"motion": 0.9239130434782609, "static": 0.07608695652173914} | 22.9277 | 2.2674 | 0 | 1 | 4 | [0.34320675711768156, 0.8323083130563392, 0.9063435806000406] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_053 | 8.1745 | box | 157 | 0.0127 | [1.7933728617677502] | {"motion": 0.33064516129032256, "static": 0.6693548387096774} | 10.4481 | 0.0169 | 0 | 1 | 8 | [0.11162341824609778, 0.7945873185883988, 0.6814051011651476] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.426436482580441, 4.1264879140544295]} | {"held": [null, null], "motion": [null, null], "static": [5.2972906436616665, 8.468037449255831]} | {"held": [null, null], "motion": [null, null], "static": [1.7278979368078056, 2.1961616080871065]} |
| path_wrist_experiment_053 | 8.1745 | parcel_orange | 123 | 0.0579 | [2.3327941613825955] | {"motion": 0.7580645161290323, "static": 0.24193548387096775} | 21.2439 | 1.0282 | 0 | 1 | 4 | [0.11162341824609778, 0.7945873185883988, 0.6814051011651476] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_054 | 8.1749 | box | 48 | 0.1042 | [1.3970737754084903, 0.33547657079387094] | {"motion": 0.058365758754863814, "static": 0.9416342412451362} | 11.5701 | 0.0159 | 0 | 1 | 1 | [0.10192505032264476, 0.6288535538315954, 0.7535416002894029] | 1 | {"held": [null, null], "motion": [null, null], "static": [6.177391989977225, 6.570535189020996]} | {"held": [null, null], "motion": [null, null], "static": [10.341880722989261, 14.44202302594532]} | {"held": [null, null], "motion": [null, null], "static": [1.849226610312064, 3.245349028526268]} |
| path_wrist_experiment_054 | 8.1749 | parcel_orange | 111 | 0.0278 | [2.09448970277622] | {"motion": 0.8054474708171206, "static": 0.19455252918287938} | 25.0894 | 1.4334 | 0 | 1 | 3 | [0.10192505032264476, 0.6288535538315954, 0.7535416002894029] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_055 | 13.0150 | box | 100 | 0.0000 | [1.117314626769502, 1.4966577375479804] | {"motion": 0.6115288220551378, "static": 0.38847117794486213} | 15.8837 | 1.6765 | 0 | 1 | 3 | [0.13051961972260884, 0.9645689175511849, 1.0278485364677878] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.3000249717241998, 1.980339997536304]} | {"held": [null, null], "motion": [null, null], "static": [3.9800139623134227, 30.294192072510466]} | {"held": [null, null], "motion": [null, null], "static": [3.5672655602863603, 70.89527185103891]} |
| path_wrist_experiment_055 | 13.0150 | parcel_orange | 201 | 0.0000 | [] | {"motion": 0.9573934837092731, "static": 0.042606516290726815} | 24.3149 | 2.3739 | 0 | 1 | 1 | [0.13051961972260884, 0.9645689175511849, 1.0278485364677878] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_056 | 8.3937 | box | 35 | 0.0000 | [1.7230998973446061] | {"motion": 0.5773584905660377, "static": 0.4226415094339623} | 30.0443 | 2.4000 | 0 | 1 | 1 | [0.24314965272502298, 1.3050163424312466, 0.6126703088181324] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.679313374888996, 2.747248249311592]} | {"held": [null, null], "motion": [null, null], "static": [5.432398302647855, 6.356007531724746]} | {"held": [null, null], "motion": [null, null], "static": [1.5965525693574114, 2.05970172025537]} |
| path_wrist_experiment_056 | 8.3937 | parcel_orange | 101 | 0.0000 | [0.6055103785785957] | {"motion": 0.9547169811320755, "static": 0.045283018867924525} | 34.3638 | 1.3275 | 0 | 1 | 2 | [0.24314965272502298, 1.3050163424312466, 0.6126703088181324] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_057 | 12.9545 | box | 68 | 0.0000 | [1.4288997590657366] | {"motion": 0.4626865671641791, "static": 0.5373134328358209} | 14.2620 | 2.7995 | 0 | 1 | 2 | [0.11852384520209491, 0.6624083868443289, 0.4311488940497461] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.8699542226656525, 2.4572357640170615]} | {"held": [null, null], "motion": [null, null], "static": [10.025971092851215, 22.578491721606156]} | {"held": [null, null], "motion": [null, null], "static": [1.3671845285979378, 35.533546210439496]} |
| path_wrist_experiment_057 | 12.9545 | parcel_orange | 110 | 0.0000 | [1.8261314404513163] | {"motion": 0.654228855721393, "static": 0.34577114427860695} | 15.8932 | 2.9262 | 0 | 1 | 3 | [0.11852384520209491, 0.6624083868443289, 0.4311488940497461] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.5917905784669073, 2.6202378313058747]} | {"held": [null, null], "motion": [null, null], "static": [5.965972645559566, 17.38771631674151]} | {"held": [null, null], "motion": [null, null], "static": [1.2592218760347096, 1.8931380724508395]} |
| path_wrist_experiment_058 | 20.2544 | box | 53 | 0.0189 | [1.4355709480125858, 1.145072990057715] | {"motion": 0.004709576138147566, "static": 0.9952904238618524} | 9.7692 | 0.0083 | 0 | 3 | 1 | [0.3054018105349239, 1.7408292068405564, 0.5774713594786742] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.126680232303231, 2.699611367458331]} | {"held": [null, null], "motion": [null, null], "static": [6.428047392449573, 9.997781550864786]} | {"held": [null, null], "motion": [null, null], "static": [2.049440250786555, 2.7154085494040006]} |
| path_wrist_experiment_058 | 20.2544 | parcel_orange | 70 | 0.0152 | [2.242465530872908] | {"motion": 0.6514913657770801, "static": 0.34850863422291994} | 23.7026 | 2.5798 | 0 | 3 | 1 | [0.3054018105349239, 1.7408292068405564, 0.5774713594786742] | 1 | {"held": [null, null], "motion": [null, null], "static": [3.8300474582251285, 4.271433865895269]} | {"held": [null, null], "motion": [null, null], "static": [5.848457537659435, 8.008975008113909]} | {"held": [null, null], "motion": [null, null], "static": [1.5431975039555286, 2.2679661447898676]} |
| path_wrist_experiment_059 | 8.8940 | box | 143 | 0.0070 | [1.737196476809519] | {"motion": 0.2246376811594203, "static": 0.7753623188405797} | 8.0284 | 0.1337 | 0 | 1 | 4 | [0.16171029400919967, 1.0531587848665518, 0.49320098753046415] | 1 | {"held": [null, null], "motion": [null, null], "static": [4.64072837415995, 4.64072837415995]} | {"held": [null, null], "motion": [null, null], "static": [5.632591547151448, 5.632591547151448]} | {"held": [null, null], "motion": [null, null], "static": [2.319922394218307, 2.319922394218307]} |
| path_wrist_experiment_059 | 8.8940 | parcel_orange | 48 | 0.0222 | [1.6686614707193403] | {"motion": 0.8514492753623188, "static": 0.14855072463768115} | 31.8403 | 1.9997 | 0 | 1 | 1 | [0.16171029400919967, 1.0531587848665518, 0.49320098753046415] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_060 | 9.1745 | box | 30 | 0.0000 | [1.5015582844887254, 0.9877476277727661] | {"motion": 0.47840531561461797, "static": 0.521594684385382} | 16.2451 | 2.0947 | 0 | 1 | 1 | [0.14015221943073564, 0.903696116356742, 0.6639156995099627] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_060 | 9.1745 | parcel_orange | 132 | 0.0000 | [0.5929187020304566] | {"motion": 0.9534883720930233, "static": 0.046511627906976744} | 42.5214 | 1.3311 | 0 | 1 | 2 | [0.14015221943073564, 0.903696116356742, 0.6639156995099627] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_061 | 11.0744 | box | 63 | 0.2222 | [2.220192106339082, 1.2467811191996638] | {"motion": 0.017543859649122806, "static": 0.9824561403508771} | 19.9858 | 0.0291 | 0 | 1 | 1 | [0.1215254141467983, 0.711517248743014, 0.47484016134736695] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_061 | 11.0744 | parcel_orange | 51 | 0.0417 | [1.5983139949079244, 1.603913962223453] | {"motion": 0.02046783625730994, "static": 0.97953216374269} | 9.7924 | 0.0148 | 0 | 1 | 1 | [0.1215254141467983, 0.711517248743014, 0.47484016134736695] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_062 | 12.2152 | box | 128 | 0.0078 | [1.477137221696199, 1.288550964390179] | {"motion": 0.16710875331564987, "static": 0.8328912466843501} | 9.0827 | 0.0155 | 0 | 1 | 3 | [0.36830992423458575, 2.4590721980736046, 0.9079444242191386] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.6619570214862804, 2.216372345445606]} | {"held": [null, null], "motion": [null, null], "static": [9.220944786211184, 27.92098244317954]} | {"held": [null, null], "motion": [null, null], "static": [2.1541090884431133, 44.652066020493564]} |
| path_wrist_experiment_062 | 12.2152 | parcel_orange | 129 | 0.0000 | [1.3690690061281878] | {"motion": 0.8488063660477454, "static": 0.15119363395225463} | 29.0471 | 2.2054 | 0 | 1 | 3 | [0.36830992423458575, 2.4590721980736046, 0.9079444242191386] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.812113265800411, 2.310807419175056]} | {"held": [null, null], "motion": [null, null], "static": [3.6603374906539923, 22.746849610729548]} | {"held": [null, null], "motion": [null, null], "static": [1.4397248166592567, 3.7173838685061007]} |
| path_wrist_experiment_063 | 11.6547 | box | 57 | 0.0000 | [1.569350471465187, 1.9789457397702008] | {"motion": 0.061452513966480445, "static": 0.9385474860335196} | 16.2414 | 0.0167 | 0 | 1 | 3 | [0.1356607411703601, 1.178518783025409, 0.8142130950708584] | 1 | {"held": [null, null], "motion": [null, null], "static": [3.4629405175836956, 4.140669626541244]} | {"held": [null, null], "motion": [null, null], "static": [9.214222872995732, 24.998459027697685]} | {"held": [null, null], "motion": [null, null], "static": [2.8307039274518075, 6.600642203236145]} |
| path_wrist_experiment_063 | 11.6547 | parcel_orange | 130 | 0.0000 | [1.5548145915509386] | {"motion": 0.9050279329608939, "static": 0.09497206703910614} | 26.2831 | 1.7125 | 0 | 1 | 3 | [0.1356607411703601, 1.178518783025409, 0.8142130950708584] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_064 | 12.1134 | box | 47 | 0.0213 | [2.027525616704594] | {"static": 1.0} | 8.4928 | — | 0 | 1 | 0 | [1.0011444398095508, 1.8667911046884347, 1.999703192227102] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.708674995350994, 3.377124498653134]} | {"held": [null, null], "motion": [null, null], "static": [9.009560363264004, 23.024766193809963]} | {"held": [null, null], "motion": [null, null], "static": [2.8099723212825127, 3.526980908695511]} |
| path_wrist_experiment_064 | 12.1134 | parcel_orange | 205 | 0.0050 | [1.4081460335685503] | {"motion": 0.9625668449197861, "static": 0.0374331550802139} | 28.1679 | 1.2680 | 0 | 1 | 2 | [1.0011444398095508, 1.8667911046884347, 1.999703192227102] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_065 | 13.8871 | box | 14 | 0.0000 | [1.2974292157499874] | {"static": 1.0} | 6.6229 | — | 0 | 1 | 0 | [0.22493769361415317, 1.0596826487342905, 0.6338446734316916] | 1 | {"held": [null, null], "motion": [null, null], "static": [3.1761081840174707, 3.1946920091042417]} | {"held": [null, null], "motion": [null, null], "static": [20.967046802721974, 27.723467844642816]} | {"held": [null, null], "motion": [null, null], "static": [3.5390489331153057, 4.369567399553541]} |
| path_wrist_experiment_065 | 13.8871 | parcel_orange | 200 | 0.0000 | [2.037990301821496] | {"motion": 0.7692307692307693, "static": 0.23076923076923078} | 35.1119 | 1.0318 | 0 | 1 | 6 | [0.22493769361415317, 1.0596826487342905, 0.6338446734316916] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_066 | 12.8955 | box | 19 | 0.0000 | [0.9083940973646095] | {"static": 1.0} | 4.4999 | — | 0 | 1 | 0 | [0.19620246914840278, 0.5603540681514663, 1.1828141158094403] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_066 | 12.8955 | parcel_orange | 174 | 0.0117 | [1.7933725869622446] | {"motion": 0.8567839195979899, "static": 0.14321608040201006} | 31.6218 | 1.3312 | 0 | 1 | 3 | [0.19620246914840278, 0.5603540681514663, 1.1828141158094403] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_067 | 9.8741 | box | 34 | 0.0882 | [0.809925536621873, 2.541511794622506] | {"motion": 0.6730769230769231, "static": 0.3269230769230769} | 18.1615 | 3.1941 | 0 | 1 | 1 | [0.26087946158291264, 1.4802387068882363, 0.7082051430461282] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_067 | 9.8741 | parcel_orange | 103 | 0.0099 | [1.345612094814437] | {"motion": 0.7307692307692307, "static": 0.2692307692307692} | 16.0188 | 1.4919 | 0 | 1 | 6 | [0.26087946158291264, 1.4802387068882363, 0.7082051430461282] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_068 | 11.2741 | box | 23 | 0.3478 | [1.4882376611255137] | {"static": 1.0} | 8.8733 | — | 0 | 1 | 0 | [0.3018567978699611, 1.5424963849302715, 1.0723098597331155] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_068 | 11.2741 | parcel_orange | 176 | 0.0231 | [1.9688526210938087] | {"motion": 0.8774928774928775, "static": 0.1225071225071225} | 29.1764 | 1.3443 | 0 | 1 | 6 | [0.3018567978699611, 1.5424963849302715, 1.0723098597331155] | 2 | {"held": [null, null], "motion": [null, null], "static": [3.25208036091069, 3.25208036091069]} | {"held": [null, null], "motion": [null, null], "static": [8.778501105528584, 8.778501105528584]} | {"held": [null, null], "motion": [null, null], "static": [3.3354738262298698, 3.3354738262298698]} |
| path_wrist_experiment_069 | 12.2325 | box | 30 | 0.4000 | [0.9958166525822499] | {"static": 1.0} | 5.6155 | — | 0 | 1 | 0 | [0.23545055732859455, 0.7681886235050632, 0.5735660540569212] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_069 | 12.2325 | parcel_orange | 145 | 0.0704 | [1.6123139241577764] | {"motion": 0.6994818652849741, "static": 0.3005181347150259} | 28.3455 | 2.1652 | 0 | 1 | 5 | [0.23545055732859455, 0.7681886235050632, 0.5735660540569212] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_070 | 12.3351 | box | 87 | 0.0575 | [1.743573360524446, 1.9219813871376263] | {"motion": 0.6735751295336787, "static": 0.32642487046632124} | 19.9366 | 3.4094 | 0 | 1 | 2 | [0.24240154568504502, 1.6468171912335816, 0.8121459066009997] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.867460376623223, 3.052170709917844]} | {"held": [null, null], "motion": [null, null], "static": [7.197559267123199, 11.930121458663104]} | {"held": [null, null], "motion": [null, null], "static": [3.063089835138972, 3.809652355907892]} |
| path_wrist_experiment_070 | 12.3351 | parcel_orange | 103 | 0.0000 | [1.185282353315731] | {"motion": 0.9196891191709845, "static": 0.08031088082901554} | 22.6891 | 3.6314 | 0 | 1 | 5 | [0.24240154568504502, 1.6468171912335816, 0.8121459066009997] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_071 | 11.4938 | box | 45 | 0.0000 | [1.204708452982066] | {"motion": 0.049586776859504134, "static": 0.9504132231404959} | 5.0832 | 0.0167 | 0 | 1 | 1 | [0.898561072021852, 2.900720605125904, 1.7223660701145942] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_071 | 11.4938 | parcel_orange | 166 | 0.0000 | [0.37403918201634234] | {"motion": 0.9862258953168044, "static": 0.013774104683195593} | 28.7253 | 1.5575 | 0 | 1 | 2 | [0.898561072021852, 2.900720605125904, 1.7223660701145942] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_072 | 10.5143 | box | 17 | 0.0000 | [0.7735308483373763] | {"motion": 0.01483679525222552, "static": 0.9851632047477745} | 4.4129 | 0.0112 | 0 | 1 | 1 | [0.32750074420182895, 2.1679623466480566, 1.1637426555811299] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_072 | 10.5143 | parcel_orange | 159 | 0.0321 | [1.2995997616190036] | {"motion": 0.8308605341246291, "static": 0.16913946587537093} | 25.0794 | 1.2159 | 0 | 1 | 4 | [0.32750074420182895, 2.1679623466480566, 1.1637426555811299] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_073 | 11.0552 | box | 26 | 0.0000 | [1.3538838312175951] | {"static": 1.0} | 6.5042 | — | 0 | 1 | 0 | [0.21931502077682974, 0.7839042843637574, 0.6405825881626446] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_073 | 11.0552 | parcel_orange | 111 | 0.0093 | [1.9912403201655577] | {"motion": 0.901685393258427, "static": 0.09831460674157304} | 25.5998 | 3.4078 | 0 | 1 | 7 | [0.21931502077682974, 0.7839042843637574, 0.6405825881626446] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_074 | 15.2944 | box | 66 | 0.0000 | [1.3883015458196766, 0.6463782539806797] | {"motion": 0.021141649048625793, "static": 0.9788583509513742} | 7.6654 | 0.0123 | 0 | 1 | 2 | [0.19841269514895377, 0.6999928811344073, 0.7166907443937882] | 1 | {"held": [null, null], "motion": [null, null], "static": [0.4607996586486799, 0.8609709805664059]} | {"held": [null, null], "motion": [null, null], "static": [12.040104381137173, 28.618570119117425]} | {"held": [null, null], "motion": [null, null], "static": [1.7413864438305144, 70.90879722680421]} |
| path_wrist_experiment_074 | 15.2944 | parcel_orange | 151 | 0.0068 | [2.0787902257833757] | {"motion": 0.8964059196617337, "static": 0.10359408033826638} | 15.3642 | 2.2758 | 0 | 1 | 1 | [0.19841269514895377, 0.6999928811344073, 0.7166907443937882] | 3 | {"held": [null, null], "motion": [null, null], "static": [2.291756263382754, 3.1079526271103015]} | {"held": [null, null], "motion": [null, null], "static": [11.759369931621238, 20.50630159795986]} | {"held": [null, null], "motion": [null, null], "static": [2.7257355063884487, 3.8056833707705486]} |
| path_wrist_experiment_075 | 10.6939 | box | 70 | 0.0000 | [1.802443837829679] | {"motion": 0.7484662576687117, "static": 0.25153374233128833} | 8.5901 | 3.2648 | 0 | 1 | 3 | [0.7100265149586504, 1.723558608797101, 0.8404918538435142] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_075 | 10.6939 | parcel_orange | 119 | 0.0000 | [0.7655452799468327] | {"motion": 0.9447852760736196, "static": 0.05521472392638037} | 29.8677 | 1.9255 | 0 | 1 | 3 | [0.7100265149586504, 1.723558608797101, 0.8404918538435142] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_076 | 14.2544 | box | 79 | 0.0000 | [1.3653619094758775, 0.9859660510736576] | {"motion": 0.035555555555555556, "static": 0.9644444444444444} | 7.2331 | 0.0146 | 0 | 1 | 2 | [0.21953150777959163, 0.6497215427384017, 0.59161309072537] | 1 | {"held": [null, null], "motion": [null, null], "static": [2.376082116975335, 2.842407485636816]} | {"held": [null, null], "motion": [null, null], "static": [8.992699290628275, 24.21490815944727]} | {"held": [null, null], "motion": [null, null], "static": [2.615372027789046, 58.30039324917634]} |
| path_wrist_experiment_076 | 14.2544 | parcel_orange | 185 | 0.1271 | [2.286019814678338] | {"motion": 0.8022222222222222, "static": 0.19777777777777777} | 25.8150 | 2.7255 | 0 | 1 | 2 | [0.21953150777959163, 0.6497215427384017, 0.59161309072537] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_077 | 13.4553 | box | 90 | 0.0000 | [1.7448633665658142, 0.945313873872768] | {"motion": 0.5386416861826698, "static": 0.4613583138173302} | 19.6189 | 3.1457 | 0 | 1 | 3 | [0.08500474438866279, 0.5299086981411519, 0.6230386193779784] | 1 | {"held": [null, null], "motion": [null, null], "static": [0.5949035657590015, 1.4227699702322787]} | {"held": [null, null], "motion": [null, null], "static": [3.2620655419085796, 6.770475236692318]} | {"held": [null, null], "motion": [null, null], "static": [2.5197840101575033, 5.362402190243662]} |
| path_wrist_experiment_077 | 13.4553 | parcel_orange | 124 | 0.0083 | [1.9475307465411507, 0.4749795571861011] | {"motion": 0.8899297423887588, "static": 0.11007025761124122} | 28.9637 | 4.2282 | 0 | 1 | 2 | [0.08500474438866279, 0.5299086981411519, 0.6230386193779784] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_078 | 11.0136 | box | 64 | 0.0000 | [1.1910481399735682, 1.3779036973281273] | {"motion": 0.6529411764705882, "static": 0.34705882352941175} | 34.0333 | 3.2229 | 0 | 1 | 2 | [0.7170978968829969, 2.051153209624091, 1.9121657188208614] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_078 | 11.0136 | parcel_orange | 115 | 0.0000 | [] | {"motion": 0.9911764705882353, "static": 0.008823529411764706} | 41.1892 | 1.8051 | 0 | 1 | 1 | [0.7170978968829969, 2.051153209624091, 1.9121657188208614] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_079 | 14.7939 | box | 40 | 0.0000 | [1.2027445268015684, 1.1115142944303162] | {"motion": 0.1949685534591195, "static": 0.8050314465408805} | 20.6959 | 1.2322 | 0 | 1 | 3 | [0.16920710334704925, 0.648945498902608, 0.8922577860368701] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.23638837883229, 1.3202432456865498]} | {"held": [null, null], "motion": [null, null], "static": [10.637948783383166, 28.782586649062658]} | {"held": [null, null], "motion": [null, null], "static": [3.627352584055158, 74.36243135405417]} |
| path_wrist_experiment_079 | 14.7939 | parcel_orange | 165 | 0.0000 | [0.7722248565012982] | {"motion": 0.9874213836477987, "static": 0.012578616352201259} | 93.5827 | 1.9977 | 0 | 1 | 2 | [0.16920710334704925, 0.648945498902608, 0.8922577860368701] | 3 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_080 | 9.9147 | box | 60 | 0.0167 | [2.206235965913939, 0.923621800069167] | {"motion": 0.015197568389057751, "static": 0.9848024316109423} | 8.5500 | 0.0153 | 0 | 1 | 1 | [0.14164490625250137, 0.7223592502972829, 0.6411866442095988] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_080 | 9.9147 | parcel_orange | 120 | 0.0171 | [2.0730494815852083] | {"motion": 0.723404255319149, "static": 0.2765957446808511} | 33.2315 | 1.7918 | 0 | 1 | 6 | [0.14164490625250137, 0.7223592502972829, 0.6411866442095988] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_081 | 14.1947 | box | 18 | 0.0000 | [0.5696617198923768] | {"motion": 0.8260869565217391, "static": 0.17391304347826086} | 13.0495 | 4.1115 | 0 | 1 | 1 | [0.133762416700121, 0.7039072634106107, 0.3965534539565132] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_081 | 14.1947 | parcel_orange | 114 | 0.0000 | [] | {"motion": 0.6224256292906178, "static": 0.37757437070938216} | 26.8725 | 1.3767 | 0 | 1 | 1 | [0.133762416700121, 0.7039072634106107, 0.3965534539565132] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_082 | 12.7350 | box | 49 | 0.0000 | [0.729296377945457] | {"motion": 0.6410891089108911, "static": 0.3589108910891089} | 7.7405 | 3.6951 | 0 | 1 | 1 | [0.3288668309686267, 1.836950690658366, 1.0778474844345807] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_082 | 12.7350 | parcel_orange | 107 | 0.0096 | [2.396978013569918] | {"motion": 0.8960396039603961, "static": 0.10396039603960396} | 37.4425 | 2.5650 | 0 | 1 | 4 | [0.3288668309686267, 1.836950690658366, 1.0778474844345807] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_083 | 11.0745 | box | 28 | 0.0000 | [0.755279217706364] | {"motion": 0.04, "static": 0.96} | 4.8010 | 0.0133 | 0 | 1 | 1 | [0.32054041179796755, 0.7498278614465507, 0.42388853482691324] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_083 | 11.0745 | parcel_orange | 76 | 0.0411 | [1.7393821459136916] | {"motion": 0.76, "static": 0.24} | 60.3246 | 3.0595 | 0 | 1 | 2 | [0.32054041179796755, 0.7498278614465507, 0.42388853482691324] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_084 | 10.7351 | box | 30 | 0.4000 | [1.682475223982394] | {"static": 1.0} | 9.7237 | — | 0 | 1 | 0 | [0.22855084207282017, 1.3356569837231764, 0.7085999530175364] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_084 | 10.7351 | parcel_orange | 132 | 0.0000 | [] | {"motion": 0.9855491329479769, "static": 0.014450867052023121} | 27.4205 | 2.5777 | 0 | 1 | 1 | [0.22855084207282017, 1.3356569837231764, 0.7085999530175364] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_085 | 10.2534 | box | 22 | 0.1364 | [1.9252723960911065] | {"static": 1.0} | 10.9243 | — | 0 | 1 | 0 | [0.4416627037756202, 0.996800820878423, 0.8312862175485201] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_085 | 10.2534 | parcel_orange | 146 | 0.0000 | [1.6660712550170793] | {"motion": 0.9359756097560976, "static": 0.06402439024390244} | 22.4135 | 1.2476 | 0 | 1 | 4 | [0.4416627037756202, 0.996800820878423, 0.8312862175485201] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_086 | 8.9951 | box | 58 | 0.1552 | [1.4186414880050615, 0.7354095908675272] | {"motion": 0.02464788732394366, "static": 0.9753521126760564} | 6.2305 | 0.0148 | 0 | 1 | 1 | [0.1225303293899076, 1.1692395109822253, 0.6671363768538638] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_086 | 8.9951 | parcel_orange | 85 | 0.0000 | [1.3090122606698975] | {"motion": 0.8767605633802817, "static": 0.12323943661971831} | 23.8530 | 1.5743 | 0 | 1 | 2 | [0.1225303293899076, 1.1692395109822253, 0.6671363768538638] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_087 | 8.6146 | box | 42 | 0.0238 | [1.350181421355232] | {"motion": 0.05818181818181818, "static": 0.9418181818181818} | 6.3938 | 0.0153 | 0 | 1 | 2 | [0.08352284365340701, 0.5768359429621819, 0.4591200376183915] | 1 | {"held": [null, null], "motion": [null, null], "static": [3.169692874959451, 3.169692874959451]} | {"held": [null, null], "motion": [null, null], "static": [2.845954140407927, 2.845954140407927]} | {"held": [null, null], "motion": [null, null], "static": [5.659547561096302, 5.659547561096302]} |
| path_wrist_experiment_087 | 8.6146 | parcel_orange | 100 | 0.0000 | [] | {"motion": 0.9854545454545455, "static": 0.014545454545454545} | 28.5945 | 2.3013 | 0 | 1 | 1 | [0.08352284365340701, 0.5768359429621819, 0.4591200376183915] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_088 | 9.0339 | box | 41 | 0.0000 | [1.3856711733174205, 0.7870240301972617] | {"motion": 0.09124087591240876, "static": 0.9087591240875912} | 18.2534 | 0.0159 | 0 | 1 | 2 | [0.7607237831878402, 2.2166563092745015, 0.7306948805710531] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_088 | 9.0339 | parcel_orange | 170 | 0.0000 | [1.3145289373228226] | {"motion": 0.8394160583941606, "static": 0.16058394160583941} | 31.6677 | 0.7045 | 0 | 1 | 4 | [0.7607237831878402, 2.2166563092745015, 0.7306948805710531] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_089 | 12.8544 | box | 49 | 0.0000 | [0.4357752841500837] | {"motion": 0.6641414141414141, "static": 0.33585858585858586} | 21.7871 | 3.5147 | 0 | 1 | 1 | [0.13450762638841018, 0.5633006390355566, 0.5268466275263819] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_089 | 12.8544 | parcel_orange | 141 | 0.0000 | [0.8178993840724067] | {"motion": 0.9696969696969697, "static": 0.030303030303030304} | 26.9964 | 3.2980 | 0 | 1 | 2 | [0.13450762638841018, 0.5633006390355566, 0.5268466275263819] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_090 | 9.1337 | box | 37 | 0.0000 | [2.0500993994014123] | {"motion": 0.0176678445229682, "static": 0.9823321554770318} | 10.4936 | 0.0158 | 0 | 1 | 1 | [0.13180529213001968, 1.1642290969867872, 0.6404286166204187] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_090 | 9.1337 | parcel_orange | 114 | 0.0364 | [1.9863167731840676] | {"motion": 0.8657243816254417, "static": 0.13427561837455831} | 42.3482 | 1.6039 | 0 | 1 | 2 | [0.13180529213001968, 1.1642290969867872, 0.6404286166204187] | 2 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_091 | 9.7547 | box | 26 | 0.0000 | [0.7563678293180015, 1.1054345930151204] | {"motion": 0.009900990099009901, "static": 0.9900990099009901} | 6.0173 | 0.0121 | 0 | 1 | 1 | [0.30234557049677435, 1.4534234565126818, 1.1446748822601363] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_091 | 9.7547 | parcel_orange | 139 | 0.0000 | [] | {"motion": 0.9900990099009901, "static": 0.009900990099009901} | 29.2648 | 1.7114 | 0 | 1 | 1 | [0.30234557049677435, 1.4534234565126818, 1.1446748822601363] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_092 | 9.6349 | box | 62 | 0.0645 | [0.5711377106096412, 2.1183729613733218] | {"motion": 0.049342105263157895, "static": 0.9506578947368421} | 7.7836 | 0.0149 | 0 | 1 | 1 | [0.4237962583716408, 1.1432980628526512, 0.6093410364701235] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_092 | 9.6349 | parcel_orange | 118 | 0.0087 | [2.487134614858742] | {"motion": 0.8552631578947368, "static": 0.14473684210526316} | 31.9784 | 1.4613 | 0 | 1 | 1 | [0.4237962583716408, 1.1432980628526512, 0.6093410364701235] | 2 | {"held": [null, null], "motion": [null, null], "static": [3.17189805813887, 4.442494999449996]} | {"held": [null, null], "motion": [null, null], "static": [5.914822589408896, 9.64341485238537]} | {"held": [null, null], "motion": [null, null], "static": [1.478837436216593, 2.9869868061879443]} |
| path_wrist_experiment_093 | 11.7954 | box | 74 | 0.0000 | [1.5364380129428334, 2.001944986559117] | {"motion": 0.5324324324324324, "static": 0.46756756756756757} | 25.0282 | 2.9272 | 0 | 1 | 2 | [0.0931393284655384, 1.1140521867541038, 0.9475480369308631] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_093 | 11.7954 | parcel_orange | 121 | 0.1780 | [2.013950310211133] | {"motion": 0.7891891891891892, "static": 0.21081081081081082} | 55.5947 | 1.9046 | 0 | 1 | 5 | [0.0931393284655384, 1.1140521867541038, 0.9475480369308631] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_094 | 10.5561 | box | 7 | 0.0000 | [0.7127390823326724] | {"static": 1.0} | 5.6532 | — | 0 | 1 | 0 | [0.48839184355877596, 1.843906972848626, 1.1581542558592428] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_094 | 10.5561 | parcel_orange | 74 | 0.0000 | [1.0313946813508954] | {"motion": 0.5108359133126935, "static": 0.4891640866873065} | 30.3968 | 1.5412 | 0 | 1 | 4 | [0.48839184355877596, 1.843906972848626, 1.1581542558592428] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_095 | 15.9351 | box | 45 | 0.0000 | [1.3666930294159203, 0.7888136093442479] | {"motion": 0.0408997955010225, "static": 0.9591002044989775} | 8.2593 | 0.0160 | 0 | 1 | 2 | [0.277233971411857, 0.976089352530158, 0.9212366347643419] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_095 | 15.9351 | parcel_orange | 112 | 0.0275 | [2.407019106081565] | {"motion": 0.934560327198364, "static": 0.065439672801636} | 31.9896 | 4.7050 | 0 | 1 | 5 | [0.277233971411857, 0.976089352530158, 0.9212366347643419] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_096 | 12.2135 | box | 60 | 0.0000 | [1.4089905181209093] | {"motion": 0.13131313131313133, "static": 0.8686868686868687} | 10.2523 | 0.5622 | 0 | 1 | 3 | [0.31459619513203907, 1.7428242500441302, 0.8546638024485702] | 1 | {"held": [null, null], "motion": [null, null], "static": [1.212693877436437, 1.53509076257407]} | {"held": [null, null], "motion": [null, null], "static": [6.517825126930564, 19.54492386953856]} | {"held": [null, null], "motion": [null, null], "static": [2.2870550973889694, 3.8310070773735783]} |
| path_wrist_experiment_096 | 12.2135 | parcel_orange | 134 | 0.0692 | [1.6383600943362098] | {"motion": 0.8585858585858586, "static": 0.1414141414141414} | 29.7433 | 2.1014 | 0 | 1 | 4 | [0.31459619513203907, 1.7428242500441302, 0.8546638024485702] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_097 | 11.2940 | box | 35 | 0.0571 | [1.839413992879312] | {"static": 1.0} | 8.1664 | — | 0 | 1 | 0 | [0.14424490684443825, 1.0541779448930653, 0.5862564682279867] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_097 | 11.2940 | parcel_orange | 113 | 0.0088 | [1.253276091058121] | {"motion": 0.8774928774928775, "static": 0.1225071225071225} | 31.5046 | 3.0990 | 0 | 1 | 3 | [0.14424490684443825, 1.0541779448930653, 0.5862564682279867] | 1 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_098 | 11.2151 | box | 8 | 0.0000 | [0.9722098137434684] | {"static": 1.0} | 6.6802 | — | 0 | 1 | 0 | [0.13132801060577992, 0.8443013035304299, 0.5612700832261295] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_098 | 11.2151 | parcel_orange | 29 | 0.0000 | [1.8511501249134341] | {"motion": 0.05555555555555555, "static": 0.9444444444444444} | 8.6529 | 0.1100 | 0 | 1 | 1 | [0.13132801060577992, 0.8443013035304299, 0.5612700832261295] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_099 | 10.4355 | box | 6 | 0.0000 | [0.5711019419703395] | {"static": 1.0} | 4.7266 | — | 0 | 1 | 0 | [0.14360185089823863, 1.4892347796272025, 1.0060106323028437] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_099 | 10.4355 | parcel_orange | 51 | 0.0000 | [] | {"motion": 0.2702702702702703, "static": 0.7297297297297297} | 28.2968 | 0.3943 | 0 | 1 | 1 | [0.14360185089823863, 1.4892347796272025, 1.0060106323028437] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_100 | 10.9134 | box | 20 | 0.0500 | [1.6962484178345658] | {"static": 1.0} | 10.9191 | — | 0 | 1 | 0 | [0.15465687930183036, 1.2707312441700633, 0.47177858175879983] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_100 | 10.9134 | parcel_orange | 39 | 0.0000 | [2.0990580993392967] | {"motion": 0.1317365269461078, "static": 0.8682634730538922} | 225.7578 | 0.2219 | 0 | 1 | 3 | [0.15465687930183036, 1.2707312441700633, 0.47177858175879983] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_101 | 11.1554 | box | 9 | 0.0000 | [0.4419644703386674] | {"motion": 0.6962750716332379, "static": 0.3037249283667622} | 37.4729 | 3.8585 | 0 | 1 | 1 | [0.16019019974362458, 1.595537263694281, 1.2604005316879645] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |
| path_wrist_experiment_101 | 11.1554 | parcel_orange | 17 | 0.2143 | [1.997194875655483] | {"static": 1.0} | 17.7799 | — | 0 | 1 | 0 | [0.16019019974362458, 1.595537263694281, 1.2604005316879645] | 0 | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} | {"held": [null, null], "motion": [null, null], "static": [null, null]} |

### CAD diagnostics

| object | held width difference mm p50/p90 | support z min m p50/p90 |
|---|---|---|
| box | —/— | -0.1229/38.7963 |
| parcel_orange | —/— | -0.1967/16.1327 |

### overlay videos

| trial | path | frames | image bytes read | wall time s | read MB/s |
| --- | --- | --- | --- | --- | --- |
| path_wrist_experiment_039 | /home/yjw/data/boost/derived/prep_v1/report/overlay_path_wrist_experiment_039.mp4 | 72 | 7580369 | 3.4553 | 2.1939 |
| path_wrist_experiment_020 | /home/yjw/data/boost/derived/prep_v1/report/overlay_path_wrist_experiment_020.mp4 | 107 | 11611097 | 4.8590 | 2.3896 |
| path_wrist_experiment_029 | /home/yjw/data/boost/derived/prep_v1/report/overlay_path_wrist_experiment_029.mp4 | 296 | 29843978 | 11.9838 | 2.4904 |

## P7 graph A / graph B

Node count: 7158; included trials: 101

| trial | excluded | reason | nodes |
| --- | --- | --- | --- |
| path_wrist_experiment_001 | False | — | 55 |
| path_wrist_experiment_002 | False | — | 76 |
| path_wrist_experiment_003 | False | — | 59 |
| path_wrist_experiment_004 | False | — | 93 |
| path_wrist_experiment_005 | False | — | 61 |
| path_wrist_experiment_006 | False | — | 69 |
| path_wrist_experiment_007 | False | — | 89 |
| path_wrist_experiment_008 | False | — | 73 |
| path_wrist_experiment_009 | False | — | 77 |
| path_wrist_experiment_010 | False | — | 106 |
| path_wrist_experiment_011 | False | — | 79 |
| path_wrist_experiment_012 | False | — | 86 |
| path_wrist_experiment_013 | False | — | 67 |
| path_wrist_experiment_014 | False | — | 59 |
| path_wrist_experiment_015 | False | — | 82 |
| path_wrist_experiment_016 | False | — | 59 |
| path_wrist_experiment_017 | False | — | 80 |
| path_wrist_experiment_018 | False | — | 65 |
| path_wrist_experiment_019 | False | — | 66 |
| path_wrist_experiment_020 | False | — | 69 |
| path_wrist_experiment_021 | False | — | 57 |
| path_wrist_experiment_022 | False | — | 114 |
| path_wrist_experiment_023 | False | — | 106 |
| path_wrist_experiment_024 | False | — | 60 |
| path_wrist_experiment_025 | False | — | 57 |
| path_wrist_experiment_026 | False | — | 57 |
| path_wrist_experiment_027 | False | — | 56 |
| path_wrist_experiment_028 | False | — | 56 |
| path_wrist_experiment_029 | False | — | 184 |
| path_wrist_experiment_030 | False | — | 58 |
| path_wrist_experiment_031 | False | — | 56 |
| path_wrist_experiment_032 | False | — | 59 |
| path_wrist_experiment_033 | False | — | 51 |
| path_wrist_experiment_034 | False | — | 58 |
| path_wrist_experiment_035 | False | — | 53 |
| path_wrist_experiment_036 | False | — | 55 |
| path_wrist_experiment_037 | False | — | 54 |
| path_wrist_experiment_038 | False | — | 51 |
| path_wrist_experiment_039 | False | — | 44 |
| path_wrist_experiment_040 | False | — | 61 |
| path_wrist_experiment_041 | False | — | 52 |
| path_wrist_experiment_042 | False | — | 52 |
| path_wrist_experiment_043 | False | — | 54 |
| path_wrist_experiment_044 | False | — | 58 |
| path_wrist_experiment_045 | False | — | 52 |
| path_wrist_experiment_046 | False | — | 100 |
| path_wrist_experiment_047 | False | — | 65 |
| path_wrist_experiment_048 | False | — | 61 |
| path_wrist_experiment_049 | False | — | 88 |
| path_wrist_experiment_050 | False | — | 64 |
| path_wrist_experiment_051 | False | — | 50 |
| path_wrist_experiment_052 | False | — | 56 |
| path_wrist_experiment_053 | False | — | 51 |
| path_wrist_experiment_054 | False | — | 53 |
| path_wrist_experiment_055 | False | — | 81 |
| path_wrist_experiment_056 | False | — | 54 |
| path_wrist_experiment_057 | False | — | 82 |
| path_wrist_experiment_058 | False | — | 129 |
| path_wrist_experiment_059 | False | — | 56 |
| path_wrist_experiment_060 | False | — | 61 |
| path_wrist_experiment_061 | False | — | 70 |
| path_wrist_experiment_062 | False | — | 77 |
| path_wrist_experiment_063 | False | — | 73 |
| path_wrist_experiment_064 | False | — | 76 |
| path_wrist_experiment_065 | False | — | 87 |
| path_wrist_experiment_066 | False | — | 81 |
| path_wrist_experiment_067 | False | — | 64 |
| path_wrist_experiment_068 | False | — | 71 |
| path_wrist_experiment_069 | False | — | 78 |
| path_wrist_experiment_070 | False | — | 78 |
| path_wrist_experiment_071 | False | — | 74 |
| path_wrist_experiment_072 | False | — | 69 |
| path_wrist_experiment_073 | False | — | 72 |
| path_wrist_experiment_074 | False | — | 96 |
| path_wrist_experiment_075 | False | — | 66 |
| path_wrist_experiment_076 | False | — | 91 |
| path_wrist_experiment_077 | False | — | 87 |
| path_wrist_experiment_078 | False | — | 69 |
| path_wrist_experiment_079 | False | — | 97 |
| path_wrist_experiment_080 | False | — | 67 |
| path_wrist_experiment_081 | False | — | 89 |
| path_wrist_experiment_082 | False | — | 82 |
| path_wrist_experiment_083 | False | — | 71 |
| path_wrist_experiment_084 | False | — | 70 |
| path_wrist_experiment_085 | False | — | 67 |
| path_wrist_experiment_086 | False | — | 58 |
| path_wrist_experiment_087 | False | — | 56 |
| path_wrist_experiment_088 | False | — | 56 |
| path_wrist_experiment_089 | False | — | 80 |
| path_wrist_experiment_090 | False | — | 58 |
| path_wrist_experiment_091 | False | — | 62 |
| path_wrist_experiment_092 | False | — | 62 |
| path_wrist_experiment_093 | False | — | 75 |
| path_wrist_experiment_094 | False | — | 66 |
| path_wrist_experiment_095 | False | — | 99 |
| path_wrist_experiment_096 | False | — | 80 |
| path_wrist_experiment_097 | False | — | 71 |
| path_wrist_experiment_098 | False | — | 70 |
| path_wrist_experiment_099 | False | — | 68 |
| path_wrist_experiment_100 | False | — | 68 |
| path_wrist_experiment_101 | False | — | 71 |

### Graph A

Bridge counts: all 75; same trial 75; cross trial 0
Rejection counts by component order ['gripper_left', 'gripper_right', 'box_hand_left_pos', 'box_hand_left_rot', 'box_hand_right_pos', 'box_hand_right_rot', 'parcel_hand_left_pos', 'parcel_hand_left_rot', 'parcel_hand_right_pos', 'parcel_hand_right_rot', 'box_parcel_pos', 'box_parcel_rot']: [0, 223, 163355, 51, 7459, 102, 21661, 32, 216, 28, 25414575, 69]
Limiting counts by component order ['gripper_left', 'gripper_right', 'box_hand_left_pos', 'box_hand_left_rot', 'box_hand_right_pos', 'box_hand_right_rot', 'parcel_hand_left_pos', 'parcel_hand_left_rot', 'parcel_hand_right_pos', 'parcel_hand_right_rot', 'box_parcel_pos', 'box_parcel_rot']: [0, 2, 8, 9, 8, 10, 2, 10, 7, 11, 7, 1]
Accepted bridge ρ p50/p90/max: [0.8765033742624746, 0.9611867644282699, 0.9984487165772984]
Sample exactness: {"computed_bridges": 1, "max_bridge_rho": 0.9984487165772984, "reference_bridges": 1, "sample_exact_match": true, "sample_pairs": 124750}
Phase-different bridges: 0; held_object-different bridges: 0
Cross-trial F object position difference mm: {"box": [null, null], "parcel_orange": [null, null]}
C < C_own row fraction: 0.2165941843608766; shortening rows p50/p90: [0.0, 4.0]
C_start / trial length median: 1.0
Cost hard check: finite True; C ≤ C_own True; valid rows 35181
τ: 3.7808912567358504; κ: 7.958043986387602

| component | r p10 | r p50 | r p90 | ε | ε floor fraction |
| --- | --- | --- | --- | --- | --- |
| box_hand_left_pos | 0.0030 | 0.0072 | 0.0710 | 0.0030 | 0.2529 |
| box_hand_left_rot | 0.0524 | 0.0524 | 0.1503 | 0.0524 | 0.6060 |
| box_hand_right_pos | 0.0114 | 0.0239 | 0.0835 | 0.0030 | 0.0000 |
| box_hand_right_rot | 0.0795 | 0.1354 | 0.2596 | 0.0524 | 0.0027 |
| box_parcel_pos | 0.0055 | 0.0180 | 0.2810 | 0.0030 | 0.0502 |
| box_parcel_rot | 0.0524 | 0.0763 | 0.2412 | 0.0524 | 0.3525 |
| gripper_left | 0.2400 | 0.2400 | 0.2400 | 0.2400 | 1.0000 |
| gripper_right | 0.2400 | 0.2400 | 0.4105 | 0.2400 | 0.6982 |
| parcel_hand_left_pos | 0.0143 | 0.0310 | 0.1230 | 0.0030 | 0.0225 |
| parcel_hand_left_rot | 0.0524 | 0.0697 | 0.1762 | 0.0524 | 0.2951 |
| parcel_hand_right_pos | 0.0247 | 0.0465 | 0.1421 | 0.0030 | 0.0000 |
| parcel_hand_right_rot | 0.0873 | 0.1420 | 0.2631 | 0.0524 | 0.0004 |

### Graph B

Bridge counts: 29; same trial 29; cross trial 0
C < C_own row fraction: 0.166993547653563; shortening rows p50/p90: [0.0, 3.0]

## Stage execution resource records

| stage | wall time s | worker processes | max process-tree PSS bytes (report row: in-process PSS sample) | max individual process PSS bytes | exit code |
| --- | --- | --- | --- | --- | --- |
| P0 | 15.1927 | 1 | 182147072 | 182147072 | 0 |
| P1 | 14.1828 | 1 | 182131712 | 182131712 | 0 |
| P2 | 77.9107 | 4 | 359454720 | 182043648 | 0 |
| P4 | 26.5151 | 4 | 527153152 | 182575104 | 0 |
| P5 | 89.1538 | 4 | 407953408 | 182401024 | 0 |
| P6 | 28.4704 | 0 + overlays 3 | 405740544 | 221815808 | 0 |
| P7 | 629.0361 | 4 | 378240000 | 378240000 | 0 |
| report | 18.1086 | 1 | 189132800 | 189132800 | 0 |

## Commits

- `d5043cf Pass delta alignment to P6 overlay generation`
- `61c3ab0 Redefine P2 FK diagnostics for waist model comparison`

## Push command

`cd /home/yjw/BOOST && git status -sb && git log --oneline origin/graph-prep..HEAD && git push origin graph-prep`
