# BOOST object pose graph v1 report

## continue6 — tag-frame correction, upright CSV, stopped at P4 (`held=0`)

- Trials: 101. U0–U2 were not rerun; P2 was reused. U3 used the user-selected `pass (user override)` decision. U4, P0, P3, P4 and D1–D4 completed. P4 produced 117 events: held 0, empty 117. P1, P5, P6 and P7 were not run after the P4 stop condition.
- Input: `apriltag_head_offline_upright.csv`; SSD read-only. P0 manifest contains raw and upright CSV hashes and the current config hash. Output root: `/home/yjw/data/boost/derived/prep_v1/`.
- Tag transform: `T_obj_tag_code = T_obj_tag_previous · Rx(π)`; translation unchanged. The old quaternion values remain comments in `configs/perception/objects.yaml`. The spec tag axes match the tracker/IPPE corner order: +x right, +y up, +z outward from the tag front.

### CAD tag-surface check after the sign correction

| Object | Tag center to CAD surface (mm) | Tag front normal to surface normal (°) | Nearest surface point in object frame (m) | Tag +z · object +z | CAD SHA-256 |
|---|---:|---:|---|---:|---|
| box | 10.350 | 0.000 | [-0.006740448, 0.003598938, 0.013500000] | 1.000000 | `177eec17897af2b2f7b1eddcad1807ea929932c2174c698c89dcff79c973b921` |
| parcel_orange | 0.586 | 19.869 | [0.000194376, 0.005568060, 0.054151884] | 0.999842 | `ae97d611b25c073daa4c3421bfea4430fe53b2d97ff45ccf78d04707f6287b75` |

### U3 sign check and decision

| Object | Static observations | Before `object +z` z p50 | Before ≤20° | After `object +z` z p50 | After ≤20° | After ≤30° | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| box | 4,754 | -0.988459 | 0/4,754 (0%) | 0.988459 | 4,278/4,754 (89.987%) | 4,278/4,754 (89.987%) | **pass (user override)** |
| parcel_orange | 2,548 | -0.929356 | 0/2,548 (0%) | 0.926722 | 1,101/2,548 (43.21%) | 1,855/2,548 (72.76%) | pass: median z > 0 |

For box, the 476 observations >30° are treated as IPPE ambiguity per the user decision; the ≤20° and ≤30° proportions are both 89.987%. The second `solvePnPGeneric` IPPE solution is ≤20° for 476/476 observations (100%); its angle p50/p90/max is 8.397/10.205/13.117°.

| Box mean pelvis-frame up axis | Total tilt (°) | Pitch x–z (°) | Roll y–z (°) |
|---|---:|---:|---:|
| [-0.030118, 0.113080, 0.993129] | 6.720 | -1.737 | 6.496 |

Parcel tilt is the observed physical tilt while the parcel is set down; it is descriptive only and is not a classification or correction target. FK used the same waist-inclusive state for `torso_link` and the head camera; `T_torso_cam` was unchanged.

### Same-observation yaw conversion check

| Object | Observations | Expected after−before mod 360 (°) | Measured p50/p90/max (°) | Within 0.1° |
|---|---:|---:|---:|---:|
| box | 4,754 | 0 | 0.000/0.000/0.000 | 4,754/4,754 |
| parcel_orange | 2,548 | 180 | 180.061/180.065/180.173 | 2,546/2,548 |

The parcel values compare each observation with its own converted counterpart. No trial-placement yaw comparison was used. U1 maximum decoded-pixel difference remains 3.

### U4, P0 and P3

- U4 current support-z samples: box n=4,754, p10/p50/p90/max = -0.261215/-0.209272/-0.200824/-0.173525 m; parcel n=2,548, -0.368211/-0.301880/-0.137922/-0.034732 m.
- U4 observation-gate rejections: box depth/FK/camera-facing = 0/0/0; parcel = 0/0/0. The zero-observation static-range fix rejects an empty range instead of emitting a pose. Old D4 reference: 741 static segments, 399 support outliers, 120 raw-observation-zero, 374 fit/inlier-zero. New post-U4 static-segment gate rows were not generated because P5 was not run after P4 held=0.
- P0 manifest: 101 trials completed; stage exit 0.
- P3 input: upright offline CSV; 101 trials; box 8,862 detections and parcel_orange 11,605; tag size 0.050 m.

| Object | Detection pass counts: apriltag / clahe_upscaled / standard / upscaled | Reprojection p50/p90/max (px) |
|---|---|---|
| box | 139 / 69 / 8,623 / 31 | 0.2623 / 0.3772 / 1.5300 |
| parcel_orange | 3,979 / 449 / 6,682 / 495 | 0.3919 / 0.6909 / 1.9773 |

At the same capture time, 7,588 live/offline detections matched. Position difference p50/p90/max = 6.94e-14/1.13e-13/2.42e-13 mm; rotation difference = 0/0/2.09e-6°.

### D1 grip distances

The current P5 `objects_pose.csv` was not produced because P5 is after the P4 held=0 stop. D1 therefore uses the U3 corrected upright static single-observation pose, selecting the latest pose at or before `t_c` and holding it through `[t_c,t_r]`; first-future fallback occurred for 7 box and 26 parcel event poses. All 117 events were right-arm events; distances were computed for both hands. Full event times and row values are in `/home/yjw/data/boost/derived/prep_v1/report/diagnostic_D_continue6.json`.

Surface and object-origin distance summaries below are p10/p50/p90/max in mm.

| Hand | Object | Surface at t_c | Surface at t_e | Surface interval min | Origin at t_c | Origin at t_e | Origin interval min |
|---|---|---|---|---|---|---|---|
| left | box | 274.5/314.8/367.0/408.3 | 275.3/314.0/370.0/401.0 | 272.4/304.8/354.5/392.1 | 429.6/464.4/526.0/561.3 | 429.7/464.8/526.6/556.5 | 426.7/455.1/509.7/542.4 |
| left | parcel_orange | 304.3/786.4/889.8/972.3 | 302.5/784.1/892.7/979.4 | 299.5/780.3/882.0/967.2 | 389.6/867.4/976.9/1,056.5 | 387.4/866.0/977.8/1,063.5 | 389.0/864.4/976.6/1,054.0 |
| right | box | 234.9/311.8/368.5/420.1 | 237.1/313.4/365.1/398.3 | 204.2/238.1/280.5/338.1 | 401.3/472.4/530.9/583.2 | 404.2/472.4/526.0/565.9 | 376.5/404.5/445.8/501.4 |
| right | parcel_orange | 356.3/497.6/580.8/633.0 | 343.3/498.6/581.0/631.8 | 251.3/497.6/579.4/631.7 | 463.7/579.9/664.3/719.5 | 449.9/578.9/662.8/721.1 | 346.8/578.0/661.5/719.5 |

### D2 box stability

| Measure across 101 trials | p50 | p90 | max |
|---|---:|---:|---:|
| Within-trial maximum position deviation from trial median (mm) | 33.07 | 45.16 | 57.08 |
| Within-trial yaw range (°) | 12.36 | 14.35 | 16.20 |
| Between-trial distance of trial median positions (mm) | 8.38 | 15.06 | 20.83 |
| Between-trial absolute yaw difference (°) | 0.72 | 1.94 | — |

Per-trial motion counts in the diagnostic detail are references from `P5.r2`; current motion segmentation was not run. Per-trial current sample rows and references are in the D diagnostic file.

### D3 parcel first-static sample

- 97/101 trials had a U3 first-static parcel sample; missing samples: 034, 051, 081, 087.
- Trial-median xyz (pelvis, m): [0.663074, -0.512909, -0.286165]. Distance to the overall median p50/p90/max = 88.15/569.37/614.40 mm; maximum pairwise distance = 798.39 mm.
- `parcel_y < 0`: 89/97. `parcel_y - box_y` p50/p90 = -0.493309/0.009832 m. Yaw p10/p50/p90/max = -128.40/55.53/107.68/168.41°.
- Seven trials: the five named candidates (006, 017, 043, 044, 061) plus 100 and 101, the two nearest remaining first-static centers among trials with `|parcel_y-box_y| ≤ 0.05 m`. Parcel pairwise distance p90 is 640.21 mm including these seven and 618.57 mm excluding them.

| Trial | Parcel xyz pelvis (m) | parcel_y−box_y (m) | Center distance (mm) | CAD surface distance (mm) | Parcel bottom−box top (mm) | first static / t_c / t_e / t_r (s from trial start) | Initial-range finding |
|---|---|---:|---:|---:|---:|---|---|
| 006 | [0.42209, -0.01079, -0.08666] | 0.00094 | 120.2 | 0.833 | -59.5 | 10.17 / 4.33 / 4.53 / 8.86 | After grip release; range-selection error |
| 017 | [0.48978, 0.03341, -0.09909] | 0.04522 | 92.2 | 2.222 | -66.2 | 10.07 / 6.13 / 6.33 / 10.89 | Inside grip interval; range-selection error |
| 043 | [0.52418, 0.00403, -0.04741] | 0.02296 | 136.2 | 2.067 | -61.5 | 6.78 / 4.33 / 4.53 / 7.91 | Inside grip interval; range-selection error |
| 044 | [0.48749, 0.01608, -0.06927] | 0.02482 | 124.9 | 0.024 | -44.5 | 6.33 / 3.59 / 3.79 / 6.45 | Inside grip interval; range-selection error |
| 061 | [0.46590, 0.00688, -0.09738] | 0.01650 | 102.0 | 0.221 | -53.5 | 9.39 / 5.43 / 5.63 / 9.73 | Inside grip interval; range-selection error |
| 100 | [0.50960, 0.00152, -0.14257] | 0.00661 | 44.8 | 0.042 | -79.8 | 10.23 / 4.87 / 5.07 / 9.59 | After grip release; range-selection error |
| 101 | [0.49152, -0.00027, -0.14130] | 0.00970 | 49.7 | 0.011 | -65.0 | 10.65 / 4.56 / 4.76 / 9.76 | After grip release; range-selection error |

All seven selected U3 samples are inside or after the P4 grip interval; none is a pre-grip first-static sample. In these poses the parcel bottom is 44.5–79.8 mm below the box top. The seven samples do not provide an initial-on-box observation.

### D4 and P4 association

- P4 nearest CAD surface distance at `t_e`, p10/p50/p90/max = 239.22/314.02/381.80/664.16 mm; minimum = 202.76 mm; events within the 50 mm association radius = 0/117.
- Per-trial P4 event/held/empty counts for all 101 trials are in `/home/yjw/data/boost/derived/prep_v1/report/diagnostic_D_continue6.md`.
- Actual execution order was U3 checks → U4 → P0 → P3 → P4 → D1–D4. P4 was run before D1–D4; its `held=0` result stopped P1, P5, P6 and P7. The post-U4 static-segment gate list is unavailable because P5 did not run.

#### P4 per-trial held/empty counts

| Trial | Events | Held | Empty |
|---|---:|---:|---:|
| path_wrist_experiment_001 | 1 | 0 | 1 |
| path_wrist_experiment_002 | 1 | 0 | 1 |
| path_wrist_experiment_003 | 1 | 0 | 1 |
| path_wrist_experiment_004 | 2 | 0 | 2 |
| path_wrist_experiment_005 | 1 | 0 | 1 |
| path_wrist_experiment_006 | 1 | 0 | 1 |
| path_wrist_experiment_007 | 1 | 0 | 1 |
| path_wrist_experiment_008 | 1 | 0 | 1 |
| path_wrist_experiment_009 | 1 | 0 | 1 |
| path_wrist_experiment_010 | 4 | 0 | 4 |
| path_wrist_experiment_011 | 1 | 0 | 1 |
| path_wrist_experiment_012 | 1 | 0 | 1 |
| path_wrist_experiment_013 | 1 | 0 | 1 |
| path_wrist_experiment_014 | 1 | 0 | 1 |
| path_wrist_experiment_015 | 1 | 0 | 1 |
| path_wrist_experiment_016 | 1 | 0 | 1 |
| path_wrist_experiment_017 | 1 | 0 | 1 |
| path_wrist_experiment_018 | 1 | 0 | 1 |
| path_wrist_experiment_019 | 1 | 0 | 1 |
| path_wrist_experiment_020 | 1 | 0 | 1 |
| path_wrist_experiment_021 | 1 | 0 | 1 |
| path_wrist_experiment_022 | 3 | 0 | 3 |
| path_wrist_experiment_023 | 2 | 0 | 2 |
| path_wrist_experiment_024 | 1 | 0 | 1 |
| path_wrist_experiment_025 | 1 | 0 | 1 |
| path_wrist_experiment_026 | 1 | 0 | 1 |
| path_wrist_experiment_027 | 1 | 0 | 1 |
| path_wrist_experiment_028 | 1 | 0 | 1 |
| path_wrist_experiment_029 | 5 | 0 | 5 |
| path_wrist_experiment_030 | 1 | 0 | 1 |
| path_wrist_experiment_031 | 1 | 0 | 1 |
| path_wrist_experiment_032 | 1 | 0 | 1 |
| path_wrist_experiment_033 | 1 | 0 | 1 |
| path_wrist_experiment_034 | 1 | 0 | 1 |
| path_wrist_experiment_035 | 1 | 0 | 1 |
| path_wrist_experiment_036 | 1 | 0 | 1 |
| path_wrist_experiment_037 | 1 | 0 | 1 |
| path_wrist_experiment_038 | 1 | 0 | 1 |
| path_wrist_experiment_039 | 1 | 0 | 1 |
| path_wrist_experiment_040 | 1 | 0 | 1 |
| path_wrist_experiment_041 | 1 | 0 | 1 |
| path_wrist_experiment_042 | 1 | 0 | 1 |
| path_wrist_experiment_043 | 1 | 0 | 1 |
| path_wrist_experiment_044 | 1 | 0 | 1 |
| path_wrist_experiment_045 | 1 | 0 | 1 |
| path_wrist_experiment_046 | 3 | 0 | 3 |
| path_wrist_experiment_047 | 1 | 0 | 1 |
| path_wrist_experiment_048 | 1 | 0 | 1 |
| path_wrist_experiment_049 | 2 | 0 | 2 |
| path_wrist_experiment_050 | 1 | 0 | 1 |
| path_wrist_experiment_051 | 1 | 0 | 1 |
| path_wrist_experiment_052 | 1 | 0 | 1 |
| path_wrist_experiment_053 | 1 | 0 | 1 |
| path_wrist_experiment_054 | 1 | 0 | 1 |
| path_wrist_experiment_055 | 1 | 0 | 1 |
| path_wrist_experiment_056 | 1 | 0 | 1 |
| path_wrist_experiment_057 | 1 | 0 | 1 |
| path_wrist_experiment_058 | 3 | 0 | 3 |
| path_wrist_experiment_059 | 1 | 0 | 1 |
| path_wrist_experiment_060 | 1 | 0 | 1 |
| path_wrist_experiment_061 | 1 | 0 | 1 |
| path_wrist_experiment_062 | 1 | 0 | 1 |
| path_wrist_experiment_063 | 1 | 0 | 1 |
| path_wrist_experiment_064 | 1 | 0 | 1 |
| path_wrist_experiment_065 | 1 | 0 | 1 |
| path_wrist_experiment_066 | 1 | 0 | 1 |
| path_wrist_experiment_067 | 1 | 0 | 1 |
| path_wrist_experiment_068 | 1 | 0 | 1 |
| path_wrist_experiment_069 | 1 | 0 | 1 |
| path_wrist_experiment_070 | 1 | 0 | 1 |
| path_wrist_experiment_071 | 1 | 0 | 1 |
| path_wrist_experiment_072 | 1 | 0 | 1 |
| path_wrist_experiment_073 | 1 | 0 | 1 |
| path_wrist_experiment_074 | 1 | 0 | 1 |
| path_wrist_experiment_075 | 1 | 0 | 1 |
| path_wrist_experiment_076 | 1 | 0 | 1 |
| path_wrist_experiment_077 | 1 | 0 | 1 |
| path_wrist_experiment_078 | 1 | 0 | 1 |
| path_wrist_experiment_079 | 1 | 0 | 1 |
| path_wrist_experiment_080 | 1 | 0 | 1 |
| path_wrist_experiment_081 | 1 | 0 | 1 |
| path_wrist_experiment_082 | 1 | 0 | 1 |
| path_wrist_experiment_083 | 1 | 0 | 1 |
| path_wrist_experiment_084 | 1 | 0 | 1 |
| path_wrist_experiment_085 | 1 | 0 | 1 |
| path_wrist_experiment_086 | 1 | 0 | 1 |
| path_wrist_experiment_087 | 1 | 0 | 1 |
| path_wrist_experiment_088 | 1 | 0 | 1 |
| path_wrist_experiment_089 | 1 | 0 | 1 |
| path_wrist_experiment_090 | 1 | 0 | 1 |
| path_wrist_experiment_091 | 1 | 0 | 1 |
| path_wrist_experiment_092 | 1 | 0 | 1 |
| path_wrist_experiment_093 | 1 | 0 | 1 |
| path_wrist_experiment_094 | 1 | 0 | 1 |
| path_wrist_experiment_095 | 1 | 0 | 1 |
| path_wrist_experiment_096 | 1 | 0 | 1 |
| path_wrist_experiment_097 | 1 | 0 | 1 |
| path_wrist_experiment_098 | 1 | 0 | 1 |
| path_wrist_experiment_099 | 1 | 0 | 1 |
| path_wrist_experiment_100 | 1 | 0 | 1 |
| path_wrist_experiment_101 | 1 | 0 | 1 |

### Stage times and resource records

MemoryMax was set to 80% of available RAM for each monitored stage. `systemd-inhibit` was active; `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`; CPU workers ≤4. Maximum PSS is process-tree PSS in bytes.

| Stage/attempt | Wall time (s) | Workers | Maximum PSS (bytes) | Exit |
|---|---:|---:|---:|---:|
| U3 | 7.092 | 1 | 175,140,864 | 3 (gate result; override applied) |
| U3 yaw/IPPE checks | 3.039 | 1 | 222,652,416 | 0 |
| U4 support baseline | 6.260 | 4 | 491,896,832 | 0 |
| P0 manifest | 115.661 | 1 | 195,951,616 | 0 |
| P3 statistics | 1.027 | 1 | 8,680,448 | 0 |
| P4 | 28.588 | 4 | 584,002,560 | 0 |
| D1–D4 serialization attempt 1 | 138.345 | 4 | 2,786,136,064 | 1 |
| D1–D4 serialization attempt 2 | 140.613 | 4 | 2,827,693,056 | 1 |
| D1–D4 final | 168.590 | 4 | 3,003,551,744 | 0 |

### Continue6 commits through D1–D4 diagnostics

- `bfb0789` Record continue6 D1-D4 diagnostics
- `33a36bb` Record continue6 static fit gate diagnostics
- `63b23cd` Reject empty static ranges and record pose gates
- `7ceb435` Use upright head observations in pose pipeline
- `bd3e200` Treat parcel tilt as descriptive in U3 checks
- `438f384` Add saved U3 convention diagnostics

Commit for this report is recorded in repository history. No push was performed.

Push command:

```bash
cd /home/yjw/BOOST && git status -sb && git fetch origin && git log --oneline origin/graph-prep..HEAD && git push origin graph-prep
```

## continue5 — head 180° restoration (stopped at U3 gate)

- Status: U0–U3 completed; U3 upright gate failed, so U4 and U5 were not run. P2 and earlier pipeline results remain unchanged.
- U0: 101 trials, 33,954 head JPEGs, 3,513,342,674 bytes (3.27 GiB); all 1280×480; no read errors, dimension mismatches, or unindexed images. `jpegtran` was available.
- U1: one logical full rotation, 33,954 JPEGs. The first process stopped after 1,028 files when its initial pixel comparison measured 3; resume rotated the remaining 32,926. The completed invocation took 154.51 s with 4 workers. Across 505 round-trip image checks (5 per trial), maximum decoded-pixel difference was 3; 64/101 trials had a sample above the 2-pixel threshold. This did not change JPEG bytes beyond the lossless rotation, and all files match their recorded after hashes.
- U2: 101 upright CSVs, 33,954 frame rows, 20,467 detections. All 20,467 observations solved with `solvePnPGeneric(IPPE_SQUARE)`; position difference p50/p90/max = 1.35e-12 / 4.07e-11 / 2.65e-10 mm; rotation difference = 0 / 1.21e-6 / 7.81e-4°. Gate passed.
- U2 image re-detection: sampled trials 001, 051, 101; 426 of 486 stored detections matched the same frame and tag. Corner difference p50/p90/max = 0 / 1.177 / 5.375 px. The specified p50 ≤ 0.5 px gate passed. The 60 unmatched stored detections are counted by trial in `U2_pose_transform.r1.json`.
- The U2 checks apply `S = diag(-1,-1,1)` in memory to both live `apriltag.csv` and offline poses for comparison; the live file remains unchanged. Of 7,654 live head detections, 7,588 matched an offline detection at the same capture time and tag. Live/offline position difference p50/p90/max = 0 / 0 / 0 mm; rotation difference = 0 / 0 / 2.09e-6°.

### U0 before/after frame samples

| Trial | Before | After |
|---|---|---|
| path_wrist_experiment_001 | [before](../../../data/boost/derived/prep_v1/report/head_rot_check/path_wrist_experiment_001_before.png) | [after](../../../data/boost/derived/prep_v1/report/head_rot_check/path_wrist_experiment_001_after.png) |
| path_wrist_experiment_051 | [before](../../../data/boost/derived/prep_v1/report/head_rot_check/path_wrist_experiment_051_before.png) | [after](../../../data/boost/derived/prep_v1/report/head_rot_check/path_wrist_experiment_051_after.png) |
| path_wrist_experiment_101 | [before](../../../data/boost/derived/prep_v1/report/head_rot_check/path_wrist_experiment_101_before.png) | [after](../../../data/boost/derived/prep_v1/report/head_rot_check/path_wrist_experiment_101_after.png) |

### U3 direction and placement checks

FK used the same interpolated joint state, including waist joints, for `torso_link` and the head camera in both before/after calculations. `T_torso_cam` was unchanged.

| Object | Before observations | Before object +z up fraction | Before object +z z p50/p90/min | After observations | After object +z up fraction | After object +z z p50/p90/min | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| box | 8,780 | 0/8,780 (0%) | -0.0606 / -0.0151 / -0.9827 | 8,780 | 0/8,780 (0%) | -0.9882 / -0.4156 / -0.9998 | **fail** |
| parcel_orange | 11,438 | 0/11,438 (0%) | -0.2609 / 0.0380 / -0.9907 | 11,438 | 0/11,438 (0%) | -0.9311 / -0.7585 / -1.0000 | **fail** |

The U3 threshold is `object +z` z component ≥ cos(20°) in at least 90% of observations. The after fractions are 0% for both objects, so the specified stop condition is met. The U3 values use the direct single-observation tag pose transformed through the configured `T_obj_tag`; they are not fitted `objects_pose.csv` poses.

Parcel initial placement used the earliest `parcel_orange_source=static` row in the existing pre-change `objects_pose.csv` only to choose a timestamp; the reported pose is the nearest direct single-observation pose at that timestamp.

U3 included 20,218 FK-evaluable detections out of 20,467 (box 8,780/8,862; parcel_orange 11,438/11,605); the other 249 had no interpolated state from `StateSeries` at their capture time. The box before/after aggregation was recomputed once to include both orientations; the gate result was unchanged.

| Metric | Before | After | Expected |
|---|---:|---:|---:|
| Parcel first-static trial median xyz (pelvis, m) | [0.7293, 0.5339, -0.1179] | [0.6405, -0.4987, -0.2043] | y < 0 |
| Parcel trials with y < 0 | 1/101 (0.99%) | 94/101 (93.07%) | ≥90% (pass) |
| Parcel pairwise trial distance p90 | 0.5603 m | 0.5602 m | ≤0.30 m (not met) |
| Parcel first-static yaw p50/p90/min/max | 79.34 / 110.30 / -169.38 / 145.63° | -61.64 / 100.66 / -142.96 / 138.44° | record only |
| Box trial-median xyz (pelvis, m) | [0.6893, 0.0416, 0.0161] | [0.5102, -0.0066, -0.1426] | record only |
| Box trial-median distance from overall median p50/p90/max | 8.99 / 17.58 / 24.58 mm | 7.75 / 14.26 / 19.91 mm | p50 ≤20 mm (record only) |
| Box pairwise trial distance p50/p90/max | 13.42 / 23.49 / 43.57 mm | 11.44 / 19.92 / 34.22 mm | record only |
| Box pairwise yaw difference p50/p90/max | 1.05 / 2.70 / 6.18° | 1.20 / 2.76 / 5.25° | record only |

### U3 per-trial first-static parcel and box medians

| Trial | Parcel xyz before (m) | Parcel xyz after (m) | Parcel yaw before/after (°) | Box xyz before (m) | Box xyz after (m) | Box yaw before/after (°) |
|---|---|---|---:|---|---|---:|
| path_wrist_experiment_001 | [0.7171, 0.4785, -0.1081] | [0.6302, -0.4442, -0.1867] | 105.45 / -104.05 | [0.6946, 0.0401, 0.0178] | [0.5090, -0.0029, -0.1467] | 95.05 / -96.51 |
| path_wrist_experiment_002 | [0.6784, 0.4428, -0.1088] | [0.6367, -0.4069, -0.1505] | 108.88 / -80.54 | [0.6925, 0.0416, 0.0140] | [0.5109, -0.0052, -0.1470] | 95.32 / -96.07 |
| path_wrist_experiment_003 | [0.7341, 0.6663, -0.2011] | [0.7418, -0.6205, -0.2234] | 91.92 / -73.50 | [0.6866, 0.0425, 0.0195] | [0.5032, -0.0067, -0.1411] | 96.08 / -98.18 |
| path_wrist_experiment_004 | [0.7304, 0.6512, -0.1612] | [0.6996, -0.6063, -0.2168] | 83.71 / -110.15 | [0.6826, 0.0361, 0.0142] | [0.5039, -0.0014, -0.1406] | 96.25 / -97.05 |
| path_wrist_experiment_005 | [0.7541, 0.5675, -0.0780] | [0.5957, -0.5324, -0.2205] | 93.83 / -99.60 | [0.6876, 0.0432, 0.0197] | [0.5031, -0.0072, -0.1438] | 92.58 / -96.50 |
| path_wrist_experiment_006 | [0.5503, 0.0028, 0.0821] | [0.4614, 0.0309, 0.0041] | 100.40 / -48.81 | [0.6873, 0.0407, 0.0216] | [0.5050, -0.0062, -0.1394] | 94.92 / -97.07 |
| path_wrist_experiment_007 | [0.7403, 0.4969, -0.0625] | [0.5827, -0.4619, -0.2043] | 96.78 / -94.12 | [0.6920, 0.0364, 0.0209] | [0.5066, -0.0005, -0.1443] | 94.49 / -94.62 |
| path_wrist_experiment_008 | [0.7150, 0.5163, -0.1693] | [0.6918, -0.4815, -0.1922] | -70.03 / 107.40 | [0.6963, 0.0383, 0.0204] | [0.5073, -0.0021, -0.1473] | 92.90 / -94.70 |
| path_wrist_experiment_009 | [0.6724, 0.4319, -0.1246] | [0.6537, -0.3976, -0.1429] | -68.71 / 83.57 | [0.6987, 0.0345, 0.0204] | [0.5090, 0.0003, -0.1483] | 96.11 / -95.59 |
| path_wrist_experiment_010 | [0.7033, 0.5058, -0.1820] | [0.7079, -0.4718, -0.1786] | -61.74 / 96.85 | [0.6967, 0.0344, 0.0112] | [0.5157, 0.0029, -0.1489] | 96.04 / -96.07 |
| path_wrist_experiment_011 | [0.7285, 0.5197, -0.1095] | [0.6334, -0.4863, -0.1940] | -65.20 / 67.28 | [0.6867, 0.0324, 0.0173] | [0.5102, 0.0019, -0.1398] | 97.74 / -97.05 |
| path_wrist_experiment_012 | [0.7663, 0.6446, -0.1747] | [0.6924, -0.6111, -0.2401] | -65.93 / 92.45 | [0.6878, 0.0354, 0.0138] | [0.5090, -0.0006, -0.1420] | 95.03 / -96.05 |
| path_wrist_experiment_013 | [0.7622, 0.6356, -0.1867] | [0.7055, -0.6014, -0.2380] | -82.22 / 58.57 | [0.6869, 0.0352, 0.0170] | [0.5067, 0.0007, -0.1403] | 96.00 / -96.54 |
| path_wrist_experiment_014 | [0.7782, 0.6552, -0.1500] | [0.6670, -0.6209, -0.2493] | -89.57 / 64.74 | [0.6880, 0.0390, 0.0187] | [0.5095, -0.0042, -0.1394] | 95.85 / -96.25 |
| path_wrist_experiment_015 | [0.7245, 0.4620, -0.0759] | [0.5997, -0.4282, -0.1870] | -51.38 / 100.66 | [0.6865, 0.0393, 0.0144] | [0.5100, -0.0049, -0.1408] | 95.18 / -96.04 |
| path_wrist_experiment_016 | [0.7600, 0.5938, -0.1424] | [0.6600, -0.5591, -0.2328] | -85.65 / 69.41 | [0.6851, 0.0404, 0.0187] | [0.5073, -0.0054, -0.1385] | 96.75 / -97.56 |
| path_wrist_experiment_017 | [0.5495, 0.0039, 0.0160] | [0.5313, 0.0292, -0.0002] | -98.44 / 110.84 | [0.6893, 0.0426, 0.0157] | [0.5118, -0.0079, -0.1408] | 95.46 / -95.92 |
| path_wrist_experiment_018 | [0.7739, 0.5781, -0.1396] | [0.6570, -0.5439, -0.2440] | -83.36 / 49.21 | [0.6855, 0.0416, 0.0166] | [0.5082, -0.0064, -0.1393] | 96.83 / -97.38 |
| path_wrist_experiment_019 | [0.6828, 0.4133, -0.1346] | [0.6624, -0.3793, -0.1536] | -60.29 / 95.64 | [0.6845, 0.0422, 0.0184] | [0.5080, -0.0066, -0.1372] | 96.07 / -96.50 |
| path_wrist_experiment_020 | [0.7442, 0.4784, -0.0323] | [0.5547, -0.4414, -0.2047] | 125.21 / -73.53 | [0.6956, 0.0629, 0.0250] | [0.5077, -0.0258, -0.1448] | 94.93 / -97.48 |
| path_wrist_experiment_021 | [0.6660, 0.4029, -0.0639] | [0.6031, -0.3664, -0.1300] | 111.62 / -86.72 | [0.6974, 0.0581, 0.0200] | [0.5131, -0.0209, -0.1467] | 97.55 / -99.65 |
| path_wrist_experiment_022 | [0.6400, 0.3694, -0.0753] | [0.6142, -0.3327, -0.1060] | 114.09 / -61.64 | [0.6893, 0.0573, 0.0190] | [0.5097, -0.0208, -0.1413] | 97.05 / -97.89 |
| path_wrist_experiment_023 | [0.7086, 0.5524, -0.1497] | [0.6761, -0.5169, -0.1834] | 88.02 / -122.43 | [0.6922, 0.0489, 0.0150] | [0.5126, -0.0121, -0.1452] | 97.39 / -98.77 |
| path_wrist_experiment_024 | [0.7043, 0.4945, -0.1756] | [0.7033, -0.4591, -0.1803] | 109.03 / -80.61 | [0.6934, 0.0533, 0.0187] | [0.5090, -0.0160, -0.1437] | 96.31 / -98.45 |
| path_wrist_experiment_025 | [0.7512, 0.5342, -0.1152] | [0.6358, -0.5000, -0.2195] | 88.55 / -117.82 | [0.6971, 0.0518, 0.0193] | [0.5137, -0.0147, -0.1469] | 96.52 / -98.83 |
| path_wrist_experiment_026 | [0.7099, 0.5302, -0.1179] | [0.6425, -0.4956, -0.1806] | 96.40 / -111.37 | [0.6972, 0.0526, 0.0172] | [0.5119, -0.0156, -0.1474] | 96.16 / -98.45 |
| path_wrist_experiment_027 | [0.6880, 0.4888, -0.1040] | [0.6349, -0.4518, -0.1590] | 94.39 / -116.44 | [0.6934, 0.0554, 0.0210] | [0.5078, -0.0191, -0.1427] | 95.47 / -97.85 |
| path_wrist_experiment_028 | [0.6810, 0.4408, -0.1224] | [0.6508, -0.4041, -0.1558] | 114.78 / -66.05 | [0.6935, 0.0513, 0.0171] | [0.5098, -0.0142, -0.1457] | 96.41 / -98.33 |
| path_wrist_experiment_029 | [0.7389, 0.6225, -0.1839] | [0.7193, -0.5807, -0.2219] | 73.41 / -138.25 | [0.6977, 0.0540, 0.0186] | [0.5095, -0.0173, -0.1488] | 95.69 / -98.15 |
| path_wrist_experiment_030 | [0.7112, 0.5021, -0.0891] | [0.6129, -0.4673, -0.1785] | 84.25 / -116.33 | [0.6883, 0.0549, 0.0181] | [0.5051, -0.0194, -0.1426] | 96.57 / -98.79 |
| path_wrist_experiment_031 | [0.7145, 0.5295, -0.1178] | [0.6405, -0.4945, -0.1861] | 84.56 / -116.40 | [0.6963, 0.0550, 0.0196] | [0.5083, -0.0180, -0.1464] | 96.49 / -98.60 |
| path_wrist_experiment_032 | [0.7293, 0.5333, -0.1164] | [0.6379, -0.4984, -0.2008] | 85.77 / -115.62 | [0.6968, 0.0518, 0.0189] | [0.5112, -0.0152, -0.1473] | 96.22 / -98.85 |
| path_wrist_experiment_033 | [0.7359, 0.5478, -0.1255] | [0.6463, -0.5130, -0.2079] | 84.98 / -115.29 | [0.6945, 0.0538, 0.0219] | [0.5079, -0.0172, -0.1439] | 94.81 / -98.67 |
| path_wrist_experiment_034 | [0.7150, 0.5356, -0.1171] | [0.6403, -0.5008, -0.1862] | 88.51 / -112.47 | [0.6902, 0.0538, 0.0200] | [0.5080, -0.0174, -0.1406] | 96.00 / -98.72 |
| path_wrist_experiment_035 | [0.7177, 0.5170, -0.1309] | [0.6617, -0.4795, -0.1931] | 78.49 / -135.24 | [0.6960, 0.0512, 0.0158] | [0.5112, -0.0149, -0.1473] | 95.86 / -98.61 |
| path_wrist_experiment_036 | [0.7055, 0.4265, -0.1212] | [0.6454, -0.3929, -0.1748] | 110.54 / -84.03 | [0.6975, 0.0517, 0.0201] | [0.5111, -0.0151, -0.1471] | 95.99 / -98.49 |
| path_wrist_experiment_037 | [0.6802, 0.4029, -0.0738] | [0.6025, -0.3669, -0.1481] | 106.64 / -70.61 | [0.6921, 0.0527, 0.0181] | [0.5117, -0.0156, -0.1429] | 95.54 / -97.63 |
| path_wrist_experiment_038 | [0.7243, 0.4202, -0.0420] | [0.5634, -0.3852, -0.1863] | 116.34 / -69.92 | [0.6929, 0.0551, 0.0150] | [0.5146, -0.0177, -0.1459] | 95.08 / -97.86 |
| path_wrist_experiment_039 | [0.6832, 0.4246, -0.1186] | [0.6477, -0.3886, -0.1559] | 104.10 / -84.69 | [0.6924, 0.0507, 0.0169] | [0.5115, -0.0148, -0.1436] | 96.53 / -98.00 |
| path_wrist_experiment_040 | [0.7785, 0.5137, -0.0235] | [0.5391, -0.4788, -0.2367] | 111.73 / -76.82 | [0.6962, 0.0558, 0.0213] | [0.5131, -0.0197, -0.1455] | 96.50 / -98.07 |
| path_wrist_experiment_041 | [0.7620, 0.6226, -0.1313] | [0.6482, -0.5869, -0.2361] | 72.04 / -124.51 | [0.6981, 0.0566, 0.0209] | [0.5139, -0.0200, -0.1459] | 97.31 / -99.26 |
| path_wrist_experiment_042 | [0.7503, 0.6518, -0.2513] | [0.7736, -0.6131, -0.2384] | 89.50 / -109.81 | [0.6915, 0.0539, 0.0188] | [0.5114, -0.0167, -0.1429] | 96.55 / -98.04 |
| path_wrist_experiment_043 | [0.5592, 0.0340, 0.1163] | [0.4282, 0.0001, 0.0004] | 89.53 / -87.77 | [0.6874, 0.0472, 0.0173] | [0.5093, -0.0126, -0.1398] | 97.86 / -99.84 |
| path_wrist_experiment_044 | [0.5103, 0.0802, 0.0552] | [0.4944, -0.0461, 0.0402] | 79.34 / -73.50 | [0.6907, 0.0494, 0.0197] | [0.5077, -0.0137, -0.1417] | 94.62 / -97.12 |
| path_wrist_experiment_045 | [0.6544, 0.3717, -0.1176] | [0.6502, -0.3373, -0.1222] | 103.60 / -79.08 | [0.6964, 0.0433, 0.0188] | [0.5062, -0.0069, -0.1481] | 96.04 / -97.83 |
| path_wrist_experiment_046 | [0.7106, 0.5113, -0.1387] | [0.6626, -0.4765, -0.1837] | 97.37 / -100.79 | [0.6945, 0.0474, 0.0161] | [0.5085, -0.0103, -0.1472] | 94.03 / -96.10 |
| path_wrist_experiment_047 | [0.6591, 0.4267, -0.1833] | [0.7134, -0.3928, -0.1373] | 95.57 / -100.11 | [0.6851, 0.0424, 0.0137] | [0.5077, -0.0071, -0.1421] | 95.10 / -96.83 |
| path_wrist_experiment_048 | [0.7285, 0.5443, -0.1188] | [0.6518, -0.5062, -0.2024] | 96.35 / -100.87 | [0.6834, 0.0458, 0.0189] | [0.5022, -0.0099, -0.1399] | 94.48 / -97.31 |
| path_wrist_experiment_049 | [0.7215, 0.6125, -0.2151] | [0.7373, -0.5776, -0.2047] | 85.71 / -112.09 | [0.6820, 0.0407, 0.0153] | [0.5055, -0.0062, -0.1374] | 96.58 / -98.17 |
| path_wrist_experiment_050 | [0.6859, 0.5192, -0.1980] | [0.7249, -0.4856, -0.1637] | 97.22 / -103.94 | [0.6839, 0.0439, 0.0160] | [0.5054, -0.0080, -0.1395] | 95.47 / -98.00 |
| path_wrist_experiment_051 | [0.7308, 0.4748, -0.0886] | [0.6097, -0.4404, -0.1972] | 110.30 / -94.22 | [0.6888, 0.0454, 0.0278] | [0.5009, -0.0093, -0.1400] | 94.40 / -96.76 |
| path_wrist_experiment_052 | [0.7002, 0.4705, -0.1154] | [0.6398, -0.4354, -0.1717] | 97.97 / -104.43 | [0.6887, 0.0425, 0.0199] | [0.5037, -0.0078, -0.1406] | 92.17 / -95.36 |
| path_wrist_experiment_053 | [0.7066, 0.5219, -0.1869] | [0.7099, -0.4870, -0.1871] | 104.44 / -75.45 | [0.6999, 0.0465, 0.0206] | [0.5075, -0.0096, -0.1492] | 94.43 / -96.80 |
| path_wrist_experiment_054 | [0.7293, 0.5971, -0.1965] | [0.7170, -0.5622, -0.2100] | 99.42 / -82.22 | [0.6880, 0.0430, 0.0226] | [0.5025, -0.0081, -0.1415] | 93.79 / -97.26 |
| path_wrist_experiment_055 | [0.6298, 0.3788, -0.1571] | [0.6898, -0.3442, -0.1069] | 107.16 / -58.55 | [0.6848, 0.0396, 0.0121] | [0.5062, -0.0035, -0.1439] | 94.29 / -95.82 |
| path_wrist_experiment_056 | [0.7081, 0.5643, -0.1954] | [0.7193, -0.5291, -0.1878] | 97.53 / -100.90 | [0.6822, 0.0397, 0.0138] | [0.5056, -0.0052, -0.1394] | 94.78 / -96.54 |
| path_wrist_experiment_057 | [0.7138, 0.5301, -0.1663] | [0.6885, -0.4943, -0.1919] | 107.94 / -78.53 | [0.6890, 0.0458, 0.0198] | [0.5053, -0.0099, -0.1420] | 95.04 / -96.62 |
| path_wrist_experiment_058 | [0.7201, 0.6734, -0.2472] | [0.7850, -0.6301, -0.2123] | 92.56 / -102.46 | [0.6803, 0.0379, 0.0160] | [0.5019, -0.0030, -0.1380] | 92.94 / -95.28 |
| path_wrist_experiment_059 | [0.7018, 0.5860, -0.1986] | [0.7225, -0.5505, -0.1850] | 87.44 / -110.15 | [0.6941, 0.0421, 0.0168] | [0.5121, -0.0044, -0.1440] | 95.61 / -97.31 |
| path_wrist_experiment_060 | [0.7950, 0.5974, -0.1146] | [0.6275, -0.5622, -0.2652] | -75.97 / 43.53 | [0.6906, 0.0425, 0.0148] | [0.5108, -0.0073, -0.1439] | 97.39 / -97.79 |
| path_wrist_experiment_061 | [0.5529, -0.0034, 0.0459] | [0.5007, 0.0364, -0.0005] | -77.93 / 112.23 | [0.6873, 0.0416, 0.0170] | [0.5086, -0.0064, -0.1403] | 95.81 / -97.42 |
| path_wrist_experiment_062 | [0.6686, 0.3552, -0.1590] | [0.6887, -0.3217, -0.1413] | -70.80 / 105.41 | [0.6893, 0.0375, 0.0120] | [0.5118, -0.0030, -0.1436] | 94.96 / -96.20 |
| path_wrist_experiment_063 | [0.7166, 0.5224, -0.1432] | [0.6655, -0.4875, -0.1909] | -76.51 / 52.17 | [0.6872, 0.0403, -0.0015] | [0.5231, -0.0045, -0.1446] | 94.57 / -96.00 |
| path_wrist_experiment_064 | [0.7715, 0.5285, -0.0292] | [0.5469, -0.4949, -0.2292] | -101.57 / 54.05 | [0.6889, 0.0345, 0.0137] | [0.5120, 0.0007, -0.1426] | 95.39 / -96.85 |
| path_wrist_experiment_065 | [0.7553, 0.5810, -0.0986] | [0.6179, -0.5469, -0.2215] | -53.97 / 127.92 | [0.6899, 0.0312, 0.0237] | [0.5055, 0.0026, -0.1370] | 95.40 / -95.33 |
| path_wrist_experiment_066 | [0.7424, 0.5618, -0.0686] | [0.5896, -0.5279, -0.2048] | -68.50 / 100.91 | [0.6854, 0.0294, 0.0210] | [0.5079, 0.0042, -0.1351] | 95.40 / -95.55 |
| path_wrist_experiment_067 | [0.7657, 0.5698, -0.1311] | [0.6480, -0.5350, -0.2376] | -126.95 / 21.19 | [0.6864, 0.0333, 0.0146] | [0.5102, 0.0017, -0.1401] | 95.73 / -95.50 |
| path_wrist_experiment_068 | [0.7384, 0.6051, -0.1798] | [0.7011, -0.5707, -0.2143] | 107.93 / -42.24 | [0.6824, 0.0350, 0.0166] | [0.5077, 0.0006, -0.1389] | 96.24 / -96.70 |
| path_wrist_experiment_069 | [0.7567, 0.5990, -0.1619] | [0.6801, -0.5645, -0.2316] | 144.26 / -19.16 | [0.6879, 0.0291, 0.0094] | [0.5127, 0.0059, -0.1442] | 96.68 / -96.03 |
| path_wrist_experiment_070 | [0.7303, 0.5660, -0.1422] | [0.6628, -0.5309, -0.2052] | 115.55 / -53.78 | [0.6848, 0.0279, 0.0084] | [0.5138, 0.0077, -0.1409] | 94.91 / -94.65 |
| path_wrist_experiment_071 | [0.7094, 0.4565, -0.1180] | [0.6429, -0.4227, -0.1775] | -137.32 / 14.79 | [0.6895, 0.0289, 0.0148] | [0.5109, 0.0051, -0.1411] | 95.73 / -94.59 |
| path_wrist_experiment_072 | [0.7465, 0.5531, -0.1366] | [0.6550, -0.5187, -0.2211] | -94.67 / 49.90 | [0.6805, 0.0430, 0.0145] | [0.5091, -0.0057, -0.1372] | 97.26 / -97.99 |
| path_wrist_experiment_073 | [0.7505, 0.5676, -0.0591] | [0.5798, -0.5336, -0.2120] | -82.65 / 88.57 | [0.6902, 0.0407, 0.0161] | [0.5109, -0.0058, -0.1422] | 93.81 / -95.12 |
| path_wrist_experiment_074 | [0.7469, 0.5345, -0.1094] | [0.6293, -0.4989, -0.2174] | -97.43 / 44.00 | [0.6936, 0.0385, 0.0114] | [0.5144, -0.0024, -0.1465] | 94.67 / -95.57 |
| path_wrist_experiment_075 | [0.7529, 0.5414, -0.1103] | [0.6293, -0.5066, -0.2231] | -110.45 / 46.36 | [0.6904, 0.0401, 0.0129] | [0.5125, -0.0050, -0.1460] | 94.70 / -95.52 |
| path_wrist_experiment_076 | [0.7679, 0.5823, -0.1018] | [0.6212, -0.5484, -0.2330] | -97.22 / 56.67 | [0.6908, 0.0383, 0.0105] | [0.5140, -0.0031, -0.1452] | 96.31 / -96.95 |
| path_wrist_experiment_077 | [0.7666, 0.6242, -0.1232] | [0.6399, -0.5899, -0.2388] | -110.81 / 45.76 | [0.6955, 0.0414, 0.0128] | [0.5139, -0.0039, -0.1475] | 95.62 / -95.86 |
| path_wrist_experiment_078 | [0.6933, 0.4317, -0.0602] | [0.5861, -0.3968, -0.1577] | -99.16 / 16.84 | [0.6855, 0.0390, 0.0093] | [0.5115, -0.0039, -0.1423] | 94.62 / -95.36 |
| path_wrist_experiment_079 | [0.7578, 0.6015, -0.1165] | [0.6330, -0.5664, -0.2299] | -125.95 / 34.23 | [0.6943, 0.0378, -0.0010] | [0.5223, -0.0014, -0.1514] | 95.18 / -95.29 |
| path_wrist_experiment_080 | [0.7422, 0.6130, -0.1476] | [0.6664, -0.5781, -0.2173] | -133.54 / 25.52 | [0.6837, 0.0433, 0.0052] | [0.5171, -0.0077, -0.1406] | 96.76 / -98.11 |
| path_wrist_experiment_081 | [0.7297, 0.5897, -0.1325] | [0.6688, -0.5490, -0.2082] | 145.63 / -53.74 | [0.6901, 0.0431, 0.0072] | [0.5182, -0.0078, -0.1448] | 96.52 / -96.90 |
| path_wrist_experiment_082 | [0.7526, 0.5610, -0.0779] | [0.5967, -0.5268, -0.2171] | 73.71 / -131.38 | [0.6816, 0.0397, 0.0081] | [0.5137, -0.0055, -0.1405] | 96.03 / -97.74 |
| path_wrist_experiment_083 | [0.7522, 0.6091, -0.1076] | [0.6254, -0.5740, -0.2232] | -55.75 / 138.44 | [0.6873, 0.0359, -0.0009] | [0.5201, -0.0012, -0.1456] | 95.50 / -97.37 |
| path_wrist_experiment_084 | [0.7659, 0.5614, -0.0997] | [0.6153, -0.5263, -0.2358] | -54.90 / 131.56 | [0.6910, 0.0361, -0.0028] | [0.5258, 0.0006, -0.1472] | 95.19 / -96.98 |
| path_wrist_experiment_085 | [0.7667, 0.5625, -0.1380] | [0.6530, -0.5271, -0.2417] | -63.57 / 89.57 | [0.6917, 0.0336, -0.0070] | [0.5275, 0.0012, -0.1486] | 95.79 / -96.56 |
| path_wrist_experiment_086 | [0.7497, 0.5375, -0.1213] | [0.6382, -0.5024, -0.2226] | -169.38 / 4.74 | [0.6858, 0.0337, 0.0008] | [0.5225, 0.0008, -0.1422] | 94.51 / -95.87 |
| path_wrist_experiment_087 | [0.7481, 0.6385, -0.1281] | [0.6471, -0.6044, -0.2192] | -75.54 / 101.19 | [0.6814, 0.0337, 0.0021] | [0.5213, 0.0008, -0.1389] | 95.41 / -96.81 |
| path_wrist_experiment_088 | [0.7424, 0.5602, -0.0789] | [0.5975, -0.5249, -0.2103] | -73.56 / 93.33 | [0.6886, 0.0414, -0.0055] | [0.5231, -0.0077, -0.1496] | 95.00 / -96.16 |
| path_wrist_experiment_089 | [0.7192, 0.4876, -0.0796] | [0.6013, -0.4527, -0.1868] | -52.95 / 70.24 | [0.6904, 0.0476, 0.0011] | [0.5247, -0.0099, -0.1458] | 95.24 / -96.39 |
| path_wrist_experiment_090 | [0.7448, 0.5339, -0.1255] | [0.6454, -0.4987, -0.2173] | 94.36 / -96.86 | [0.6841, 0.0453, 0.0059] | [0.5160, -0.0099, -0.1412] | 95.31 / -96.56 |
| path_wrist_experiment_091 | [0.7349, 0.5285, -0.1102] | [0.6326, -0.4923, -0.2062] | 94.68 / -112.97 | [0.6823, 0.0435, 0.0053] | [0.5172, -0.0078, -0.1387] | 96.30 / -97.23 |
| path_wrist_experiment_092 | [0.7706, 0.5845, -0.1049] | [0.6228, -0.5514, -0.2357] | 68.93 / -132.03 | [0.6884, 0.0440, 0.0113] | [0.5137, -0.0081, -0.1417] | 95.43 / -96.18 |
| path_wrist_experiment_093 | [0.7664, 0.6230, -0.1537] | [0.6704, -0.5877, -0.2419] | 84.13 / -122.44 | [0.6829, 0.0415, 0.0151] | [0.5076, -0.0061, -0.1387] | 94.72 / -96.56 |
| path_wrist_experiment_094 | [0.7463, 0.5691, -0.0601] | [0.5800, -0.5348, -0.2086] | 54.83 / -142.96 | [0.6863, 0.0402, 0.0179] | [0.5097, -0.0061, -0.1362] | 95.12 / -96.22 |
| path_wrist_experiment_095 | [0.7829, 0.6193, -0.1141] | [0.6280, -0.5851, -0.2530] | -100.16 / 57.74 | [0.6907, 0.0357, 0.0164] | [0.5098, -0.0019, -0.1441] | 94.64 / -96.92 |
| path_wrist_experiment_096 | [0.7831, 0.6287, -0.1270] | [0.6415, -0.5939, -0.2550] | -100.80 / 57.67 | [0.6877, 0.0419, 0.0139] | [0.5097, -0.0070, -0.1426] | 95.31 / -96.61 |
| path_wrist_experiment_097 | [0.7702, 0.5962, -0.0841] | [0.6009, -0.5612, -0.2365] | -110.16 / 45.97 | [0.6841, 0.0410, 0.0103] | [0.5112, -0.0059, -0.1405] | 95.42 / -97.68 |
| path_wrist_experiment_098 | [0.5725, 0.0323, 0.0230] | [0.5202, 0.0040, -0.0235] | -86.72 / 88.75 | [0.6803, 0.0408, 0.0170] | [0.5102, -0.0068, -0.1329] | 97.39 / -98.63 |
| path_wrist_experiment_099 | [0.4566, 0.0895, 0.0971] | [0.4592, -0.0564, 0.0976] | -105.93 / 101.57 | [0.6860, 0.0421, 0.0122] | [0.5139, -0.0080, -0.1393] | 98.35 / -97.13 |
| path_wrist_experiment_100 | [0.5573, 0.0018, 0.0236] | [0.5203, 0.0303, -0.0090] | -77.35 / 92.72 | [0.6903, 0.0389, 0.0122] | [0.5137, -0.0042, -0.1455] | 93.80 / -95.58 |
| path_wrist_experiment_101 | [0.5827, 0.0302, 0.0433] | [0.4953, 0.0045, -0.0335] | -87.76 / 82.26 | [0.6905, 0.0415, 0.0137] | [0.5141, -0.0072, -0.1406] | 93.05 / -98.05 |

The full U3 before/after check took 8.11 s (1 worker; peak monitored PSS 152,107,008 bytes). U2 took 71.58 s (1 worker; peak monitored PSS 233,220,096 bytes). No P0, P1, P4, P5, P6, or P7 rerun was started. D1–D4 and U4 remain uncomputed in this continue5 run because the U3 upright gate failed.

Remaining issue: the object-frame +z direction after the specified image/camera transform is nearly vertical but negative in the pelvis frame for the direct observations, while the gate requires positive vertical alignment. Review the gate's object/tag-frame convention before authorizing continuation.

Future recording note: live capture would need `rotation: 180` in Thor teleimager `dex1_cam_nature_head_stereo.yaml` and corresponding live tracker crop/intrinsic changes; the user decides whether to make that change.

## 진단 D (현재 prep_v1, 코드 변경 전)

- 입력: data.csv, objects_pose.csv, object_fit.json, apriltag_head_offline.csv; trials=101, 재사용 delta=-55.0 ms.
- D1 물체 pose는 `objects_pose.csv`의 `{object}_source` 값이다. t_c/t_e는 가장 가까운 출력 행, 구간 최소값은 t_c ≤ t ≤ t_r의 valid 행을 사용했다. 그립 중심은 전체 FK에서 Dex1 finger link 원점의 중점 c_right이고, 표면 거리는 원 CAD triangle mesh까지 계산했다.

### D1 오른손 grip 구간 parcel/box 거리

#### box

| 시점 | event 수 | 표면 거리 p10/p50/p90/max (m) | 원점 거리 p10/p50/p90/max (m) |
|---|---:|---:|---:|
| t_c | 117 | 0.4506 / 0.5310 / 0.5925 / 0.6324 | 0.5062 / 0.5804 / 0.6428 / 0.6797 |
| t_e | 114 | 0.4618 / 0.5291 / 0.5793 / 0.6300 | 0.5070 / 0.5781 / 0.6353 / 0.6771 |
| t_c–t_r 표면 최소 시점 | 117 | 0.3322 / 0.3821 / 0.4362 / 0.5230 | 0.4162 / 0.4653 / 0.5122 / 0.5740 |

| trial | event | t_c / t_e / t_r (ns) | t_c 표면/원점, source | t_e 표면/원점, source | interval min time (ns) | min 표면/원점, source |
|---|---:|---|---|---|---:|---|
| path_wrist_experiment_001 | 0 | 87655582558190 / 87655782558190 / 87658742592367 | 0.5106/0.5572, static (row Δ +0.0 ms) | 0.4868/0.5326, static (row Δ -20.0 ms) | 87656722550330 | 0.4079/0.4778, static |
| path_wrist_experiment_002 | 0 | 87671463803528 / 87671663803528 / 87678083690630 | 0.4799/0.5199, motion (row Δ +0.0 ms) | 0.4757/0.5159, motion (row Δ +2.2 ms) | 87674643114477 | 0.3682/0.4826, motion |
| path_wrist_experiment_003 | 0 | 87691722301658 / 87691922301658 / 87695222546608 | 0.5610/0.6135, static (row Δ +0.0 ms) | 0.5487/0.6003, static (row Δ +20.0 ms) | 87692883347641 | 0.3999/0.4653, static |
| path_wrist_experiment_004 | 0 | 87707042537374 / 87707242537374 / 87708882396947 | 0.5261/0.5814, static (row Δ +0.0 ms) | 0.5153/0.5705, static (row Δ -19.9 ms) | 87708482660576 | 0.3934/0.4725, static |
| path_wrist_experiment_004 | 1 | 87711182596159 / 87711382596159 / 87717062050237 | 0.4478/0.5013, static (row Δ +0.0 ms) | 0.4513/0.5060, static (row Δ -0.0 ms) | 87713283341033 | 0.3401/0.4222, static |
| path_wrist_experiment_005 | 0 | 87733161656833 / 87733361656833 / 87736402831796 | 0.5452/0.5858, motion (row Δ +0.0 ms) | 0.5371/0.5785, motion (row Δ +0.6 ms) | 87734322932527 | 0.4012/0.4671, motion |
| path_wrist_experiment_006 | 0 | 87748822245231 / 87749022245231 / 87753342749534 | 0.6324/0.6794, static (row Δ +0.0 ms) | 0.5839/0.6324, static (row Δ +0.5 ms) | 87750503042153 | 0.4620/0.5228, static |
| path_wrist_experiment_007 | 0 | 87768022601378 / 87768222601378 / 87773683177937 | 0.4315/0.5822, motion (row Δ +0.0 ms) | 0.5137/0.5578, motion (row Δ +0.8 ms) | 87768842731647 | 0.3877/0.5240, motion |
| path_wrist_experiment_008 | 0 | 87811082398527 / 87811282398527 / 87815862152804 | 0.4955/0.5385, static (row Δ +0.0 ms) | 0.4809/0.5201, static (row Δ +0.1 ms) | 87812682369509 | 0.3352/0.4766, motion |
| path_wrist_experiment_009 | 0 | 87829042330715 / 87829242330715 / 87834383899583 | 0.4790/0.5108, motion (row Δ +0.0 ms) | 0.4720/0.5035, motion (row Δ -0.0 ms) | 87832443407145 | 0.3848/0.5027, motion |
| path_wrist_experiment_010 | 0 | 87847244057157 / 87847503223069 / 87848583378458 | 0.4570/0.4989, static (row Δ +0.0 ms) | 0.4566/0.4989, static (row Δ -0.3 ms) | 87848583378458 | 0.4344/0.4745, static |
| path_wrist_experiment_010 | 1 | 87850563216512 / 87850763216512 / 87851923004132 | 0.4429/0.4859, static (row Δ +0.0 ms) | 0.4444/0.4878, static (row Δ -20.1 ms) | 87851722908765 | 0.4389/0.4829, static |
| path_wrist_experiment_010 | 2 | 87853743230763 / — / 87854982523347 | 0.4234/0.4688, static (row Δ +0.0 ms) | — | 87854803138010 | 0.3759/0.4234, static |
| path_wrist_experiment_010 | 3 | 87857403488833 / — / 87859002948295 | 0.4582/0.5085, static (row Δ +0.0 ms) | — | 87857962394421 | 0.4302/0.4770, static |
| path_wrist_experiment_011 | 0 | 87869202460659 / 87869402460659 / 87874082785444 | 0.4943/0.5386, static (row Δ +0.0 ms) | 0.4714/0.5159, static (row Δ +0.0 ms) | 87870602513307 | 0.3778/0.4395, static |
| path_wrist_experiment_012 | 0 | 87889802225084 / 87890002225084 / 87895022544124 | 0.4964/0.5464, motion (row Δ +0.0 ms) | 0.4952/0.5455, motion (row Δ +0.3 ms) | 87891562521372 | 0.3810/0.4363, static |
| path_wrist_experiment_013 | 0 | 87907322820197 / 87907522820197 / 87911622495580 | 0.5122/0.5671, static (row Δ +0.0 ms) | 0.5097/0.5644, static (row Δ +0.1 ms) | 87909022381916 | 0.3891/0.4641, static |
| path_wrist_experiment_014 | 0 | 87924362261241 / 87924562261241 / 87928903260852 | 0.5962/0.6487, static (row Δ +0.0 ms) | 0.5785/0.6326, static (row Δ +0.0 ms) | 87926122374869 | 0.3799/0.4501, static |
| path_wrist_experiment_015 | 0 | 87947243159338 / 87947443159338 / 87951283142729 | 0.5386/0.5843, static (row Δ +0.0 ms) | 0.5212/0.5672, static (row Δ -0.4 ms) | 87948702865663 | 0.3871/0.4491, static |
| path_wrist_experiment_016 | 0 | 87978682561295 / 87978882561295 / 87982242777789 | 0.5222/0.5734, static (row Δ +0.0 ms) | 0.5196/0.5714, static (row Δ +20.0 ms) | 87979883075849 | 0.3779/0.4374, static |
| path_wrist_experiment_017 | 0 | 87995422982978 / 87995622982978 / 88000182452053 | 0.5676/0.6200, static (row Δ +0.0 ms) | 0.5562/0.6073, static (row Δ -19.4 ms) | 87998702037169 | 0.3208/0.4564, motion |
| path_wrist_experiment_018 | 0 | 88013763552566 / 88013963552566 / 88016603126556 | 0.5222/0.5787, static (row Δ +0.0 ms) | 0.4750/0.5347, static (row Δ +19.6 ms) | 88014582517657 | 0.3779/0.4472, static |
| path_wrist_experiment_019 | 0 | 88029042901991 / 88029242901991 / 88033902433220 | 0.4603/0.5081, motion (row Δ +0.0 ms) | 0.4621/0.5104, motion (row Δ -0.3 ms) | 88033902432581 | 0.2729/0.4254, static |
| path_wrist_experiment_020 | 0 | 85787163867569 / 85787363867569 / 85790824049015 | 0.6137/0.6562, motion (row Δ +0.0 ms) | 0.6276/0.6658, static (row Δ +19.8 ms) | 85789704265661 | 0.3747/0.4926, motion |
| path_wrist_experiment_021 | 0 | 85809164155634 / 85809364155634 / 85812743415978 | 0.5617/0.6028, static (row Δ +0.0 ms) | 0.5579/0.5977, static (row Δ +19.8 ms) | 85811343817991 | 0.4488/0.4912, motion |
| path_wrist_experiment_022 | 0 | 85827723713201 / 85827923713201 / 85829203757450 | 0.5002/0.5334, motion (row Δ +0.0 ms) | 0.4856/0.5240, static (row Δ +0.2 ms) | 85827804721512 | 0.4798/0.5183, motion |
| path_wrist_experiment_022 | 1 | 85831265820436 / 85831465820436 / 85833123810558 | 0.4622/0.5034, static (row Δ +0.0 ms) | 0.4617/0.5031, static (row Δ -21.1 ms) | 85831943727644 | 0.4554/0.5027, static |
| path_wrist_experiment_022 | 2 | 85835483617024 / 85835683617024 / 85839804272598 | 0.4450/0.4924, static (row Δ +0.0 ms) | 0.4440/0.4907, static (row Δ +1.0 ms) | 85838783569492 | 0.3384/0.4525, motion |
| path_wrist_experiment_023 | 0 | 85854304595682 / 85854504595682 / 85856923727382 | 0.5368/0.5811, static (row Δ +0.0 ms) | 0.5375/0.5817, static (row Δ -0.8 ms) | 85856383768117 | 0.4511/0.5221, static |
| path_wrist_experiment_023 | 1 | 85860664169781 / 85860864169781 / 85864463776391 | 0.4740/0.5176, static (row Δ +0.0 ms) | 0.4775/0.5206, static (row Δ +19.4 ms) | 85862303914288 | 0.4324/0.4956, static |
| path_wrist_experiment_024 | 0 | 85879763532593 / 85879963532593 / 85882984229089 | 0.5018/0.5518, motion (row Δ +0.0 ms) | 0.4970/0.5468, motion (row Δ +0.5 ms) | 85881143625092 | 0.3902/0.5133, motion |
| path_wrist_experiment_025 | 0 | 85897383867467 / 85897583867467 / 85901143285915 | 0.6272/0.6748, motion (row Δ +0.0 ms) | 0.6158/0.6633, static (row Δ -0.6 ms) | 85899783245822 | 0.3681/0.4716, motion |
| path_wrist_experiment_026 | 0 | 85914184229486 / 85914384229486 / 85917144018710 | 0.5503/0.5952, static (row Δ +0.0 ms) | 0.5497/0.5949, static (row Δ +0.1 ms) | 85915963536123 | 0.3701/0.4923, motion |
| path_wrist_experiment_027 | 0 | 85930523917354 / 85930723917354 / 85933883782139 | 0.5544/0.6035, static (row Δ +0.0 ms) | 0.5569/0.6070, static (row Δ +19.8 ms) | 85932504731149 | 0.4282/0.5115, motion |
| path_wrist_experiment_028 | 0 | 85948104206779 / 85948304206779 / 85950984288771 | 0.5242/0.5681, static (row Δ +0.0 ms) | 0.5222/0.5668, static (row Δ -0.3 ms) | 85950263472834 | 0.4287/0.4873, motion |
| path_wrist_experiment_029 | 0 | 85963903720504 / 85964103720504 / 85965523536262 | 0.5398/0.5886, motion (row Δ +0.0 ms) | 0.5452/0.5939, motion (row Δ +0.7 ms) | 85964924108446 | 0.4902/0.5716, motion |
| path_wrist_experiment_029 | 1 | 85968123442558 / 85968323442558 / 85970124557873 | 0.5442/0.5989, motion (row Δ +0.0 ms) | 0.5432/0.5980, motion (row Δ +21.0 ms) | 85969884360358 | 0.4576/0.5365, motion |
| path_wrist_experiment_029 | 2 | 85975643955195 / 85975843955195 / 85977904343499 | 0.4902/0.5379, motion (row Δ +0.0 ms) | 0.4901/0.5379, motion (row Δ -0.3 ms) | 85977543601090 | 0.4205/0.4880, motion |
| path_wrist_experiment_029 | 3 | 85980443900832 / 85980643900832 / 85982543745388 | 0.4832/0.5289, motion (row Δ +0.0 ms) | 0.4800/0.5249, motion (row Δ -0.1 ms) | 85981523661057 | 0.4190/0.4812, motion |
| path_wrist_experiment_029 | 4 | 85984844151614 / 85985044151614 / 85987564224091 | 0.4452/0.4838, motion (row Δ +0.0 ms) | 0.4428/0.4819, motion (row Δ -0.3 ms) | 85986444207961 | 0.3578/0.4850, motion |
| path_wrist_experiment_030 | 0 | 85999264759147 / 85999464759147 / 86002784380387 | 0.5366/0.5818, static (row Δ +0.0 ms) | 0.5352/0.5805, static (row Δ -0.7 ms) | 86002784380387 | 0.4268/0.4567, static |
| path_wrist_experiment_031 | 0 | 86017884227695 / 86018084227695 / 86020784088995 | 0.4628/0.5997, motion (row Δ +0.0 ms) | 0.5374/0.5831, static (row Δ +0.7 ms) | 86019644155782 | 0.3203/0.4475, motion |
| path_wrist_experiment_032 | 0 | 86034104408591 / 86034304408591 / 86036964342721 | 0.5362/0.5804, static (row Δ +0.0 ms) | 0.5201/0.5687, motion (row Δ +0.1 ms) | 86034805089172 | 0.4172/0.5403, motion |
| path_wrist_experiment_033 | 0 | 86048904926527 / 86049104926527 / 86051704683596 | 0.5516/0.5980, static (row Δ +0.0 ms) | 0.5482/0.5945, static (row Δ -0.2 ms) | 86050883573139 | 0.3361/0.4629, motion |
| path_wrist_experiment_034 | 0 | 86064083295476 / 86064283295476 / 86067763931792 | 0.5398/0.5885, static (row Δ +0.0 ms) | 0.5369/0.5856, static (row Δ -0.0 ms) | 86066283921192 | 0.3254/0.4593, motion |
| path_wrist_experiment_035 | 0 | 86080043973533 / 86080243973533 / 86083363833505 | 0.5064/0.5504, static (row Δ +0.0 ms) | 0.5056/0.5498, static (row Δ -0.2 ms) | 86081643821005 | 0.3864/0.5075, motion |
| path_wrist_experiment_036 | 0 | 86098323814371 / 86098523814371 / 86101084211183 | 0.5333/0.5714, static (row Δ +0.0 ms) | 0.5138/0.5560, motion (row Δ +0.3 ms) | 86099343041779 | 0.3974/0.5255, motion |
| path_wrist_experiment_037 | 0 | 86113683721934 / 86113883721934 / 86116604332713 | 0.5332/0.5734, static (row Δ +0.0 ms) | 0.5340/0.5748, static (row Δ +20.0 ms) | 86115243994031 | 0.4085/0.4715, motion |
| path_wrist_experiment_038 | 0 | 86129803758763 / 86130003758763 / 86133444124229 | 0.5131/0.6005, motion (row Δ +0.0 ms) | 0.5027/0.6010, motion (row Δ +0.1 ms) | 86131343931029 | 0.3931/0.5132, motion |
| path_wrist_experiment_039 | 0 | 86144504586638 / 86144704586638 / 86147803482654 | 0.5303/0.5708, static (row Δ +0.0 ms) | 0.5350/0.5690, motion (row Δ +19.1 ms) | 86147703849381 | 0.3872/0.4197, static |
| path_wrist_experiment_040 | 0 | 86161023878293 / 86161223878293 / 86164083483075 | 0.6157/0.6539, motion (row Δ +0.0 ms) | 0.6300/0.6656, motion (row Δ -19.7 ms) | 86162943733590 | 0.3630/0.4857, motion |
| path_wrist_experiment_041 | 0 | 86176564261401 / 86176764261401 / 86178923911673 | 0.5937/0.6393, static (row Δ +0.0 ms) | 0.5902/0.6363, static (row Δ +19.6 ms) | 86177744677664 | 0.4336/0.4779, motion |
| path_wrist_experiment_042 | 0 | 86191523660980 / 86191723660980 / 86194503920192 | 0.5113/0.5611, static (row Δ +0.0 ms) | 0.5075/0.5579, static (row Δ -19.5 ms) | 86192343796358 | 0.3546/0.4921, motion |
| path_wrist_experiment_043 | 0 | 86207544095403 / 86207744095403 / 86211123655079 | 0.5526/0.6068, static (row Δ +0.0 ms) | 0.5530/0.6073, static (row Δ +0.2 ms) | 86208443327736 | 0.4538/0.4977, static |
| path_wrist_experiment_044 | 0 | 86221883591891 / 86222083591891 / 86224743959919 | 0.6291/0.6797, static (row Δ +0.0 ms) | 0.6264/0.6771, static (row Δ +1.1 ms) | 86223043717766 | 0.4581/0.4994, static |
| path_wrist_experiment_045 | 0 | 86239444705631 / 86239644705631 / 86242543779593 | 0.3781/0.5207, motion (row Δ +0.0 ms) | 0.4745/0.5126, motion (row Δ -1.0 ms) | 86240743959501 | 0.3684/0.4820, motion |
| path_wrist_experiment_046 | 0 | 86253504114766 / 86253704114766 / 86255123613532 | 0.5393/0.6054, motion (row Δ +0.0 ms) | 0.5476/0.6020, motion (row Δ +0.4 ms) | 86254443708901 | 0.3507/0.4856, motion |
| path_wrist_experiment_046 | 1 | 86257084173408 / 86257284173408 / 86258283551399 | 0.4176/0.5119, motion (row Δ +0.0 ms) | 0.4093/0.5092, motion (row Δ +19.7 ms) | 86257923752745 | 0.3912/0.5079, motion |
| path_wrist_experiment_046 | 2 | 86260224106056 / — / 86264864504060 | 0.4734/0.5244, static (row Δ +0.0 ms) | — | 86262183587501 | 0.3091/0.4279, motion |
| path_wrist_experiment_047 | 0 | 86278204459895 / 86278443483630 / 86282383888336 | 0.3512/0.4997, motion (row Δ +0.0 ms) | 0.3485/0.4968, motion (row Δ +0.5 ms) | 86279683962708 | 0.2950/0.4217, motion |
| path_wrist_experiment_048 | 0 | 86295243381210 / 86295443381210 / 86299003769459 | 0.5012/0.5501, static (row Δ +0.0 ms) | 0.5008/0.5498, static (row Δ +0.1 ms) | 86296623781965 | 0.4038/0.4523, static |
| path_wrist_experiment_049 | 0 | 86311343940887 / 86311543940887 / 86312703746611 | 0.4456/0.4931, static (row Δ +0.0 ms) | 0.4454/0.4933, static (row Δ -19.1 ms) | 86312283640836 | 0.4078/0.4614, static |
| path_wrist_experiment_049 | 1 | 86314344458912 / 86314544458912 / 86318403371977 | 0.4849/0.5354, static (row Δ +0.0 ms) | 0.4848/0.5352, static (row Δ +0.2 ms) | 86315304184920 | 0.4027/0.4556, static |
| path_wrist_experiment_050 | 0 | 86331743674803 / 86331943674803 / 86335003759203 | 0.4445/0.4926, static (row Δ +0.0 ms) | 0.4440/0.4929, static (row Δ +0.4 ms) | 86332903598407 | 0.3743/0.4395, static |
| path_wrist_experiment_051 | 0 | 86347943932184 / 86348143932184 / 86351363608665 | 0.5545/0.5974, static (row Δ +0.0 ms) | 0.5427/0.5843, static (row Δ -19.4 ms) | 86349744088653 | 0.3575/0.4854, motion |
| path_wrist_experiment_052 | 0 | 86363023999996 / 86363223999996 / 86366504415278 | 0.4880/0.5320, static (row Δ +0.0 ms) | 0.4860/0.5304, static (row Δ +19.7 ms) | 86365164366709 | 0.3706/0.4967, motion |
| path_wrist_experiment_053 | 0 | 86379083693781 / 86379283693781 / 86382583356061 | 0.5310/0.5759, static (row Δ +0.0 ms) | 0.5311/0.5771, motion (row Δ +0.6 ms) | 86380883937428 | 0.3642/0.4724, motion |
| path_wrist_experiment_054 | 0 | 86394284049475 / 86394484049475 / 86397864174828 | 0.5411/0.5910, static (row Δ +0.0 ms) | 0.5399/0.5897, static (row Δ +19.6 ms) | 86396343929577 | 0.4194/0.4504, motion |
| path_wrist_experiment_055 | 0 | 86412604696134 / 86412804696134 / 86416844491192 | 0.4525/0.4866, motion (row Δ +0.0 ms) | 0.4502/0.4868, motion (row Δ +19.9 ms) | 86414103467695 | 0.3576/0.4782, motion |
| path_wrist_experiment_056 | 0 | 86429743661157 / 86429943661157 / 86433163895800 | 0.4827/0.5455, motion (row Δ +0.0 ms) | 0.4865/0.5441, motion (row Δ +1.4 ms) | 86430863711731 | 0.4173/0.4811, motion |
| path_wrist_experiment_057 | 0 | 86447383584644 / 86447583584644 / 86451743711382 | 0.4732/0.5787, motion (row Δ +0.0 ms) | 0.4686/0.5790, motion (row Δ +0.0 ms) | 86448304123365 | 0.3945/0.5182, motion |
| path_wrist_experiment_058 | 0 | 86471544435772 / 86471744435772 / 86472664147707 | 0.5230/0.5740, static (row Δ +0.0 ms) | 0.5286/0.5795, static (row Δ -0.3 ms) | 86471544435772 | 0.5230/0.5740, static |
| path_wrist_experiment_058 | 1 | 86474803475269 / 86475003475269 / 86476423707930 | 0.4818/0.5344, static (row Δ +0.0 ms) | 0.4834/0.5356, static (row Δ +0.6 ms) | 86475883915583 | 0.4059/0.4749, static |
| path_wrist_experiment_058 | 2 | 86478443784761 / 86478643784761 / 86485244067374 | 0.4887/0.5441, static (row Δ +0.0 ms) | 0.4893/0.5448, static (row Δ +0.1 ms) | 86483043897458 | 0.3803/0.4809, motion |
| path_wrist_experiment_059 | 0 | 86497724286348 / 86497924286348 / 86501283972838 | 0.5201/0.5709, static (row Δ +0.0 ms) | 0.5187/0.5695, static (row Δ -19.8 ms) | 86499743773913 | 0.3962/0.5076, motion |
| path_wrist_experiment_060 | 0 | 88045282955480 / 88045482955480 / 88049062927040 | 0.5917/0.6450, motion (row Δ +0.0 ms) | 0.5797/0.6331, motion (row Δ +19.4 ms) | 88046422769638 | 0.3927/0.4575, motion |
| path_wrist_experiment_061 | 0 | 88061602290512 / 88061802290512 / 88065902585781 | 0.5800/0.6413, static (row Δ +0.0 ms) | 0.5742/0.6366, static (row Δ +1.0 ms) | 88063302475358 | 0.3895/0.4579, static |
| path_wrist_experiment_062 | 0 | 88092883593815 / 88093083593815 / 88098002609871 | 0.4072/0.4500, static (row Δ +0.0 ms) | 0.4053/0.4501, static (row Δ -0.9 ms) | 88094122674039 | 0.3563/0.4441, motion |
| path_wrist_experiment_063 | 0 | 88111582596634 / 88111782596634 / 88115922924512 | 0.4944/0.5466, static (row Δ +0.0 ms) | 0.4765/0.5279, static (row Δ +0.1 ms) | 88113662899596 | 0.3824/0.4916, motion |
| path_wrist_experiment_064 | 0 | 88132482524475 / 88132682524475 / 88136822689922 | 0.5215/0.5706, static (row Δ +0.0 ms) | 0.5197/0.5691, static (row Δ +20.3 ms) | 88134503615081 | 0.4116/0.4669, static |
| path_wrist_experiment_065 | 0 | 88151282878582 / 88151482878582 / 88155822791580 | 0.5217/0.5725, static (row Δ +0.0 ms) | 0.5228/0.5736, static (row Δ -0.1 ms) | 88155822791580 | 0.3851/0.4179, static |
| path_wrist_experiment_066 | 0 | 88169943609319 / 88170143609319 / 88174402549051 | 0.5326/0.5800, static (row Δ +0.0 ms) | 0.5297/0.5776, static (row Δ -1.3 ms) | 88174402549051 | 0.3661/0.3921, static |
| path_wrist_experiment_067 | 0 | 88187963282776 / 88188163282776 / 88191382639876 | 0.5554/0.6053, motion (row Δ +0.0 ms) | 0.5452/0.5970, motion (row Δ -0.1 ms) | 88189143115722 | 0.3869/0.4604, motion |
| path_wrist_experiment_068 | 0 | 88204043397777 / 88204243397777 / 88208482732516 | 0.5022/0.5550, static (row Δ +0.0 ms) | 0.5050/0.5579, static (row Δ -0.1 ms) | 88208482732516 | 0.3664/0.3840, static |
| path_wrist_experiment_069 | 0 | 88221322661337 / 88221522661337 / 88225582624173 | 0.5546/0.5992, static (row Δ +0.0 ms) | 0.5516/0.5962, static (row Δ -19.2 ms) | 88225582624173 | 0.3668/0.3893, static |
| path_wrist_experiment_070 | 0 | 88239522668773 / 88239722668773 / 88243883184383 | 0.5345/0.5796, motion (row Δ +0.0 ms) | 0.5302/0.5758, motion (row Δ +0.1 ms) | 88241262708911 | 0.3380/0.3947, motion |
| path_wrist_experiment_071 | 0 | 88258022547976 / 88258222547976 / 88263022347783 | 0.5325/0.5787, static (row Δ +0.0 ms) | 0.5307/0.5761, static (row Δ +0.3 ms) | 88260182763762 | 0.3276/0.4379, motion |
| path_wrist_experiment_072 | 0 | 88278042791242 / 88278242791242 / 88281843147486 | 0.5791/0.6297, static (row Δ +0.0 ms) | 0.5784/0.6299, static (row Δ -0.1 ms) | 88279802431321 | 0.3821/0.4309, static |
| path_wrist_experiment_073 | 0 | 88298403516620 / 88298603516620 / 88303023400062 | 0.6180/0.6660, static (row Δ +0.0 ms) | 0.6193/0.6667, static (row Δ +19.2 ms) | 88303023400062 | 0.3765/0.4153, static |
| path_wrist_experiment_074 | 0 | 88319002647112 / 88319202647112 / 88327622943233 | 0.5695/0.6151, static (row Δ +0.0 ms) | 0.5538/0.5990, static (row Δ +0.0 ms) | 88327622943233 | 0.3675/0.4066, static |
| path_wrist_experiment_075 | 0 | 88341803133103 / 88342003133103 / 88345982501040 | 0.5632/0.6086, motion (row Δ +0.0 ms) | 0.5588/0.6033, motion (row Δ +0.0 ms) | 88345342945911 | 0.3214/0.4460, motion |
| path_wrist_experiment_076 | 0 | 88358643043573 / 88358843043573 / 88364882571432 | 0.5759/0.6216, static (row Δ +0.0 ms) | 0.5645/0.6084, static (row Δ -0.0 ms) | 88362923158674 | 0.3763/0.4931, motion |
| path_wrist_experiment_077 | 0 | 88378643416173 / 88378843416173 / 88385222683854 | 0.6139/0.6569, motion (row Δ +0.0 ms) | 0.6081/0.6516, motion (row Δ -0.0 ms) | 88385222683854 | 0.3963/0.4324, static |
| path_wrist_experiment_078 | 0 | 88399782402485 / 88399982402485 / 88404722876403 | 0.5739/0.6140, motion (row Δ +0.0 ms) | 0.5650/0.6024, motion (row Δ +0.2 ms) | 88402382368666 | 0.3252/0.4364, motion |
| path_wrist_experiment_079 | 0 | 88417223207914 / 88417423207914 / 88424602985177 | 0.5863/0.6368, static (row Δ +0.0 ms) | 0.5764/0.6276, static (row Δ -0.2 ms) | 88420742323909 | 0.3745/0.5104, motion |
| path_wrist_experiment_080 | 0 | 88438602299187 / 88438802299187 / 88443183071013 | 0.5448/0.5947, static (row Δ +0.0 ms) | 0.5423/0.5935, static (row Δ -19.6 ms) | 88440343137365 | 0.3894/0.4537, static |
| path_wrist_experiment_081 | 0 | 88455402974889 / 88455602974889 / 88462542810136 | 0.5187/0.6147, motion (row Δ +0.0 ms) | 0.5071/0.6080, motion (row Δ +0.5 ms) | 88462542810136 | 0.2816/0.3957, motion |
| path_wrist_experiment_082 | 0 | 88477403524284 / 88477603524284 / 88482082241350 | 0.5686/0.6230, motion (row Δ +0.0 ms) | 0.5652/0.6201, motion (row Δ -0.3 ms) | 88479042515130 | 0.3186/0.4206, motion |
| path_wrist_experiment_083 | 0 | 88495682684543 / 88495882684543 / 88499482605211 | 0.5827/0.6393, static (row Δ +0.0 ms) | 0.5508/0.6074, static (row Δ -0.2 ms) | 88497443819556 | 0.2812/0.3979, motion |
| path_wrist_experiment_084 | 0 | 88511702827023 / 88511902827023 / 88516343759071 | 0.5222/0.5701, static (row Δ +0.0 ms) | 0.5231/0.5719, static (row Δ -0.0 ms) | 88516343759071 | 0.3778/0.4035, static |
| path_wrist_experiment_085 | 0 | 88529843080349 / 88530043080349 / 88534244166073 | 0.5518/0.6012, static (row Δ +0.0 ms) | 0.5495/0.5994, static (row Δ -19.6 ms) | 88534244166073 | 0.3649/0.4039, static |
| path_wrist_experiment_086 | 0 | 88544802603971 / 88545002603971 / 88548982615341 | 0.4945/0.5417, static (row Δ +0.0 ms) | 0.4957/0.5433, static (row Δ -19.9 ms) | 88546503115139 | 0.3609/0.4168, static |
| path_wrist_experiment_087 | 0 | 88563522522300 / 88563722522300 / 88567103203084 | 0.5545/0.6073, static (row Δ +0.0 ms) | 0.5579/0.6107, static (row Δ +0.3 ms) | 88564982727369 | 0.3402/0.3923, motion |
| path_wrist_experiment_088 | 0 | 88577482714316 / 88577682714316 / 88581343245741 | 0.5523/0.6082, static (row Δ +0.0 ms) | 0.5486/0.6047, static (row Δ +20.1 ms) | 88581343245741 | 0.3605/0.4068, static |
| path_wrist_experiment_089 | 0 | 88592402791808 / 88592602791808 / 88599982712560 | 0.5069/0.6040, motion (row Δ +0.0 ms) | 0.5009/0.6033, motion (row Δ +0.4 ms) | 88595843223218 | 0.3465/0.4873, motion |
| path_wrist_experiment_090 | 0 | 89077444580099 / 89077644580099 / 89080924070057 | 0.5312/0.5829, static (row Δ +0.0 ms) | 0.5284/0.5808, static (row Δ -0.2 ms) | 89078605278465 | 0.3668/0.4367, static |
| path_wrist_experiment_091 | 0 | 89104742893344 / 89104942893344 / 89109203530511 | 0.5210/0.5688, static (row Δ +0.0 ms) | 0.5174/0.5651, static (row Δ -0.1 ms) | 89106482911538 | 0.3963/0.4557, static |
| path_wrist_experiment_092 | 0 | 89123543372262 / 89123743372262 / 89128182685250 | 0.6136/0.6604, static (row Δ +0.0 ms) | 0.6049/0.6533, static (row Δ +19.4 ms) | 89125203494508 | 0.3813/0.4376, static |
| path_wrist_experiment_093 | 0 | 89139823014484 / 89140023014484 / 89145982887243 | 0.4716/0.5678, motion (row Δ +0.0 ms) | 0.4782/0.5704, motion (row Δ -0.1 ms) | 89141903110636 | 0.3881/0.4183, motion |
| path_wrist_experiment_094 | 0 | 89162322786242 / 89162522786242 / 89167123078729 | 0.5421/0.5932, static (row Δ +0.0 ms) | 0.5362/0.5876, static (row Δ +0.2 ms) | 89164003673059 | 0.3804/0.4404, static |
| path_wrist_experiment_095 | 0 | 89183262909630 / 89183462909630 / 89188702924612 | 0.5496/0.6026, static (row Δ +0.0 ms) | 0.5359/0.5916, static (row Δ -0.6 ms) | 89184742383206 | 0.3940/0.4653, static |
| path_wrist_experiment_096 | 0 | 89202283188931 / 89202483188931 / 89207503438887 | 0.5872/0.6402, static (row Δ +0.0 ms) | 0.5709/0.6208, static (row Δ -0.2 ms) | 89204642509328 | 0.3691/0.4781, motion |
| path_wrist_experiment_097 | 0 | 89220242846729 / 89220442846729 / 89224662792152 | 0.5488/0.6001, static (row Δ +0.0 ms) | 0.5467/0.5995, static (row Δ +0.4 ms) | 89221862761150 | 0.3727/0.4325, static |
| path_wrist_experiment_098 | 0 | 89238543341384 / 89238743341384 / 89242982606828 | 0.6018/0.6550, static (row Δ +0.0 ms) | 0.5907/0.6448, static (row Δ -0.6 ms) | 89240282792694 | 0.3726/0.4319, static |
| path_wrist_experiment_099 | 0 | 89255022601112 / 89255222601112 / 89259382583600 | 0.6012/0.6478, static (row Δ +0.0 ms) | 0.6039/0.6503, static (row Δ -18.8 ms) | 89257003434131 | 0.4450/0.4861, static |
| path_wrist_experiment_100 | 0 | 89271102623125 / 89271302623125 / 89275822866579 | 0.5662/0.6198, static (row Δ +0.0 ms) | 0.5696/0.6229, static (row Δ +0.5 ms) | 89273142162986 | 0.3886/0.4365, static |
| path_wrist_experiment_101 | 0 | 89287923480432 / 89288123480432 / 89293122820639 | 0.5526/0.6365, motion (row Δ +0.0 ms) | 0.5605/0.6421, motion (row Δ -0.3 ms) | 89289842685255 | 0.4000/0.4327, motion |

#### parcel_orange

| 시점 | event 수 | 표면 거리 p10/p50/p90/max (m) | 원점 거리 p10/p50/p90/max (m) |
|---|---:|---:|---:|
| t_c | 117 | 0.6631 / 0.9072 / 1.0900 / 216.9900 | 0.7354 / 0.9628 / 1.1686 / 217.1009 |
| t_e | 114 | 0.6480 / 0.8852 / 1.0785 / 216.9916 | 0.7056 / 0.9536 / 1.1599 / 217.1025 |
| t_c–t_r 표면 최소 시점 | 117 | 0.1848 / 0.3074 / 0.8154 / 216.9870 | 0.2424 / 0.3425 / 0.8651 / 217.0979 |

| trial | event | t_c / t_e / t_r (ns) | t_c 표면/원점, source | t_e 표면/원점, source | interval min time (ns) | min 표면/원점, source |
|---|---:|---|---|---|---:|---|
| path_wrist_experiment_001 | 0 | 87655582558190 / 87655782558190 / 87658742592367 | 0.9239/0.9910, motion (row Δ +0.0 ms) | 0.8801/0.9444, motion (row Δ -20.0 ms) | 87658742592367 | 0.3115/0.3431, motion |
| path_wrist_experiment_002 | 0 | 87671463803528 / 87671663803528 / 87678083690630 | 0.7699/0.8181, motion (row Δ +0.0 ms) | 0.7578/0.8058, motion (row Δ +2.2 ms) | 87677943430613 | 0.3896/0.3930, motion |
| path_wrist_experiment_003 | 0 | 87691722301658 / 87691922301658 / 87695222546608 | 31.7740/31.8642, static (row Δ +0.0 ms) | 31.7617/31.8519, static (row Δ +20.0 ms) | 87695222546608 | 0.4888/0.5077, motion |
| path_wrist_experiment_004 | 0 | 87707042537374 / 87707242537374 / 87708882396947 | 1.1337/1.2062, motion (row Δ +0.0 ms) | 1.1105/1.1826, motion (row Δ -19.9 ms) | 87708882396947 | 0.9078/0.9816, motion |
| path_wrist_experiment_004 | 1 | 87711182596159 / 87711382596159 / 87717062050237 | 0.7452/0.8142, motion (row Δ +0.0 ms) | 0.7360/0.8051, motion (row Δ -0.0 ms) | 87716143183994 | 0.3390/0.3502, motion |
| path_wrist_experiment_005 | 0 | 87733161656833 / 87733361656833 / 87736402831796 | 0.9138/0.9672, motion (row Δ +0.0 ms) | 0.8831/0.9363, motion (row Δ +0.6 ms) | 87736402831796 | 0.4035/0.4403, motion |
| path_wrist_experiment_006 | 0 | 87748822245231 / 87749022245231 / 87753342749534 | 0.5351/0.5501, static (row Δ +0.0 ms) | 0.4866/0.5036, static (row Δ +0.5 ms) | 87752622667920 | 0.3188/0.3348, static |
| path_wrist_experiment_007 | 0 | 87768022601378 / 87768222601378 / 87773683177937 | 0.8331/0.9052, motion (row Δ +0.0 ms) | 0.8302/0.9159, motion (row Δ +0.8 ms) | 87773683177937 | 0.4891/0.5283, motion |
| path_wrist_experiment_008 | 0 | 87811082398527 / 87811282398527 / 87815862152804 | 0.8421/0.8722, motion (row Δ +0.0 ms) | 0.7363/0.7821, motion (row Δ +0.1 ms) | 87815862152804 | 0.3294/0.3447, motion |
| path_wrist_experiment_009 | 0 | 87829042330715 / 87829242330715 / 87834383899583 | 0.6832/0.7370, motion (row Δ +0.0 ms) | 0.6364/0.7000, motion (row Δ -0.0 ms) | 87834383899583 | 0.3678/0.3948, motion |
| path_wrist_experiment_010 | 0 | 87847244057157 / 87847503223069 / 87848583378458 | 0.8318/0.8959, motion (row Δ +0.0 ms) | 0.8193/0.8859, motion (row Δ -0.3 ms) | 87848522715419 | 0.7867/0.8419, motion |
| path_wrist_experiment_010 | 1 | 87850563216512 / 87850763216512 / 87851923004132 | 0.8312/0.8943, motion (row Δ +0.0 ms) | 0.8279/0.8920, motion (row Δ -20.1 ms) | 87850644056326 | 0.8221/0.8869, motion |
| path_wrist_experiment_010 | 2 | 87853743230763 / — / 87854982523347 | 0.8155/0.8838, motion (row Δ +0.0 ms) | — | 87854782810918 | 0.7929/0.8627, motion |
| path_wrist_experiment_010 | 3 | 87857403488833 / — / 87859002948295 | 0.8392/0.9093, motion (row Δ +0.0 ms) | — | 87858802731041 | 0.7770/0.8338, motion |
| path_wrist_experiment_011 | 0 | 87869202460659 / 87869402460659 / 87874082785444 | 0.9064/0.9355, motion (row Δ +0.0 ms) | 0.8613/0.9069, motion (row Δ +0.0 ms) | 87874082785444 | 0.3260/0.3407, motion |
| path_wrist_experiment_012 | 0 | 87889802225084 / 87890002225084 / 87895022544124 | 1.0007/1.0598, motion (row Δ +0.0 ms) | 0.9714/1.0253, motion (row Δ +0.3 ms) | 87894722627830 | 0.3333/0.3507, motion |
| path_wrist_experiment_013 | 0 | 87907322820197 / 87907522820197 / 87911622495580 | 1.0744/1.1281, motion (row Δ +0.0 ms) | 1.0795/1.1410, motion (row Δ +0.1 ms) | 87911262307007 | 0.2972/0.3100, motion |
| path_wrist_experiment_014 | 0 | 87924362261241 / 87924562261241 / 87928903260852 | 1.1254/1.1924, motion (row Δ +0.0 ms) | 1.1091/1.1797, motion (row Δ +0.0 ms) | 87928602395966 | 0.2870/0.3277, motion |
| path_wrist_experiment_015 | 0 | 87947243159338 / 87947443159338 / 87951283142729 | 0.8619/0.9211, motion (row Δ +0.0 ms) | 0.8267/0.8595, motion (row Δ -0.4 ms) | 87951283142729 | 0.3108/0.3418, motion |
| path_wrist_experiment_016 | 0 | 87978682561295 / 87978882561295 / 87982242777789 | 0.9150/0.9698, motion (row Δ +0.0 ms) | 0.8831/0.9385, motion (row Δ +20.0 ms) | 87982242777789 | 0.3308/0.3499, motion |
| path_wrist_experiment_017 | 0 | 87995422982978 / 87995622982978 / 88000182452053 | 7.2587/7.3471, static (row Δ +0.0 ms) | 7.2668/7.3551, static (row Δ -19.4 ms) | 87999642249735 | 0.2875/0.3162, motion |
| path_wrist_experiment_018 | 0 | 88013763552566 / 88013963552566 / 88016603126556 | 1.0297/1.0640, static (row Δ +0.0 ms) | 0.9910/1.0265, static (row Δ +19.6 ms) | 88016503077335 | 0.8361/0.8466, static |
| path_wrist_experiment_019 | 0 | 88029042901991 / 88029242901991 / 88033902433220 | 0.8419/0.8769, motion (row Δ +0.0 ms) | 0.8414/0.8832, motion (row Δ -0.3 ms) | 88032162682088 | 0.2210/0.2720, motion |
| path_wrist_experiment_020 | 0 | 85787163867569 / 85787363867569 / 85790824049015 | 0.9312/0.9400, motion (row Δ +0.0 ms) | 0.9350/0.9402, motion (row Δ +19.8 ms) | 85790743931134 | 0.3274/0.3465, motion |
| path_wrist_experiment_021 | 0 | 85809164155634 / 85809364155634 / 85812743415978 | 0.8294/0.8823, motion (row Δ +0.0 ms) | 0.7898/0.8088, motion (row Δ +19.8 ms) | 85812704239386 | 0.2969/0.3125, motion |
| path_wrist_experiment_022 | 0 | 85827723713201 / 85827923713201 / 85829203757450 | 0.6561/0.6981, motion (row Δ +0.0 ms) | 0.6561/0.6959, motion (row Δ +0.2 ms) | 85828024198174 | 0.6500/0.6937, static |
| path_wrist_experiment_022 | 1 | 85831265820436 / 85831465820436 / 85833123810558 | 0.6550/0.7022, motion (row Δ +0.0 ms) | 0.6510/0.6975, motion (row Δ -21.1 ms) | 85831683530960 | 0.6380/0.6858, motion |
| path_wrist_experiment_022 | 2 | 85835483617024 / 85835683617024 / 85839804272598 | 0.6481/0.7117, motion (row Δ +0.0 ms) | 0.6325/0.6978, motion (row Δ +1.0 ms) | 85839603711887 | 0.3024/0.3437, motion |
| path_wrist_experiment_023 | 0 | 85854304595682 / 85854504595682 / 85856923727382 | 0.9211/0.9580, motion (row Δ +0.0 ms) | 0.9111/0.9495, motion (row Δ -0.8 ms) | 85855863402463 | 0.8294/0.8687, motion |
| path_wrist_experiment_023 | 1 | 85860664169781 / 85860864169781 / 85864463776391 | 0.8012/0.8559, motion (row Δ +0.0 ms) | 0.8231/0.8778, motion (row Δ +19.4 ms) | 85864424431920 | 0.7382/0.7968, static |
| path_wrist_experiment_024 | 0 | 85879763532593 / 85879963532593 / 85882984229089 | 0.7290/0.7868, motion (row Δ +0.0 ms) | 0.7056/0.7649, motion (row Δ +0.5 ms) | 85882963978814 | 0.3179/0.3214, motion |
| path_wrist_experiment_025 | 0 | 85897383867467 / 85897583867467 / 85901143285915 | 1.0739/1.1376, motion (row Δ +0.0 ms) | 1.0649/1.1514, motion (row Δ -0.6 ms) | 85901143285915 | 0.3879/0.4012, motion |
| path_wrist_experiment_026 | 0 | 85914184229486 / 85914384229486 / 85917144018710 | 0.8947/0.9628, motion (row Δ +0.0 ms) | 0.8835/0.9577, motion (row Δ +0.1 ms) | 85917144018710 | 0.3985/0.4249, motion |
| path_wrist_experiment_027 | 0 | 85930523917354 / 85930723917354 / 85933883782139 | 0.9629/1.0258, motion (row Δ +0.0 ms) | 0.9499/1.0154, motion (row Δ +19.8 ms) | 85933883782139 | 0.4367/0.4520, motion |
| path_wrist_experiment_028 | 0 | 85948104206779 / 85948304206779 / 85950984288771 | 0.8273/0.8817, motion (row Δ +0.0 ms) | 0.8345/0.9001, motion (row Δ -0.3 ms) | 85950683331462 | 0.2605/0.2733, motion |
| path_wrist_experiment_029 | 0 | 85963903720504 / 85964103720504 / 85965523536262 | 1.0933/1.1693, motion (row Δ +0.0 ms) | 1.0601/1.1438, motion (row Δ +0.7 ms) | 85964223899140 | 1.0231/1.1117, motion |
| path_wrist_experiment_029 | 1 | 85968123442558 / 85968323442558 / 85970124557873 | 1.0719/1.1666, motion (row Δ +0.0 ms) | 1.0736/1.1675, motion (row Δ +21.0 ms) | 85970124557873 | 1.0619/1.1366, motion |
| path_wrist_experiment_029 | 2 | 85975643955195 / 85975843955195 / 85977904343499 | 1.0513/1.1317, motion (row Δ +0.0 ms) | 1.0490/1.1333, motion (row Δ -0.3 ms) | 85977843906330 | 0.9839/1.0323, motion |
| path_wrist_experiment_029 | 3 | 85980443900832 / 85980643900832 / 85982543745388 | 0.9488/1.0031, motion (row Δ +0.0 ms) | 0.9234/0.9805, motion (row Δ -0.1 ms) | 85982304725414 | 0.7983/0.8505, static |
| path_wrist_experiment_029 | 4 | 85984844151614 / 85985044151614 / 85987564224091 | 0.7721/0.8231, motion (row Δ +0.0 ms) | 0.7433/0.7869, motion (row Δ -0.3 ms) | 85987444186179 | 0.2220/0.3283, motion |
| path_wrist_experiment_030 | 0 | 85999264759147 / 85999464759147 / 86002784380387 | 0.8171/0.8814, motion (row Δ +0.0 ms) | 0.7826/0.8454, motion (row Δ -0.7 ms) | 86002104141382 | 0.2139/0.2429, motion |
| path_wrist_experiment_031 | 0 | 86017884227695 / 86018084227695 / 86020784088995 | 0.8250/0.8963, motion (row Δ +0.0 ms) | 0.7846/0.8541, motion (row Δ +0.7 ms) | 86020304275159 | 0.2127/0.2380, motion |
| path_wrist_experiment_032 | 0 | 86034104408591 / 86034304408591 / 86036964342721 | 0.8263/0.8707, motion (row Δ +0.0 ms) | 0.7831/0.8297, motion (row Δ +0.1 ms) | 86036743904875 | 0.1965/0.2924, motion |
| path_wrist_experiment_033 | 0 | 86048904926527 / 86049104926527 / 86051704683596 | 0.9870/1.0541, motion (row Δ +0.0 ms) | 0.9597/1.0316, motion (row Δ -0.2 ms) | 86051364176808 | 0.2408/0.2473, motion |
| path_wrist_experiment_034 | 0 | 86064083295476 / 86064283295476 / 86067763931792 | 1.0334/1.0958, motion (row Δ +0.0 ms) | 0.9772/1.0611, motion (row Δ -0.0 ms) | 86066984151273 | 0.1839/0.2596, motion |
| path_wrist_experiment_035 | 0 | 86080043973533 / 86080243973533 / 86083363833505 | 0.9072/0.9972, motion (row Δ +0.0 ms) | 0.8770/0.9757, motion (row Δ -0.2 ms) | 86083304298864 | 0.3791/0.3822, static |
| path_wrist_experiment_036 | 0 | 86098323814371 / 86098523814371 / 86101084211183 | 0.7629/0.8048, motion (row Δ +0.0 ms) | 0.7949/0.8447, motion (row Δ +0.3 ms) | 86100144287714 | 0.1412/0.2157, motion |
| path_wrist_experiment_037 | 0 | 86113683721934 / 86113883721934 / 86116604332713 | 0.7661/0.8142, motion (row Δ +0.0 ms) | 0.7709/0.8554, motion (row Δ +20.0 ms) | 86116244929275 | 0.2263/0.2515, motion |
| path_wrist_experiment_038 | 0 | 86129803758763 / 86130003758763 / 86133444124229 | 0.7735/0.8331, motion (row Δ +0.0 ms) | 0.7858/0.8686, motion (row Δ +0.1 ms) | 86133044609790 | 0.2642/0.2700, motion |
| path_wrist_experiment_039 | 0 | 86144504586638 / 86144704586638 / 86147803482654 | 0.7791/0.8210, motion (row Δ +0.0 ms) | 0.7927/0.8531, motion (row Δ +19.1 ms) | 86146603564625 | 0.1388/0.2485, motion |
| path_wrist_experiment_040 | 0 | 86161023878293 / 86161223878293 / 86164083483075 | 0.9312/0.9734, motion (row Δ +0.0 ms) | 0.8974/0.9974, motion (row Δ -19.7 ms) | 86163003764611 | 0.1935/0.2696, motion |
| path_wrist_experiment_041 | 0 | 86176564261401 / 86176764261401 / 86178923911673 | 0.9655/1.0442, motion (row Δ +0.0 ms) | 0.9240/1.0012, motion (row Δ +19.6 ms) | 86178923911673 | 0.4325/0.4530, motion |
| path_wrist_experiment_042 | 0 | 86191523660980 / 86191723660980 / 86194503920192 | 0.8745/0.9524, motion (row Δ +0.0 ms) | 0.8237/0.9023, motion (row Δ -19.5 ms) | 86193504089826 | 0.2870/0.3126, motion |
| path_wrist_experiment_043 | 0 | 86207544095403 / 86207744095403 / 86211123655079 | 0.3896/0.5151, static (row Δ +0.0 ms) | 0.3901/0.5156, static (row Δ +0.2 ms) | 86208804181818 | 0.2580/0.3490, static |
| path_wrist_experiment_044 | 0 | 86221883591891 / 86222083591891 / 86224743959919 | 0.4689/0.5386, static (row Δ +0.0 ms) | 0.4663/0.5356, static (row Δ +1.1 ms) | 86223844338268 | 0.2809/0.3327, motion |
| path_wrist_experiment_045 | 0 | 86239444705631 / 86239644705631 / 86242543779593 | 0.7147/0.7572, motion (row Δ +0.0 ms) | 0.7011/0.7613, motion (row Δ -1.0 ms) | 86242543779593 | 0.2082/0.3017, motion |
| path_wrist_experiment_046 | 0 | 86253504114766 / 86253704114766 / 86255123613532 | 0.9948/1.0680, motion (row Δ +0.0 ms) | 1.0157/1.0848, motion (row Δ +0.4 ms) | 86255083644746 | 0.8308/0.9032, motion |
| path_wrist_experiment_046 | 1 | 86257084173408 / 86257284173408 / 86258283551399 | 0.8839/0.9608, motion (row Δ +0.0 ms) | 0.8805/0.9647, motion (row Δ +19.7 ms) | 86258283551399 | 0.8109/0.8852, motion |
| path_wrist_experiment_046 | 2 | 86260224106056 / — / 86264864504060 | 0.6927/0.7372, motion (row Δ +0.0 ms) | — | 86264684427627 | 0.3309/0.3356, motion |
| path_wrist_experiment_047 | 0 | 86278204459895 / 86278443483630 / 86282383888336 | 0.7534/0.8188, static (row Δ +0.0 ms) | 0.7515/0.8170, static (row Δ +0.5 ms) | 86281644404478 | 0.2764/0.3425, motion |
| path_wrist_experiment_048 | 0 | 86295243381210 / 86295443381210 / 86299003769459 | 0.9285/0.9854, static (row Δ +0.0 ms) | 0.9284/0.9854, static (row Δ +0.1 ms) | 86299003769459 | 0.7760/0.8165, static |
| path_wrist_experiment_049 | 0 | 86311343940887 / 86311543940887 / 86312703746611 | 0.9417/1.0166, motion (row Δ +0.0 ms) | 0.9463/1.0210, motion (row Δ -19.1 ms) | 86312443276985 | 0.9394/1.0119, motion |
| path_wrist_experiment_049 | 1 | 86314344458912 / 86314544458912 / 86318403371977 | 0.9801/1.0746, motion (row Δ +0.0 ms) | 0.9740/1.0718, motion (row Δ +0.2 ms) | 86318403371977 | 0.4352/0.4995, motion |
| path_wrist_experiment_050 | 0 | 86331743674803 / 86331943674803 / 86335003759203 | 0.8136/0.8814, motion (row Δ +0.0 ms) | 0.8274/0.8964, motion (row Δ +0.4 ms) | 86334083898108 | 0.2252/0.2887, motion |
| path_wrist_experiment_051 | 0 | 86347943932184 / 86348143932184 / 86351363608665 | 0.8700/0.9241, motion (row Δ +0.0 ms) | 0.8204/0.8746, motion (row Δ -19.4 ms) | 86350883203536 | 0.2923/0.2939, motion |
| path_wrist_experiment_052 | 0 | 86363023999996 / 86363223999996 / 86366504415278 | 0.7334/0.7932, motion (row Δ +0.0 ms) | 0.7101/0.7711, motion (row Δ +19.7 ms) | 86366504415278 | 0.3971/0.4119, motion |
| path_wrist_experiment_053 | 0 | 86379083693781 / 86379283693781 / 86382583356061 | 0.9128/0.9763, motion (row Δ +0.0 ms) | 0.9090/0.9772, motion (row Δ +0.6 ms) | 86381743839613 | 0.1916/0.2417, motion |
| path_wrist_experiment_054 | 0 | 86394284049475 / 86394484049475 / 86397864174828 | 1.0131/1.0762, motion (row Δ +0.0 ms) | 1.0057/1.0659, motion (row Δ +19.6 ms) | 86397864174828 | 0.3721/0.3932, motion |
| path_wrist_experiment_055 | 0 | 86412604696134 / 86412804696134 / 86416844491192 | 0.6597/0.7177, motion (row Δ +0.0 ms) | 0.6467/0.7001, motion (row Δ +19.9 ms) | 86416844491192 | 0.3988/0.4247, motion |
| path_wrist_experiment_056 | 0 | 86429743661157 / 86429943661157 / 86433163895800 | 0.8802/0.9497, motion (row Δ +0.0 ms) | 0.8998/0.9790, motion (row Δ +1.4 ms) | 86432984436435 | 0.3262/0.3557, motion |
| path_wrist_experiment_057 | 0 | 86447383584644 / 86447583584644 / 86451743711382 | 0.8973/0.9781, motion (row Δ +0.0 ms) | 0.8765/0.9607, motion (row Δ +0.0 ms) | 86451743711382 | 0.4502/0.4916, motion |
| path_wrist_experiment_058 | 0 | 86471544435772 / 86471744435772 / 86472664147707 | 216.9900/217.1009, static (row Δ +0.0 ms) | 216.9916/217.1025, static (row Δ -0.3 ms) | 86472664147707 | 216.9870/217.0979, static |
| path_wrist_experiment_058 | 1 | 86474803475269 / 86475003475269 / 86476423707930 | 1.0878/1.1586, motion (row Δ +0.0 ms) | 1.0686/1.1326, motion (row Δ +0.6 ms) | 86476283497041 | 0.9532/1.0224, motion |
| path_wrist_experiment_058 | 2 | 86478443784761 / 86478643784761 / 86485244067374 | 0.8152/0.8774, motion (row Δ +0.0 ms) | 0.8000/0.8617, motion (row Δ +0.1 ms) | 86484343915291 | 0.3894/0.3943, motion |
| path_wrist_experiment_059 | 0 | 86497724286348 / 86497924286348 / 86501283972838 | 0.9794/1.0405, motion (row Δ +0.0 ms) | 0.9489/1.0107, motion (row Δ -19.8 ms) | 86501283972838 | 0.3815/0.3993, motion |
| path_wrist_experiment_060 | 0 | 88045282955480 / 88045482955480 / 88049062927040 | 1.1020/1.1907, motion (row Δ +0.0 ms) | 1.0738/1.1737, motion (row Δ +19.4 ms) | 88048702473610 | 0.2612/0.3031, motion |
| path_wrist_experiment_061 | 0 | 88061602290512 / 88061802290512 / 88065902585781 | 0.4801/0.5141, static (row Δ +0.0 ms) | 0.4746/0.5096, static (row Δ +1.0 ms) | 88063322479886 | 0.2643/0.3307, static |
| path_wrist_experiment_062 | 0 | 88092883593815 / 88093083593815 / 88098002609871 | 0.6874/0.7329, motion (row Δ +0.0 ms) | 0.7196/0.7689, motion (row Δ -0.9 ms) | 88098002609871 | 0.2553/0.3031, motion |
| path_wrist_experiment_063 | 0 | 88111582596634 / 88111782596634 / 88115922924512 | 1.0227/1.0540, motion (row Δ +0.0 ms) | 0.9416/0.9973, motion (row Δ +0.1 ms) | 88115462633577 | 0.3563/0.3712, motion |
| path_wrist_experiment_064 | 0 | 88132482524475 / 88132682524475 / 88136822689922 | 0.8824/0.9484, motion (row Δ +0.0 ms) | 0.9021/0.9328, motion (row Δ +20.3 ms) | 88135982851901 | 0.2472/0.3106, motion |
| path_wrist_experiment_065 | 0 | 88151282878582 / 88151482878582 / 88155822791580 | 0.9713/1.0348, motion (row Δ +0.0 ms) | 0.9428/1.0148, motion (row Δ -0.1 ms) | 88154522659988 | 0.2140/0.2398, motion |
| path_wrist_experiment_066 | 0 | 88169943609319 / 88170143609319 / 88174402549051 | 0.9634/1.0370, motion (row Δ +0.0 ms) | 0.9205/0.9963, motion (row Δ -1.3 ms) | 88174302654987 | 0.2215/0.2360, motion |
| path_wrist_experiment_067 | 0 | 88187963282776 / 88188163282776 / 88191382639876 | 1.0613/1.1183, motion (row Δ +0.0 ms) | 1.0345/1.0983, motion (row Δ -0.1 ms) | 88191362483425 | 0.2799/0.3204, motion |
| path_wrist_experiment_068 | 0 | 88204043397777 / 88204243397777 / 88208482732516 | 1.0017/1.0658, motion (row Δ +0.0 ms) | 1.0111/1.0701, motion (row Δ -0.1 ms) | 88208482732516 | 0.2142/0.3068, motion |
| path_wrist_experiment_069 | 0 | 88221322661337 / 88221522661337 / 88225582624173 | 1.0654/1.0765, motion (row Δ +0.0 ms) | 1.0161/1.0669, motion (row Δ -19.2 ms) | 88225582624173 | 0.2274/0.3497, motion |
| path_wrist_experiment_070 | 0 | 88239522668773 / 88239722668773 / 88243883184383 | 0.9058/0.9559, motion (row Δ +0.0 ms) | 0.8869/0.9375, motion (row Δ +0.1 ms) | 88243803065680 | 0.3621/0.3865, motion |
| path_wrist_experiment_071 | 0 | 88258022547976 / 88258222547976 / 88263022347783 | 0.9567/1.0256, motion (row Δ +0.0 ms) | 0.9261/1.0192, motion (row Δ +0.3 ms) | 88261682696085 | 0.1668/0.1711, motion |
| path_wrist_experiment_072 | 0 | 88278042791242 / 88278242791242 / 88281843147486 | 1.0770/1.1681, motion (row Δ +0.0 ms) | 1.1097/1.2041, motion (row Δ -0.1 ms) | 88280082596424 | 0.1818/0.2666, motion |
| path_wrist_experiment_073 | 0 | 88298403516620 / 88298603516620 / 88303023400062 | 0.8720/0.9216, motion (row Δ +0.0 ms) | 0.8551/0.9047, motion (row Δ +19.2 ms) | 88303003439144 | 0.2704/0.3426, motion |
| path_wrist_experiment_074 | 0 | 88319002647112 / 88319202647112 / 88327622943233 | 1.0080/1.0683, motion (row Δ +0.0 ms) | 0.9720/1.0539, motion (row Δ +0.0 ms) | 88324203883088 | 0.1139/0.1531, motion |
| path_wrist_experiment_075 | 0 | 88341803133103 / 88342003133103 / 88345982501040 | 1.0692/1.1345, motion (row Δ +0.0 ms) | 1.0453/1.1177, motion (row Δ +0.0 ms) | 88345982501040 | 0.3157/0.3635, motion |
| path_wrist_experiment_076 | 0 | 88358643043573 / 88358843043573 / 88364882571432 | 1.0660/1.0781, motion (row Δ +0.0 ms) | 1.0001/1.0458, motion (row Δ -0.0 ms) | 88364882571432 | 0.3221/0.3833, motion |
| path_wrist_experiment_077 | 0 | 88378643416173 / 88378843416173 / 88385222683854 | 0.7556/0.8555, motion (row Δ +0.0 ms) | 0.7354/0.8383, motion (row Δ -0.0 ms) | 88384642944353 | 0.1015/0.2005, motion |
| path_wrist_experiment_078 | 0 | 88399782402485 / 88399982402485 / 88404722876403 | 0.9903/1.0590, motion (row Δ +0.0 ms) | 0.9652/1.0143, motion (row Δ +0.2 ms) | 88404603371673 | 0.2587/0.2904, motion |
| path_wrist_experiment_079 | 0 | 88417223207914 / 88417423207914 / 88424602985177 | 1.1027/1.1716, motion (row Δ +0.0 ms) | 1.0828/1.1635, motion (row Δ -0.2 ms) | 88422043240510 | 0.1165/0.2057, motion |
| path_wrist_experiment_080 | 0 | 88438602299187 / 88438802299187 / 88443183071013 | 1.0556/1.1268, static (row Δ +0.0 ms) | 1.0565/1.1418, motion (row Δ -19.6 ms) | 88443022497621 | 0.2999/0.3270, motion |
| path_wrist_experiment_081 | 0 | 88455402974889 / 88455602974889 / 88462542810136 | 1.0818/1.0870, static (row Δ +0.0 ms) | 1.0760/1.0816, static (row Δ +0.5 ms) | 88461402539678 | 0.0961/0.1300, motion |
| path_wrist_experiment_082 | 0 | 88477403524284 / 88477603524284 / 88482082241350 | 1.1691/1.2054, motion (row Δ +0.0 ms) | 1.1742/1.2086, motion (row Δ -0.3 ms) | 88480983176214 | 0.2218/0.2515, motion |
| path_wrist_experiment_083 | 0 | 88495682684543 / 88495882684543 / 88499482605211 | 0.8065/0.9038, motion (row Δ +0.0 ms) | 0.7560/0.8544, motion (row Δ -0.2 ms) | 88499182938399 | 0.2176/0.3154, motion |
| path_wrist_experiment_084 | 0 | 88511702827023 / 88511902827023 / 88516343759071 | 0.7479/0.8080, motion (row Δ +0.0 ms) | 0.7302/0.7889, motion (row Δ -0.0 ms) | 88516203156260 | 0.2477/0.2812, motion |
| path_wrist_experiment_085 | 0 | 88529843080349 / 88530043080349 / 88534244166073 | 1.0389/1.1275, motion (row Δ +0.0 ms) | 0.9809/1.0731, motion (row Δ -19.6 ms) | 88532443723776 | 0.1854/0.2990, motion |
| path_wrist_experiment_086 | 0 | 88544802603971 / 88545002603971 / 88548982615341 | 1.0433/1.0867, motion (row Δ +0.0 ms) | 1.0590/1.1033, motion (row Δ -19.9 ms) | 88548602900484 | 0.3208/0.3498, motion |
| path_wrist_experiment_087 | 0 | 88563522522300 / 88563722522300 / 88567103203084 | 0.6654/0.7563, motion (row Δ +0.0 ms) | 0.6307/0.7297, motion (row Δ +0.3 ms) | 88565743203745 | 0.0914/0.1660, motion |
| path_wrist_experiment_088 | 0 | 88577482714316 / 88577682714316 / 88581343245741 | 1.0103/1.0892, motion (row Δ +0.0 ms) | 1.0004/1.0799, motion (row Δ +20.1 ms) | 88579422797420 | 0.1089/0.1895, motion |
| path_wrist_experiment_089 | 0 | 88592402791808 / 88592602791808 / 88599982712560 | 0.7655/0.8560, motion (row Δ +0.0 ms) | 0.7524/0.8421, motion (row Δ +0.4 ms) | 88597983115007 | 0.1832/0.2455, motion |
| path_wrist_experiment_090 | 0 | 89077444580099 / 89077644580099 / 89080924070057 | 1.0465/1.1115, motion (row Δ +0.0 ms) | 1.0277/1.1125, motion (row Δ -0.2 ms) | 89080924070057 | 0.3164/0.3537, motion |
| path_wrist_experiment_091 | 0 | 89104742893344 / 89104942893344 / 89109203530511 | 0.9659/1.0202, motion (row Δ +0.0 ms) | 0.8512/0.8701, motion (row Δ -0.1 ms) | 89109042694812 | 0.3074/0.3159, motion |
| path_wrist_experiment_092 | 0 | 89123543372262 / 89123743372262 / 89128182685250 | 1.0994/1.1790, motion (row Δ +0.0 ms) | 1.0810/1.1683, motion (row Δ +19.4 ms) | 89127143325427 | 0.2115/0.2941, motion |
| path_wrist_experiment_093 | 0 | 89139823014484 / 89140023014484 / 89145982887243 | 1.0178/1.0854, motion (row Δ +0.0 ms) | 1.0151/1.0757, motion (row Δ -0.1 ms) | 89144742825733 | 0.2870/0.2886, motion |
| path_wrist_experiment_094 | 0 | 89162322786242 / 89162522786242 / 89167123078729 | 1.1461/1.1950, motion (row Δ +0.0 ms) | 1.0366/1.0572, motion (row Δ +0.2 ms) | 89162843797409 | 0.9439/1.0365, motion |
| path_wrist_experiment_095 | 0 | 89183262909630 / 89183462909630 / 89188702924612 | 0.6431/0.7383, motion (row Δ +0.0 ms) | 0.6232/0.7185, motion (row Δ -0.6 ms) | 89187402745962 | 0.2802/0.3650, motion |
| path_wrist_experiment_096 | 0 | 89202283188931 / 89202483188931 / 89207503438887 | 1.0837/1.1644, motion (row Δ +0.0 ms) | 1.1045/1.1131, motion (row Δ -0.2 ms) | 89207303373916 | 0.3023/0.3249, motion |
| path_wrist_experiment_097 | 0 | 89220242846729 / 89220442846729 / 89224662792152 | 0.8685/0.9317, motion (row Δ +0.0 ms) | 0.8492/0.9127, motion (row Δ +0.4 ms) | 89224262862855 | 0.3414/0.3528, motion |
| path_wrist_experiment_098 | 0 | 89238543341384 / 89238743341384 / 89242982606828 | 13.7255/13.8150, static (row Δ +0.0 ms) | 13.7338/13.8233, static (row Δ -0.6 ms) | 89242743020176 | 0.3315/0.3472, motion |
| path_wrist_experiment_099 | 0 | 89255022601112 / 89255222601112 / 89259382583600 | 0.4462/0.5266, static (row Δ +0.0 ms) | 0.4493/0.5300, static (row Δ -18.8 ms) | 89257143254112 | 0.2375/0.3183, static |
| path_wrist_experiment_100 | 0 | 89271102623125 / 89271302623125 / 89275822866579 | 0.4992/0.5438, static (row Δ +0.0 ms) | 0.5024/0.5470, static (row Δ +0.5 ms) | 89275522890892 | 0.2935/0.3212, motion |
| path_wrist_experiment_101 | 0 | 89287923480432 / 89288123480432 / 89293122820639 | 0.4985/0.5436, static (row Δ +0.0 ms) | 0.5044/0.5498, static (row Δ -0.3 ms) | 89289842685255 | 0.2871/0.3330, static |

### D2 box 안정성 (pelvis 좌표계)

- trial 내 위치 중앙값 대비 max 편차 p50/p90/max: 32.59 / 61484.87 / 603054.51 mm.
- trial 내 yaw 범위 p50/p90/max: 17.023 / 95.968 / 193.170°.
- trial 간 box 중앙 위치 거리 p50/p90/max: 11.03 / 19.23 / 27.57 mm.
- trial 간 yaw 차 p50/p90: 0.574 / 1.546°.

| trial | box trial median xyz (m) | max deviation (mm) | yaw range (°) | motion segments | valid rows |
|---|---|---:|---:|---:|---:|
| path_wrist_experiment_001 | 0.6882, 0.0383, 0.0151 | 38.41 | 19.252 | 1 | 270 |
| path_wrist_experiment_002 | 0.6901, 0.0428, 0.0113 | 61.20 | 19.257 | 1 | 373 |
| path_wrist_experiment_003 | 0.6876, 0.0422, 0.0195 | 0.00 | 0.000 | 0 | 289 |
| path_wrist_experiment_004 | 0.6769, 0.0357, 0.0134 | 27.20 | 16.048 | 3 | 458 |
| path_wrist_experiment_005 | 0.6875, 0.0422, 0.0171 | 33.39 | 20.560 | 3 | 297 |
| path_wrist_experiment_006 | 0.6874, 0.0405, 0.0194 | 0.00 | 0.000 | 0 | 340 |
| path_wrist_experiment_007 | 0.6988, 0.0373, 0.0198 | 49.30 | 19.444 | 8 | 437 |
| path_wrist_experiment_008 | 0.6995, 0.0379, 0.0202 | 9426.95 | 85.240 | 13 | 360 |
| path_wrist_experiment_009 | 0.7025, 0.0336, 0.0207 | 105577.11 | 90.849 | 4 | 378 |
| path_wrist_experiment_010 | 0.6971, 0.0334, 0.0086 | 50.54 | 19.992 | 4 | 525 |
| path_wrist_experiment_011 | 0.6865, 0.0321, 0.0190 | 0.00 | 0.000 | 0 | 390 |
| path_wrist_experiment_012 | 0.6943, 0.0357, 0.0143 | 31.89 | 17.023 | 3 | 425 |
| path_wrist_experiment_013 | 0.6846, 0.0349, 0.0186 | 0.00 | 0.000 | 0 | 328 |
| path_wrist_experiment_014 | 0.6875, 0.0388, 0.0187 | 10.23 | 0.512 | 1 | 289 |
| path_wrist_experiment_015 | 0.6846, 0.0398, 0.0128 | 24.31 | 10.688 | 1 | 406 |
| path_wrist_experiment_016 | 0.6875, 0.0399, 0.0169 | 0.00 | 0.000 | 0 | 289 |
| path_wrist_experiment_017 | 0.6862, 0.0424, 0.0152 | 60.13 | 16.045 | 1 | 392 |
| path_wrist_experiment_018 | 0.6879, 0.0409, 0.0178 | 22.50 | 1.670 | 1 | 317 |
| path_wrist_experiment_019 | 0.6767, 0.0407, 0.0178 | 36.37 | 140.299 | 4 | 322 |
| path_wrist_experiment_020 | 0.6989, 0.0633, 0.0254 | 375043.11 | 68.884 | 7 | 340 |
| path_wrist_experiment_021 | 0.6947, 0.0583, 0.0212 | 88834.85 | 79.840 | 5 | 278 |
| path_wrist_experiment_022 | 0.6869, 0.0566, 0.0200 | 84613.81 | 118.244 | 15 | 564 |
| path_wrist_experiment_023 | 0.6880, 0.0501, 0.0164 | 123746.71 | 17.926 | 1 | 523 |
| path_wrist_experiment_024 | 0.6873, 0.0526, 0.0197 | 39.02 | 19.815 | 11 | 294 |
| path_wrist_experiment_025 | 0.6897, 0.0542, 0.0178 | 20126.99 | 26.293 | 10 | 279 |
| path_wrist_experiment_026 | 0.6960, 0.0526, 0.0182 | 17503.04 | 21.161 | 5 | 277 |
| path_wrist_experiment_027 | 0.6916, 0.0566, 0.0220 | 27.02 | 18.281 | 2 | 274 |
| path_wrist_experiment_028 | 0.6913, 0.0515, 0.0197 | 3458.97 | 148.607 | 7 | 274 |
| path_wrist_experiment_029 | 0.6766, 0.0528, 0.0281 | 67.72 | 21.494 | 2 | 914 |
| path_wrist_experiment_030 | 0.6878, 0.0558, 0.0143 | 11.29 | 0.887 | 1 | 282 |
| path_wrist_experiment_031 | 0.6952, 0.0552, 0.0215 | 25203.08 | 99.631 | 5 | 276 |
| path_wrist_experiment_032 | 0.6973, 0.0519, 0.0214 | 117094.85 | 18.869 | 5 | 288 |
| path_wrist_experiment_033 | 0.6955, 0.0524, 0.0201 | 43624.87 | 95.968 | 6 | 247 |
| path_wrist_experiment_034 | 0.6899, 0.0541, 0.0224 | 61484.87 | 182.064 | 7 | 286 |
| path_wrist_experiment_035 | 0.6967, 0.0509, 0.0167 | 28.27 | 18.488 | 3 | 261 |
| path_wrist_experiment_036 | 0.6988, 0.0517, 0.0207 | 232183.70 | 193.170 | 6 | 267 |
| path_wrist_experiment_037 | 0.6947, 0.0520, 0.0199 | 327997.78 | 98.793 | 6 | 263 |
| path_wrist_experiment_038 | 0.6883, 0.0522, 0.0158 | 37.85 | 20.561 | 4 | 251 |
| path_wrist_experiment_039 | 0.6920, 0.0500, 0.0134 | 40.44 | 19.718 | 7 | 216 |
| path_wrist_experiment_040 | 0.6987, 0.0584, 0.0194 | 14631.19 | 156.057 | 5 | 301 |
| path_wrist_experiment_041 | 0.6973, 0.0570, 0.0219 | 30.87 | 13.804 | 2 | 256 |
| path_wrist_experiment_042 | 0.6916, 0.0532, 0.0187 | 2517.65 | 31.685 | 4 | 254 |
| path_wrist_experiment_043 | 0.6842, 0.0477, 0.0187 | 0.00 | 0.000 | 0 | 265 |
| path_wrist_experiment_044 | 0.6881, 0.0508, 0.0159 | 15.07 | 7.847 | 2 | 286 |
| path_wrist_experiment_045 | 0.7076, 0.0465, 0.0182 | 603054.51 | 39.314 | 5 | 254 |
| path_wrist_experiment_046 | 0.6924, 0.0490, 0.0207 | 38.95 | 23.329 | 2 | 494 |
| path_wrist_experiment_047 | 0.6924, 0.0425, 0.0366 | 38540.41 | 138.752 | 1 | 320 |
| path_wrist_experiment_048 | 0.6836, 0.0454, 0.0173 | 0.00 | 0.000 | 0 | 298 |
| path_wrist_experiment_049 | 0.6824, 0.0403, 0.0144 | 0.00 | 0.000 | 0 | 433 |
| path_wrist_experiment_050 | 0.6837, 0.0438, 0.0148 | 0.00 | 0.000 | 0 | 312 |
| path_wrist_experiment_051 | 0.6883, 0.0439, 0.0256 | 30.01 | 16.697 | 2 | 246 |
| path_wrist_experiment_052 | 0.6903, 0.0415, 0.0154 | 38.40 | 19.668 | 3 | 276 |
| path_wrist_experiment_053 | 0.7023, 0.0466, 0.0180 | 2579.51 | 56.144 | 8 | 248 |
| path_wrist_experiment_054 | 0.6915, 0.0430, 0.0208 | 44.13 | 3.382 | 1 | 257 |
| path_wrist_experiment_055 | 0.6876, 0.0377, 0.0105 | 36.01 | 17.841 | 3 | 399 |
| path_wrist_experiment_056 | 0.6974, 0.0403, 0.0132 | 4543.50 | 21.408 | 1 | 265 |
| path_wrist_experiment_057 | 0.6881, 0.0451, 0.0238 | 26.46 | 17.040 | 2 | 402 |
| path_wrist_experiment_058 | 0.6756, 0.0370, 0.0160 | 27.20 | 14.324 | 1 | 637 |
| path_wrist_experiment_059 | 0.6962, 0.0432, 0.0157 | 92958.61 | 35.280 | 4 | 276 |
| path_wrist_experiment_060 | 0.6860, 0.0434, 0.0184 | 32.80 | 2.284 | 1 | 301 |
| path_wrist_experiment_061 | 0.6897, 0.0398, 0.0184 | 16.35 | 6.084 | 1 | 342 |
| path_wrist_experiment_062 | 0.6877, 0.0360, 0.0059 | 38.94 | 18.803 | 3 | 377 |
| path_wrist_experiment_063 | 0.6821, 0.0386, 0.0003 | 32.59 | 16.623 | 3 | 358 |
| path_wrist_experiment_064 | 0.6884, 0.0338, 0.0130 | 0.00 | 0.000 | 0 | 374 |
| path_wrist_experiment_065 | 0.6845, 0.0312, 0.0194 | 0.00 | 0.000 | 0 | 429 |
| path_wrist_experiment_066 | 0.6823, 0.0295, 0.0213 | 0.00 | 0.000 | 0 | 398 |
| path_wrist_experiment_067 | 0.6906, 0.0336, 0.0068 | 19.48 | 2.829 | 1 | 312 |
| path_wrist_experiment_068 | 0.6816, 0.0358, 0.0156 | 0.00 | 0.000 | 0 | 351 |
| path_wrist_experiment_069 | 0.6939, 0.0275, 0.0104 | 0.00 | 0.000 | 0 | 386 |
| path_wrist_experiment_070 | 0.6832, 0.0271, 0.0090 | 33.43 | 18.488 | 2 | 386 |
| path_wrist_experiment_071 | 0.6882, 0.0267, 0.0175 | 27.43 | 15.006 | 1 | 363 |
| path_wrist_experiment_072 | 0.6801, 0.0436, 0.0133 | 3317.55 | 10.137 | 1 | 337 |
| path_wrist_experiment_073 | 0.6861, 0.0398, 0.0148 | 0.00 | 0.000 | 0 | 356 |
| path_wrist_experiment_074 | 0.6918, 0.0379, 0.0114 | 26.03 | 15.948 | 2 | 473 |
| path_wrist_experiment_075 | 0.6913, 0.0347, 0.0088 | 32.75 | 19.718 | 3 | 326 |
| path_wrist_experiment_076 | 0.6863, 0.0369, 0.0170 | 25.47 | 17.713 | 2 | 450 |
| path_wrist_experiment_077 | 0.6959, 0.0386, 0.0118 | 40.15 | 22.313 | 3 | 427 |
| path_wrist_experiment_078 | 0.7072, 0.0386, -0.0031 | 65.24 | 21.123 | 2 | 340 |
| path_wrist_experiment_079 | 0.6895, 0.0370, 0.0011 | 30.99 | 18.133 | 3 | 477 |
| path_wrist_experiment_080 | 0.6811, 0.0431, 0.0058 | 11.26 | 1.027 | 1 | 329 |
| path_wrist_experiment_081 | 0.6890, 0.0426, 0.0156 | 25.73 | 19.238 | 1 | 437 |
| path_wrist_experiment_082 | 0.6814, 0.0381, 0.0067 | 5121.24 | 100.441 | 1 | 404 |
| path_wrist_experiment_083 | 0.6895, 0.0340, -0.0015 | 54.56 | 17.904 | 1 | 350 |
| path_wrist_experiment_084 | 0.6911, 0.0337, -0.0016 | 0.00 | 0.000 | 0 | 346 |
| path_wrist_experiment_085 | 0.6857, 0.0329, -0.0028 | 0.00 | 0.000 | 0 | 328 |
| path_wrist_experiment_086 | 0.6849, 0.0318, 0.0004 | 26.62 | 15.655 | 1 | 284 |
| path_wrist_experiment_087 | 0.6850, 0.0330, 0.0014 | 16.82 | 3.082 | 2 | 275 |
| path_wrist_experiment_088 | 0.6825, 0.0488, -0.0051 | 35.68 | 16.949 | 2 | 274 |
| path_wrist_experiment_089 | 0.6867, 0.0479, 0.0059 | 57.20 | 19.816 | 1 | 396 |
| path_wrist_experiment_090 | 0.6784, 0.0445, 0.0075 | 11509.59 | 15.160 | 1 | 283 |
| path_wrist_experiment_091 | 0.6836, 0.0445, 0.0043 | 19.89 | 3.066 | 1 | 303 |
| path_wrist_experiment_092 | 0.6851, 0.0451, 0.0130 | 21.90 | 13.157 | 1 | 304 |
| path_wrist_experiment_093 | 0.6850, 0.0422, 0.0172 | 28.73 | 18.234 | 2 | 370 |
| path_wrist_experiment_094 | 0.6819, 0.0398, 0.0193 | 0.00 | 0.000 | 0 | 323 |
| path_wrist_experiment_095 | 0.6937, 0.0393, 0.0097 | 27.14 | 14.450 | 2 | 489 |
| path_wrist_experiment_096 | 0.6840, 0.0419, 0.0146 | 43.57 | 15.868 | 3 | 396 |
| path_wrist_experiment_097 | 0.6848, 0.0409, 0.0086 | 0.00 | 0.000 | 0 | 351 |
| path_wrist_experiment_098 | 0.6818, 0.0409, 0.0165 | 0.00 | 0.000 | 0 | 342 |
| path_wrist_experiment_099 | 0.6862, 0.0424, 0.0119 | 0.00 | 0.000 | 0 | 333 |
| path_wrist_experiment_100 | 0.6878, 0.0365, 0.0095 | 0.00 | 0.000 | 0 | 334 |
| path_wrist_experiment_101 | 0.6826, 0.0421, 0.0241 | 23.23 | 14.058 | 1 | 349 |

### D3 parcel 초기 배치 (trial의 첫 관측 static 구간)

| trial | parcel 위치 xyz pelvis (m) | parcel y − box y (m) | yaw (°) | 관측 수 |
|---|---|---:|---:|---:|
| path_wrist_experiment_001 | 0.7082, 0.4805, -0.0945 | 0.4451 | 103.926 | 23 |
| path_wrist_experiment_002 | 0.6869, 0.4525, -0.1065 | 0.4091 | 110.294 | 18 |
| path_wrist_experiment_003 | 0.5951, -0.0009, 0.1065 | -0.0431 | 109.874 | 2 |
| path_wrist_experiment_004 | 0.5715, 0.0262, 0.0590 | -0.0095 | 97.466 | 43 |
| path_wrist_experiment_005 | 0.7570, 0.5704, -0.0787 | 0.5279 | 93.007 | 26 |
| path_wrist_experiment_006 | 0.5496, 0.0015, 0.0830 | -0.0391 | 100.714 | 3 |
| path_wrist_experiment_007 | 0.7427, 0.4977, -0.0653 | 0.4634 | 99.555 | 14 |
| path_wrist_experiment_008 | 0.6981, 0.5057, -0.1542 | 0.4678 | -69.366 | 37 |
| path_wrist_experiment_009 | 0.6740, 0.4334, -0.1165 | 0.3968 | -66.753 | 45 |
| path_wrist_experiment_010 | 0.6613, 0.5070, -0.2586 | 0.4735 | -72.208 | 38 |
| path_wrist_experiment_011 | 0.7093, 0.5186, -0.0821 | 0.4865 | -61.401 | 10 |
| path_wrist_experiment_012 | 0.7798, 0.6572, -0.1821 | 0.6217 | -65.872 | 24 |
| path_wrist_experiment_013 | 0.7592, 0.6427, -0.1729 | 0.6077 | -78.766 | 19 |
| path_wrist_experiment_014 | 0.5613, 0.0164, 0.0620 | -0.0225 | -94.415 | 21 |
| path_wrist_experiment_015 | 0.7050, 0.4630, -0.0546 | 0.4247 | -51.388 | 32 |
| path_wrist_experiment_017 | 0.5645, 0.0225, 0.0671 | -0.0199 | -95.514 | 21 |
| path_wrist_experiment_018 | 0.7604, 0.5694, -0.1352 | 0.5285 | -75.114 | 40 |
| path_wrist_experiment_019 | 0.6553, 0.4038, -0.1094 | 0.3631 | -59.783 | 13 |
| path_wrist_experiment_020 | 0.7267, 0.4672, -0.0192 | 0.4039 | 122.352 | 26 |
| path_wrist_experiment_021 | 0.6710, 0.4144, -0.0588 | 0.3561 | 112.069 | 55 |
| path_wrist_experiment_022 | 0.6158, 0.3232, -0.1335 | 0.2667 | 109.388 | 63 |
| path_wrist_experiment_023 | 0.6972, 0.4940, -0.1425 | 0.4439 | -66.352 | 63 |
| path_wrist_experiment_024 | 0.6838, 0.4909, -0.1476 | 0.4384 | 109.512 | 28 |
| path_wrist_experiment_026 | 0.7176, 0.5442, -0.1149 | 0.4917 | 99.074 | 11 |
| path_wrist_experiment_027 | 0.7016, 0.4968, -0.1061 | 0.4402 | 96.364 | 46 |
| path_wrist_experiment_028 | 0.6749, 0.4460, -0.1091 | 0.3941 | 112.144 | 39 |
| path_wrist_experiment_029 | 0.6710, 0.4555, -0.1678 | 0.4009 | -55.390 | 41 |
| path_wrist_experiment_031 | 0.7169, 0.5332, -0.1120 | 0.4780 | 87.704 | 38 |
| path_wrist_experiment_032 | 0.7344, 0.5455, -0.1064 | 0.4936 | 87.640 | 15 |
| path_wrist_experiment_033 | 0.5681, 0.0135, 0.0797 | -0.0407 | 120.523 | 38 |
| path_wrist_experiment_035 | 0.5639, 0.0321, 0.0584 | -0.0188 | 101.196 | 42 |
| path_wrist_experiment_036 | 0.6821, 0.4229, -0.0872 | 0.3703 | 109.490 | 17 |
| path_wrist_experiment_037 | 0.6971, 0.4108, -0.0750 | 0.3580 | 109.024 | 4 |
| path_wrist_experiment_038 | 0.7069, 0.4130, -0.0193 | 0.3608 | 118.185 | 17 |
| path_wrist_experiment_039 | 0.6720, 0.4120, -0.1011 | 0.3626 | 105.203 | 20 |
| path_wrist_experiment_040 | 0.7757, 0.5117, -0.0204 | 0.4532 | 111.441 | 9 |
| path_wrist_experiment_042 | 0.5888, 0.0254, 0.0448 | -0.0289 | 102.222 | 31 |
| path_wrist_experiment_044 | 0.5186, 0.0186, 0.0614 | -0.0257 | 92.552 | 4 |
| path_wrist_experiment_045 | 0.6507, 0.3702, -0.1100 | 0.3289 | 105.442 | 41 |
| path_wrist_experiment_046 | 0.7189, 0.5187, -0.1337 | 0.4719 | 99.441 | 2 |
| path_wrist_experiment_047 | 0.6576, 0.4372, -0.1789 | 0.3948 | 99.222 | 32 |
| path_wrist_experiment_048 | 0.7479, 0.5558, -0.1279 | 0.5105 | 96.467 | 14 |
| path_wrist_experiment_049 | 0.5309, 0.0192, 0.1089 | -0.0212 | 78.301 | 2 |
| path_wrist_experiment_052 | 0.6993, 0.4726, -0.1123 | 0.4311 | 101.238 | 6 |
| path_wrist_experiment_053 | 0.7088, 0.5258, -0.1788 | 0.4792 | 106.142 | 44 |
| path_wrist_experiment_054 | 0.7299, 0.6037, -0.1858 | 0.5607 | 102.140 | 20 |
| path_wrist_experiment_056 | 0.7146, 0.5686, -0.2020 | 0.5287 | 98.230 | 6 |
| path_wrist_experiment_057 | 0.7069, 0.5294, -0.1507 | 0.4844 | 109.035 | 55 |
| path_wrist_experiment_058 | 0.5734, -0.0124, 0.0608 | -0.0493 | 111.352 | 35 |
| path_wrist_experiment_059 | 0.5621, 0.0262, 0.0631 | -0.0170 | 97.381 | 30 |
| path_wrist_experiment_060 | 0.7898, 0.6115, -0.1109 | 0.5682 | -89.848 | 8 |
| path_wrist_experiment_061 | 0.5611, -0.0125, 0.0372 | -0.0524 | -74.880 | 10 |
| path_wrist_experiment_062 | 0.6521, 0.3571, -0.1447 | 0.3211 | -69.701 | 49 |
| path_wrist_experiment_063 | 0.7312, 0.5344, -0.1504 | 0.4957 | -78.811 | 29 |
| path_wrist_experiment_064 | 0.7715, 0.5129, -0.0471 | 0.4791 | -74.397 | 11 |
| path_wrist_experiment_065 | 0.7375, 0.5735, -0.0776 | 0.5423 | -54.536 | 22 |
| path_wrist_experiment_066 | 0.7434, 0.5675, -0.0694 | 0.5380 | -68.751 | 50 |
| path_wrist_experiment_067 | 0.7590, 0.5712, -0.1187 | 0.5405 | -126.340 | 19 |
| path_wrist_experiment_068 | 0.7340, 0.6057, -0.1701 | 0.5699 | 114.575 | 28 |
| path_wrist_experiment_069 | 0.7514, 0.5975, -0.1559 | 0.5700 | 140.951 | 41 |
| path_wrist_experiment_070 | 0.7320, 0.5647, -0.1322 | 0.5385 | 122.986 | 13 |
| path_wrist_experiment_071 | 0.6138, 0.0218, 0.0265 | -0.0049 | -6.713 | 1 |
| path_wrist_experiment_072 | 0.7409, 0.5599, -0.1251 | 0.5163 | -98.471 | 38 |
| path_wrist_experiment_073 | 0.7357, 0.5627, -0.0433 | 0.5229 | -83.152 | 23 |
| path_wrist_experiment_074 | 0.5900, -0.0168, 0.0374 | -0.0547 | -45.777 | 38 |
| path_wrist_experiment_075 | 0.7426, 0.5414, -0.0943 | 0.4996 | -113.257 | 12 |
| path_wrist_experiment_076 | 0.7510, 0.5822, -0.0796 | 0.5454 | -103.349 | 72 |
| path_wrist_experiment_077 | 0.5955, 0.0033, 0.0266 | -0.0390 | 33.255 | 38 |
| path_wrist_experiment_079 | 0.7575, 0.6089, -0.1095 | 0.5720 | -127.624 | 1 |
| path_wrist_experiment_080 | 0.7564, 0.6333, -0.1529 | 0.5902 | -135.601 | 11 |
| path_wrist_experiment_082 | 0.7479, 0.5593, -0.0732 | 0.5182 | 76.826 | 34 |
| path_wrist_experiment_083 | 0.7562, 0.6151, -0.1074 | 0.5811 | -54.702 | 24 |
| path_wrist_experiment_085 | 0.7574, 0.5662, -0.1281 | 0.5333 | -70.250 | 12 |
| path_wrist_experiment_086 | 0.7497, 0.5347, -0.1218 | 0.5029 | -168.443 | 29 |
| path_wrist_experiment_088 | 0.7362, 0.5536, -0.0710 | 0.5048 | -71.898 | 37 |
| path_wrist_experiment_089 | 0.7168, 0.4856, -0.0772 | 0.4444 | -52.462 | 9 |
| path_wrist_experiment_090 | 0.7478, 0.5351, -0.1260 | 0.4906 | 98.474 | 33 |
| path_wrist_experiment_092 | 0.5766, 0.0264, 0.0381 | -0.0112 | 97.827 | 38 |
| path_wrist_experiment_093 | 0.7509, 0.6134, -0.1361 | 0.5754 | 86.024 | 37 |
| path_wrist_experiment_094 | 0.7595, 0.5846, -0.0716 | 0.5447 | 55.974 | 10 |
| path_wrist_experiment_095 | 0.7703, 0.6198, -0.0942 | 0.5859 | -104.500 | 24 |
| path_wrist_experiment_096 | 0.7782, 0.6282, -0.1259 | 0.5863 | -99.787 | 45 |
| path_wrist_experiment_097 | 0.7715, 0.6056, -0.0831 | 0.5647 | -110.497 | 22 |
| path_wrist_experiment_098 | 0.5844, 0.0208, 0.0536 | -0.0201 | -81.708 | 17 |
| path_wrist_experiment_100 | 0.5989, 0.0210, 0.0413 | -0.0155 | -87.159 | 2 |
| path_wrist_experiment_101 | 0.5786, 0.0188, 0.0465 | -0.0226 | -86.263 | 14 |

- parcel 거리: global median [0.7085119179396451, 0.5017272445742295, -0.09783364026458169] m; trial별 거리 p50/p90/max 101.76 / 529.34 / 555.13 mm; 최대 쌍 거리 744.10 mm.
- parcel yaw circular median 100.714°, 절대 원형 편차 p50/p90 32.062 / 172.767°.
- 기대 조건(y < 0, global median 거리 ≤300 mm) 이탈 trial: path_wrist_experiment_001, path_wrist_experiment_002, path_wrist_experiment_003, path_wrist_experiment_004, path_wrist_experiment_005, path_wrist_experiment_006, path_wrist_experiment_007, path_wrist_experiment_008, path_wrist_experiment_009, path_wrist_experiment_010, path_wrist_experiment_011, path_wrist_experiment_012, path_wrist_experiment_013, path_wrist_experiment_014, path_wrist_experiment_015, path_wrist_experiment_017, path_wrist_experiment_018, path_wrist_experiment_019, path_wrist_experiment_020, path_wrist_experiment_021, path_wrist_experiment_022, path_wrist_experiment_023, path_wrist_experiment_024, path_wrist_experiment_026, path_wrist_experiment_027, path_wrist_experiment_028, path_wrist_experiment_029, path_wrist_experiment_031, path_wrist_experiment_032, path_wrist_experiment_033, path_wrist_experiment_035, path_wrist_experiment_036, path_wrist_experiment_037, path_wrist_experiment_038, path_wrist_experiment_039, path_wrist_experiment_040, path_wrist_experiment_042, path_wrist_experiment_044, path_wrist_experiment_045, path_wrist_experiment_046, path_wrist_experiment_047, path_wrist_experiment_048, path_wrist_experiment_049, path_wrist_experiment_052, path_wrist_experiment_053, path_wrist_experiment_054, path_wrist_experiment_056, path_wrist_experiment_057, path_wrist_experiment_058, path_wrist_experiment_059, path_wrist_experiment_060, path_wrist_experiment_061, path_wrist_experiment_062, path_wrist_experiment_063, path_wrist_experiment_064, path_wrist_experiment_065, path_wrist_experiment_066, path_wrist_experiment_067, path_wrist_experiment_068, path_wrist_experiment_069, path_wrist_experiment_070, path_wrist_experiment_071, path_wrist_experiment_072, path_wrist_experiment_073, path_wrist_experiment_074, path_wrist_experiment_075, path_wrist_experiment_076, path_wrist_experiment_077, path_wrist_experiment_079, path_wrist_experiment_080, path_wrist_experiment_082, path_wrist_experiment_083, path_wrist_experiment_085, path_wrist_experiment_086, path_wrist_experiment_088, path_wrist_experiment_089, path_wrist_experiment_090, path_wrist_experiment_092, path_wrist_experiment_093, path_wrist_experiment_094, path_wrist_experiment_095, path_wrist_experiment_096, path_wrist_experiment_097, path_wrist_experiment_098, path_wrist_experiment_100, path_wrist_experiment_101.
- 첫 parcel static 관측이 없는 trial: path_wrist_experiment_016, path_wrist_experiment_025, path_wrist_experiment_030, path_wrist_experiment_034, path_wrist_experiment_041, path_wrist_experiment_043, path_wrist_experiment_050, path_wrist_experiment_051, path_wrist_experiment_055, path_wrist_experiment_078, path_wrist_experiment_081, path_wrist_experiment_084, path_wrist_experiment_087, path_wrist_experiment_091, path_wrist_experiment_099.

### D4 support-z outlier static segments

- 물체별 전체 static-segment 중앙값 z (m): {"box": -0.12286300308994798, "parcel_orange": -0.1967288832774809}; static segment 수 {'box': 359, 'parcel_orange': 382}; 이탈 segment 수 399.
| trial | object | segment | support z / median Δ (m) | fit obs/inliers | raw static obs | IPPE h1 reproj p50/p90 px; depth p50/p90 m | IPPE h2 reproj p50/p90 px; depth p50/p90 m |
|---|---|---:|---|---:|---:|---|---|
| path_wrist_experiment_007 | box | 1 | -60.3734 / -60.2506 | 0/0 | 127 | 0.257/0.346; 0.773/0.776 | 0.528/0.789; 0.772/0.775 |
| path_wrist_experiment_007 | box | 2 | -169.3087 / -169.1859 | 0/0 | 114 | 0.256/0.346; 0.773/0.776 | 0.528/0.787; 0.772/0.775 |
| path_wrist_experiment_007 | box | 3 | -160.4958 / -160.3730 | 0/0 | 113 | 0.257/0.346; 0.773/0.776 | 0.528/0.787; 0.772/0.775 |
| path_wrist_experiment_007 | box | 4 | -105.6740 / -105.5512 | 0/0 | 112 | 0.257/0.346; 0.773/0.776 | 0.528/0.788; 0.772/0.775 |
| path_wrist_experiment_007 | box | 5 | 14.0402 / +14.1631 | 0/0 | 101 | 0.257/0.346; 0.773/0.776 | 0.528/0.789; 0.772/0.775 |
| path_wrist_experiment_007 | box | 6 | -56.0734 / -55.9506 | 0/0 | 82 | 0.257/0.337; 0.772/0.776 | 0.526/0.790; 0.772/0.775 |
| path_wrist_experiment_007 | box | 7 | -65.8012 / -65.6783 | 0/0 | 58 | 0.255/0.324; 0.773/0.775 | 0.523/0.790; 0.772/0.774 |
| path_wrist_experiment_008 | box | 1 | 2.1003 / +2.2232 | 0/0 | 130 | 0.270/0.369; 0.783/0.790 | 0.557/0.783; 0.782/0.790 |
| path_wrist_experiment_008 | box | 2 | -23.5386 / -23.4158 | 0/0 | 125 | 0.269/0.367; 0.783/0.791 | 0.557/0.783; 0.782/0.790 |
| path_wrist_experiment_008 | box | 3 | -3.1526 / -3.0297 | 0/0 | 113 | 0.269/0.367; 0.783/0.790 | 0.557/0.783; 0.783/0.790 |
| path_wrist_experiment_008 | box | 4 | -0.8000 / -0.6772 | 0/0 | 108 | 0.269/0.367; 0.783/0.790 | 0.557/0.783; 0.782/0.790 |
| path_wrist_experiment_008 | box | 5 | -20.7109 / -20.5880 | 0/0 | 97 | 0.271/0.367; 0.783/0.792 | 0.557/0.783; 0.783/0.791 |
| path_wrist_experiment_008 | box | 6 | -13.6391 / -13.5163 | 0/0 | 96 | 0.270/0.367; 0.783/0.792 | 0.557/0.783; 0.783/0.791 |
| path_wrist_experiment_008 | box | 7 | -6.5775 / -6.4547 | 0/0 | 95 | 0.269/0.367; 0.783/0.792 | 0.557/0.783; 0.783/0.791 |
| path_wrist_experiment_008 | box | 8 | -0.7382 / -0.6154 | 0/0 | 75 | 0.269/0.367; 0.783/0.785 | 0.557/0.783; 0.783/0.786 |
| path_wrist_experiment_008 | box | 9 | -1.0174 / -0.8945 | 0/0 | 72 | 0.275/0.367; 0.783/0.785 | 0.557/0.783; 0.783/0.786 |
| path_wrist_experiment_008 | box | 10 | 2.5154 / +2.6383 | 0/0 | 27 | 0.266/0.352; 0.776/0.783 | 0.528/0.598; 0.775/0.783 |
| path_wrist_experiment_008 | box | 11 | -0.9711 / -0.8483 | 0/0 | 18 | 0.264/0.389; 0.776/0.779 | 0.528/0.587; 0.775/0.778 |
| path_wrist_experiment_008 | box | 12 | -0.9363 / -0.8134 | 0/0 | 3 | 0.261/0.261; 0.776/0.776 | 0.528/0.528; 0.775/0.775 |
| path_wrist_experiment_008 | box | 13 | 0.5011 / +0.6240 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_009 | box | 1 | 22.1741 / +22.2969 | 0/0 | 3 | 0.039/0.040; 0.776/0.777 | 0.568/0.569; 0.775/0.776 |
| path_wrist_experiment_009 | box | 2 | 61.0521 / +61.1750 | 0/0 | 2 | 0.039/0.040; 0.776/0.777 | 0.569/0.569; 0.775/0.776 |
| path_wrist_experiment_009 | box | 3 | -127.6841 / -127.5612 | 0/0 | 1 | 0.039/0.039; 0.777/0.777 | 0.568/0.568; 0.776/0.776 |
| path_wrist_experiment_009 | box | 4 | 88.8011 / +88.9240 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_010 | box | 2 | -1.9389 / -1.8161 | 0/0 | 37 | 0.220/0.300; 0.789/0.803 | 0.522/0.569; 0.788/0.803 |
| path_wrist_experiment_010 | box | 3 | -3.6220 / -3.4991 | 0/0 | 26 | 0.219/0.297; 0.790/0.804 | 0.511/0.546; 0.789/0.804 |
| path_wrist_experiment_019 | box | 2 | 29.4014 / +29.5242 | 0/0 | 4 | 0.435/0.457; 0.757/0.760 | 0.631/0.692; 0.756/0.759 |
| path_wrist_experiment_019 | box | 3 | -12.5518 / -12.4290 | 0/0 | 3 | 0.455/0.457; 0.757/0.760 | 0.660/0.697; 0.756/0.760 |
| path_wrist_experiment_020 | box | 1 | 47.6492 / +47.7721 | 0/0 | 98 | 0.281/0.340; 0.781/0.787 | 0.532/0.645; 0.780/0.786 |
| path_wrist_experiment_020 | box | 2 | 53.1336 / +53.2565 | 0/0 | 55 | 0.276/0.335; 0.781/0.786 | 0.527/0.727; 0.780/0.785 |
| path_wrist_experiment_020 | box | 3 | 190.6520 / +190.7748 | 0/0 | 44 | 0.283/0.338; 0.782/0.786 | 0.529/0.782; 0.781/0.786 |
| path_wrist_experiment_020 | box | 4 | -159.3591 / -159.2362 | 0/0 | 37 | 0.281/0.337; 0.782/0.786 | 0.532/0.781; 0.782/0.786 |
| path_wrist_experiment_020 | box | 5 | 121.9900 / +122.1129 | 0/0 | 31 | 0.263/0.340; 0.782/0.786 | 0.526/0.782; 0.782/0.786 |
| path_wrist_experiment_020 | box | 6 | 42.7323 / +42.8552 | 0/0 | 18 | 0.112/0.359; 0.782/0.786 | 0.520/0.787; 0.781/0.786 |
| path_wrist_experiment_020 | box | 7 | 63.2584 / +63.3812 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_021 | box | 1 | -96.1565 / -96.0337 | 0/0 | 137 | 0.176/0.329; 0.783/0.790 | 0.543/0.777; 0.782/0.790 |
| path_wrist_experiment_021 | box | 2 | 1.2167 / +1.3396 | 0/0 | 134 | 0.176/0.329; 0.783/0.790 | 0.543/0.778; 0.782/0.790 |
| path_wrist_experiment_021 | box | 3 | 13.6267 / +13.7496 | 0/0 | 2 | 0.246/0.389; 0.777/0.781 | 0.669/0.767; 0.776/0.780 |
| path_wrist_experiment_021 | box | 4 | -7.2599 / -7.1370 | 0/0 | 1 | 0.425/0.425; 0.772/0.772 | 0.791/0.791; 0.771/0.771 |
| path_wrist_experiment_021 | box | 5 | 33.3936 / +33.5165 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_022 | box | 8 | 0.0895 / +0.2124 | 0/0 | 278 | 0.258/0.398; 0.774/0.784 | 0.645/0.807; 0.773/0.782 |
| path_wrist_experiment_022 | box | 14 | -7.2328 / -7.1099 | 0/0 | 22 | 0.259/0.312; 0.773/0.776 | 0.535/0.803; 0.772/0.774 |
| path_wrist_experiment_022 | box | 15 | -54.0929 / -53.9700 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_023 | box | 0 | 14.1858 / +14.3086 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_024 | box | 1 | 892711351958.1412 / +892711351958.2640 | 0/0 | 88 | 0.273/0.329; 0.773/0.787 | 0.535/0.805; 0.771/0.786 |
| path_wrist_experiment_024 | box | 2 | -23611880300541.2578 / -23611880300541.1367 | 0/0 | 65 | 0.274/0.322; 0.772/0.787 | 0.530/0.831; 0.771/0.786 |
| path_wrist_experiment_024 | box | 3 | -1611563380702.4556 / -1611563380702.3328 | 0/0 | 60 | 0.274/0.320; 0.772/0.787 | 0.528/0.809; 0.771/0.786 |
| path_wrist_experiment_024 | box | 4 | -10567921424242.4141 / -10567921424242.2910 | 0/0 | 54 | 0.273/0.317; 0.772/0.787 | 0.536/0.836; 0.771/0.786 |
| path_wrist_experiment_024 | box | 5 | 1988471509768.3667 / +1988471509768.4895 | 0/0 | 50 | 0.268/0.311; 0.771/0.787 | 0.557/0.851; 0.771/0.786 |
| path_wrist_experiment_024 | box | 6 | -516884588046.2552 / -516884588046.1323 | 0/0 | 40 | 0.273/0.311; 0.771/0.779 | 0.571/0.872; 0.771/0.777 |
| path_wrist_experiment_024 | box | 7 | 88998166236.7544 / +88998166236.8773 | 0/0 | 26 | 0.274/0.311; 0.771/0.776 | 0.547/0.827; 0.771/0.775 |
| path_wrist_experiment_024 | box | 8 | 1851833179223.4844 / +1851833179223.6072 | 0/0 | 18 | 0.257/0.312; 0.770/0.776 | 0.619/0.856; 0.770/0.775 |
| path_wrist_experiment_024 | box | 9 | 10091528403064.8281 / +10091528403064.9512 | 0/0 | 17 | 0.261/0.312; 0.770/0.776 | 0.582/0.859; 0.769/0.775 |
| path_wrist_experiment_024 | box | 10 | -62227807803.9251 / -62227807803.8022 | 0/0 | 5 | 0.188/0.268; 0.771/0.777 | 0.524/0.627; 0.770/0.777 |
| path_wrist_experiment_025 | box | 1 | 77.4277 / +77.5506 | 0/0 | 58 | 0.268/0.308; 0.775/0.786 | 0.535/0.802; 0.774/0.785 |
| path_wrist_experiment_025 | box | 2 | 3.8676 / +3.9905 | 0/0 | 54 | 0.267/0.297; 0.775/0.787 | 0.505/0.801; 0.775/0.786 |
| path_wrist_experiment_025 | box | 3 | 13.5539 / +13.6768 | 0/0 | 53 | 0.267/0.296; 0.775/0.787 | 0.483/0.773; 0.775/0.786 |
| path_wrist_experiment_025 | box | 4 | 40.9171 / +41.0400 | 0/0 | 52 | 0.262/0.297; 0.775/0.787 | 0.505/0.786; 0.775/0.786 |
| path_wrist_experiment_025 | box | 5 | 12.1084 / +12.2312 | 0/0 | 49 | 0.257/0.297; 0.775/0.787 | 0.528/0.692; 0.775/0.786 |
| path_wrist_experiment_025 | box | 6 | -169.8172 / -169.6944 | 0/0 | 36 | 0.257/0.298; 0.774/0.785 | 0.537/0.665; 0.774/0.784 |
| path_wrist_experiment_025 | box | 7 | -38.2295 / -38.1066 | 0/0 | 35 | 0.257/0.298; 0.774/0.785 | 0.528/0.662; 0.774/0.784 |
| path_wrist_experiment_025 | box | 8 | 2.1083 / +2.2312 | 0/0 | 20 | 0.223/0.297; 0.773/0.784 | 0.571/0.686; 0.772/0.783 |
| path_wrist_experiment_025 | box | 9 | 56.1501 / +56.2729 | 0/0 | 8 | 0.223/0.262; 0.774/0.778 | 0.442/0.665; 0.774/0.778 |
| path_wrist_experiment_025 | box | 10 | -8.1098 / -7.9870 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_026 | box | 1 | 5.5642 / +5.6871 | 0/0 | 144 | 0.317/0.405; 0.785/0.787 | 0.528/0.800; 0.784/0.786 |
| path_wrist_experiment_026 | box | 2 | 189.7079 / +189.8307 | 0/0 | 142 | 0.317/0.405; 0.785/0.787 | 0.529/0.800; 0.784/0.786 |
| path_wrist_experiment_026 | box | 3 | -55.0741 / -54.9513 | 0/0 | 9 | 0.311/0.342; 0.776/0.782 | 0.524/0.603; 0.775/0.781 |
| path_wrist_experiment_026 | box | 4 | 27.6408 / +27.7637 | 0/0 | 7 | 0.311/0.355; 0.776/0.779 | 0.396/0.651; 0.775/0.778 |
| path_wrist_experiment_026 | box | 5 | -16.1882 / -16.0653 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_028 | box | 1 | 304.0540 / +304.1768 | 0/0 | 88 | 0.256/0.392; 0.778/0.785 | 0.523/0.783; 0.777/0.785 |
| path_wrist_experiment_028 | box | 2 | -8.3521 / -8.2292 | 0/0 | 82 | 0.257/0.392; 0.778/0.786 | 0.523/0.783; 0.777/0.785 |
| path_wrist_experiment_028 | box | 3 | 0.0913 / +0.2142 | 0/0 | 62 | 0.257/0.385; 0.776/0.784 | 0.523/0.782; 0.776/0.783 |
| path_wrist_experiment_028 | box | 4 | -1.3474 / -1.2245 | 0/0 | 61 | 0.256/0.392; 0.776/0.784 | 0.523/0.783; 0.776/0.783 |
| path_wrist_experiment_028 | box | 5 | 15.1543 / +15.2771 | 0/0 | 4 | 0.258/0.262; 0.774/0.784 | 0.297/0.451; 0.774/0.783 |
| path_wrist_experiment_028 | box | 6 | 5.9283 / +6.0512 | 0/0 | 3 | 0.255/0.259; 0.776/0.785 | 0.299/0.472; 0.775/0.784 |
| path_wrist_experiment_028 | box | 7 | 1.1970 / +1.3198 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_031 | box | 1 | 1.6957 / +1.8186 | 0/0 | 116 | 0.260/0.323; 0.782/0.787 | 0.523/0.750; 0.781/0.786 |
| path_wrist_experiment_031 | box | 2 | 1.6640 / +1.7869 | 0/0 | 115 | 0.260/0.323; 0.782/0.787 | 0.523/0.751; 0.781/0.786 |
| path_wrist_experiment_031 | box | 3 | -19.4681 / -19.3452 | 0/0 | 77 | 0.232/0.324; 0.783/0.790 | 0.523/0.644; 0.782/0.789 |
| path_wrist_experiment_031 | box | 4 | 2.6733 / +2.7962 | 0/0 | 27 | 0.260/0.325; 0.777/0.785 | 0.448/0.592; 0.777/0.784 |
| path_wrist_experiment_031 | box | 5 | 2.2521 / +2.3750 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_032 | box | 1 | 1001.3154 / +1001.4382 | 0/0 | 100 | 0.275/0.325; 0.784/0.789 | 0.522/0.641; 0.783/0.789 |
| path_wrist_experiment_032 | box | 2 | -587.9987 / -587.8758 | 0/0 | 94 | 0.276/0.326; 0.785/0.789 | 0.523/0.642; 0.784/0.789 |
| path_wrist_experiment_032 | box | 3 | 11.8779 / +12.0008 | 0/0 | 45 | 0.312/0.324; 0.783/0.788 | 0.522/0.563; 0.782/0.787 |
| path_wrist_experiment_032 | box | 4 | 3.7698 / +3.8927 | 0/0 | 12 | 0.318/0.399; 0.784/0.788 | 0.523/0.558; 0.783/0.787 |
| path_wrist_experiment_032 | box | 5 | 16.6990 / +16.8219 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_033 | box | 1 | 999.2233 / +999.3461 | 0/0 | 53 | 0.265/0.321; 0.773/0.786 | 0.521/0.799; 0.772/0.785 |
| path_wrist_experiment_033 | box | 2 | -33.9307 / -33.8078 | 0/0 | 52 | 0.265/0.321; 0.773/0.786 | 0.522/0.799; 0.772/0.785 |
| path_wrist_experiment_033 | box | 3 | -104.1029 / -103.9801 | 0/0 | 41 | 0.265/0.303; 0.773/0.786 | 0.518/0.775; 0.772/0.786 |
| path_wrist_experiment_033 | box | 4 | -234.1667 / -234.0438 | 0/0 | 34 | 0.258/0.303; 0.772/0.786 | 0.519/0.774; 0.772/0.786 |
| path_wrist_experiment_033 | box | 5 | 38.2661 / +38.3890 | 0/0 | 29 | 0.252/0.296; 0.772/0.786 | 0.517/0.775; 0.771/0.786 |
| path_wrist_experiment_033 | box | 6 | -36.1884 / -36.0655 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_034 | box | 1 | 1070.0996 / +1070.2225 | 0/0 | 101 | 0.262/0.327; 0.775/0.787 | 0.517/0.773; 0.774/0.786 |
| path_wrist_experiment_034 | box | 2 | 1062.3455 / +1062.4684 | 0/0 | 79 | 0.263/0.319; 0.775/0.786 | 0.517/0.643; 0.775/0.785 |
| path_wrist_experiment_034 | box | 3 | 1585.2068 / +1585.3297 | 0/0 | 73 | 0.263/0.318; 0.774/0.786 | 0.516/0.643; 0.773/0.785 |
| path_wrist_experiment_034 | box | 4 | -855.6758 / -855.5530 | 0/0 | 69 | 0.263/0.314; 0.772/0.786 | 0.516/0.643; 0.773/0.785 |
| path_wrist_experiment_034 | box | 5 | 392.1026 / +392.2254 | 0/0 | 63 | 0.263/0.311; 0.772/0.786 | 0.516/0.644; 0.772/0.785 |
| path_wrist_experiment_034 | box | 6 | 285.3005 / +285.4234 | 0/0 | 1 | 0.288/0.288; 0.772/0.772 | 0.453/0.453; 0.771/0.771 |
| path_wrist_experiment_034 | box | 7 | 59.1885 / +59.3114 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_036 | box | 1 | 113.4936 / +113.6165 | 0/0 | 82 | 0.270/0.327; 0.785/0.787 | 0.522/0.643; 0.784/0.787 |
| path_wrist_experiment_036 | box | 2 | 172.9031 / +173.0259 | 0/0 | 81 | 0.270/0.327; 0.785/0.787 | 0.522/0.643; 0.784/0.787 |
| path_wrist_experiment_036 | box | 3 | 103.2800 / +103.4029 | 0/0 | 68 | 0.265/0.322; 0.785/0.787 | 0.523/0.663; 0.784/0.787 |
| path_wrist_experiment_036 | box | 4 | 93.3836 / +93.5065 | 0/0 | 29 | 0.312/0.327; 0.785/0.787 | 0.521/0.551; 0.784/0.787 |
| path_wrist_experiment_036 | box | 5 | 34.1178 / +34.2406 | 0/0 | 17 | 0.317/0.327; 0.785/0.787 | 0.521/0.635; 0.784/0.786 |
| path_wrist_experiment_036 | box | 6 | 229.9079 / +230.0308 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_037 | box | 1 | 2.7509 / +2.8738 | 0/0 | 80 | 0.268/0.395; 0.778/0.790 | 0.550/0.797; 0.777/0.789 |
| path_wrist_experiment_037 | box | 2 | -4.7010 / -4.5781 | 0/0 | 79 | 0.267/0.395; 0.778/0.790 | 0.544/0.798; 0.777/0.789 |
| path_wrist_experiment_037 | box | 3 | 100.7982 / +100.9211 | 0/0 | 56 | 0.267/0.395; 0.778/0.789 | 0.595/0.795; 0.777/0.788 |
| path_wrist_experiment_037 | box | 4 | -21.8645 / -21.7417 | 0/0 | 42 | 0.267/0.395; 0.778/0.785 | 0.643/0.795; 0.776/0.784 |
| path_wrist_experiment_037 | box | 5 | 23.6896 / +23.8125 | 0/0 | 13 | 0.393/0.395; 0.778/0.778 | 0.795/0.795; 0.776/0.777 |
| path_wrist_experiment_037 | box | 6 | 318.8107 / +318.9336 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_038 | box | 1 | 1.8064 / +1.9293 | 0/0 | 11 | 0.267/0.321; 0.772/0.786 | 0.467/0.544; 0.771/0.785 |
| path_wrist_experiment_038 | box | 2 | 116.8627 / +116.9856 | 0/0 | 2 | 0.180/0.245; 0.773/0.775 | 0.421/0.519; 0.772/0.774 |
| path_wrist_experiment_038 | box | 3 | 19.9350 / +20.0579 | 0/0 | 1 | 0.261/0.261; 0.769/0.769 | 0.298/0.298; 0.769/0.769 |
| path_wrist_experiment_039 | box | 1 | 0.1697 / +0.2926 | 0/0 | 53 | 0.261/0.378; 0.778/0.786 | 0.528/0.803; 0.777/0.785 |
| path_wrist_experiment_039 | box | 2 | 0.8412 / +0.9641 | 0/0 | 49 | 0.258/0.325; 0.777/0.785 | 0.521/0.803; 0.777/0.784 |
| path_wrist_experiment_039 | box | 3 | 2.6913 / +2.8142 | 0/0 | 33 | 0.253/0.319; 0.778/0.783 | 0.518/0.803; 0.777/0.783 |
| path_wrist_experiment_039 | box | 4 | 53.3142 / +53.4370 | 0/0 | 31 | 0.253/0.321; 0.778/0.784 | 0.483/0.803; 0.777/0.783 |
| path_wrist_experiment_039 | box | 5 | -45.9391 / -45.8162 | 0/0 | 23 | 0.253/0.322; 0.776/0.779 | 0.518/0.803; 0.775/0.778 |
| path_wrist_experiment_039 | box | 6 | 3.3008 / +3.4237 | 0/0 | 10 | 0.252/0.259; 0.774/0.779 | 0.304/0.678; 0.774/0.778 |
| path_wrist_experiment_040 | box | 1 | -271.8216 / -271.6987 | 0/0 | 18 | 0.283/0.503; 0.766/0.774 | 0.574/1.046; 0.765/0.773 |
| path_wrist_experiment_040 | box | 2 | -208.9099 / -208.7870 | 0/0 | 17 | 0.259/0.509; 0.766/0.774 | 0.574/1.046; 0.766/0.773 |
| path_wrist_experiment_040 | box | 3 | -2.1075 / -1.9847 | 0/0 | 16 | 0.259/0.483; 0.766/0.774 | 0.574/1.046; 0.765/0.773 |
| path_wrist_experiment_040 | box | 5 | -11.3825 / -11.2596 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_042 | box | 1 | -89.2625 / -89.1396 | 0/0 | 83 | 0.268/0.324; 0.776/0.786 | 0.545/0.805; 0.775/0.786 |
| path_wrist_experiment_042 | box | 2 | -117.6337 / -117.5108 | 0/0 | 75 | 0.268/0.324; 0.776/0.788 | 0.545/0.805; 0.775/0.787 |
| path_wrist_experiment_042 | box | 3 | -9.7711 / -9.6482 | 0/0 | 53 | 0.268/0.324; 0.776/0.786 | 0.546/0.805; 0.775/0.785 |
| path_wrist_experiment_042 | box | 4 | -0.8979 / -0.7751 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_044 | box | 1 | -0.0211 / +0.1018 | 0/0 | 1 | 0.250/0.250; 0.779/0.779 | 0.297/0.297; 0.778/0.778 |
| path_wrist_experiment_045 | box | 1 | 624.6870 / +624.8099 | 0/0 | 22 | 0.231/0.307; 0.777/0.789 | 0.534/0.606; 0.777/0.789 |
| path_wrist_experiment_045 | box | 2 | -284.0024 / -283.8795 | 0/0 | 21 | 0.209/0.308; 0.777/0.789 | 0.542/0.612; 0.777/0.789 |
| path_wrist_experiment_045 | box | 3 | -253.4229 / -253.3000 | 0/0 | 19 | 0.060/0.304; 0.774/0.790 | 0.542/0.564; 0.773/0.789 |
| path_wrist_experiment_045 | box | 4 | -579.4263 / -579.3034 | 0/0 | 1 | 0.258/0.258; 0.778/0.778 | 0.291/0.291; 0.777/0.777 |
| path_wrist_experiment_045 | box | 5 | -578.0469 / -577.9240 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_047 | box | 0 | 18.0451 / +18.1680 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_053 | box | 1 | 1.6690 / +1.7918 | 0/0 | 70 | 0.258/0.317; 0.782/0.790 | 0.519/0.777; 0.782/0.789 |
| path_wrist_experiment_053 | box | 2 | 1.1659 / +1.2887 | 0/0 | 69 | 0.258/0.317; 0.782/0.790 | 0.519/0.777; 0.782/0.789 |
| path_wrist_experiment_053 | box | 3 | 0.7394 / +0.8622 | 0/0 | 67 | 0.258/0.317; 0.782/0.790 | 0.519/0.778; 0.782/0.789 |
| path_wrist_experiment_053 | box | 4 | -0.0103 / +0.1126 | 0/0 | 37 | 0.239/0.296; 0.787/0.790 | 0.519/0.639; 0.787/0.789 |
| path_wrist_experiment_053 | box | 5 | -1.3510 / -1.2282 | 0/0 | 31 | 0.257/0.305; 0.781/0.790 | 0.519/0.639; 0.781/0.789 |
| path_wrist_experiment_053 | box | 6 | 2.0617 / +2.1846 | 0/0 | 6 | 0.257/0.287; 0.785/0.790 | 0.519/0.651; 0.785/0.789 |
| path_wrist_experiment_053 | box | 7 | -1.9802 / -1.8573 | 0/0 | 1 | 0.262/0.262; 0.776/0.776 | 0.292/0.292; 0.775/0.775 |
| path_wrist_experiment_053 | box | 8 | -2.3959 / -2.2731 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_059 | box | 1 | 11.8918 / +12.0147 | 0/0 | 88 | 0.253/0.339; 0.781/0.790 | 0.518/0.787; 0.780/0.789 |
| path_wrist_experiment_059 | box | 2 | 0.0721 / +0.1950 | 0/0 | 85 | 0.253/0.339; 0.781/0.790 | 0.519/0.789; 0.780/0.789 |
| path_wrist_experiment_059 | box | 3 | 2.2181 / +2.3409 | 0/0 | 4 | 0.243/0.256; 0.785/0.794 | 0.580/0.735; 0.784/0.793 |
| path_wrist_experiment_059 | box | 4 | -57.5305 / -57.4076 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_072 | box | 0 | -0.4256 / -0.3027 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_082 | box | 0 | -5.1540 / -5.0311 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_090 | box | 0 | -9.3937 / -9.2709 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_001 | parcel_orange | 3 | -0.0253 / +0.1714 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_002 | parcel_orange | 1 | 3359.8658 / +3360.0626 | 0/0 | 16 | 0.425/0.595; 0.887/0.905 | 0.697/0.807; 0.886/0.904 |
| path_wrist_experiment_002 | parcel_orange | 2 | -85.2545 / -85.0578 | 0/0 | 14 | 0.424/0.597; 0.887/0.905 | 0.697/0.812; 0.886/0.904 |
| path_wrist_experiment_002 | parcel_orange | 3 | -93.0642 / -92.8674 | 0/0 | 2 | 0.397/0.437; 0.888/0.889 | 0.683/0.705; 0.886/0.888 |
| path_wrist_experiment_002 | parcel_orange | 4 | 148.6805 / +148.8772 | 0/0 | 1 | 0.346/0.346; 0.889/0.889 | 0.656/0.656; 0.888/0.888 |
| path_wrist_experiment_002 | parcel_orange | 5 | 857.6413 / +857.8380 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_003 | parcel_orange | 0 | -13.0198 / -12.8230 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_003 | parcel_orange | 1 | 0.0313 / +0.2280 | 2/2 | 2 | 0.396/0.532; 0.678/0.680 | 0.539/0.644; 0.678/0.679 |
| path_wrist_experiment_004 | parcel_orange | 0 | -1.1450 / -0.9483 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_004 | parcel_orange | 1 | -0.0435 / +0.1532 | 43/43 | 43 | 0.119/0.276; 0.679/0.689 | 0.848/0.939; 0.678/0.688 |
| path_wrist_experiment_005 | parcel_orange | 1 | 0.0439 / +0.2407 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_006 | parcel_orange | 0 | -0.0296 / +0.1671 | 3/3 | 3 | 0.334/0.451; 0.634/0.635 | 1.540/1.626; 0.631/0.632 |
| path_wrist_experiment_007 | parcel_orange | 3 | -0.0196 / +0.1771 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_008 | parcel_orange | 2 | -0.0444 / +0.1524 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_009 | parcel_orange | 1 | -13.2763 / -13.0796 | 0/0 | 45 | 0.261/0.436; 0.896/0.912 | 0.571/0.698; 0.895/0.911 |
| path_wrist_experiment_009 | parcel_orange | 2 | -9.2524 / -9.0557 | 0/0 | 15 | 0.249/0.352; 0.894/0.908 | 0.571/0.700; 0.894/0.908 |
| path_wrist_experiment_009 | parcel_orange | 3 | 0.3718 / +0.5685 | 0/0 | 10 | 0.275/0.341; 0.895/0.909 | 0.604/0.692; 0.894/0.908 |
| path_wrist_experiment_009 | parcel_orange | 4 | 1.8556 / +2.0524 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_010 | parcel_orange | 0 | -0.3662 / -0.1694 | 38/38 | 38 | 0.248/0.323; 0.992/1.015 | 0.582/0.648; 0.991/1.014 |
| path_wrist_experiment_010 | parcel_orange | 1 | -0.5049 / -0.3082 | 0/0 | 38 | 0.248/0.323; 0.992/1.015 | 0.582/0.648; 0.991/1.014 |
| path_wrist_experiment_010 | parcel_orange | 2 | 4.4455 / +4.6423 | 0/0 | 29 | 0.236/0.294; 0.992/0.999 | 0.581/0.638; 0.991/0.998 |
| path_wrist_experiment_010 | parcel_orange | 3 | -2.2450 / -2.0483 | 0/0 | 15 | 0.191/0.277; 0.993/1.016 | 0.542/0.626; 0.992/1.015 |
| path_wrist_experiment_010 | parcel_orange | 4 | -1.0178 / -0.8211 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_011 | parcel_orange | 3 | -0.0295 / +0.1672 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_012 | parcel_orange | 1 | -398.3080 / -398.1113 | 0/0 | 3 | 0.471/0.476; 1.016/1.017 | 0.600/0.611; 1.016/1.016 |
| path_wrist_experiment_012 | parcel_orange | 2 | -227.4534 / -227.2567 | 0/0 | 2 | 0.469/0.470; 1.015/1.016 | 0.586/0.597; 1.014/1.016 |
| path_wrist_experiment_012 | parcel_orange | 3 | -429.3307 / -429.1340 | 0/0 | 1 | 0.471/0.471; 1.016/1.016 | 0.600/0.600; 1.016/1.016 |
| path_wrist_experiment_012 | parcel_orange | 4 | 127.0784 / +127.2752 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_013 | parcel_orange | 1 | -10.7304 / -10.5337 | 0/0 | 19 | 0.518/0.720; 1.004/1.020 | 0.808/1.005; 1.003/1.019 |
| path_wrist_experiment_013 | parcel_orange | 2 | -2.8982 / -2.7015 | 0/0 | 12 | 0.541/0.713; 1.004/1.018 | 0.825/0.988; 1.003/1.016 |
| path_wrist_experiment_013 | parcel_orange | 3 | -17.9605 / -17.7638 | 0/0 | 1 | 0.216/0.216; 1.005/1.005 | 0.531/0.531; 1.005/1.005 |
| path_wrist_experiment_013 | parcel_orange | 4 | -5.4838 / -5.2870 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_014 | parcel_orange | 0 | -1.0672 / -0.8705 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_014 | parcel_orange | 1 | -0.0418 / +0.1549 | 21/21 | 21 | 0.266/0.419; 0.683/0.691 | 0.794/1.120; 0.681/0.691 |
| path_wrist_experiment_015 | parcel_orange | 1 | -2.5742 / -2.3775 | 0/0 | 32 | 0.484/0.677; 0.872/0.884 | 0.621/0.756; 0.871/0.883 |
| path_wrist_experiment_015 | parcel_orange | 2 | -4.1010 / -3.9042 | 0/0 | 22 | 0.420/0.717; 0.872/0.884 | 0.537/0.814; 0.872/0.883 |
| path_wrist_experiment_015 | parcel_orange | 3 | 1.3950 / +1.5918 | 0/0 | 21 | 0.420/0.677; 0.873/0.884 | 0.537/0.755; 0.872/0.883 |
| path_wrist_experiment_015 | parcel_orange | 4 | -18.4804 / -18.2836 | 0/0 | 6 | 0.420/0.571; 0.865/0.874 | 0.499/0.674; 0.865/0.874 |
| path_wrist_experiment_015 | parcel_orange | 5 | 6.5169 / +6.7136 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_016 | parcel_orange | 1 | -0.0399 / +0.1568 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_017 | parcel_orange | 0 | -1.7813 / -1.5846 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_017 | parcel_orange | 1 | -0.0503 / +0.1465 | 21/21 | 21 | 0.270/0.776; 0.679/0.682 | 1.033/1.458; 0.677/0.681 |
| path_wrist_experiment_018 | parcel_orange | 1 | 132.2019 / +132.3986 | 0/0 | 40 | 0.406/0.643; 0.965/0.976 | 0.575/0.791; 0.965/0.975 |
| path_wrist_experiment_018 | parcel_orange | 2 | 127.3698 / +127.5665 | 0/0 | 2 | 0.183/0.187; 0.966/0.968 | 0.340/0.395; 0.966/0.968 |
| path_wrist_experiment_018 | parcel_orange | 3 | -193.8575 / -193.6608 | 0/0 | 1 | 0.178/0.178; 0.968/0.968 | 0.408/0.408; 0.968/0.968 |
| path_wrist_experiment_018 | parcel_orange | 4 | -81.0036 / -80.8068 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_019 | parcel_orange | 1 | -20.9883 / -20.7916 | 0/0 | 13 | 0.212/0.353; 0.888/0.905 | 0.374/0.457; 0.888/0.904 |
| path_wrist_experiment_019 | parcel_orange | 2 | -6.1212 / -5.9245 | 0/0 | 8 | 0.241/0.353; 0.888/0.897 | 0.399/0.490; 0.887/0.897 |
| path_wrist_experiment_019 | parcel_orange | 3 | 48.7091 / +48.9058 | 0/0 | 1 | 0.272/0.272; 0.887/0.887 | 0.567/0.567; 0.886/0.886 |
| path_wrist_experiment_019 | parcel_orange | 4 | -5.4541 / -5.2573 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_020 | parcel_orange | 1 | 13206.6143 / +13206.8110 | 0/0 | 26 | 0.539/0.690; 0.850/0.862 | 0.683/0.767; 0.850/0.862 |
| path_wrist_experiment_020 | parcel_orange | 2 | 11864.6924 / +11864.8891 | 0/0 | 23 | 0.535/0.721; 0.851/0.865 | 0.671/0.791; 0.850/0.865 |
| path_wrist_experiment_020 | parcel_orange | 3 | 2097.5228 / +2097.7196 | 0/0 | 19 | 0.535/0.668; 0.851/0.870 | 0.664/0.743; 0.850/0.870 |
| path_wrist_experiment_020 | parcel_orange | 4 | -9975.2483 / -9975.0516 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_021 | parcel_orange | 2 | -0.0466 / +0.1501 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_022 | parcel_orange | 1 | 9.0227 / +9.2194 | 0/0 | 63 | 0.282/0.364; 0.861/0.867 | 0.622/0.698; 0.860/0.866 |
| path_wrist_experiment_022 | parcel_orange | 2 | 1.6905 / +1.8872 | 0/0 | 52 | 0.294/0.368; 0.860/0.865 | 0.627/0.701; 0.859/0.864 |
| path_wrist_experiment_022 | parcel_orange | 3 | -5.0296 / -4.8328 | 0/0 | 46 | 0.286/0.360; 0.861/0.865 | 0.623/0.691; 0.860/0.864 |
| path_wrist_experiment_022 | parcel_orange | 4 | -11.2382 / -11.0415 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_024 | parcel_orange | 1 | -1.6680 / -1.4712 | 0/0 | 28 | 0.610/0.687; 0.925/0.930 | 0.899/0.976; 0.924/0.928 |
| path_wrist_experiment_024 | parcel_orange | 2 | -1.9509 / -1.7542 | 0/0 | 26 | 0.608/0.691; 0.925/0.930 | 0.894/0.979; 0.923/0.928 |
| path_wrist_experiment_024 | parcel_orange | 3 | 6.3280 / +6.5247 | 0/0 | 15 | 0.600/0.678; 0.925/0.928 | 0.877/0.971; 0.924/0.927 |
| path_wrist_experiment_024 | parcel_orange | 4 | -0.6052 / -0.4085 | 0/0 | 14 | 0.597/0.679; 0.925/0.929 | 0.874/0.971; 0.923/0.927 |
| path_wrist_experiment_024 | parcel_orange | 5 | 1.3269 / +1.5236 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_025 | parcel_orange | 1 | -0.0434 / +0.1533 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_026 | parcel_orange | 1 | -1.9965 / -1.7998 | 0/0 | 11 | 0.703/0.755; 0.925/0.932 | 1.028/1.103; 0.923/0.930 |
| path_wrist_experiment_026 | parcel_orange | 2 | 16.2882 / +16.4850 | 0/0 | 9 | 0.707/0.771; 0.925/0.934 | 1.033/1.116; 0.923/0.933 |
| path_wrist_experiment_026 | parcel_orange | 3 | -7.2280 / -7.0313 | 0/0 | 6 | 0.705/0.755; 0.922/0.932 | 1.030/1.043; 0.921/0.930 |
| path_wrist_experiment_026 | parcel_orange | 4 | 14.7332 / +14.9299 | 0/0 | 4 | 0.701/0.706; 0.922/0.923 | 1.036/1.045; 0.920/0.921 |
| path_wrist_experiment_026 | parcel_orange | 5 | 2.8532 / +3.0500 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_027 | parcel_orange | 2 | -0.0354 / +0.1614 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_028 | parcel_orange | 1 | 9912.5415 / +9912.7382 | 0/0 | 28 | 0.521/0.662; 0.901/0.916 | 0.835/0.974; 0.899/0.915 |
| path_wrist_experiment_028 | parcel_orange | 2 | 1203.0902 / +1203.2870 | 0/0 | 14 | 0.521/0.649; 0.901/0.911 | 0.835/0.946; 0.900/0.910 |
| path_wrist_experiment_028 | parcel_orange | 3 | -2986.7961 / -2986.5994 | 0/0 | 12 | 0.521/0.622; 0.901/0.913 | 0.835/0.931; 0.899/0.912 |
| path_wrist_experiment_028 | parcel_orange | 4 | 4208.8732 / +4209.0700 | 0/0 | 11 | 0.519/0.587; 0.901/0.914 | 0.831/0.881; 0.900/0.913 |
| path_wrist_experiment_028 | parcel_orange | 5 | 5175.4328 / +5175.6295 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_029 | parcel_orange | 1 | -0.3115 / -0.1148 | 0/0 | 41 | 0.285/0.379; 0.936/0.954 | 0.652/0.754; 0.936/0.953 |
| path_wrist_experiment_029 | parcel_orange | 2 | -0.3001 / -0.1034 | 0/0 | 4 | 0.244/0.272; 0.938/0.948 | 0.618/0.665; 0.937/0.948 |
| path_wrist_experiment_029 | parcel_orange | 3 | -0.0104 / +0.1863 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_030 | parcel_orange | 1 | -0.0523 / +0.1445 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_031 | parcel_orange | 3 | -0.0298 / +0.1669 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_032 | parcel_orange | 1 | -3.2002 / -3.0035 | 0/0 | 15 | 0.711/0.785; 0.940/0.943 | 0.994/1.116; 0.939/0.942 |
| path_wrist_experiment_032 | parcel_orange | 2 | 0.2964 / +0.4931 | 0/0 | 8 | 0.718/0.757; 0.937/0.945 | 1.011/1.078; 0.935/0.943 |
| path_wrist_experiment_032 | parcel_orange | 3 | -1.8868 / -1.6900 | 0/0 | 1 | 0.711/0.711; 0.933/0.933 | 1.044/1.044; 0.931/0.931 |
| path_wrist_experiment_032 | parcel_orange | 4 | 7.5050 / +7.7017 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_033 | parcel_orange | 0 | 1837.5213 / +1837.7180 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_033 | parcel_orange | 1 | -0.0427 / +0.1540 | 38/35 | 38 | 0.200/0.462; 0.665/0.674 | 1.026/1.282; 0.663/0.673 |
| path_wrist_experiment_034 | parcel_orange | 1 | -0.0408 / +0.1559 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_035 | parcel_orange | 0 | -103.3463 / -103.1496 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_035 | parcel_orange | 1 | -0.0396 / +0.1571 | 42/39 | 42 | 0.340/0.440; 0.672/0.686 | 0.720/0.885; 0.671/0.685 |
| path_wrist_experiment_036 | parcel_orange | 1 | -3.7529 / -3.5561 | 0/0 | 17 | 0.721/0.863; 0.872/0.893 | 1.036/1.115; 0.871/0.891 |
| path_wrist_experiment_036 | parcel_orange | 2 | -19.8358 / -19.6391 | 0/0 | 16 | 0.713/0.859; 0.872/0.894 | 1.035/1.083; 0.871/0.892 |
| path_wrist_experiment_036 | parcel_orange | 3 | 8.1463 / +8.3430 | 0/0 | 15 | 0.705/0.860; 0.872/0.894 | 1.034/1.074; 0.871/0.892 |
| path_wrist_experiment_036 | parcel_orange | 4 | -35.4401 / -35.2434 | 0/0 | 9 | 0.705/0.761; 0.871/0.896 | 1.034/1.078; 0.869/0.894 |
| path_wrist_experiment_036 | parcel_orange | 5 | -0.0432 / +0.1535 | 0/0 | 8 | 0.713/0.772; 0.870/0.898 | 1.035/1.088; 0.868/0.896 |
| path_wrist_experiment_036 | parcel_orange | 6 | -0.3695 / -0.1727 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_037 | parcel_orange | 1 | -13.5090 / -13.3122 | 0/0 | 4 | 0.840/1.121; 0.874/0.875 | 1.161/1.434; 0.872/0.873 |
| path_wrist_experiment_037 | parcel_orange | 2 | -5.9102 / -5.7135 | 0/0 | 3 | 0.943/1.146; 0.875/0.875 | 1.259/1.458; 0.873/0.874 |
| path_wrist_experiment_037 | parcel_orange | 3 | -9.5435 / -9.3467 | 0/0 | 2 | 0.818/0.918; 0.875/0.875 | 1.122/1.232; 0.873/0.874 |
| path_wrist_experiment_037 | parcel_orange | 4 | -1.7491 / -1.5523 | 0/0 | 1 | 0.693/0.693; 0.875/0.875 | 0.985/0.985; 0.874/0.874 |
| path_wrist_experiment_037 | parcel_orange | 5 | -13.3762 / -13.1794 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_038 | parcel_orange | 1 | -0.9601 / -0.7634 | 0/0 | 17 | 0.732/0.845; 0.847/0.852 | 1.089/1.154; 0.846/0.850 |
| path_wrist_experiment_038 | parcel_orange | 2 | -2.3925 / -2.1958 | 0/0 | 9 | 0.736/0.843; 0.850/0.852 | 1.089/1.153; 0.848/0.851 |
| path_wrist_experiment_038 | parcel_orange | 3 | 8.7214 / +8.9181 | 0/0 | 1 | 0.845/0.845; 0.850/0.850 | 1.153/1.153; 0.848/0.848 |
| path_wrist_experiment_038 | parcel_orange | 4 | 4.5971 / +4.7938 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_039 | parcel_orange | 3 | -0.0344 / +0.1623 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_040 | parcel_orange | 2 | -0.0344 / +0.1624 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_041 | parcel_orange | 1 | -0.0460 / +0.1507 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_042 | parcel_orange | 0 | -1.0498 / -0.8530 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_042 | parcel_orange | 1 | -0.0650 / +0.1317 | 31/31 | 31 | 0.253/0.321; 0.710/0.717 | 0.400/0.542; 0.710/0.716 |
| path_wrist_experiment_043 | parcel_orange | 0 | 0.0502 / +0.2469 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_043 | parcel_orange | 1 | -0.0522 / +0.1446 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_044 | parcel_orange | 0 | -0.0476 / +0.1492 | 4/4 | 4 | 0.200/0.208; 0.656/0.656 | 0.780/0.920; 0.655/0.656 |
| path_wrist_experiment_044 | parcel_orange | 1 | -0.0374 / +0.1594 | 0/0 | 4 | 0.200/0.208; 0.656/0.656 | 0.780/0.920; 0.655/0.656 |
| path_wrist_experiment_044 | parcel_orange | 2 | 0.0015 / +0.1982 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_045 | parcel_orange | 1 | -42.4086 / -42.2119 | 0/0 | 40 | 0.454/0.536; 0.873/0.880 | 0.780/0.848; 0.871/0.878 |
| path_wrist_experiment_045 | parcel_orange | 2 | -28.4579 / -28.2612 | 0/0 | 29 | 0.454/0.536; 0.871/0.879 | 0.784/0.841; 0.870/0.877 |
| path_wrist_experiment_045 | parcel_orange | 3 | 123.0593 / +123.2560 | 0/0 | 17 | 0.426/0.512; 0.873/0.880 | 0.766/0.815; 0.871/0.878 |
| path_wrist_experiment_045 | parcel_orange | 4 | 7.7107 / +7.9074 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_046 | parcel_orange | 3 | -0.0357 / +0.1611 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_047 | parcel_orange | 1 | 10.2302 / +10.4270 | 0/0 | 32 | 0.452/0.647; 0.931/0.951 | 0.791/0.911; 0.928/0.950 |
| path_wrist_experiment_047 | parcel_orange | 2 | 7.0150 / +7.2118 | 0/0 | 31 | 0.451/0.648; 0.931/0.952 | 0.789/0.911; 0.929/0.951 |
| path_wrist_experiment_047 | parcel_orange | 3 | 2.3291 / +2.5258 | 0/0 | 30 | 0.449/0.651; 0.931/0.953 | 0.787/0.914; 0.928/0.952 |
| path_wrist_experiment_047 | parcel_orange | 4 | 0.6361 / +0.8328 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_049 | parcel_orange | 0 | 0.0182 / +0.2149 | 2/2 | 2 | 0.369/0.447; 0.611/0.613 | 1.440/1.578; 0.608/0.610 |
| path_wrist_experiment_049 | parcel_orange | 1 | 0.0106 / +0.2073 | 0/0 | 2 | 0.369/0.447; 0.611/0.613 | 1.440/1.578; 0.608/0.610 |
| path_wrist_experiment_049 | parcel_orange | 2 | 0.0172 / +0.2139 | 23/23 | 23 | 0.418/0.645; 0.613/0.618 | 1.501/1.657; 0.610/0.616 |
| path_wrist_experiment_050 | parcel_orange | 0 | -0.3114 / -0.1147 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_050 | parcel_orange | 1 | 0.0513 / +0.2480 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_051 | parcel_orange | 1 | -0.0401 / +0.1566 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_052 | parcel_orange | 4 | 0.0321 / +0.2288 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_053 | parcel_orange | 1 | -17.0987 / -16.9020 | 0/0 | 44 | 0.310/0.404; 0.968/0.984 | 0.585/0.652; 0.967/0.983 |
| path_wrist_experiment_053 | parcel_orange | 2 | -12.8809 / -12.6842 | 0/0 | 26 | 0.308/0.401; 0.969/0.979 | 0.571/0.652; 0.968/0.978 |
| path_wrist_experiment_053 | parcel_orange | 4 | 4.1956 / +4.3923 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_054 | parcel_orange | 3 | -0.0423 / +0.1544 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_055 | parcel_orange | 1 | -0.0303 / +0.1664 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_056 | parcel_orange | 0 | -0.3124 / -0.1157 | 6/6 | 6 | 0.454/0.580; 0.978/1.000 | 0.773/0.861; 0.976/0.999 |
| path_wrist_experiment_056 | parcel_orange | 1 | -0.3052 / -0.1085 | 0/0 | 1 | 0.273/0.273; 0.986/0.986 | 0.558/0.558; 0.985/0.985 |
| path_wrist_experiment_056 | parcel_orange | 2 | 0.0425 / +0.2392 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_057 | parcel_orange | 3 | -0.0024 / +0.1943 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_058 | parcel_orange | 0 | 124.8261 / +125.0228 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_058 | parcel_orange | 1 | -0.0600 / +0.1367 | 35/34 | 35 | 0.233/0.320; 0.680/0.692 | 0.875/0.995; 0.679/0.690 |
| path_wrist_experiment_059 | parcel_orange | 0 | 13.8354 / +14.0321 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_059 | parcel_orange | 1 | -0.0360 / +0.1607 | 30/29 | 30 | 0.232/0.391; 0.665/0.679 | 0.952/1.209; 0.664/0.677 |
| path_wrist_experiment_060 | parcel_orange | 2 | -0.0361 / +0.1607 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_061 | parcel_orange | 0 | -0.0668 / +0.1299 | 10/9 | 10 | 0.634/0.842; 0.689/0.699 | 1.471/1.518; 0.687/0.695 |
| path_wrist_experiment_061 | parcel_orange | 1 | -0.0656 / +0.1311 | 31/30 | 31 | 0.236/0.459; 0.692/0.697 | 1.328/1.571; 0.688/0.694 |
| path_wrist_experiment_062 | parcel_orange | 3 | -0.0625 / +0.1343 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_063 | parcel_orange | 3 | -0.0282 / +0.1685 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_064 | parcel_orange | 2 | -0.0309 / +0.1658 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_065 | parcel_orange | 1 | 10.8226 / +11.0193 | 0/0 | 22 | 0.347/0.602; 0.923/0.925 | 0.556/0.794; 0.923/0.925 |
| path_wrist_experiment_065 | parcel_orange | 2 | 0.7089 / +0.9056 | 0/0 | 21 | 0.358/0.603; 0.923/0.925 | 0.557/0.798; 0.923/0.925 |
| path_wrist_experiment_065 | parcel_orange | 3 | 1.1110 / +1.3078 | 0/0 | 20 | 0.347/0.604; 0.923/0.925 | 0.556/0.807; 0.923/0.925 |
| path_wrist_experiment_065 | parcel_orange | 4 | -0.3513 / -0.1546 | 0/0 | 15 | 0.360/0.607; 0.924/0.926 | 0.571/0.855; 0.924/0.926 |
| path_wrist_experiment_065 | parcel_orange | 5 | -20.5949 / -20.3982 | 0/0 | 5 | 0.332/0.589; 0.923/0.936 | 0.556/0.871; 0.923/0.936 |
| path_wrist_experiment_065 | parcel_orange | 6 | 8.4178 / +8.6145 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_066 | parcel_orange | 3 | -0.0651 / +0.1317 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_067 | parcel_orange | 1 | 0.0198 / +0.2165 | 0/0 | 19 | 0.409/0.561; 0.958/0.964 | 0.545/0.735; 0.958/0.964 |
| path_wrist_experiment_067 | parcel_orange | 2 | -1.4863 / -1.2896 | 0/0 | 18 | 0.419/0.561; 0.958/0.964 | 0.540/0.735; 0.958/0.964 |
| path_wrist_experiment_067 | parcel_orange | 3 | 66.2530 / +66.4497 | 0/0 | 7 | 0.555/0.602; 0.956/0.961 | 0.732/0.798; 0.956/0.961 |
| path_wrist_experiment_067 | parcel_orange | 5 | -2.1381 / -1.9414 | 0/0 | 1 | 0.667/0.667; 0.962/0.962 | 0.891/0.891; 0.962/0.962 |
| path_wrist_experiment_067 | parcel_orange | 6 | -3.1363 / -2.9395 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_068 | parcel_orange | 1 | 81.5990 / +81.7957 | 0/0 | 27 | 0.473/0.598; 0.979/0.994 | 0.917/1.073; 0.978/0.992 |
| path_wrist_experiment_068 | parcel_orange | 2 | 99.0954 / +99.2921 | 0/0 | 26 | 0.471/0.598; 0.979/0.994 | 0.915/1.073; 0.977/0.992 |
| path_wrist_experiment_068 | parcel_orange | 3 | 36.8790 / +37.0757 | 0/0 | 7 | 0.563/0.648; 0.980/0.981 | 0.986/1.089; 0.978/0.979 |
| path_wrist_experiment_068 | parcel_orange | 4 | 85.3040 / +85.5008 | 0/0 | 6 | 0.580/0.661; 0.978/0.981 | 1.030/1.093; 0.977/0.979 |
| path_wrist_experiment_068 | parcel_orange | 5 | -58.3392 / -58.1424 | 0/0 | 1 | 0.724/0.724; 0.975/0.975 | 1.113/1.113; 0.973/0.973 |
| path_wrist_experiment_068 | parcel_orange | 6 | 139.4043 / +139.6010 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_069 | parcel_orange | 1 | 34.6171 / +34.8139 | 0/0 | 37 | 0.279/0.415; 0.978/0.984 | 0.583/0.688; 0.978/0.983 |
| path_wrist_experiment_069 | parcel_orange | 2 | -2.3185 / -2.1217 | 0/0 | 34 | 0.280/0.381; 0.978/0.983 | 0.583/0.662; 0.978/0.983 |
| path_wrist_experiment_069 | parcel_orange | 3 | -7.2615 / -7.0648 | 0/0 | 27 | 0.279/0.415; 0.978/0.983 | 0.585/0.688; 0.978/0.983 |
| path_wrist_experiment_069 | parcel_orange | 4 | 22.8053 / +23.0021 | 0/0 | 4 | 0.451/0.669; 0.983/0.992 | 0.742/0.913; 0.982/0.991 |
| path_wrist_experiment_069 | parcel_orange | 5 | 45.5222 / +45.7190 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_070 | parcel_orange | 5 | -0.0437 / +0.1530 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_071 | parcel_orange | 0 | -0.0734 / +0.1233 | 1/1 | 1 | 0.380/0.380; 0.751/0.751 | 0.554/0.554; 0.750/0.750 |
| path_wrist_experiment_071 | parcel_orange | 1 | -0.0883 / +0.1085 | 0/0 | 1 | 0.380/0.380; 0.751/0.751 | 0.554/0.554; 0.750/0.750 |
| path_wrist_experiment_071 | parcel_orange | 2 | -0.0786 / +0.1182 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_072 | parcel_orange | 1 | -295.1261 / -294.9294 | 0/0 | 38 | 0.452/0.715; 0.952/0.959 | 0.690/0.946; 0.952/0.959 |
| path_wrist_experiment_072 | parcel_orange | 2 | -9.4291 / -9.2324 | 0/0 | 23 | 0.484/0.714; 0.950/0.958 | 0.692/0.945; 0.950/0.958 |
| path_wrist_experiment_072 | parcel_orange | 3 | -14.8767 / -14.6800 | 0/0 | 6 | 0.510/0.706; 0.950/0.958 | 0.665/0.976; 0.950/0.958 |
| path_wrist_experiment_072 | parcel_orange | 4 | -4.5506 / -4.3538 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_073 | parcel_orange | 1 | -59.3109 / -59.1142 | 0/0 | 23 | 0.548/0.784; 0.899/0.913 | 0.663/0.843; 0.898/0.913 |
| path_wrist_experiment_073 | parcel_orange | 2 | -128.1114 / -127.9146 | 0/0 | 22 | 0.549/0.793; 0.899/0.913 | 0.656/0.843; 0.899/0.913 |
| path_wrist_experiment_073 | parcel_orange | 3 | -60.1653 / -59.9686 | 0/0 | 17 | 0.551/0.801; 0.899/0.914 | 0.803/0.853; 0.900/0.914 |
| path_wrist_experiment_073 | parcel_orange | 4 | -277.0695 / -276.8728 | 0/0 | 14 | 0.540/0.712; 0.903/0.914 | 0.733/0.851; 0.903/0.914 |
| path_wrist_experiment_073 | parcel_orange | 5 | 46.6321 / +46.8288 | 0/0 | 9 | 0.551/0.725; 0.901/0.912 | 0.803/0.821; 0.901/0.912 |
| path_wrist_experiment_073 | parcel_orange | 6 | -292.9025 / -292.7058 | 0/0 | 4 | 0.486/0.710; 0.899/0.907 | 0.806/0.809; 0.899/0.907 |
| path_wrist_experiment_073 | parcel_orange | 7 | -1112.5683 / -1112.3716 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_074 | parcel_orange | 0 | 26.5201 / +26.7168 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_074 | parcel_orange | 1 | -0.0830 / +0.1137 | 38/37 | 38 | 0.384/0.543; 0.712/0.721 | 1.033/1.221; 0.710/0.719 |
| path_wrist_experiment_075 | parcel_orange | 3 | -0.0296 / +0.1671 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_076 | parcel_orange | 2 | -0.0520 / +0.1447 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_077 | parcel_orange | 0 | -0.0816 / +0.1151 | 38/37 | 38 | 0.375/0.456; 0.722/0.730 | 0.883/0.964; 0.720/0.729 |
| path_wrist_experiment_077 | parcel_orange | 1 | -0.0750 / +0.1217 | 0/0 | 38 | 0.375/0.456; 0.722/0.730 | 0.883/0.964; 0.720/0.729 |
| path_wrist_experiment_077 | parcel_orange | 2 | -0.0826 / +0.1141 | 2/2 | 2 | 0.263/0.373; 0.736/0.741 | 0.748/0.840; 0.735/0.739 |
| path_wrist_experiment_078 | parcel_orange | 1 | -0.0798 / +0.1169 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_079 | parcel_orange | 2 | -0.0520 / +0.1447 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_080 | parcel_orange | 1 | -29.7173 / -29.5205 | 0/0 | 11 | 0.415/0.566; 0.996/0.998 | 0.654/0.819; 0.995/0.998 |
| path_wrist_experiment_080 | parcel_orange | 2 | 528.5881 / +528.7848 | 0/0 | 10 | 0.418/0.585; 0.995/0.999 | 0.656/0.833; 0.994/0.998 |
| path_wrist_experiment_080 | parcel_orange | 3 | -69.3668 / -69.1701 | 0/0 | 9 | 0.421/0.604; 0.996/0.999 | 0.658/0.848; 0.995/0.999 |
| path_wrist_experiment_080 | parcel_orange | 4 | -859.0846 / -858.8879 | 0/0 | 6 | 0.381/0.624; 0.997/1.000 | 0.631/0.858; 0.997/1.000 |
| path_wrist_experiment_080 | parcel_orange | 5 | -1.5715 / -1.3748 | 0/0 | 5 | 0.415/0.650; 0.998/1.001 | 0.658/0.880; 0.998/1.000 |
| path_wrist_experiment_080 | parcel_orange | 6 | -258.4643 / -258.2676 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_081 | parcel_orange | 1 | -0.0618 / +0.1349 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_082 | parcel_orange | 1 | 16041903.4251 / +16041903.6219 | 0/0 | 32 | 0.587/0.644; 0.921/0.935 | 0.993/1.073; 0.920/0.934 |
| path_wrist_experiment_082 | parcel_orange | 2 | 25265539.4150 / +25265539.6117 | 0/0 | 2 | 0.469/0.566; 0.919/0.920 | 0.892/1.022; 0.918/0.920 |
| path_wrist_experiment_082 | parcel_orange | 3 | -2869447.6833 / -2869447.4866 | 0/0 | 1 | 0.590/0.590; 0.917/0.917 | 1.055/1.055; 0.916/0.916 |
| path_wrist_experiment_082 | parcel_orange | 4 | 16118.5148 / +16118.7116 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_083 | parcel_orange | 2 | -0.0898 / +0.1069 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_085 | parcel_orange | 1 | -18.8543 / -18.6575 | 0/0 | 6 | 0.182/0.215; 0.963/0.963 | 0.379/0.383; 0.962/0.963 |
| path_wrist_experiment_085 | parcel_orange | 2 | 2.2240 / +2.4207 | 0/0 | 5 | 0.182/0.215; 0.963/0.963 | 0.379/0.379; 0.963/0.963 |
| path_wrist_experiment_085 | parcel_orange | 3 | 18.2310 / +18.4277 | 0/0 | 4 | 0.182/0.205; 0.963/0.963 | 0.379/0.379; 0.963/0.963 |
| path_wrist_experiment_085 | parcel_orange | 4 | 0.6917 / +0.8884 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_086 | parcel_orange | 2 | -0.0354 / +0.1613 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_087 | parcel_orange | 1 | -0.0818 / +0.1149 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_088 | parcel_orange | 4 | -0.0631 / +0.1336 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_089 | parcel_orange | 2 | -0.0232 / +0.1736 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_090 | parcel_orange | 2 | -0.0398 / +0.1570 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_091 | parcel_orange | 1 | -0.0507 / +0.1460 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_092 | parcel_orange | 0 | -341.8475 / -341.6507 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_092 | parcel_orange | 1 | -0.0571 / +0.1396 | 38/37 | 38 | 0.216/0.441; 0.697/0.705 | 0.786/0.989; 0.696/0.704 |
| path_wrist_experiment_093 | parcel_orange | 1 | 931049.0243 / +931049.2211 | 0/0 | 30 | 0.690/0.804; 0.970/0.980 | 1.068/1.184; 0.969/0.978 |
| path_wrist_experiment_093 | parcel_orange | 2 | -26186.7697 / -26186.5729 | 0/0 | 20 | 0.617/0.781; 0.972/0.979 | 0.974/1.151; 0.971/0.978 |
| path_wrist_experiment_093 | parcel_orange | 3 | 49093.6663 / +49093.8630 | 0/0 | 17 | 0.560/0.774; 0.974/0.979 | 0.895/1.157; 0.973/0.978 |
| path_wrist_experiment_093 | parcel_orange | 4 | 116623.9357 / +116624.1324 | 0/0 | 2 | 0.733/0.756; 0.979/0.980 | 1.091/1.121; 0.977/0.978 |
| path_wrist_experiment_093 | parcel_orange | 5 | 62305.2250 / +62305.4218 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_094 | parcel_orange | 1 | 3.5911 / +3.7878 | 0/0 | 10 | 0.536/0.546; 0.923/0.934 | 0.899/0.987; 0.923/0.933 |
| path_wrist_experiment_094 | parcel_orange | 2 | 5.0609 / +5.2576 | 0/0 | 7 | 0.536/0.537; 0.923/0.929 | 0.899/0.899; 0.922/0.929 |
| path_wrist_experiment_094 | parcel_orange | 3 | -9.4853 / -9.2885 | 0/0 | 6 | 0.536/0.536; 0.923/0.930 | 0.899/0.899; 0.922/0.930 |
| path_wrist_experiment_094 | parcel_orange | 4 | -1.0667 / -0.8700 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_095 | parcel_orange | 1 | -5663389387522124.0000 / -5663389387522124.0000 | 0/0 | 24 | 0.566/0.797; 0.955/0.960 | 0.855/1.100; 0.954/0.959 |
| path_wrist_experiment_095 | parcel_orange | 2 | -5287135432541779.0000 / -5287135432541779.0000 | 0/0 | 20 | 0.577/0.801; 0.956/0.962 | 0.859/1.101; 0.955/0.961 |
| path_wrist_experiment_095 | parcel_orange | 3 | -5759889804953098.0000 / -5759889804953098.0000 | 0/0 | 10 | 0.585/0.797; 0.955/0.958 | 0.865/1.100; 0.954/0.957 |
| path_wrist_experiment_095 | parcel_orange | 4 | -924708438304450.3750 / -924708438304450.1250 | 0/0 | 4 | 0.584/0.735; 0.955/0.955 | 0.865/1.031; 0.954/0.954 |
| path_wrist_experiment_095 | parcel_orange | 5 | 11474791758507.7461 / +11474791758507.9434 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_096 | parcel_orange | 1 | -227.2952 / -227.0985 | 0/0 | 41 | 0.518/0.720; 0.983/0.987 | 0.758/0.961; 0.982/0.987 |
| path_wrist_experiment_096 | parcel_orange | 2 | -443.7930 / -443.5963 | 0/0 | 35 | 0.638/0.759; 0.983/0.987 | 0.861/1.007; 0.982/0.987 |
| path_wrist_experiment_096 | parcel_orange | 3 | -476.9416 / -476.7449 | 0/0 | 1 | 0.459/0.459; 0.982/0.982 | 0.684/0.684; 0.981/0.981 |
| path_wrist_experiment_096 | parcel_orange | 4 | -235.7958 / -235.5991 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_097 | parcel_orange | 3 | -0.0522 / +0.1445 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_098 | parcel_orange | 0 | 2.1634 / +2.3601 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_098 | parcel_orange | 1 | -0.0445 / +0.1522 | 17/17 | 17 | 0.239/0.341; 0.708/0.714 | 0.600/0.685; 0.707/0.713 |
| path_wrist_experiment_099 | parcel_orange | 0 | 0.0045 / +0.2012 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_099 | parcel_orange | 1 | -0.0542 / +0.1425 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_100 | parcel_orange | 0 | -0.0571 / +0.1397 | 2/2 | 2 | 0.248/0.268; 0.724/0.726 | 0.495/0.642; 0.724/0.726 |
| path_wrist_experiment_100 | parcel_orange | 1 | -0.0557 / +0.1410 | 0/0 | 2 | 0.248/0.268; 0.724/0.726 | 0.495/0.642; 0.724/0.726 |
| path_wrist_experiment_100 | parcel_orange | 2 | 0.0124 / +0.2091 | 0/0 | 1 | 0.274/0.274; 0.721/0.721 | 0.678/0.678; 0.720/0.720 |
| path_wrist_experiment_100 | parcel_orange | 3 | 0.0190 / +0.2158 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_101 | parcel_orange | 0 | -0.0535 / +0.1433 | 14/11 | 14 | 0.290/0.534; 0.703/0.712 | 0.626/0.892; 0.702/0.711 |

- D diagnostic elapsed: 51.8 s.

## 진단 D2–D4 재계산 (P4/P1 후)

- 재계산 완료: 101 trial. P1 유효 관측 0개, δ 미추정. P5는 실행하지 않아 입력 `objects_pose.csv`와 `object_fit.json`은 기존 결과 그대로다.
- D2–D4 값은 해당 결과에서 다시 계산했다. 초기 진단 D의 D2–D4 및 기존 pose 결과와 아래 표가 일치한다.
- D1은 코드 변경 전 진단 D 절을 유지한다. 새 P4 연관 거리와 `.r1` 비교는 P4 절에 기록한다.

### D2 box 안정성 (pelvis 좌표계)

- trial 내 위치 중앙값 대비 max 편차 p50/p90/max: 32.59 / 61484.87 / 603054.51 mm.
- trial 내 yaw 범위 p50/p90/max: 17.023 / 95.968 / 193.170°.
- trial 간 box 중앙 위치 거리 p50/p90/max: 11.03 / 19.23 / 27.57 mm.
- trial 간 yaw 차 p50/p90: 0.574 / 1.546°.

| trial | box trial median xyz (m) | max deviation (mm) | yaw range (°) | motion segments | valid rows |
|---|---|---:|---:|---:|---:|
| path_wrist_experiment_001 | 0.6882, 0.0383, 0.0151 | 38.41 | 19.252 | 1 | 270 |
| path_wrist_experiment_002 | 0.6901, 0.0428, 0.0113 | 61.20 | 19.257 | 1 | 373 |
| path_wrist_experiment_003 | 0.6876, 0.0422, 0.0195 | 0.00 | 0.000 | 0 | 289 |
| path_wrist_experiment_004 | 0.6769, 0.0357, 0.0134 | 27.20 | 16.048 | 3 | 458 |
| path_wrist_experiment_005 | 0.6875, 0.0422, 0.0171 | 33.39 | 20.560 | 3 | 297 |
| path_wrist_experiment_006 | 0.6874, 0.0405, 0.0194 | 0.00 | 0.000 | 0 | 340 |
| path_wrist_experiment_007 | 0.6988, 0.0373, 0.0198 | 49.30 | 19.444 | 8 | 437 |
| path_wrist_experiment_008 | 0.6995, 0.0379, 0.0202 | 9426.95 | 85.240 | 13 | 360 |
| path_wrist_experiment_009 | 0.7025, 0.0336, 0.0207 | 105577.11 | 90.849 | 4 | 378 |
| path_wrist_experiment_010 | 0.6971, 0.0334, 0.0086 | 50.54 | 19.992 | 4 | 525 |
| path_wrist_experiment_011 | 0.6865, 0.0321, 0.0190 | 0.00 | 0.000 | 0 | 390 |
| path_wrist_experiment_012 | 0.6943, 0.0357, 0.0143 | 31.89 | 17.023 | 3 | 425 |
| path_wrist_experiment_013 | 0.6846, 0.0349, 0.0186 | 0.00 | 0.000 | 0 | 328 |
| path_wrist_experiment_014 | 0.6875, 0.0388, 0.0187 | 10.23 | 0.512 | 1 | 289 |
| path_wrist_experiment_015 | 0.6846, 0.0398, 0.0128 | 24.31 | 10.688 | 1 | 406 |
| path_wrist_experiment_016 | 0.6875, 0.0399, 0.0169 | 0.00 | 0.000 | 0 | 289 |
| path_wrist_experiment_017 | 0.6862, 0.0424, 0.0152 | 60.13 | 16.045 | 1 | 392 |
| path_wrist_experiment_018 | 0.6879, 0.0409, 0.0178 | 22.50 | 1.670 | 1 | 317 |
| path_wrist_experiment_019 | 0.6767, 0.0407, 0.0178 | 36.37 | 140.299 | 4 | 322 |
| path_wrist_experiment_020 | 0.6989, 0.0633, 0.0254 | 375043.11 | 68.884 | 7 | 340 |
| path_wrist_experiment_021 | 0.6947, 0.0583, 0.0212 | 88834.85 | 79.840 | 5 | 278 |
| path_wrist_experiment_022 | 0.6869, 0.0566, 0.0200 | 84613.81 | 118.244 | 15 | 564 |
| path_wrist_experiment_023 | 0.6880, 0.0501, 0.0164 | 123746.71 | 17.926 | 1 | 523 |
| path_wrist_experiment_024 | 0.6873, 0.0526, 0.0197 | 39.02 | 19.815 | 11 | 294 |
| path_wrist_experiment_025 | 0.6897, 0.0542, 0.0178 | 20126.99 | 26.293 | 10 | 279 |
| path_wrist_experiment_026 | 0.6960, 0.0526, 0.0182 | 17503.04 | 21.161 | 5 | 277 |
| path_wrist_experiment_027 | 0.6916, 0.0566, 0.0220 | 27.02 | 18.281 | 2 | 274 |
| path_wrist_experiment_028 | 0.6913, 0.0515, 0.0197 | 3458.97 | 148.607 | 7 | 274 |
| path_wrist_experiment_029 | 0.6766, 0.0528, 0.0281 | 67.72 | 21.494 | 2 | 914 |
| path_wrist_experiment_030 | 0.6878, 0.0558, 0.0143 | 11.29 | 0.887 | 1 | 282 |
| path_wrist_experiment_031 | 0.6952, 0.0552, 0.0215 | 25203.08 | 99.631 | 5 | 276 |
| path_wrist_experiment_032 | 0.6973, 0.0519, 0.0214 | 117094.85 | 18.869 | 5 | 288 |
| path_wrist_experiment_033 | 0.6955, 0.0524, 0.0201 | 43624.87 | 95.968 | 6 | 247 |
| path_wrist_experiment_034 | 0.6899, 0.0541, 0.0224 | 61484.87 | 182.064 | 7 | 286 |
| path_wrist_experiment_035 | 0.6967, 0.0509, 0.0167 | 28.27 | 18.488 | 3 | 261 |
| path_wrist_experiment_036 | 0.6988, 0.0517, 0.0207 | 232183.70 | 193.170 | 6 | 267 |
| path_wrist_experiment_037 | 0.6947, 0.0520, 0.0199 | 327997.78 | 98.793 | 6 | 263 |
| path_wrist_experiment_038 | 0.6883, 0.0522, 0.0158 | 37.85 | 20.561 | 4 | 251 |
| path_wrist_experiment_039 | 0.6920, 0.0500, 0.0134 | 40.44 | 19.718 | 7 | 216 |
| path_wrist_experiment_040 | 0.6987, 0.0584, 0.0194 | 14631.19 | 156.057 | 5 | 301 |
| path_wrist_experiment_041 | 0.6973, 0.0570, 0.0219 | 30.87 | 13.804 | 2 | 256 |
| path_wrist_experiment_042 | 0.6916, 0.0532, 0.0187 | 2517.65 | 31.685 | 4 | 254 |
| path_wrist_experiment_043 | 0.6842, 0.0477, 0.0187 | 0.00 | 0.000 | 0 | 265 |
| path_wrist_experiment_044 | 0.6881, 0.0508, 0.0159 | 15.07 | 7.847 | 2 | 286 |
| path_wrist_experiment_045 | 0.7076, 0.0465, 0.0182 | 603054.51 | 39.314 | 5 | 254 |
| path_wrist_experiment_046 | 0.6924, 0.0490, 0.0207 | 38.95 | 23.329 | 2 | 494 |
| path_wrist_experiment_047 | 0.6924, 0.0425, 0.0366 | 38540.41 | 138.752 | 1 | 320 |
| path_wrist_experiment_048 | 0.6836, 0.0454, 0.0173 | 0.00 | 0.000 | 0 | 298 |
| path_wrist_experiment_049 | 0.6824, 0.0403, 0.0144 | 0.00 | 0.000 | 0 | 433 |
| path_wrist_experiment_050 | 0.6837, 0.0438, 0.0148 | 0.00 | 0.000 | 0 | 312 |
| path_wrist_experiment_051 | 0.6883, 0.0439, 0.0256 | 30.01 | 16.697 | 2 | 246 |
| path_wrist_experiment_052 | 0.6903, 0.0415, 0.0154 | 38.40 | 19.668 | 3 | 276 |
| path_wrist_experiment_053 | 0.7023, 0.0466, 0.0180 | 2579.51 | 56.144 | 8 | 248 |
| path_wrist_experiment_054 | 0.6915, 0.0430, 0.0208 | 44.13 | 3.382 | 1 | 257 |
| path_wrist_experiment_055 | 0.6876, 0.0377, 0.0105 | 36.01 | 17.841 | 3 | 399 |
| path_wrist_experiment_056 | 0.6974, 0.0403, 0.0132 | 4543.50 | 21.408 | 1 | 265 |
| path_wrist_experiment_057 | 0.6881, 0.0451, 0.0238 | 26.46 | 17.040 | 2 | 402 |
| path_wrist_experiment_058 | 0.6756, 0.0370, 0.0160 | 27.20 | 14.324 | 1 | 637 |
| path_wrist_experiment_059 | 0.6962, 0.0432, 0.0157 | 92958.61 | 35.280 | 4 | 276 |
| path_wrist_experiment_060 | 0.6860, 0.0434, 0.0184 | 32.80 | 2.284 | 1 | 301 |
| path_wrist_experiment_061 | 0.6897, 0.0398, 0.0184 | 16.35 | 6.084 | 1 | 342 |
| path_wrist_experiment_062 | 0.6877, 0.0360, 0.0059 | 38.94 | 18.803 | 3 | 377 |
| path_wrist_experiment_063 | 0.6821, 0.0386, 0.0003 | 32.59 | 16.623 | 3 | 358 |
| path_wrist_experiment_064 | 0.6884, 0.0338, 0.0130 | 0.00 | 0.000 | 0 | 374 |
| path_wrist_experiment_065 | 0.6845, 0.0312, 0.0194 | 0.00 | 0.000 | 0 | 429 |
| path_wrist_experiment_066 | 0.6823, 0.0295, 0.0213 | 0.00 | 0.000 | 0 | 398 |
| path_wrist_experiment_067 | 0.6906, 0.0336, 0.0068 | 19.48 | 2.829 | 1 | 312 |
| path_wrist_experiment_068 | 0.6816, 0.0358, 0.0156 | 0.00 | 0.000 | 0 | 351 |
| path_wrist_experiment_069 | 0.6939, 0.0275, 0.0104 | 0.00 | 0.000 | 0 | 386 |
| path_wrist_experiment_070 | 0.6832, 0.0271, 0.0090 | 33.43 | 18.488 | 2 | 386 |
| path_wrist_experiment_071 | 0.6882, 0.0267, 0.0175 | 27.43 | 15.006 | 1 | 363 |
| path_wrist_experiment_072 | 0.6801, 0.0436, 0.0133 | 3317.55 | 10.137 | 1 | 337 |
| path_wrist_experiment_073 | 0.6861, 0.0398, 0.0148 | 0.00 | 0.000 | 0 | 356 |
| path_wrist_experiment_074 | 0.6918, 0.0379, 0.0114 | 26.03 | 15.948 | 2 | 473 |
| path_wrist_experiment_075 | 0.6913, 0.0347, 0.0088 | 32.75 | 19.718 | 3 | 326 |
| path_wrist_experiment_076 | 0.6863, 0.0369, 0.0170 | 25.47 | 17.713 | 2 | 450 |
| path_wrist_experiment_077 | 0.6959, 0.0386, 0.0118 | 40.15 | 22.313 | 3 | 427 |
| path_wrist_experiment_078 | 0.7072, 0.0386, -0.0031 | 65.24 | 21.123 | 2 | 340 |
| path_wrist_experiment_079 | 0.6895, 0.0370, 0.0011 | 30.99 | 18.133 | 3 | 477 |
| path_wrist_experiment_080 | 0.6811, 0.0431, 0.0058 | 11.26 | 1.027 | 1 | 329 |
| path_wrist_experiment_081 | 0.6890, 0.0426, 0.0156 | 25.73 | 19.238 | 1 | 437 |
| path_wrist_experiment_082 | 0.6814, 0.0381, 0.0067 | 5121.24 | 100.441 | 1 | 404 |
| path_wrist_experiment_083 | 0.6895, 0.0340, -0.0015 | 54.56 | 17.904 | 1 | 350 |
| path_wrist_experiment_084 | 0.6911, 0.0337, -0.0016 | 0.00 | 0.000 | 0 | 346 |
| path_wrist_experiment_085 | 0.6857, 0.0329, -0.0028 | 0.00 | 0.000 | 0 | 328 |
| path_wrist_experiment_086 | 0.6849, 0.0318, 0.0004 | 26.62 | 15.655 | 1 | 284 |
| path_wrist_experiment_087 | 0.6850, 0.0330, 0.0014 | 16.82 | 3.082 | 2 | 275 |
| path_wrist_experiment_088 | 0.6825, 0.0488, -0.0051 | 35.68 | 16.949 | 2 | 274 |
| path_wrist_experiment_089 | 0.6867, 0.0479, 0.0059 | 57.20 | 19.816 | 1 | 396 |
| path_wrist_experiment_090 | 0.6784, 0.0445, 0.0075 | 11509.59 | 15.160 | 1 | 283 |
| path_wrist_experiment_091 | 0.6836, 0.0445, 0.0043 | 19.89 | 3.066 | 1 | 303 |
| path_wrist_experiment_092 | 0.6851, 0.0451, 0.0130 | 21.90 | 13.157 | 1 | 304 |
| path_wrist_experiment_093 | 0.6850, 0.0422, 0.0172 | 28.73 | 18.234 | 2 | 370 |
| path_wrist_experiment_094 | 0.6819, 0.0398, 0.0193 | 0.00 | 0.000 | 0 | 323 |
| path_wrist_experiment_095 | 0.6937, 0.0393, 0.0097 | 27.14 | 14.450 | 2 | 489 |
| path_wrist_experiment_096 | 0.6840, 0.0419, 0.0146 | 43.57 | 15.868 | 3 | 396 |
| path_wrist_experiment_097 | 0.6848, 0.0409, 0.0086 | 0.00 | 0.000 | 0 | 351 |
| path_wrist_experiment_098 | 0.6818, 0.0409, 0.0165 | 0.00 | 0.000 | 0 | 342 |
| path_wrist_experiment_099 | 0.6862, 0.0424, 0.0119 | 0.00 | 0.000 | 0 | 333 |
| path_wrist_experiment_100 | 0.6878, 0.0365, 0.0095 | 0.00 | 0.000 | 0 | 334 |
| path_wrist_experiment_101 | 0.6826, 0.0421, 0.0241 | 23.23 | 14.058 | 1 | 349 |

### D3 parcel 초기 배치 (trial의 첫 관측 static 구간)

| trial | parcel 위치 xyz pelvis (m) | parcel y − box y (m) | yaw (°) | 관측 수 |
|---|---|---:|---:|---:|
| path_wrist_experiment_001 | 0.7082, 0.4805, -0.0945 | 0.4451 | 103.926 | 23 |
| path_wrist_experiment_002 | 0.6869, 0.4525, -0.1065 | 0.4091 | 110.294 | 18 |
| path_wrist_experiment_003 | 0.5951, -0.0009, 0.1065 | -0.0431 | 109.874 | 2 |
| path_wrist_experiment_004 | 0.5715, 0.0262, 0.0590 | -0.0095 | 97.466 | 43 |
| path_wrist_experiment_005 | 0.7570, 0.5704, -0.0787 | 0.5279 | 93.007 | 26 |
| path_wrist_experiment_006 | 0.5496, 0.0015, 0.0830 | -0.0391 | 100.714 | 3 |
| path_wrist_experiment_007 | 0.7427, 0.4977, -0.0653 | 0.4634 | 99.555 | 14 |
| path_wrist_experiment_008 | 0.6981, 0.5057, -0.1542 | 0.4678 | -69.366 | 37 |
| path_wrist_experiment_009 | 0.6740, 0.4334, -0.1165 | 0.3968 | -66.753 | 45 |
| path_wrist_experiment_010 | 0.6613, 0.5070, -0.2586 | 0.4735 | -72.208 | 38 |
| path_wrist_experiment_011 | 0.7093, 0.5186, -0.0821 | 0.4865 | -61.401 | 10 |
| path_wrist_experiment_012 | 0.7798, 0.6572, -0.1821 | 0.6217 | -65.872 | 24 |
| path_wrist_experiment_013 | 0.7592, 0.6427, -0.1729 | 0.6077 | -78.766 | 19 |
| path_wrist_experiment_014 | 0.5613, 0.0164, 0.0620 | -0.0225 | -94.415 | 21 |
| path_wrist_experiment_015 | 0.7050, 0.4630, -0.0546 | 0.4247 | -51.388 | 32 |
| path_wrist_experiment_017 | 0.5645, 0.0225, 0.0671 | -0.0199 | -95.514 | 21 |
| path_wrist_experiment_018 | 0.7604, 0.5694, -0.1352 | 0.5285 | -75.114 | 40 |
| path_wrist_experiment_019 | 0.6553, 0.4038, -0.1094 | 0.3631 | -59.783 | 13 |
| path_wrist_experiment_020 | 0.7267, 0.4672, -0.0192 | 0.4039 | 122.352 | 26 |
| path_wrist_experiment_021 | 0.6710, 0.4144, -0.0588 | 0.3561 | 112.069 | 55 |
| path_wrist_experiment_022 | 0.6158, 0.3232, -0.1335 | 0.2667 | 109.388 | 63 |
| path_wrist_experiment_023 | 0.6972, 0.4940, -0.1425 | 0.4439 | -66.352 | 63 |
| path_wrist_experiment_024 | 0.6838, 0.4909, -0.1476 | 0.4384 | 109.512 | 28 |
| path_wrist_experiment_026 | 0.7176, 0.5442, -0.1149 | 0.4917 | 99.074 | 11 |
| path_wrist_experiment_027 | 0.7016, 0.4968, -0.1061 | 0.4402 | 96.364 | 46 |
| path_wrist_experiment_028 | 0.6749, 0.4460, -0.1091 | 0.3941 | 112.144 | 39 |
| path_wrist_experiment_029 | 0.6710, 0.4555, -0.1678 | 0.4009 | -55.390 | 41 |
| path_wrist_experiment_031 | 0.7169, 0.5332, -0.1120 | 0.4780 | 87.704 | 38 |
| path_wrist_experiment_032 | 0.7344, 0.5455, -0.1064 | 0.4936 | 87.640 | 15 |
| path_wrist_experiment_033 | 0.5681, 0.0135, 0.0797 | -0.0407 | 120.523 | 38 |
| path_wrist_experiment_035 | 0.5639, 0.0321, 0.0584 | -0.0188 | 101.196 | 42 |
| path_wrist_experiment_036 | 0.6821, 0.4229, -0.0872 | 0.3703 | 109.490 | 17 |
| path_wrist_experiment_037 | 0.6971, 0.4108, -0.0750 | 0.3580 | 109.024 | 4 |
| path_wrist_experiment_038 | 0.7069, 0.4130, -0.0193 | 0.3608 | 118.185 | 17 |
| path_wrist_experiment_039 | 0.6720, 0.4120, -0.1011 | 0.3626 | 105.203 | 20 |
| path_wrist_experiment_040 | 0.7757, 0.5117, -0.0204 | 0.4532 | 111.441 | 9 |
| path_wrist_experiment_042 | 0.5888, 0.0254, 0.0448 | -0.0289 | 102.222 | 31 |
| path_wrist_experiment_044 | 0.5186, 0.0186, 0.0614 | -0.0257 | 92.552 | 4 |
| path_wrist_experiment_045 | 0.6507, 0.3702, -0.1100 | 0.3289 | 105.442 | 41 |
| path_wrist_experiment_046 | 0.7189, 0.5187, -0.1337 | 0.4719 | 99.441 | 2 |
| path_wrist_experiment_047 | 0.6576, 0.4372, -0.1789 | 0.3948 | 99.222 | 32 |
| path_wrist_experiment_048 | 0.7479, 0.5558, -0.1279 | 0.5105 | 96.467 | 14 |
| path_wrist_experiment_049 | 0.5309, 0.0192, 0.1089 | -0.0212 | 78.301 | 2 |
| path_wrist_experiment_052 | 0.6993, 0.4726, -0.1123 | 0.4311 | 101.238 | 6 |
| path_wrist_experiment_053 | 0.7088, 0.5258, -0.1788 | 0.4792 | 106.142 | 44 |
| path_wrist_experiment_054 | 0.7299, 0.6037, -0.1858 | 0.5607 | 102.140 | 20 |
| path_wrist_experiment_056 | 0.7146, 0.5686, -0.2020 | 0.5287 | 98.230 | 6 |
| path_wrist_experiment_057 | 0.7069, 0.5294, -0.1507 | 0.4844 | 109.035 | 55 |
| path_wrist_experiment_058 | 0.5734, -0.0124, 0.0608 | -0.0493 | 111.352 | 35 |
| path_wrist_experiment_059 | 0.5621, 0.0262, 0.0631 | -0.0170 | 97.381 | 30 |
| path_wrist_experiment_060 | 0.7898, 0.6115, -0.1109 | 0.5682 | -89.848 | 8 |
| path_wrist_experiment_061 | 0.5611, -0.0125, 0.0372 | -0.0524 | -74.880 | 10 |
| path_wrist_experiment_062 | 0.6521, 0.3571, -0.1447 | 0.3211 | -69.701 | 49 |
| path_wrist_experiment_063 | 0.7312, 0.5344, -0.1504 | 0.4957 | -78.811 | 29 |
| path_wrist_experiment_064 | 0.7715, 0.5129, -0.0471 | 0.4791 | -74.397 | 11 |
| path_wrist_experiment_065 | 0.7375, 0.5735, -0.0776 | 0.5423 | -54.536 | 22 |
| path_wrist_experiment_066 | 0.7434, 0.5675, -0.0694 | 0.5380 | -68.751 | 50 |
| path_wrist_experiment_067 | 0.7590, 0.5712, -0.1187 | 0.5405 | -126.340 | 19 |
| path_wrist_experiment_068 | 0.7340, 0.6057, -0.1701 | 0.5699 | 114.575 | 28 |
| path_wrist_experiment_069 | 0.7514, 0.5975, -0.1559 | 0.5700 | 140.951 | 41 |
| path_wrist_experiment_070 | 0.7320, 0.5647, -0.1322 | 0.5385 | 122.986 | 13 |
| path_wrist_experiment_071 | 0.6138, 0.0218, 0.0265 | -0.0049 | -6.713 | 1 |
| path_wrist_experiment_072 | 0.7409, 0.5599, -0.1251 | 0.5163 | -98.471 | 38 |
| path_wrist_experiment_073 | 0.7357, 0.5627, -0.0433 | 0.5229 | -83.152 | 23 |
| path_wrist_experiment_074 | 0.5900, -0.0168, 0.0374 | -0.0547 | -45.777 | 38 |
| path_wrist_experiment_075 | 0.7426, 0.5414, -0.0943 | 0.4996 | -113.257 | 12 |
| path_wrist_experiment_076 | 0.7510, 0.5822, -0.0796 | 0.5454 | -103.349 | 72 |
| path_wrist_experiment_077 | 0.5955, 0.0033, 0.0266 | -0.0390 | 33.255 | 38 |
| path_wrist_experiment_079 | 0.7575, 0.6089, -0.1095 | 0.5720 | -127.624 | 1 |
| path_wrist_experiment_080 | 0.7564, 0.6333, -0.1529 | 0.5902 | -135.601 | 11 |
| path_wrist_experiment_082 | 0.7479, 0.5593, -0.0732 | 0.5182 | 76.826 | 34 |
| path_wrist_experiment_083 | 0.7562, 0.6151, -0.1074 | 0.5811 | -54.702 | 24 |
| path_wrist_experiment_085 | 0.7574, 0.5662, -0.1281 | 0.5333 | -70.250 | 12 |
| path_wrist_experiment_086 | 0.7497, 0.5347, -0.1218 | 0.5029 | -168.443 | 29 |
| path_wrist_experiment_088 | 0.7362, 0.5536, -0.0710 | 0.5048 | -71.898 | 37 |
| path_wrist_experiment_089 | 0.7168, 0.4856, -0.0772 | 0.4444 | -52.462 | 9 |
| path_wrist_experiment_090 | 0.7478, 0.5351, -0.1260 | 0.4906 | 98.474 | 33 |
| path_wrist_experiment_092 | 0.5766, 0.0264, 0.0381 | -0.0112 | 97.827 | 38 |
| path_wrist_experiment_093 | 0.7509, 0.6134, -0.1361 | 0.5754 | 86.024 | 37 |
| path_wrist_experiment_094 | 0.7595, 0.5846, -0.0716 | 0.5447 | 55.974 | 10 |
| path_wrist_experiment_095 | 0.7703, 0.6198, -0.0942 | 0.5859 | -104.500 | 24 |
| path_wrist_experiment_096 | 0.7782, 0.6282, -0.1259 | 0.5863 | -99.787 | 45 |
| path_wrist_experiment_097 | 0.7715, 0.6056, -0.0831 | 0.5647 | -110.497 | 22 |
| path_wrist_experiment_098 | 0.5844, 0.0208, 0.0536 | -0.0201 | -81.708 | 17 |
| path_wrist_experiment_100 | 0.5989, 0.0210, 0.0413 | -0.0155 | -87.159 | 2 |
| path_wrist_experiment_101 | 0.5786, 0.0188, 0.0465 | -0.0226 | -86.263 | 14 |

- parcel 거리: global median [0.7085119179396451, 0.5017272445742295, -0.09783364026458169] m; trial별 거리 p50/p90/max 101.76 / 529.34 / 555.13 mm; 최대 쌍 거리 744.10 mm.
- parcel yaw circular median 100.714°, 절대 원형 편차 p50/p90 32.062 / 172.767°.
- 기대 조건(y < 0, global median 거리 ≤300 mm) 이탈 trial: path_wrist_experiment_001, path_wrist_experiment_002, path_wrist_experiment_003, path_wrist_experiment_004, path_wrist_experiment_005, path_wrist_experiment_006, path_wrist_experiment_007, path_wrist_experiment_008, path_wrist_experiment_009, path_wrist_experiment_010, path_wrist_experiment_011, path_wrist_experiment_012, path_wrist_experiment_013, path_wrist_experiment_014, path_wrist_experiment_015, path_wrist_experiment_017, path_wrist_experiment_018, path_wrist_experiment_019, path_wrist_experiment_020, path_wrist_experiment_021, path_wrist_experiment_022, path_wrist_experiment_023, path_wrist_experiment_024, path_wrist_experiment_026, path_wrist_experiment_027, path_wrist_experiment_028, path_wrist_experiment_029, path_wrist_experiment_031, path_wrist_experiment_032, path_wrist_experiment_033, path_wrist_experiment_035, path_wrist_experiment_036, path_wrist_experiment_037, path_wrist_experiment_038, path_wrist_experiment_039, path_wrist_experiment_040, path_wrist_experiment_042, path_wrist_experiment_044, path_wrist_experiment_045, path_wrist_experiment_046, path_wrist_experiment_047, path_wrist_experiment_048, path_wrist_experiment_049, path_wrist_experiment_052, path_wrist_experiment_053, path_wrist_experiment_054, path_wrist_experiment_056, path_wrist_experiment_057, path_wrist_experiment_058, path_wrist_experiment_059, path_wrist_experiment_060, path_wrist_experiment_061, path_wrist_experiment_062, path_wrist_experiment_063, path_wrist_experiment_064, path_wrist_experiment_065, path_wrist_experiment_066, path_wrist_experiment_067, path_wrist_experiment_068, path_wrist_experiment_069, path_wrist_experiment_070, path_wrist_experiment_071, path_wrist_experiment_072, path_wrist_experiment_073, path_wrist_experiment_074, path_wrist_experiment_075, path_wrist_experiment_076, path_wrist_experiment_077, path_wrist_experiment_079, path_wrist_experiment_080, path_wrist_experiment_082, path_wrist_experiment_083, path_wrist_experiment_085, path_wrist_experiment_086, path_wrist_experiment_088, path_wrist_experiment_089, path_wrist_experiment_090, path_wrist_experiment_092, path_wrist_experiment_093, path_wrist_experiment_094, path_wrist_experiment_095, path_wrist_experiment_096, path_wrist_experiment_097, path_wrist_experiment_098, path_wrist_experiment_100, path_wrist_experiment_101.
- 첫 parcel static 관측이 없는 trial: path_wrist_experiment_016, path_wrist_experiment_025, path_wrist_experiment_030, path_wrist_experiment_034, path_wrist_experiment_041, path_wrist_experiment_043, path_wrist_experiment_050, path_wrist_experiment_051, path_wrist_experiment_055, path_wrist_experiment_078, path_wrist_experiment_081, path_wrist_experiment_084, path_wrist_experiment_087, path_wrist_experiment_091, path_wrist_experiment_099.

### D4 support-z outlier static segments

- 물체별 전체 static-segment 중앙값 z (m): {"box": -0.12286300308994798, "parcel_orange": -0.1967288832774809}; static segment 수 {'box': 359, 'parcel_orange': 382}; 이탈 segment 수 399.
| trial | object | segment | support z / median Δ (m) | fit obs/inliers | raw static obs | IPPE h1 reproj p50/p90 px; depth p50/p90 m | IPPE h2 reproj p50/p90 px; depth p50/p90 m |
|---|---|---:|---|---:|---:|---|---|
| path_wrist_experiment_007 | box | 1 | -60.3734 / -60.2506 | 0/0 | 127 | 0.257/0.346; 0.773/0.776 | 0.528/0.789; 0.772/0.775 |
| path_wrist_experiment_007 | box | 2 | -169.3087 / -169.1859 | 0/0 | 114 | 0.256/0.346; 0.773/0.776 | 0.528/0.787; 0.772/0.775 |
| path_wrist_experiment_007 | box | 3 | -160.4958 / -160.3730 | 0/0 | 113 | 0.257/0.346; 0.773/0.776 | 0.528/0.787; 0.772/0.775 |
| path_wrist_experiment_007 | box | 4 | -105.6740 / -105.5512 | 0/0 | 112 | 0.257/0.346; 0.773/0.776 | 0.528/0.788; 0.772/0.775 |
| path_wrist_experiment_007 | box | 5 | 14.0402 / +14.1631 | 0/0 | 101 | 0.257/0.346; 0.773/0.776 | 0.528/0.789; 0.772/0.775 |
| path_wrist_experiment_007 | box | 6 | -56.0734 / -55.9506 | 0/0 | 82 | 0.257/0.337; 0.772/0.776 | 0.526/0.790; 0.772/0.775 |
| path_wrist_experiment_007 | box | 7 | -65.8012 / -65.6783 | 0/0 | 58 | 0.255/0.324; 0.773/0.775 | 0.523/0.790; 0.772/0.774 |
| path_wrist_experiment_008 | box | 1 | 2.1003 / +2.2232 | 0/0 | 130 | 0.270/0.369; 0.783/0.790 | 0.557/0.783; 0.782/0.790 |
| path_wrist_experiment_008 | box | 2 | -23.5386 / -23.4158 | 0/0 | 125 | 0.269/0.367; 0.783/0.791 | 0.557/0.783; 0.782/0.790 |
| path_wrist_experiment_008 | box | 3 | -3.1526 / -3.0297 | 0/0 | 113 | 0.269/0.367; 0.783/0.790 | 0.557/0.783; 0.783/0.790 |
| path_wrist_experiment_008 | box | 4 | -0.8000 / -0.6772 | 0/0 | 108 | 0.269/0.367; 0.783/0.790 | 0.557/0.783; 0.782/0.790 |
| path_wrist_experiment_008 | box | 5 | -20.7109 / -20.5880 | 0/0 | 97 | 0.271/0.367; 0.783/0.792 | 0.557/0.783; 0.783/0.791 |
| path_wrist_experiment_008 | box | 6 | -13.6391 / -13.5163 | 0/0 | 96 | 0.270/0.367; 0.783/0.792 | 0.557/0.783; 0.783/0.791 |
| path_wrist_experiment_008 | box | 7 | -6.5775 / -6.4547 | 0/0 | 95 | 0.269/0.367; 0.783/0.792 | 0.557/0.783; 0.783/0.791 |
| path_wrist_experiment_008 | box | 8 | -0.7382 / -0.6154 | 0/0 | 75 | 0.269/0.367; 0.783/0.785 | 0.557/0.783; 0.783/0.786 |
| path_wrist_experiment_008 | box | 9 | -1.0174 / -0.8945 | 0/0 | 72 | 0.275/0.367; 0.783/0.785 | 0.557/0.783; 0.783/0.786 |
| path_wrist_experiment_008 | box | 10 | 2.5154 / +2.6383 | 0/0 | 27 | 0.266/0.352; 0.776/0.783 | 0.528/0.598; 0.775/0.783 |
| path_wrist_experiment_008 | box | 11 | -0.9711 / -0.8483 | 0/0 | 18 | 0.264/0.389; 0.776/0.779 | 0.528/0.587; 0.775/0.778 |
| path_wrist_experiment_008 | box | 12 | -0.9363 / -0.8134 | 0/0 | 3 | 0.261/0.261; 0.776/0.776 | 0.528/0.528; 0.775/0.775 |
| path_wrist_experiment_008 | box | 13 | 0.5011 / +0.6240 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_009 | box | 1 | 22.1741 / +22.2969 | 0/0 | 3 | 0.039/0.040; 0.776/0.777 | 0.568/0.569; 0.775/0.776 |
| path_wrist_experiment_009 | box | 2 | 61.0521 / +61.1750 | 0/0 | 2 | 0.039/0.040; 0.776/0.777 | 0.569/0.569; 0.775/0.776 |
| path_wrist_experiment_009 | box | 3 | -127.6841 / -127.5612 | 0/0 | 1 | 0.039/0.039; 0.777/0.777 | 0.568/0.568; 0.776/0.776 |
| path_wrist_experiment_009 | box | 4 | 88.8011 / +88.9240 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_010 | box | 2 | -1.9389 / -1.8161 | 0/0 | 37 | 0.220/0.300; 0.789/0.803 | 0.522/0.569; 0.788/0.803 |
| path_wrist_experiment_010 | box | 3 | -3.6220 / -3.4991 | 0/0 | 26 | 0.219/0.297; 0.790/0.804 | 0.511/0.546; 0.789/0.804 |
| path_wrist_experiment_019 | box | 2 | 29.4014 / +29.5242 | 0/0 | 4 | 0.435/0.457; 0.757/0.760 | 0.631/0.692; 0.756/0.759 |
| path_wrist_experiment_019 | box | 3 | -12.5518 / -12.4290 | 0/0 | 3 | 0.455/0.457; 0.757/0.760 | 0.660/0.697; 0.756/0.760 |
| path_wrist_experiment_020 | box | 1 | 47.6492 / +47.7721 | 0/0 | 98 | 0.281/0.340; 0.781/0.787 | 0.532/0.645; 0.780/0.786 |
| path_wrist_experiment_020 | box | 2 | 53.1336 / +53.2565 | 0/0 | 55 | 0.276/0.335; 0.781/0.786 | 0.527/0.727; 0.780/0.785 |
| path_wrist_experiment_020 | box | 3 | 190.6520 / +190.7748 | 0/0 | 44 | 0.283/0.338; 0.782/0.786 | 0.529/0.782; 0.781/0.786 |
| path_wrist_experiment_020 | box | 4 | -159.3591 / -159.2362 | 0/0 | 37 | 0.281/0.337; 0.782/0.786 | 0.532/0.781; 0.782/0.786 |
| path_wrist_experiment_020 | box | 5 | 121.9900 / +122.1129 | 0/0 | 31 | 0.263/0.340; 0.782/0.786 | 0.526/0.782; 0.782/0.786 |
| path_wrist_experiment_020 | box | 6 | 42.7323 / +42.8552 | 0/0 | 18 | 0.112/0.359; 0.782/0.786 | 0.520/0.787; 0.781/0.786 |
| path_wrist_experiment_020 | box | 7 | 63.2584 / +63.3812 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_021 | box | 1 | -96.1565 / -96.0337 | 0/0 | 137 | 0.176/0.329; 0.783/0.790 | 0.543/0.777; 0.782/0.790 |
| path_wrist_experiment_021 | box | 2 | 1.2167 / +1.3396 | 0/0 | 134 | 0.176/0.329; 0.783/0.790 | 0.543/0.778; 0.782/0.790 |
| path_wrist_experiment_021 | box | 3 | 13.6267 / +13.7496 | 0/0 | 2 | 0.246/0.389; 0.777/0.781 | 0.669/0.767; 0.776/0.780 |
| path_wrist_experiment_021 | box | 4 | -7.2599 / -7.1370 | 0/0 | 1 | 0.425/0.425; 0.772/0.772 | 0.791/0.791; 0.771/0.771 |
| path_wrist_experiment_021 | box | 5 | 33.3936 / +33.5165 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_022 | box | 8 | 0.0895 / +0.2124 | 0/0 | 278 | 0.258/0.398; 0.774/0.784 | 0.645/0.807; 0.773/0.782 |
| path_wrist_experiment_022 | box | 14 | -7.2328 / -7.1099 | 0/0 | 22 | 0.259/0.312; 0.773/0.776 | 0.535/0.803; 0.772/0.774 |
| path_wrist_experiment_022 | box | 15 | -54.0929 / -53.9700 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_023 | box | 0 | 14.1858 / +14.3086 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_024 | box | 1 | 892711351958.1412 / +892711351958.2640 | 0/0 | 88 | 0.273/0.329; 0.773/0.787 | 0.535/0.805; 0.771/0.786 |
| path_wrist_experiment_024 | box | 2 | -23611880300541.2578 / -23611880300541.1367 | 0/0 | 65 | 0.274/0.322; 0.772/0.787 | 0.530/0.831; 0.771/0.786 |
| path_wrist_experiment_024 | box | 3 | -1611563380702.4556 / -1611563380702.3328 | 0/0 | 60 | 0.274/0.320; 0.772/0.787 | 0.528/0.809; 0.771/0.786 |
| path_wrist_experiment_024 | box | 4 | -10567921424242.4141 / -10567921424242.2910 | 0/0 | 54 | 0.273/0.317; 0.772/0.787 | 0.536/0.836; 0.771/0.786 |
| path_wrist_experiment_024 | box | 5 | 1988471509768.3667 / +1988471509768.4895 | 0/0 | 50 | 0.268/0.311; 0.771/0.787 | 0.557/0.851; 0.771/0.786 |
| path_wrist_experiment_024 | box | 6 | -516884588046.2552 / -516884588046.1323 | 0/0 | 40 | 0.273/0.311; 0.771/0.779 | 0.571/0.872; 0.771/0.777 |
| path_wrist_experiment_024 | box | 7 | 88998166236.7544 / +88998166236.8773 | 0/0 | 26 | 0.274/0.311; 0.771/0.776 | 0.547/0.827; 0.771/0.775 |
| path_wrist_experiment_024 | box | 8 | 1851833179223.4844 / +1851833179223.6072 | 0/0 | 18 | 0.257/0.312; 0.770/0.776 | 0.619/0.856; 0.770/0.775 |
| path_wrist_experiment_024 | box | 9 | 10091528403064.8281 / +10091528403064.9512 | 0/0 | 17 | 0.261/0.312; 0.770/0.776 | 0.582/0.859; 0.769/0.775 |
| path_wrist_experiment_024 | box | 10 | -62227807803.9251 / -62227807803.8022 | 0/0 | 5 | 0.188/0.268; 0.771/0.777 | 0.524/0.627; 0.770/0.777 |
| path_wrist_experiment_025 | box | 1 | 77.4277 / +77.5506 | 0/0 | 58 | 0.268/0.308; 0.775/0.786 | 0.535/0.802; 0.774/0.785 |
| path_wrist_experiment_025 | box | 2 | 3.8676 / +3.9905 | 0/0 | 54 | 0.267/0.297; 0.775/0.787 | 0.505/0.801; 0.775/0.786 |
| path_wrist_experiment_025 | box | 3 | 13.5539 / +13.6768 | 0/0 | 53 | 0.267/0.296; 0.775/0.787 | 0.483/0.773; 0.775/0.786 |
| path_wrist_experiment_025 | box | 4 | 40.9171 / +41.0400 | 0/0 | 52 | 0.262/0.297; 0.775/0.787 | 0.505/0.786; 0.775/0.786 |
| path_wrist_experiment_025 | box | 5 | 12.1084 / +12.2312 | 0/0 | 49 | 0.257/0.297; 0.775/0.787 | 0.528/0.692; 0.775/0.786 |
| path_wrist_experiment_025 | box | 6 | -169.8172 / -169.6944 | 0/0 | 36 | 0.257/0.298; 0.774/0.785 | 0.537/0.665; 0.774/0.784 |
| path_wrist_experiment_025 | box | 7 | -38.2295 / -38.1066 | 0/0 | 35 | 0.257/0.298; 0.774/0.785 | 0.528/0.662; 0.774/0.784 |
| path_wrist_experiment_025 | box | 8 | 2.1083 / +2.2312 | 0/0 | 20 | 0.223/0.297; 0.773/0.784 | 0.571/0.686; 0.772/0.783 |
| path_wrist_experiment_025 | box | 9 | 56.1501 / +56.2729 | 0/0 | 8 | 0.223/0.262; 0.774/0.778 | 0.442/0.665; 0.774/0.778 |
| path_wrist_experiment_025 | box | 10 | -8.1098 / -7.9870 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_026 | box | 1 | 5.5642 / +5.6871 | 0/0 | 144 | 0.317/0.405; 0.785/0.787 | 0.528/0.800; 0.784/0.786 |
| path_wrist_experiment_026 | box | 2 | 189.7079 / +189.8307 | 0/0 | 142 | 0.317/0.405; 0.785/0.787 | 0.529/0.800; 0.784/0.786 |
| path_wrist_experiment_026 | box | 3 | -55.0741 / -54.9513 | 0/0 | 9 | 0.311/0.342; 0.776/0.782 | 0.524/0.603; 0.775/0.781 |
| path_wrist_experiment_026 | box | 4 | 27.6408 / +27.7637 | 0/0 | 7 | 0.311/0.355; 0.776/0.779 | 0.396/0.651; 0.775/0.778 |
| path_wrist_experiment_026 | box | 5 | -16.1882 / -16.0653 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_028 | box | 1 | 304.0540 / +304.1768 | 0/0 | 88 | 0.256/0.392; 0.778/0.785 | 0.523/0.783; 0.777/0.785 |
| path_wrist_experiment_028 | box | 2 | -8.3521 / -8.2292 | 0/0 | 82 | 0.257/0.392; 0.778/0.786 | 0.523/0.783; 0.777/0.785 |
| path_wrist_experiment_028 | box | 3 | 0.0913 / +0.2142 | 0/0 | 62 | 0.257/0.385; 0.776/0.784 | 0.523/0.782; 0.776/0.783 |
| path_wrist_experiment_028 | box | 4 | -1.3474 / -1.2245 | 0/0 | 61 | 0.256/0.392; 0.776/0.784 | 0.523/0.783; 0.776/0.783 |
| path_wrist_experiment_028 | box | 5 | 15.1543 / +15.2771 | 0/0 | 4 | 0.258/0.262; 0.774/0.784 | 0.297/0.451; 0.774/0.783 |
| path_wrist_experiment_028 | box | 6 | 5.9283 / +6.0512 | 0/0 | 3 | 0.255/0.259; 0.776/0.785 | 0.299/0.472; 0.775/0.784 |
| path_wrist_experiment_028 | box | 7 | 1.1970 / +1.3198 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_031 | box | 1 | 1.6957 / +1.8186 | 0/0 | 116 | 0.260/0.323; 0.782/0.787 | 0.523/0.750; 0.781/0.786 |
| path_wrist_experiment_031 | box | 2 | 1.6640 / +1.7869 | 0/0 | 115 | 0.260/0.323; 0.782/0.787 | 0.523/0.751; 0.781/0.786 |
| path_wrist_experiment_031 | box | 3 | -19.4681 / -19.3452 | 0/0 | 77 | 0.232/0.324; 0.783/0.790 | 0.523/0.644; 0.782/0.789 |
| path_wrist_experiment_031 | box | 4 | 2.6733 / +2.7962 | 0/0 | 27 | 0.260/0.325; 0.777/0.785 | 0.448/0.592; 0.777/0.784 |
| path_wrist_experiment_031 | box | 5 | 2.2521 / +2.3750 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_032 | box | 1 | 1001.3154 / +1001.4382 | 0/0 | 100 | 0.275/0.325; 0.784/0.789 | 0.522/0.641; 0.783/0.789 |
| path_wrist_experiment_032 | box | 2 | -587.9987 / -587.8758 | 0/0 | 94 | 0.276/0.326; 0.785/0.789 | 0.523/0.642; 0.784/0.789 |
| path_wrist_experiment_032 | box | 3 | 11.8779 / +12.0008 | 0/0 | 45 | 0.312/0.324; 0.783/0.788 | 0.522/0.563; 0.782/0.787 |
| path_wrist_experiment_032 | box | 4 | 3.7698 / +3.8927 | 0/0 | 12 | 0.318/0.399; 0.784/0.788 | 0.523/0.558; 0.783/0.787 |
| path_wrist_experiment_032 | box | 5 | 16.6990 / +16.8219 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_033 | box | 1 | 999.2233 / +999.3461 | 0/0 | 53 | 0.265/0.321; 0.773/0.786 | 0.521/0.799; 0.772/0.785 |
| path_wrist_experiment_033 | box | 2 | -33.9307 / -33.8078 | 0/0 | 52 | 0.265/0.321; 0.773/0.786 | 0.522/0.799; 0.772/0.785 |
| path_wrist_experiment_033 | box | 3 | -104.1029 / -103.9801 | 0/0 | 41 | 0.265/0.303; 0.773/0.786 | 0.518/0.775; 0.772/0.786 |
| path_wrist_experiment_033 | box | 4 | -234.1667 / -234.0438 | 0/0 | 34 | 0.258/0.303; 0.772/0.786 | 0.519/0.774; 0.772/0.786 |
| path_wrist_experiment_033 | box | 5 | 38.2661 / +38.3890 | 0/0 | 29 | 0.252/0.296; 0.772/0.786 | 0.517/0.775; 0.771/0.786 |
| path_wrist_experiment_033 | box | 6 | -36.1884 / -36.0655 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_034 | box | 1 | 1070.0996 / +1070.2225 | 0/0 | 101 | 0.262/0.327; 0.775/0.787 | 0.517/0.773; 0.774/0.786 |
| path_wrist_experiment_034 | box | 2 | 1062.3455 / +1062.4684 | 0/0 | 79 | 0.263/0.319; 0.775/0.786 | 0.517/0.643; 0.775/0.785 |
| path_wrist_experiment_034 | box | 3 | 1585.2068 / +1585.3297 | 0/0 | 73 | 0.263/0.318; 0.774/0.786 | 0.516/0.643; 0.773/0.785 |
| path_wrist_experiment_034 | box | 4 | -855.6758 / -855.5530 | 0/0 | 69 | 0.263/0.314; 0.772/0.786 | 0.516/0.643; 0.773/0.785 |
| path_wrist_experiment_034 | box | 5 | 392.1026 / +392.2254 | 0/0 | 63 | 0.263/0.311; 0.772/0.786 | 0.516/0.644; 0.772/0.785 |
| path_wrist_experiment_034 | box | 6 | 285.3005 / +285.4234 | 0/0 | 1 | 0.288/0.288; 0.772/0.772 | 0.453/0.453; 0.771/0.771 |
| path_wrist_experiment_034 | box | 7 | 59.1885 / +59.3114 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_036 | box | 1 | 113.4936 / +113.6165 | 0/0 | 82 | 0.270/0.327; 0.785/0.787 | 0.522/0.643; 0.784/0.787 |
| path_wrist_experiment_036 | box | 2 | 172.9031 / +173.0259 | 0/0 | 81 | 0.270/0.327; 0.785/0.787 | 0.522/0.643; 0.784/0.787 |
| path_wrist_experiment_036 | box | 3 | 103.2800 / +103.4029 | 0/0 | 68 | 0.265/0.322; 0.785/0.787 | 0.523/0.663; 0.784/0.787 |
| path_wrist_experiment_036 | box | 4 | 93.3836 / +93.5065 | 0/0 | 29 | 0.312/0.327; 0.785/0.787 | 0.521/0.551; 0.784/0.787 |
| path_wrist_experiment_036 | box | 5 | 34.1178 / +34.2406 | 0/0 | 17 | 0.317/0.327; 0.785/0.787 | 0.521/0.635; 0.784/0.786 |
| path_wrist_experiment_036 | box | 6 | 229.9079 / +230.0308 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_037 | box | 1 | 2.7509 / +2.8738 | 0/0 | 80 | 0.268/0.395; 0.778/0.790 | 0.550/0.797; 0.777/0.789 |
| path_wrist_experiment_037 | box | 2 | -4.7010 / -4.5781 | 0/0 | 79 | 0.267/0.395; 0.778/0.790 | 0.544/0.798; 0.777/0.789 |
| path_wrist_experiment_037 | box | 3 | 100.7982 / +100.9211 | 0/0 | 56 | 0.267/0.395; 0.778/0.789 | 0.595/0.795; 0.777/0.788 |
| path_wrist_experiment_037 | box | 4 | -21.8645 / -21.7417 | 0/0 | 42 | 0.267/0.395; 0.778/0.785 | 0.643/0.795; 0.776/0.784 |
| path_wrist_experiment_037 | box | 5 | 23.6896 / +23.8125 | 0/0 | 13 | 0.393/0.395; 0.778/0.778 | 0.795/0.795; 0.776/0.777 |
| path_wrist_experiment_037 | box | 6 | 318.8107 / +318.9336 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_038 | box | 1 | 1.8064 / +1.9293 | 0/0 | 11 | 0.267/0.321; 0.772/0.786 | 0.467/0.544; 0.771/0.785 |
| path_wrist_experiment_038 | box | 2 | 116.8627 / +116.9856 | 0/0 | 2 | 0.180/0.245; 0.773/0.775 | 0.421/0.519; 0.772/0.774 |
| path_wrist_experiment_038 | box | 3 | 19.9350 / +20.0579 | 0/0 | 1 | 0.261/0.261; 0.769/0.769 | 0.298/0.298; 0.769/0.769 |
| path_wrist_experiment_039 | box | 1 | 0.1697 / +0.2926 | 0/0 | 53 | 0.261/0.378; 0.778/0.786 | 0.528/0.803; 0.777/0.785 |
| path_wrist_experiment_039 | box | 2 | 0.8412 / +0.9641 | 0/0 | 49 | 0.258/0.325; 0.777/0.785 | 0.521/0.803; 0.777/0.784 |
| path_wrist_experiment_039 | box | 3 | 2.6913 / +2.8142 | 0/0 | 33 | 0.253/0.319; 0.778/0.783 | 0.518/0.803; 0.777/0.783 |
| path_wrist_experiment_039 | box | 4 | 53.3142 / +53.4370 | 0/0 | 31 | 0.253/0.321; 0.778/0.784 | 0.483/0.803; 0.777/0.783 |
| path_wrist_experiment_039 | box | 5 | -45.9391 / -45.8162 | 0/0 | 23 | 0.253/0.322; 0.776/0.779 | 0.518/0.803; 0.775/0.778 |
| path_wrist_experiment_039 | box | 6 | 3.3008 / +3.4237 | 0/0 | 10 | 0.252/0.259; 0.774/0.779 | 0.304/0.678; 0.774/0.778 |
| path_wrist_experiment_040 | box | 1 | -271.8216 / -271.6987 | 0/0 | 18 | 0.283/0.503; 0.766/0.774 | 0.574/1.046; 0.765/0.773 |
| path_wrist_experiment_040 | box | 2 | -208.9099 / -208.7870 | 0/0 | 17 | 0.259/0.509; 0.766/0.774 | 0.574/1.046; 0.766/0.773 |
| path_wrist_experiment_040 | box | 3 | -2.1075 / -1.9847 | 0/0 | 16 | 0.259/0.483; 0.766/0.774 | 0.574/1.046; 0.765/0.773 |
| path_wrist_experiment_040 | box | 5 | -11.3825 / -11.2596 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_042 | box | 1 | -89.2625 / -89.1396 | 0/0 | 83 | 0.268/0.324; 0.776/0.786 | 0.545/0.805; 0.775/0.786 |
| path_wrist_experiment_042 | box | 2 | -117.6337 / -117.5108 | 0/0 | 75 | 0.268/0.324; 0.776/0.788 | 0.545/0.805; 0.775/0.787 |
| path_wrist_experiment_042 | box | 3 | -9.7711 / -9.6482 | 0/0 | 53 | 0.268/0.324; 0.776/0.786 | 0.546/0.805; 0.775/0.785 |
| path_wrist_experiment_042 | box | 4 | -0.8979 / -0.7751 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_044 | box | 1 | -0.0211 / +0.1018 | 0/0 | 1 | 0.250/0.250; 0.779/0.779 | 0.297/0.297; 0.778/0.778 |
| path_wrist_experiment_045 | box | 1 | 624.6870 / +624.8099 | 0/0 | 22 | 0.231/0.307; 0.777/0.789 | 0.534/0.606; 0.777/0.789 |
| path_wrist_experiment_045 | box | 2 | -284.0024 / -283.8795 | 0/0 | 21 | 0.209/0.308; 0.777/0.789 | 0.542/0.612; 0.777/0.789 |
| path_wrist_experiment_045 | box | 3 | -253.4229 / -253.3000 | 0/0 | 19 | 0.060/0.304; 0.774/0.790 | 0.542/0.564; 0.773/0.789 |
| path_wrist_experiment_045 | box | 4 | -579.4263 / -579.3034 | 0/0 | 1 | 0.258/0.258; 0.778/0.778 | 0.291/0.291; 0.777/0.777 |
| path_wrist_experiment_045 | box | 5 | -578.0469 / -577.9240 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_047 | box | 0 | 18.0451 / +18.1680 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_053 | box | 1 | 1.6690 / +1.7918 | 0/0 | 70 | 0.258/0.317; 0.782/0.790 | 0.519/0.777; 0.782/0.789 |
| path_wrist_experiment_053 | box | 2 | 1.1659 / +1.2887 | 0/0 | 69 | 0.258/0.317; 0.782/0.790 | 0.519/0.777; 0.782/0.789 |
| path_wrist_experiment_053 | box | 3 | 0.7394 / +0.8622 | 0/0 | 67 | 0.258/0.317; 0.782/0.790 | 0.519/0.778; 0.782/0.789 |
| path_wrist_experiment_053 | box | 4 | -0.0103 / +0.1126 | 0/0 | 37 | 0.239/0.296; 0.787/0.790 | 0.519/0.639; 0.787/0.789 |
| path_wrist_experiment_053 | box | 5 | -1.3510 / -1.2282 | 0/0 | 31 | 0.257/0.305; 0.781/0.790 | 0.519/0.639; 0.781/0.789 |
| path_wrist_experiment_053 | box | 6 | 2.0617 / +2.1846 | 0/0 | 6 | 0.257/0.287; 0.785/0.790 | 0.519/0.651; 0.785/0.789 |
| path_wrist_experiment_053 | box | 7 | -1.9802 / -1.8573 | 0/0 | 1 | 0.262/0.262; 0.776/0.776 | 0.292/0.292; 0.775/0.775 |
| path_wrist_experiment_053 | box | 8 | -2.3959 / -2.2731 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_059 | box | 1 | 11.8918 / +12.0147 | 0/0 | 88 | 0.253/0.339; 0.781/0.790 | 0.518/0.787; 0.780/0.789 |
| path_wrist_experiment_059 | box | 2 | 0.0721 / +0.1950 | 0/0 | 85 | 0.253/0.339; 0.781/0.790 | 0.519/0.789; 0.780/0.789 |
| path_wrist_experiment_059 | box | 3 | 2.2181 / +2.3409 | 0/0 | 4 | 0.243/0.256; 0.785/0.794 | 0.580/0.735; 0.784/0.793 |
| path_wrist_experiment_059 | box | 4 | -57.5305 / -57.4076 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_072 | box | 0 | -0.4256 / -0.3027 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_082 | box | 0 | -5.1540 / -5.0311 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_090 | box | 0 | -9.3937 / -9.2709 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_001 | parcel_orange | 3 | -0.0253 / +0.1714 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_002 | parcel_orange | 1 | 3359.8658 / +3360.0626 | 0/0 | 16 | 0.425/0.595; 0.887/0.905 | 0.697/0.807; 0.886/0.904 |
| path_wrist_experiment_002 | parcel_orange | 2 | -85.2545 / -85.0578 | 0/0 | 14 | 0.424/0.597; 0.887/0.905 | 0.697/0.812; 0.886/0.904 |
| path_wrist_experiment_002 | parcel_orange | 3 | -93.0642 / -92.8674 | 0/0 | 2 | 0.397/0.437; 0.888/0.889 | 0.683/0.705; 0.886/0.888 |
| path_wrist_experiment_002 | parcel_orange | 4 | 148.6805 / +148.8772 | 0/0 | 1 | 0.346/0.346; 0.889/0.889 | 0.656/0.656; 0.888/0.888 |
| path_wrist_experiment_002 | parcel_orange | 5 | 857.6413 / +857.8380 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_003 | parcel_orange | 0 | -13.0198 / -12.8230 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_003 | parcel_orange | 1 | 0.0313 / +0.2280 | 2/2 | 2 | 0.396/0.532; 0.678/0.680 | 0.539/0.644; 0.678/0.679 |
| path_wrist_experiment_004 | parcel_orange | 0 | -1.1450 / -0.9483 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_004 | parcel_orange | 1 | -0.0435 / +0.1532 | 43/43 | 43 | 0.119/0.276; 0.679/0.689 | 0.848/0.939; 0.678/0.688 |
| path_wrist_experiment_005 | parcel_orange | 1 | 0.0439 / +0.2407 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_006 | parcel_orange | 0 | -0.0296 / +0.1671 | 3/3 | 3 | 0.334/0.451; 0.634/0.635 | 1.540/1.626; 0.631/0.632 |
| path_wrist_experiment_007 | parcel_orange | 3 | -0.0196 / +0.1771 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_008 | parcel_orange | 2 | -0.0444 / +0.1524 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_009 | parcel_orange | 1 | -13.2763 / -13.0796 | 0/0 | 45 | 0.261/0.436; 0.896/0.912 | 0.571/0.698; 0.895/0.911 |
| path_wrist_experiment_009 | parcel_orange | 2 | -9.2524 / -9.0557 | 0/0 | 15 | 0.249/0.352; 0.894/0.908 | 0.571/0.700; 0.894/0.908 |
| path_wrist_experiment_009 | parcel_orange | 3 | 0.3718 / +0.5685 | 0/0 | 10 | 0.275/0.341; 0.895/0.909 | 0.604/0.692; 0.894/0.908 |
| path_wrist_experiment_009 | parcel_orange | 4 | 1.8556 / +2.0524 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_010 | parcel_orange | 0 | -0.3662 / -0.1694 | 38/38 | 38 | 0.248/0.323; 0.992/1.015 | 0.582/0.648; 0.991/1.014 |
| path_wrist_experiment_010 | parcel_orange | 1 | -0.5049 / -0.3082 | 0/0 | 38 | 0.248/0.323; 0.992/1.015 | 0.582/0.648; 0.991/1.014 |
| path_wrist_experiment_010 | parcel_orange | 2 | 4.4455 / +4.6423 | 0/0 | 29 | 0.236/0.294; 0.992/0.999 | 0.581/0.638; 0.991/0.998 |
| path_wrist_experiment_010 | parcel_orange | 3 | -2.2450 / -2.0483 | 0/0 | 15 | 0.191/0.277; 0.993/1.016 | 0.542/0.626; 0.992/1.015 |
| path_wrist_experiment_010 | parcel_orange | 4 | -1.0178 / -0.8211 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_011 | parcel_orange | 3 | -0.0295 / +0.1672 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_012 | parcel_orange | 1 | -398.3080 / -398.1113 | 0/0 | 3 | 0.471/0.476; 1.016/1.017 | 0.600/0.611; 1.016/1.016 |
| path_wrist_experiment_012 | parcel_orange | 2 | -227.4534 / -227.2567 | 0/0 | 2 | 0.469/0.470; 1.015/1.016 | 0.586/0.597; 1.014/1.016 |
| path_wrist_experiment_012 | parcel_orange | 3 | -429.3307 / -429.1340 | 0/0 | 1 | 0.471/0.471; 1.016/1.016 | 0.600/0.600; 1.016/1.016 |
| path_wrist_experiment_012 | parcel_orange | 4 | 127.0784 / +127.2752 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_013 | parcel_orange | 1 | -10.7304 / -10.5337 | 0/0 | 19 | 0.518/0.720; 1.004/1.020 | 0.808/1.005; 1.003/1.019 |
| path_wrist_experiment_013 | parcel_orange | 2 | -2.8982 / -2.7015 | 0/0 | 12 | 0.541/0.713; 1.004/1.018 | 0.825/0.988; 1.003/1.016 |
| path_wrist_experiment_013 | parcel_orange | 3 | -17.9605 / -17.7638 | 0/0 | 1 | 0.216/0.216; 1.005/1.005 | 0.531/0.531; 1.005/1.005 |
| path_wrist_experiment_013 | parcel_orange | 4 | -5.4838 / -5.2870 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_014 | parcel_orange | 0 | -1.0672 / -0.8705 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_014 | parcel_orange | 1 | -0.0418 / +0.1549 | 21/21 | 21 | 0.266/0.419; 0.683/0.691 | 0.794/1.120; 0.681/0.691 |
| path_wrist_experiment_015 | parcel_orange | 1 | -2.5742 / -2.3775 | 0/0 | 32 | 0.484/0.677; 0.872/0.884 | 0.621/0.756; 0.871/0.883 |
| path_wrist_experiment_015 | parcel_orange | 2 | -4.1010 / -3.9042 | 0/0 | 22 | 0.420/0.717; 0.872/0.884 | 0.537/0.814; 0.872/0.883 |
| path_wrist_experiment_015 | parcel_orange | 3 | 1.3950 / +1.5918 | 0/0 | 21 | 0.420/0.677; 0.873/0.884 | 0.537/0.755; 0.872/0.883 |
| path_wrist_experiment_015 | parcel_orange | 4 | -18.4804 / -18.2836 | 0/0 | 6 | 0.420/0.571; 0.865/0.874 | 0.499/0.674; 0.865/0.874 |
| path_wrist_experiment_015 | parcel_orange | 5 | 6.5169 / +6.7136 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_016 | parcel_orange | 1 | -0.0399 / +0.1568 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_017 | parcel_orange | 0 | -1.7813 / -1.5846 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_017 | parcel_orange | 1 | -0.0503 / +0.1465 | 21/21 | 21 | 0.270/0.776; 0.679/0.682 | 1.033/1.458; 0.677/0.681 |
| path_wrist_experiment_018 | parcel_orange | 1 | 132.2019 / +132.3986 | 0/0 | 40 | 0.406/0.643; 0.965/0.976 | 0.575/0.791; 0.965/0.975 |
| path_wrist_experiment_018 | parcel_orange | 2 | 127.3698 / +127.5665 | 0/0 | 2 | 0.183/0.187; 0.966/0.968 | 0.340/0.395; 0.966/0.968 |
| path_wrist_experiment_018 | parcel_orange | 3 | -193.8575 / -193.6608 | 0/0 | 1 | 0.178/0.178; 0.968/0.968 | 0.408/0.408; 0.968/0.968 |
| path_wrist_experiment_018 | parcel_orange | 4 | -81.0036 / -80.8068 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_019 | parcel_orange | 1 | -20.9883 / -20.7916 | 0/0 | 13 | 0.212/0.353; 0.888/0.905 | 0.374/0.457; 0.888/0.904 |
| path_wrist_experiment_019 | parcel_orange | 2 | -6.1212 / -5.9245 | 0/0 | 8 | 0.241/0.353; 0.888/0.897 | 0.399/0.490; 0.887/0.897 |
| path_wrist_experiment_019 | parcel_orange | 3 | 48.7091 / +48.9058 | 0/0 | 1 | 0.272/0.272; 0.887/0.887 | 0.567/0.567; 0.886/0.886 |
| path_wrist_experiment_019 | parcel_orange | 4 | -5.4541 / -5.2573 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_020 | parcel_orange | 1 | 13206.6143 / +13206.8110 | 0/0 | 26 | 0.539/0.690; 0.850/0.862 | 0.683/0.767; 0.850/0.862 |
| path_wrist_experiment_020 | parcel_orange | 2 | 11864.6924 / +11864.8891 | 0/0 | 23 | 0.535/0.721; 0.851/0.865 | 0.671/0.791; 0.850/0.865 |
| path_wrist_experiment_020 | parcel_orange | 3 | 2097.5228 / +2097.7196 | 0/0 | 19 | 0.535/0.668; 0.851/0.870 | 0.664/0.743; 0.850/0.870 |
| path_wrist_experiment_020 | parcel_orange | 4 | -9975.2483 / -9975.0516 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_021 | parcel_orange | 2 | -0.0466 / +0.1501 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_022 | parcel_orange | 1 | 9.0227 / +9.2194 | 0/0 | 63 | 0.282/0.364; 0.861/0.867 | 0.622/0.698; 0.860/0.866 |
| path_wrist_experiment_022 | parcel_orange | 2 | 1.6905 / +1.8872 | 0/0 | 52 | 0.294/0.368; 0.860/0.865 | 0.627/0.701; 0.859/0.864 |
| path_wrist_experiment_022 | parcel_orange | 3 | -5.0296 / -4.8328 | 0/0 | 46 | 0.286/0.360; 0.861/0.865 | 0.623/0.691; 0.860/0.864 |
| path_wrist_experiment_022 | parcel_orange | 4 | -11.2382 / -11.0415 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_024 | parcel_orange | 1 | -1.6680 / -1.4712 | 0/0 | 28 | 0.610/0.687; 0.925/0.930 | 0.899/0.976; 0.924/0.928 |
| path_wrist_experiment_024 | parcel_orange | 2 | -1.9509 / -1.7542 | 0/0 | 26 | 0.608/0.691; 0.925/0.930 | 0.894/0.979; 0.923/0.928 |
| path_wrist_experiment_024 | parcel_orange | 3 | 6.3280 / +6.5247 | 0/0 | 15 | 0.600/0.678; 0.925/0.928 | 0.877/0.971; 0.924/0.927 |
| path_wrist_experiment_024 | parcel_orange | 4 | -0.6052 / -0.4085 | 0/0 | 14 | 0.597/0.679; 0.925/0.929 | 0.874/0.971; 0.923/0.927 |
| path_wrist_experiment_024 | parcel_orange | 5 | 1.3269 / +1.5236 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_025 | parcel_orange | 1 | -0.0434 / +0.1533 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_026 | parcel_orange | 1 | -1.9965 / -1.7998 | 0/0 | 11 | 0.703/0.755; 0.925/0.932 | 1.028/1.103; 0.923/0.930 |
| path_wrist_experiment_026 | parcel_orange | 2 | 16.2882 / +16.4850 | 0/0 | 9 | 0.707/0.771; 0.925/0.934 | 1.033/1.116; 0.923/0.933 |
| path_wrist_experiment_026 | parcel_orange | 3 | -7.2280 / -7.0313 | 0/0 | 6 | 0.705/0.755; 0.922/0.932 | 1.030/1.043; 0.921/0.930 |
| path_wrist_experiment_026 | parcel_orange | 4 | 14.7332 / +14.9299 | 0/0 | 4 | 0.701/0.706; 0.922/0.923 | 1.036/1.045; 0.920/0.921 |
| path_wrist_experiment_026 | parcel_orange | 5 | 2.8532 / +3.0500 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_027 | parcel_orange | 2 | -0.0354 / +0.1614 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_028 | parcel_orange | 1 | 9912.5415 / +9912.7382 | 0/0 | 28 | 0.521/0.662; 0.901/0.916 | 0.835/0.974; 0.899/0.915 |
| path_wrist_experiment_028 | parcel_orange | 2 | 1203.0902 / +1203.2870 | 0/0 | 14 | 0.521/0.649; 0.901/0.911 | 0.835/0.946; 0.900/0.910 |
| path_wrist_experiment_028 | parcel_orange | 3 | -2986.7961 / -2986.5994 | 0/0 | 12 | 0.521/0.622; 0.901/0.913 | 0.835/0.931; 0.899/0.912 |
| path_wrist_experiment_028 | parcel_orange | 4 | 4208.8732 / +4209.0700 | 0/0 | 11 | 0.519/0.587; 0.901/0.914 | 0.831/0.881; 0.900/0.913 |
| path_wrist_experiment_028 | parcel_orange | 5 | 5175.4328 / +5175.6295 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_029 | parcel_orange | 1 | -0.3115 / -0.1148 | 0/0 | 41 | 0.285/0.379; 0.936/0.954 | 0.652/0.754; 0.936/0.953 |
| path_wrist_experiment_029 | parcel_orange | 2 | -0.3001 / -0.1034 | 0/0 | 4 | 0.244/0.272; 0.938/0.948 | 0.618/0.665; 0.937/0.948 |
| path_wrist_experiment_029 | parcel_orange | 3 | -0.0104 / +0.1863 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_030 | parcel_orange | 1 | -0.0523 / +0.1445 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_031 | parcel_orange | 3 | -0.0298 / +0.1669 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_032 | parcel_orange | 1 | -3.2002 / -3.0035 | 0/0 | 15 | 0.711/0.785; 0.940/0.943 | 0.994/1.116; 0.939/0.942 |
| path_wrist_experiment_032 | parcel_orange | 2 | 0.2964 / +0.4931 | 0/0 | 8 | 0.718/0.757; 0.937/0.945 | 1.011/1.078; 0.935/0.943 |
| path_wrist_experiment_032 | parcel_orange | 3 | -1.8868 / -1.6900 | 0/0 | 1 | 0.711/0.711; 0.933/0.933 | 1.044/1.044; 0.931/0.931 |
| path_wrist_experiment_032 | parcel_orange | 4 | 7.5050 / +7.7017 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_033 | parcel_orange | 0 | 1837.5213 / +1837.7180 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_033 | parcel_orange | 1 | -0.0427 / +0.1540 | 38/35 | 38 | 0.200/0.462; 0.665/0.674 | 1.026/1.282; 0.663/0.673 |
| path_wrist_experiment_034 | parcel_orange | 1 | -0.0408 / +0.1559 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_035 | parcel_orange | 0 | -103.3463 / -103.1496 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_035 | parcel_orange | 1 | -0.0396 / +0.1571 | 42/39 | 42 | 0.340/0.440; 0.672/0.686 | 0.720/0.885; 0.671/0.685 |
| path_wrist_experiment_036 | parcel_orange | 1 | -3.7529 / -3.5561 | 0/0 | 17 | 0.721/0.863; 0.872/0.893 | 1.036/1.115; 0.871/0.891 |
| path_wrist_experiment_036 | parcel_orange | 2 | -19.8358 / -19.6391 | 0/0 | 16 | 0.713/0.859; 0.872/0.894 | 1.035/1.083; 0.871/0.892 |
| path_wrist_experiment_036 | parcel_orange | 3 | 8.1463 / +8.3430 | 0/0 | 15 | 0.705/0.860; 0.872/0.894 | 1.034/1.074; 0.871/0.892 |
| path_wrist_experiment_036 | parcel_orange | 4 | -35.4401 / -35.2434 | 0/0 | 9 | 0.705/0.761; 0.871/0.896 | 1.034/1.078; 0.869/0.894 |
| path_wrist_experiment_036 | parcel_orange | 5 | -0.0432 / +0.1535 | 0/0 | 8 | 0.713/0.772; 0.870/0.898 | 1.035/1.088; 0.868/0.896 |
| path_wrist_experiment_036 | parcel_orange | 6 | -0.3695 / -0.1727 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_037 | parcel_orange | 1 | -13.5090 / -13.3122 | 0/0 | 4 | 0.840/1.121; 0.874/0.875 | 1.161/1.434; 0.872/0.873 |
| path_wrist_experiment_037 | parcel_orange | 2 | -5.9102 / -5.7135 | 0/0 | 3 | 0.943/1.146; 0.875/0.875 | 1.259/1.458; 0.873/0.874 |
| path_wrist_experiment_037 | parcel_orange | 3 | -9.5435 / -9.3467 | 0/0 | 2 | 0.818/0.918; 0.875/0.875 | 1.122/1.232; 0.873/0.874 |
| path_wrist_experiment_037 | parcel_orange | 4 | -1.7491 / -1.5523 | 0/0 | 1 | 0.693/0.693; 0.875/0.875 | 0.985/0.985; 0.874/0.874 |
| path_wrist_experiment_037 | parcel_orange | 5 | -13.3762 / -13.1794 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_038 | parcel_orange | 1 | -0.9601 / -0.7634 | 0/0 | 17 | 0.732/0.845; 0.847/0.852 | 1.089/1.154; 0.846/0.850 |
| path_wrist_experiment_038 | parcel_orange | 2 | -2.3925 / -2.1958 | 0/0 | 9 | 0.736/0.843; 0.850/0.852 | 1.089/1.153; 0.848/0.851 |
| path_wrist_experiment_038 | parcel_orange | 3 | 8.7214 / +8.9181 | 0/0 | 1 | 0.845/0.845; 0.850/0.850 | 1.153/1.153; 0.848/0.848 |
| path_wrist_experiment_038 | parcel_orange | 4 | 4.5971 / +4.7938 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_039 | parcel_orange | 3 | -0.0344 / +0.1623 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_040 | parcel_orange | 2 | -0.0344 / +0.1624 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_041 | parcel_orange | 1 | -0.0460 / +0.1507 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_042 | parcel_orange | 0 | -1.0498 / -0.8530 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_042 | parcel_orange | 1 | -0.0650 / +0.1317 | 31/31 | 31 | 0.253/0.321; 0.710/0.717 | 0.400/0.542; 0.710/0.716 |
| path_wrist_experiment_043 | parcel_orange | 0 | 0.0502 / +0.2469 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_043 | parcel_orange | 1 | -0.0522 / +0.1446 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_044 | parcel_orange | 0 | -0.0476 / +0.1492 | 4/4 | 4 | 0.200/0.208; 0.656/0.656 | 0.780/0.920; 0.655/0.656 |
| path_wrist_experiment_044 | parcel_orange | 1 | -0.0374 / +0.1594 | 0/0 | 4 | 0.200/0.208; 0.656/0.656 | 0.780/0.920; 0.655/0.656 |
| path_wrist_experiment_044 | parcel_orange | 2 | 0.0015 / +0.1982 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_045 | parcel_orange | 1 | -42.4086 / -42.2119 | 0/0 | 40 | 0.454/0.536; 0.873/0.880 | 0.780/0.848; 0.871/0.878 |
| path_wrist_experiment_045 | parcel_orange | 2 | -28.4579 / -28.2612 | 0/0 | 29 | 0.454/0.536; 0.871/0.879 | 0.784/0.841; 0.870/0.877 |
| path_wrist_experiment_045 | parcel_orange | 3 | 123.0593 / +123.2560 | 0/0 | 17 | 0.426/0.512; 0.873/0.880 | 0.766/0.815; 0.871/0.878 |
| path_wrist_experiment_045 | parcel_orange | 4 | 7.7107 / +7.9074 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_046 | parcel_orange | 3 | -0.0357 / +0.1611 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_047 | parcel_orange | 1 | 10.2302 / +10.4270 | 0/0 | 32 | 0.452/0.647; 0.931/0.951 | 0.791/0.911; 0.928/0.950 |
| path_wrist_experiment_047 | parcel_orange | 2 | 7.0150 / +7.2118 | 0/0 | 31 | 0.451/0.648; 0.931/0.952 | 0.789/0.911; 0.929/0.951 |
| path_wrist_experiment_047 | parcel_orange | 3 | 2.3291 / +2.5258 | 0/0 | 30 | 0.449/0.651; 0.931/0.953 | 0.787/0.914; 0.928/0.952 |
| path_wrist_experiment_047 | parcel_orange | 4 | 0.6361 / +0.8328 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_049 | parcel_orange | 0 | 0.0182 / +0.2149 | 2/2 | 2 | 0.369/0.447; 0.611/0.613 | 1.440/1.578; 0.608/0.610 |
| path_wrist_experiment_049 | parcel_orange | 1 | 0.0106 / +0.2073 | 0/0 | 2 | 0.369/0.447; 0.611/0.613 | 1.440/1.578; 0.608/0.610 |
| path_wrist_experiment_049 | parcel_orange | 2 | 0.0172 / +0.2139 | 23/23 | 23 | 0.418/0.645; 0.613/0.618 | 1.501/1.657; 0.610/0.616 |
| path_wrist_experiment_050 | parcel_orange | 0 | -0.3114 / -0.1147 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_050 | parcel_orange | 1 | 0.0513 / +0.2480 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_051 | parcel_orange | 1 | -0.0401 / +0.1566 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_052 | parcel_orange | 4 | 0.0321 / +0.2288 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_053 | parcel_orange | 1 | -17.0987 / -16.9020 | 0/0 | 44 | 0.310/0.404; 0.968/0.984 | 0.585/0.652; 0.967/0.983 |
| path_wrist_experiment_053 | parcel_orange | 2 | -12.8809 / -12.6842 | 0/0 | 26 | 0.308/0.401; 0.969/0.979 | 0.571/0.652; 0.968/0.978 |
| path_wrist_experiment_053 | parcel_orange | 4 | 4.1956 / +4.3923 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_054 | parcel_orange | 3 | -0.0423 / +0.1544 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_055 | parcel_orange | 1 | -0.0303 / +0.1664 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_056 | parcel_orange | 0 | -0.3124 / -0.1157 | 6/6 | 6 | 0.454/0.580; 0.978/1.000 | 0.773/0.861; 0.976/0.999 |
| path_wrist_experiment_056 | parcel_orange | 1 | -0.3052 / -0.1085 | 0/0 | 1 | 0.273/0.273; 0.986/0.986 | 0.558/0.558; 0.985/0.985 |
| path_wrist_experiment_056 | parcel_orange | 2 | 0.0425 / +0.2392 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_057 | parcel_orange | 3 | -0.0024 / +0.1943 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_058 | parcel_orange | 0 | 124.8261 / +125.0228 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_058 | parcel_orange | 1 | -0.0600 / +0.1367 | 35/34 | 35 | 0.233/0.320; 0.680/0.692 | 0.875/0.995; 0.679/0.690 |
| path_wrist_experiment_059 | parcel_orange | 0 | 13.8354 / +14.0321 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_059 | parcel_orange | 1 | -0.0360 / +0.1607 | 30/29 | 30 | 0.232/0.391; 0.665/0.679 | 0.952/1.209; 0.664/0.677 |
| path_wrist_experiment_060 | parcel_orange | 2 | -0.0361 / +0.1607 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_061 | parcel_orange | 0 | -0.0668 / +0.1299 | 10/9 | 10 | 0.634/0.842; 0.689/0.699 | 1.471/1.518; 0.687/0.695 |
| path_wrist_experiment_061 | parcel_orange | 1 | -0.0656 / +0.1311 | 31/30 | 31 | 0.236/0.459; 0.692/0.697 | 1.328/1.571; 0.688/0.694 |
| path_wrist_experiment_062 | parcel_orange | 3 | -0.0625 / +0.1343 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_063 | parcel_orange | 3 | -0.0282 / +0.1685 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_064 | parcel_orange | 2 | -0.0309 / +0.1658 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_065 | parcel_orange | 1 | 10.8226 / +11.0193 | 0/0 | 22 | 0.347/0.602; 0.923/0.925 | 0.556/0.794; 0.923/0.925 |
| path_wrist_experiment_065 | parcel_orange | 2 | 0.7089 / +0.9056 | 0/0 | 21 | 0.358/0.603; 0.923/0.925 | 0.557/0.798; 0.923/0.925 |
| path_wrist_experiment_065 | parcel_orange | 3 | 1.1110 / +1.3078 | 0/0 | 20 | 0.347/0.604; 0.923/0.925 | 0.556/0.807; 0.923/0.925 |
| path_wrist_experiment_065 | parcel_orange | 4 | -0.3513 / -0.1546 | 0/0 | 15 | 0.360/0.607; 0.924/0.926 | 0.571/0.855; 0.924/0.926 |
| path_wrist_experiment_065 | parcel_orange | 5 | -20.5949 / -20.3982 | 0/0 | 5 | 0.332/0.589; 0.923/0.936 | 0.556/0.871; 0.923/0.936 |
| path_wrist_experiment_065 | parcel_orange | 6 | 8.4178 / +8.6145 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_066 | parcel_orange | 3 | -0.0651 / +0.1317 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_067 | parcel_orange | 1 | 0.0198 / +0.2165 | 0/0 | 19 | 0.409/0.561; 0.958/0.964 | 0.545/0.735; 0.958/0.964 |
| path_wrist_experiment_067 | parcel_orange | 2 | -1.4863 / -1.2896 | 0/0 | 18 | 0.419/0.561; 0.958/0.964 | 0.540/0.735; 0.958/0.964 |
| path_wrist_experiment_067 | parcel_orange | 3 | 66.2530 / +66.4497 | 0/0 | 7 | 0.555/0.602; 0.956/0.961 | 0.732/0.798; 0.956/0.961 |
| path_wrist_experiment_067 | parcel_orange | 5 | -2.1381 / -1.9414 | 0/0 | 1 | 0.667/0.667; 0.962/0.962 | 0.891/0.891; 0.962/0.962 |
| path_wrist_experiment_067 | parcel_orange | 6 | -3.1363 / -2.9395 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_068 | parcel_orange | 1 | 81.5990 / +81.7957 | 0/0 | 27 | 0.473/0.598; 0.979/0.994 | 0.917/1.073; 0.978/0.992 |
| path_wrist_experiment_068 | parcel_orange | 2 | 99.0954 / +99.2921 | 0/0 | 26 | 0.471/0.598; 0.979/0.994 | 0.915/1.073; 0.977/0.992 |
| path_wrist_experiment_068 | parcel_orange | 3 | 36.8790 / +37.0757 | 0/0 | 7 | 0.563/0.648; 0.980/0.981 | 0.986/1.089; 0.978/0.979 |
| path_wrist_experiment_068 | parcel_orange | 4 | 85.3040 / +85.5008 | 0/0 | 6 | 0.580/0.661; 0.978/0.981 | 1.030/1.093; 0.977/0.979 |
| path_wrist_experiment_068 | parcel_orange | 5 | -58.3392 / -58.1424 | 0/0 | 1 | 0.724/0.724; 0.975/0.975 | 1.113/1.113; 0.973/0.973 |
| path_wrist_experiment_068 | parcel_orange | 6 | 139.4043 / +139.6010 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_069 | parcel_orange | 1 | 34.6171 / +34.8139 | 0/0 | 37 | 0.279/0.415; 0.978/0.984 | 0.583/0.688; 0.978/0.983 |
| path_wrist_experiment_069 | parcel_orange | 2 | -2.3185 / -2.1217 | 0/0 | 34 | 0.280/0.381; 0.978/0.983 | 0.583/0.662; 0.978/0.983 |
| path_wrist_experiment_069 | parcel_orange | 3 | -7.2615 / -7.0648 | 0/0 | 27 | 0.279/0.415; 0.978/0.983 | 0.585/0.688; 0.978/0.983 |
| path_wrist_experiment_069 | parcel_orange | 4 | 22.8053 / +23.0021 | 0/0 | 4 | 0.451/0.669; 0.983/0.992 | 0.742/0.913; 0.982/0.991 |
| path_wrist_experiment_069 | parcel_orange | 5 | 45.5222 / +45.7190 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_070 | parcel_orange | 5 | -0.0437 / +0.1530 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_071 | parcel_orange | 0 | -0.0734 / +0.1233 | 1/1 | 1 | 0.380/0.380; 0.751/0.751 | 0.554/0.554; 0.750/0.750 |
| path_wrist_experiment_071 | parcel_orange | 1 | -0.0883 / +0.1085 | 0/0 | 1 | 0.380/0.380; 0.751/0.751 | 0.554/0.554; 0.750/0.750 |
| path_wrist_experiment_071 | parcel_orange | 2 | -0.0786 / +0.1182 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_072 | parcel_orange | 1 | -295.1261 / -294.9294 | 0/0 | 38 | 0.452/0.715; 0.952/0.959 | 0.690/0.946; 0.952/0.959 |
| path_wrist_experiment_072 | parcel_orange | 2 | -9.4291 / -9.2324 | 0/0 | 23 | 0.484/0.714; 0.950/0.958 | 0.692/0.945; 0.950/0.958 |
| path_wrist_experiment_072 | parcel_orange | 3 | -14.8767 / -14.6800 | 0/0 | 6 | 0.510/0.706; 0.950/0.958 | 0.665/0.976; 0.950/0.958 |
| path_wrist_experiment_072 | parcel_orange | 4 | -4.5506 / -4.3538 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_073 | parcel_orange | 1 | -59.3109 / -59.1142 | 0/0 | 23 | 0.548/0.784; 0.899/0.913 | 0.663/0.843; 0.898/0.913 |
| path_wrist_experiment_073 | parcel_orange | 2 | -128.1114 / -127.9146 | 0/0 | 22 | 0.549/0.793; 0.899/0.913 | 0.656/0.843; 0.899/0.913 |
| path_wrist_experiment_073 | parcel_orange | 3 | -60.1653 / -59.9686 | 0/0 | 17 | 0.551/0.801; 0.899/0.914 | 0.803/0.853; 0.900/0.914 |
| path_wrist_experiment_073 | parcel_orange | 4 | -277.0695 / -276.8728 | 0/0 | 14 | 0.540/0.712; 0.903/0.914 | 0.733/0.851; 0.903/0.914 |
| path_wrist_experiment_073 | parcel_orange | 5 | 46.6321 / +46.8288 | 0/0 | 9 | 0.551/0.725; 0.901/0.912 | 0.803/0.821; 0.901/0.912 |
| path_wrist_experiment_073 | parcel_orange | 6 | -292.9025 / -292.7058 | 0/0 | 4 | 0.486/0.710; 0.899/0.907 | 0.806/0.809; 0.899/0.907 |
| path_wrist_experiment_073 | parcel_orange | 7 | -1112.5683 / -1112.3716 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_074 | parcel_orange | 0 | 26.5201 / +26.7168 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_074 | parcel_orange | 1 | -0.0830 / +0.1137 | 38/37 | 38 | 0.384/0.543; 0.712/0.721 | 1.033/1.221; 0.710/0.719 |
| path_wrist_experiment_075 | parcel_orange | 3 | -0.0296 / +0.1671 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_076 | parcel_orange | 2 | -0.0520 / +0.1447 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_077 | parcel_orange | 0 | -0.0816 / +0.1151 | 38/37 | 38 | 0.375/0.456; 0.722/0.730 | 0.883/0.964; 0.720/0.729 |
| path_wrist_experiment_077 | parcel_orange | 1 | -0.0750 / +0.1217 | 0/0 | 38 | 0.375/0.456; 0.722/0.730 | 0.883/0.964; 0.720/0.729 |
| path_wrist_experiment_077 | parcel_orange | 2 | -0.0826 / +0.1141 | 2/2 | 2 | 0.263/0.373; 0.736/0.741 | 0.748/0.840; 0.735/0.739 |
| path_wrist_experiment_078 | parcel_orange | 1 | -0.0798 / +0.1169 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_079 | parcel_orange | 2 | -0.0520 / +0.1447 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_080 | parcel_orange | 1 | -29.7173 / -29.5205 | 0/0 | 11 | 0.415/0.566; 0.996/0.998 | 0.654/0.819; 0.995/0.998 |
| path_wrist_experiment_080 | parcel_orange | 2 | 528.5881 / +528.7848 | 0/0 | 10 | 0.418/0.585; 0.995/0.999 | 0.656/0.833; 0.994/0.998 |
| path_wrist_experiment_080 | parcel_orange | 3 | -69.3668 / -69.1701 | 0/0 | 9 | 0.421/0.604; 0.996/0.999 | 0.658/0.848; 0.995/0.999 |
| path_wrist_experiment_080 | parcel_orange | 4 | -859.0846 / -858.8879 | 0/0 | 6 | 0.381/0.624; 0.997/1.000 | 0.631/0.858; 0.997/1.000 |
| path_wrist_experiment_080 | parcel_orange | 5 | -1.5715 / -1.3748 | 0/0 | 5 | 0.415/0.650; 0.998/1.001 | 0.658/0.880; 0.998/1.000 |
| path_wrist_experiment_080 | parcel_orange | 6 | -258.4643 / -258.2676 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_081 | parcel_orange | 1 | -0.0618 / +0.1349 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_082 | parcel_orange | 1 | 16041903.4251 / +16041903.6219 | 0/0 | 32 | 0.587/0.644; 0.921/0.935 | 0.993/1.073; 0.920/0.934 |
| path_wrist_experiment_082 | parcel_orange | 2 | 25265539.4150 / +25265539.6117 | 0/0 | 2 | 0.469/0.566; 0.919/0.920 | 0.892/1.022; 0.918/0.920 |
| path_wrist_experiment_082 | parcel_orange | 3 | -2869447.6833 / -2869447.4866 | 0/0 | 1 | 0.590/0.590; 0.917/0.917 | 1.055/1.055; 0.916/0.916 |
| path_wrist_experiment_082 | parcel_orange | 4 | 16118.5148 / +16118.7116 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_083 | parcel_orange | 2 | -0.0898 / +0.1069 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_085 | parcel_orange | 1 | -18.8543 / -18.6575 | 0/0 | 6 | 0.182/0.215; 0.963/0.963 | 0.379/0.383; 0.962/0.963 |
| path_wrist_experiment_085 | parcel_orange | 2 | 2.2240 / +2.4207 | 0/0 | 5 | 0.182/0.215; 0.963/0.963 | 0.379/0.379; 0.963/0.963 |
| path_wrist_experiment_085 | parcel_orange | 3 | 18.2310 / +18.4277 | 0/0 | 4 | 0.182/0.205; 0.963/0.963 | 0.379/0.379; 0.963/0.963 |
| path_wrist_experiment_085 | parcel_orange | 4 | 0.6917 / +0.8884 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_086 | parcel_orange | 2 | -0.0354 / +0.1613 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_087 | parcel_orange | 1 | -0.0818 / +0.1149 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_088 | parcel_orange | 4 | -0.0631 / +0.1336 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_089 | parcel_orange | 2 | -0.0232 / +0.1736 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_090 | parcel_orange | 2 | -0.0398 / +0.1570 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_091 | parcel_orange | 1 | -0.0507 / +0.1460 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_092 | parcel_orange | 0 | -341.8475 / -341.6507 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_092 | parcel_orange | 1 | -0.0571 / +0.1396 | 38/37 | 38 | 0.216/0.441; 0.697/0.705 | 0.786/0.989; 0.696/0.704 |
| path_wrist_experiment_093 | parcel_orange | 1 | 931049.0243 / +931049.2211 | 0/0 | 30 | 0.690/0.804; 0.970/0.980 | 1.068/1.184; 0.969/0.978 |
| path_wrist_experiment_093 | parcel_orange | 2 | -26186.7697 / -26186.5729 | 0/0 | 20 | 0.617/0.781; 0.972/0.979 | 0.974/1.151; 0.971/0.978 |
| path_wrist_experiment_093 | parcel_orange | 3 | 49093.6663 / +49093.8630 | 0/0 | 17 | 0.560/0.774; 0.974/0.979 | 0.895/1.157; 0.973/0.978 |
| path_wrist_experiment_093 | parcel_orange | 4 | 116623.9357 / +116624.1324 | 0/0 | 2 | 0.733/0.756; 0.979/0.980 | 1.091/1.121; 0.977/0.978 |
| path_wrist_experiment_093 | parcel_orange | 5 | 62305.2250 / +62305.4218 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_094 | parcel_orange | 1 | 3.5911 / +3.7878 | 0/0 | 10 | 0.536/0.546; 0.923/0.934 | 0.899/0.987; 0.923/0.933 |
| path_wrist_experiment_094 | parcel_orange | 2 | 5.0609 / +5.2576 | 0/0 | 7 | 0.536/0.537; 0.923/0.929 | 0.899/0.899; 0.922/0.929 |
| path_wrist_experiment_094 | parcel_orange | 3 | -9.4853 / -9.2885 | 0/0 | 6 | 0.536/0.536; 0.923/0.930 | 0.899/0.899; 0.922/0.930 |
| path_wrist_experiment_094 | parcel_orange | 4 | -1.0667 / -0.8700 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_095 | parcel_orange | 1 | -5663389387522124.0000 / -5663389387522124.0000 | 0/0 | 24 | 0.566/0.797; 0.955/0.960 | 0.855/1.100; 0.954/0.959 |
| path_wrist_experiment_095 | parcel_orange | 2 | -5287135432541779.0000 / -5287135432541779.0000 | 0/0 | 20 | 0.577/0.801; 0.956/0.962 | 0.859/1.101; 0.955/0.961 |
| path_wrist_experiment_095 | parcel_orange | 3 | -5759889804953098.0000 / -5759889804953098.0000 | 0/0 | 10 | 0.585/0.797; 0.955/0.958 | 0.865/1.100; 0.954/0.957 |
| path_wrist_experiment_095 | parcel_orange | 4 | -924708438304450.3750 / -924708438304450.1250 | 0/0 | 4 | 0.584/0.735; 0.955/0.955 | 0.865/1.031; 0.954/0.954 |
| path_wrist_experiment_095 | parcel_orange | 5 | 11474791758507.7461 / +11474791758507.9434 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_096 | parcel_orange | 1 | -227.2952 / -227.0985 | 0/0 | 41 | 0.518/0.720; 0.983/0.987 | 0.758/0.961; 0.982/0.987 |
| path_wrist_experiment_096 | parcel_orange | 2 | -443.7930 / -443.5963 | 0/0 | 35 | 0.638/0.759; 0.983/0.987 | 0.861/1.007; 0.982/0.987 |
| path_wrist_experiment_096 | parcel_orange | 3 | -476.9416 / -476.7449 | 0/0 | 1 | 0.459/0.459; 0.982/0.982 | 0.684/0.684; 0.981/0.981 |
| path_wrist_experiment_096 | parcel_orange | 4 | -235.7958 / -235.5991 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_097 | parcel_orange | 3 | -0.0522 / +0.1445 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_098 | parcel_orange | 0 | 2.1634 / +2.3601 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_098 | parcel_orange | 1 | -0.0445 / +0.1522 | 17/17 | 17 | 0.239/0.341; 0.708/0.714 | 0.600/0.685; 0.707/0.713 |
| path_wrist_experiment_099 | parcel_orange | 0 | 0.0045 / +0.2012 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_099 | parcel_orange | 1 | -0.0542 / +0.1425 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_100 | parcel_orange | 0 | -0.0571 / +0.1397 | 2/2 | 2 | 0.248/0.268; 0.724/0.726 | 0.495/0.642; 0.724/0.726 |
| path_wrist_experiment_100 | parcel_orange | 1 | -0.0557 / +0.1410 | 0/0 | 2 | 0.248/0.268; 0.724/0.726 | 0.495/0.642; 0.724/0.726 |
| path_wrist_experiment_100 | parcel_orange | 2 | 0.0124 / +0.2091 | 0/0 | 1 | 0.274/0.274; 0.721/0.721 | 0.678/0.678; 0.720/0.720 |
| path_wrist_experiment_100 | parcel_orange | 3 | 0.0190 / +0.2158 | 0/0 | 0 | —/—; —/— | —/—; —/— |
| path_wrist_experiment_101 | parcel_orange | 0 | -0.0535 / +0.1433 | 14/11 | 14 | 0.290/0.534; 0.703/0.712 | 0.626/0.892; 0.702/0.711 |

- D diagnostic elapsed: 55.9 s.

## §2 recorded CAD values and requested changes

Change 1, CAD stop gate: distance > 30 mm or normal angle > 45°
Change 2, observations: `apriltag_head_offline.csv`; P3 image re-detection: 0 trials
Offline CSV totals: 101 trials; box: 8862 detections; parcel_orange: 11605 detections; tag size: 0.050 m
Resume rule: code commit is provenance only; P0 reused 101/101 done records and results because trial input SHA-256 (including offline CSV) and configuration hash match `inputs_manifest.json` (e287ac14f65077e330259148c9517d99e4b8d60156145f2022b9d6416c8e0b4a); recorded P0 code commit(s): 42a4b451861acf343de26763dcb8327fdb0f540a; P0 input parsing, FK, and time-alignment code unchanged in `git diff 42a4b45..HEAD`.

| object | CAD path | sha256 | bbox (m) | tag center to surface (mm) | normal angle (°) | nearest surface point in object frame (m) | quaternion norm | tag z · object z |
|---|---|---|---|---:|---:|---|---:|---:|
| box | boost/sim/mujoco/assets/box_parcel_room/photo_texture/box_cardboard.obj | 177eec17897af2b2f7b1eddcad1807ea929932c2174c698c89dcff79c973b921 | 0.200 × 0.237 × 0.099 | 10.350 | 0.000 | [-0.006740448, 0.003598938, 0.013500000] | 1.000000 | 1.000000 |
| parcel_orange | /media/yjw/Extreme SSD/parcel_orange/parcel_orange.obj | ae97d611b25c073daa4c3421bfea4430fe53b2d97ff45ccf78d04707f6287b75 | 0.199618 × 0.180704 × 0.058997 | 0.586 | 19.869 | [0.000194376, 0.005568060, 0.054151884] | 1.000030 | 0.999842 |

head_camera parent: torso_link; crop: [0, 0, 640, 480]
T_parent_cam xyz m: [0.092978839059, 0.01753, 0.465225339059]; quat wxyz: [0.255707185749, -0.659252482101, 0.659252482101, -0.255707185749]
optical x in torso: [0.0, -1.0, 0.0]; optical z in torso: [0.6743023875843549, 0.0, -0.7384553406253072]
head intrinsics fx/fy/cx/cy: [481.5342051, 497.6123241, 350.6096702, 268.8452522]; distortion: [0.4664939317, -0.02582157506, -0.09551809725, 0.09222191365, 0.1217519067]

Report build monotonic duration s: 5.578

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

δ: not estimated; eligible held observations: 0; P1.r1 δ ms: -55

| δ ms | current Cauchy fit cost | P1.r1 Cauchy fit cost |
| --- | --- | --- |
| -80 | 0.0000 | 89468.6800 |
| -75 | 0.0000 | 89801.8886 |
| -70 | 0.0000 | 88052.4296 |
| -65 | 0.0000 | 91095.0266 |
| -60 | 0.0000 | 89099.3705 |
| -55 | 0.0000 | 82560.7866 |
| -50 | 0.0000 | 82921.5301 |
| -45 | 0.0000 | 89840.3117 |
| -40 | 0.0000 | 86712.1055 |
| -35 | 0.0000 | 85708.2623 |
| -30 | 0.0000 | 85512.5152 |
| -25 | 0.0000 | 86071.4116 |
| -20 | 0.0000 | 86156.1246 |
| -15 | 0.0000 | 85664.6897 |
| -10 | 0.0000 | 85374.1529 |
| -5 | 0.0000 | 85790.9592 |
| 0 | 0.0000 | 95334.5215 |
| 5 | 0.0000 | 93933.7039 |
| 10 | 0.0000 | 98759.6395 |
| 15 | 0.0000 | 100173.3252 |
| 20 | 0.0000 | 99005.6131 |
| 25 | 0.0000 | 98805.9435 |
| 30 | 0.0000 | 101785.8788 |
| 35 | 0.0000 | 101875.8618 |
| 40 | 0.0000 | 101065.5870 |
| 45 | 0.0000 | 99652.8497 |
| 50 | 0.0000 | 100577.8550 |
| 55 | 0.0000 | 101066.3821 |
| 60 | 0.0000 | 105454.5159 |
| 65 | 0.0000 | 105991.2184 |
| 70 | 0.0000 | 102538.0410 |
| 75 | 0.0000 | 101697.7983 |
| 80 | 0.0000 | 103565.7574 |

<svg xmlns="http://www.w3.org/2000/svg" width="720" height="280" viewBox="0 0 720 280">
<polyline fill="none" stroke="#174ea6" stroke-width="2" points="46.00,234.00 65.62,234.00 85.25,234.00 104.88,234.00 124.50,234.00 144.12,234.00 163.75,234.00 183.38,234.00 203.00,234.00 222.62,234.00 242.25,234.00 261.88,234.00 281.50,234.00 301.12,234.00 320.75,234.00 340.38,234.00 360.00,234.00 379.62,234.00 399.25,234.00 418.88,234.00 438.50,234.00 458.12,234.00 477.75,234.00 497.38,234.00 517.00,234.00 536.62,234.00 556.25,234.00 575.88,234.00 595.50,234.00 615.12,234.00 634.75,234.00 654.38,234.00 674.00,234.00"/></svg>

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

| result | segments | held | empty | missing distance | nearest surface distance p10/p50/p90/max mm |
| --- | --- | --- | --- | --- | --- |
| current | 117 | 0 | 117 | 13 | 469.3748/538.4556/601.0134/939.1453 |
| P4.r1 | 117 | 0 | 117 | 6 | 464.1473/537.9870/619.9767/1086.3573 |

| trial | arm | segments | held | empty | nearest distance p50/p90/max mm | hand_json contact agreement | P4.r1 held | P4.r1 empty | P4.r1 nearest p50/p90/max mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| path_wrist_experiment_001 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_001 | right | 1 | 0 | 1 | 495.4643/495.4643/495.4643 | 0.9407 | 0 | 1 | 481.9230/481.9230/481.9230 |
| path_wrist_experiment_002 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_002 | right | 1 | 0 | 1 | 468.9795/468.9795/468.9795 | 0.9571 | 0 | 1 | 467.5627/467.5627/467.5627 |
| path_wrist_experiment_003 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_003 | right | 1 | 0 | 1 | 551.1774/551.1774/551.1774 | 0.9377 | 0 | 1 | 550.6914/550.6914/550.6914 |
| path_wrist_experiment_004 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_004 | right | 2 | 0 | 2 | 521.2066/521.2066/521.2066 | 0.9192 | 0 | 2 | 521.6714/521.6714/521.6714 |
| path_wrist_experiment_005 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_005 | right | 1 | 0 | 1 | 524.3135/524.3135/524.3135 | 0.9832 | 0 | 1 | 523.0877/523.0877/523.0877 |
| path_wrist_experiment_006 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_006 | right | 1 | 0 | 1 | 584.0808/584.0808/584.0808 | 0.6559 | 0 | 1 | 584.0334/584.0334/584.0334 |
| path_wrist_experiment_007 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_007 | right | 1 | 0 | 1 | 513.9964/513.9964/513.9964 | 0.9611 | 0 | 1 | 487.4004/487.4004/487.4004 |
| path_wrist_experiment_008 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_008 | right | 1 | 0 | 1 | 482.7051/482.7051/482.7051 | 0.9556 | 0 | 1 | 476.0595/476.0595/476.0595 |
| path_wrist_experiment_009 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_009 | right | 1 | 0 | 1 | 470.2974/470.2974/470.2974 | 0.9524 | 0 | 1 | 465.3385/465.3385/465.3385 |
| path_wrist_experiment_010 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_010 | right | 4 | 0 | 4 | 447.5076/447.5076/447.5076 | 0.9010 | 0 | 4 | 639.0462/792.6838/831.0932 |
| path_wrist_experiment_011 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_011 | right | 1 | 0 | 1 | 472.8689/472.8689/472.8689 | 0.9821 | 0 | 1 | 473.0819/473.0819/473.0819 |
| path_wrist_experiment_012 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_012 | right | 1 | 0 | 1 | 496.6388/496.6388/496.6388 | 0.9624 | 0 | 1 | 488.6360/488.6360/488.6360 |
| path_wrist_experiment_013 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_013 | right | 1 | 0 | 1 | 505.8201/505.8201/505.8201 | 0.9512 | 0 | 1 | 506.5711/506.5711/506.5711 |
| path_wrist_experiment_014 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_014 | right | 1 | 0 | 1 | 580.0189/580.0189/580.0189 | 0.9758 | 0 | 1 | 579.9943/579.9943/579.9943 |
| path_wrist_experiment_015 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_015 | right | 1 | 0 | 1 | 524.4881/524.4881/524.4881 | 0.9581 | 0 | 1 | 524.2675/524.2675/524.2675 |
| path_wrist_experiment_016 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_016 | right | 1 | 0 | 1 | 523.2582/523.2582/523.2582 | 0.9619 | 0 | 1 | 524.5192/524.5192/524.5192 |
| path_wrist_experiment_017 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_017 | right | 1 | 0 | 1 | 561.8106/561.8106/561.8106 | 0.9592 | 0 | 1 | 561.0315/561.0315/561.0315 |
| path_wrist_experiment_018 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_018 | right | 1 | 0 | 1 | 472.9383/472.9383/472.9383 | 0.9085 | 0 | 1 | 473.5320/473.5320/473.5320 |
| path_wrist_experiment_019 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_019 | right | 1 | 0 | 1 | 449.2926/449.2926/449.2926 | 0.9658 | 0 | 1 | 450.5024/450.5024/450.5024 |
| path_wrist_experiment_020 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_020 | right | 1 | 0 | 1 | 624.9435/624.9435/624.9435 | 0.7265 | 0 | 1 | 625.1792/625.1792/625.1792 |
| path_wrist_experiment_021 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_021 | right | 1 | 0 | 1 | 558.3681/558.3681/558.3681 | 0.9388 | 0 | 1 | 556.0913/556.0913/556.0913 |
| path_wrist_experiment_022 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_022 | right | 3 | 0 | 3 | 464.3420/487.6031/493.4183 | 0.9273 | 0 | 3 | 464.1473/485.3243/490.6185 |
| path_wrist_experiment_023 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_023 | right | 2 | 0 | 2 | 685.3083/802.5555/831.8673 | 0.9579 | 0 | 2 | 692.2034/814.4590/845.0229 |
| path_wrist_experiment_024 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_024 | right | 1 | 0 | 1 | 503.6247/503.6247/503.6247 | 0.9830 | 0 | 1 | 496.6509/496.6509/496.6509 |
| path_wrist_experiment_025 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_025 | right | 1 | 0 | 1 | 623.7076/623.7076/623.7076 | 0.9427 | 0 | 1 | 619.9767/619.9767/619.9767 |
| path_wrist_experiment_026 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_026 | right | 1 | 0 | 1 | 547.6942/547.6942/547.6942 | 0.7365 | 0 | 1 | 546.6035/546.6035/546.6035 |
| path_wrist_experiment_027 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_027 | right | 1 | 0 | 1 | 558.8475/558.8475/558.8475 | 0.9380 | 0 | 1 | 549.7802/549.7802/549.7802 |
| path_wrist_experiment_028 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_028 | right | 1 | 0 | 1 | 522.1682/522.1682/522.1682 | 0.9891 | 0 | 1 | 519.9848/519.9848/519.9848 |
| path_wrist_experiment_029 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_029 | right | 5 | 0 | 5 | 668.5173/758.3327/780.7865 | 0.9190 | 0 | 5 | 964.8559/1077.8630/1086.3573 |
| path_wrist_experiment_030 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_030 | right | 1 | 0 | 1 | 533.6711/533.6711/533.6711 | 0.9397 | 0 | 1 | 534.1647/534.1647/534.1647 |
| path_wrist_experiment_031 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_031 | right | 1 | 0 | 1 | 535.4856/535.4856/535.4856 | 0.9420 | 0 | 1 | 532.4823/532.4823/532.4823 |
| path_wrist_experiment_032 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_032 | right | 1 | 0 | 1 | 534.4508/534.4508/534.4508 | 0.9444 | 0 | 1 | 532.9331/532.9331/532.9331 |
| path_wrist_experiment_033 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_033 | right | 1 | 0 | 1 | 550.2359/550.2359/550.2359 | 0.9757 | 0 | 1 | 544.3672/544.3672/544.3672 |
| path_wrist_experiment_034 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_034 | right | 1 | 0 | 1 | 541.1754/541.1754/541.1754 | 0.9755 | 0 | 1 | 537.3178/537.3178/537.3178 |
| path_wrist_experiment_035 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_035 | right | 1 | 0 | 1 | 506.5542/506.5542/506.5542 | 0.9808 | 0 | 1 | 504.3839/504.3839/504.3839 |
| path_wrist_experiment_036 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_036 | right | 1 | 0 | 1 | 527.1414/527.1414/527.1414 | 0.9775 | 0 | 1 | 522.6081/522.6081/522.6081 |
| path_wrist_experiment_037 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_037 | right | 1 | 0 | 1 | 536.2897/536.2897/536.2897 | 0.9886 | 0 | 1 | 529.7626/529.7626/529.7626 |
| path_wrist_experiment_038 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_038 | right | 1 | 0 | 1 | 547.3343/547.3343/547.3343 | 0.9841 | 0 | 1 | 539.2593/539.2593/539.2593 |
| path_wrist_experiment_039 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_039 | right | 1 | 0 | 1 | 518.4983/518.4983/518.4983 | 0.9259 | 0 | 1 | 515.7366/515.7366/515.7366 |
| path_wrist_experiment_040 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_040 | right | 1 | 0 | 1 | 620.4419/620.4419/620.4419 | 0.9468 | 0 | 1 | 605.9182/605.9182/605.9182 |
| path_wrist_experiment_041 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_041 | right | 1 | 0 | 1 | 590.2831/590.2831/590.2831 | 0.9375 | 0 | 1 | 587.4112/587.4112/587.4112 |
| path_wrist_experiment_042 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_042 | right | 1 | 0 | 1 | 509.9418/509.9418/509.9418 | 0.9331 | 0 | 1 | 505.3947/505.3947/505.3947 |
| path_wrist_experiment_043 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_043 | right | 1 | 0 | 1 | 557.2027/557.2027/557.2027 | 0.8830 | 0 | 1 | 556.1775/556.1775/556.1775 |
| path_wrist_experiment_044 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_044 | right | 1 | 0 | 1 | 628.7226/628.7226/628.7226 | 0.9406 | 0 | 1 | 623.0574/623.0574/623.0574 |
| path_wrist_experiment_045 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_045 | right | 1 | 0 | 1 | 458.5124/458.5124/458.5124 | 0.9803 | 0 | 1 | 461.2745/461.2745/461.2745 |
| path_wrist_experiment_046 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_046 | right | 3 | 0 | 3 | 544.6511/544.6511/544.6511 | 0.9555 | 0 | 3 | 681.7404/792.2585/819.8880 |
| path_wrist_experiment_047 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_047 | right | 1 | 0 | 1 | 452.7591/452.7591/452.7591 | 0.9781 | 0 | 1 | 452.7333/452.7333/452.7333 |
| path_wrist_experiment_048 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_048 | right | 1 | 0 | 1 | 939.1453/939.1453/939.1453 | 0.9832 | 0 | 1 | 935.0596/935.0596/935.0596 |
| path_wrist_experiment_049 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_049 | right | 2 | 0 | 2 | 447.8580/447.8580/447.8580 | 0.9145 | 0 | 2 | 729.3848/955.5407/1012.0797 |
| path_wrist_experiment_050 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_050 | right | 1 | 0 | 1 | 442.2198/442.2198/442.2198 | 0.9487 | 0 | 1 | 442.6757/442.6757/442.6757 |
| path_wrist_experiment_051 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_051 | right | 1 | 0 | 1 | 540.4464/540.4464/540.4464 | 0.9350 | 0 | 1 | 537.6179/537.6179/537.6179 |
| path_wrist_experiment_052 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_052 | right | 1 | 0 | 1 | 483.6274/483.6274/483.6274 | 0.9819 | 0 | 1 | 483.6869/483.6869/483.6869 |
| path_wrist_experiment_053 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_053 | right | 1 | 0 | 1 | 529.0533/529.0533/529.0533 | 0.9355 | 0 | 1 | 526.2040/526.2040/526.2040 |
| path_wrist_experiment_054 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_054 | right | 1 | 0 | 1 | 539.0369/539.0369/539.0369 | 0.9300 | 0 | 1 | 539.5532/539.5532/539.5532 |
| path_wrist_experiment_055 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_055 | right | 1 | 0 | 1 | 436.9477/436.9477/436.9477 | 0.9549 | 0 | 1 | 436.9520/436.9520/436.9520 |
| path_wrist_experiment_056 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_056 | right | 1 | 0 | 1 | 922.4888/922.4888/922.4888 | 0.9396 | 0 | 1 | 397.0717/397.0717/397.0717 |
| path_wrist_experiment_057 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_057 | right | 1 | 0 | 1 | 505.3110/505.3110/505.3110 | 0.9900 | 0 | 1 | 507.7331/507.7331/507.7331 |
| path_wrist_experiment_058 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_058 | right | 3 | 0 | 3 | —/—/— | 0.9451 | 0 | 3 | 456.3087/456.3087/456.3087 |
| path_wrist_experiment_059 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_059 | right | 1 | 0 | 1 | 518.7136/518.7136/518.7136 | 0.9420 | 0 | 1 | 518.9973/518.9973/518.9973 |
| path_wrist_experiment_060 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_060 | right | 1 | 0 | 1 | 584.0321/584.0321/584.0321 | 0.9369 | 0 | 1 | 584.1186/584.1186/584.1186 |
| path_wrist_experiment_061 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_061 | right | 1 | 0 | 1 | 578.8774/578.8774/578.8774 | 0.9883 | 0 | 1 | 578.8104/578.8104/578.8104 |
| path_wrist_experiment_062 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_062 | right | 1 | 0 | 1 | 408.7591/408.7591/408.7591 | 0.9549 | 0 | 1 | 408.2931/408.2931/408.2931 |
| path_wrist_experiment_063 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_063 | right | 1 | 0 | 1 | 480.8162/480.8162/480.8162 | 0.9497 | 0 | 1 | 481.4964/481.4964/481.4964 |
| path_wrist_experiment_064 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_064 | right | 1 | 0 | 1 | 519.8814/519.8814/519.8814 | 0.9786 | 0 | 1 | 518.8151/518.8151/518.8151 |
| path_wrist_experiment_065 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_065 | right | 1 | 0 | 1 | 523.9603/523.9603/523.9603 | 0.9837 | 0 | 1 | 523.9888/523.9888/523.9888 |
| path_wrist_experiment_066 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_066 | right | 1 | 0 | 1 | 529.5929/529.5929/529.5929 | 0.9573 | 0 | 1 | 529.6566/529.6566/529.6566 |
| path_wrist_experiment_067 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_067 | right | 1 | 0 | 1 | 545.1296/545.1296/545.1296 | 0.9679 | 0 | 1 | 545.1241/545.1241/545.1241 |
| path_wrist_experiment_068 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_068 | right | 1 | 0 | 1 | 504.5547/504.5547/504.5547 | 0.9487 | 0 | 1 | 504.8833/504.8833/504.8833 |
| path_wrist_experiment_069 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_069 | right | 1 | 0 | 1 | 551.4237/551.4237/551.4237 | 0.9560 | 0 | 1 | 551.5730/551.5730/551.5730 |
| path_wrist_experiment_070 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_070 | right | 1 | 0 | 1 | 543.7689/543.7689/543.7689 | 0.9585 | 0 | 1 | 543.9527/543.9527/543.9527 |
| path_wrist_experiment_071 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_071 | right | 1 | 0 | 1 | 530.9235/530.9235/530.9235 | 0.9835 | 0 | 1 | 530.6703/530.6703/530.6703 |
| path_wrist_experiment_072 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_072 | right | 1 | 0 | 1 | 572.9218/572.9218/572.9218 | 0.9496 | 0 | 1 | 572.9489/572.9489/572.9489 |
| path_wrist_experiment_073 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_073 | right | 1 | 0 | 1 | 619.2800/619.2800/619.2800 | 0.6208 | 0 | 1 | 619.2874/619.2874/619.2874 |
| path_wrist_experiment_074 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_074 | right | 1 | 0 | 1 | 552.5737/552.5737/552.5737 | 0.9662 | 0 | 1 | 553.3688/553.3688/553.3688 |
| path_wrist_experiment_075 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_075 | right | 1 | 0 | 1 | 552.2840/552.2840/552.2840 | 0.9847 | 0 | 1 | 552.2679/552.2679/552.2679 |
| path_wrist_experiment_076 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_076 | right | 1 | 0 | 1 | 568.5854/568.5854/568.5854 | 0.9600 | 0 | 1 | 568.2890/568.2890/568.2890 |
| path_wrist_experiment_077 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_077 | right | 1 | 0 | 1 | 590.4247/590.4247/590.4247 | 0.9883 | 0 | 1 | 589.5613/589.5613/589.5613 |
| path_wrist_experiment_078 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_078 | right | 1 | 0 | 1 | 531.0146/531.0146/531.0146 | 0.9500 | 0 | 1 | 530.9737/530.9737/530.9737 |
| path_wrist_experiment_079 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_079 | right | 1 | 0 | 1 | 561.1652/561.1652/561.1652 | 0.9602 | 0 | 1 | 561.1795/561.1795/561.1795 |
| path_wrist_experiment_080 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_080 | right | 1 | 0 | 1 | 548.9763/548.9763/548.9763 | 0.9453 | 0 | 1 | 549.2123/549.2123/549.2123 |
| path_wrist_experiment_081 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_081 | right | 1 | 0 | 1 | 556.7092/556.7092/556.7092 | 0.9611 | 0 | 1 | 556.8827/556.8827/556.8827 |
| path_wrist_experiment_082 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_082 | right | 1 | 0 | 1 | 560.9549/560.9549/560.9549 | 0.9579 | 0 | 1 | 560.9950/560.9950/560.9950 |
| path_wrist_experiment_083 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_083 | right | 1 | 0 | 1 | 550.7279/550.7279/550.7279 | 0.9486 | 0 | 1 | 550.8193/550.8193/550.8193 |
| path_wrist_experiment_084 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_084 | right | 1 | 0 | 1 | 523.9968/523.9968/523.9968 | 0.7052 | 0 | 1 | 524.1973/524.1973/524.1973 |
| path_wrist_experiment_085 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_085 | right | 1 | 0 | 1 | 552.0002/552.0002/552.0002 | 0.9451 | 0 | 1 | 552.3512/552.3512/552.3512 |
| path_wrist_experiment_086 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_086 | right | 1 | 0 | 1 | 495.8915/495.8915/495.8915 | 0.9894 | 0 | 1 | 495.6929/495.6929/495.6929 |
| path_wrist_experiment_087 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_087 | right | 1 | 0 | 1 | 558.3912/558.3912/558.3912 | 0.9418 | 0 | 1 | 558.4407/558.4407/558.4407 |
| path_wrist_experiment_088 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_088 | right | 1 | 0 | 1 | 545.6617/545.6617/545.6617 | 0.9416 | 0 | 1 | 545.8160/545.8160/545.8160 |
| path_wrist_experiment_089 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_089 | right | 1 | 0 | 1 | 558.1390/558.1390/558.1390 | 0.9596 | 0 | 1 | 558.3306/558.3306/558.3306 |
| path_wrist_experiment_090 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_090 | right | 1 | 0 | 1 | 538.1618/538.1618/538.1618 | 0.9399 | 0 | 1 | 537.9870/537.9870/537.9870 |
| path_wrist_experiment_091 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_091 | right | 1 | 0 | 1 | 515.2830/515.2830/515.2830 | 0.6205 | 0 | 1 | 516.0898/516.0898/516.0898 |
| path_wrist_experiment_092 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_092 | right | 1 | 0 | 1 | 605.2902/605.2902/605.2902 | 0.9737 | 0 | 1 | 599.7075/599.7075/599.7075 |
| path_wrist_experiment_093 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_093 | right | 1 | 0 | 1 | 520.3845/520.3845/520.3845 | 0.9784 | 0 | 1 | 520.4287/520.4287/520.4287 |
| path_wrist_experiment_094 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_094 | right | 1 | 0 | 1 | 537.1038/537.1038/537.1038 | 0.5913 | 0 | 1 | 536.2282/536.2282/536.2282 |
| path_wrist_experiment_095 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_095 | right | 1 | 0 | 1 | 534.0034/534.0034/534.0034 | 0.9673 | 0 | 1 | 533.0638/533.0638/533.0638 |
| path_wrist_experiment_096 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_096 | right | 1 | 0 | 1 | 572.7697/572.7697/572.7697 | 0.9470 | 0 | 1 | 572.4593/572.4593/572.4593 |
| path_wrist_experiment_097 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_097 | right | 1 | 0 | 1 | 540.9260/540.9260/540.9260 | 0.9858 | 0 | 1 | 544.6337/544.6337/544.6337 |
| path_wrist_experiment_098 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_098 | right | 1 | 0 | 1 | 592.2049/592.2049/592.2049 | 0.9854 | 0 | 1 | 591.5107/591.5107/591.5107 |
| path_wrist_experiment_099 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_099 | right | 1 | 0 | 1 | 604.7884/604.7884/604.7884 | 0.9730 | 0 | 1 | 603.8886/603.8886/603.8886 |
| path_wrist_experiment_100 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_100 | right | 1 | 0 | 1 | 568.8303/568.8303/568.8303 | 0.9521 | 0 | 1 | 568.2691/568.2691/568.2691 |
| path_wrist_experiment_101 | left | 0 | 0 | 0 | —/—/— | 1.0000 | 0 | 0 | —/—/— |
| path_wrist_experiment_101 | right | 1 | 0 | 1 | 591.8138/591.8138/591.8138 | 0.9513 | 0 | 1 | 591.0206/591.0206/591.0206 |

P5–P7 execution status: not recalculated after the P4 zero-held gate; existing stage outputs remain in place.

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
| P1 | 95.2633 | 4 | 347513856 | 181470208 | 0 |
| P2 | 77.9107 | 4 | 359454720 | 182043648 | 0 |
| P4 | 63.5838 | 4 | 552318976 | 185776128 | 0 |
| P5 | 89.1538 | 4 | 407953408 | 182401024 | 0 |
| P6 | 28.4704 | 0 + overlays 3 | 405740544 | 221815808 | 0 |
| P7 | 629.0361 | 4 | 378240000 | 378240000 | 0 |
| report | 5.6042 | 1 | 188460032 | 188460032 | 0 |

## Commits

- `56e20df Report P4 and delta rerun references`
- `75fdf83 Leave delta unset without held observations`
- `ff286f7 Apply static pose gates to grasp association`

## Push command

`cd /home/yjw/BOOST && git status -sb && git log --oneline origin/graph-prep..HEAD && git push origin graph-prep`
