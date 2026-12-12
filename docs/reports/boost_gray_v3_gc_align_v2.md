# BOOST gray v3 — GC head sim-paired alignment v2

## Input root pose and scene placement

- run.json: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/gc_walk_gray/20261212_235441_562104/run.json`
- cycles NPZ: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/gc_walk_gray/20261212_235441_562104/episode_0_r01_cycles.npz`
- created_at: `2026-12-12T23:54:55+09:00`
- root_qpos7 xyz + quat wxyz: `[0.34095661099433444, 0.005526279113037433, 0.7739265963101349, 0.9993596147925141, 0.0002610769680347646, 0.012223307837746401, -0.03362860249965266]`
- pelvis world xyz: `[0.34095661099433444, 0.005526279113037433, 0.7739265963101349]`; yaw -0.06727859 rad
- G1 phase-0 outside-table: 0/7685 = 0.00000000%; pass=True
- phase-2 clamped frames: 1469; clamp distance p50/p90 [0.0, 0.010876848955892887] m
- phase-0 vs F5 median reference trial xy distance p50/p90: [0.031614762380429956, 0.06479955028678495] m
- phase frame counts: {'0': 7685, '1': 6839, '2': 4814}
- P1 robot-mask IoU: 0.99498891 across 15 frames; pass=True
- P2 token pool max absolute difference: 0.0060962439; pass=True

## Stage time and resources

| Stage | seconds | details |
|---|---:|---|
| sim_views_v2 | 2320.409 | render 1899.894s; 19338 rendered |
| sim_tokens_v2 | 82.587 | cache `/home/yjw/data/boost/derived/prep_gray_v1/policy_v3/head_tokens_sim_v2/tokens.npy`; 5821820928 bytes; GPU peak 2313522176 bytes |
| gc_align_v2 | 4770.000 | train 4759.990s; GPU nvidia-smi memory.used sampled max 1857 MiB; torch allocator peak unavailable |
| check_gc_align_v2 | 72.263 | 378 held-out decisions |

## GC checkpoint metrics

| Checkpoint | C1 WP1 position error p50/p90 mm (phase 0,1,2) | C1 IK failure rate | C1 grip-close ratio (phase 0,1,2) | C2 sim/real h²/var | C3 sim start fraction | C3 sim | C3 real upper bound |
|---|---|---:|---|---:|---:|---|---|
| orig | 0:39.77/88.61, 1:55.65/106.03, 2:45.69/76.01 | 0.000000 | 0.12162162162162163, 0.9609375, 0.11764705882352941 | 260.065 | 0.0 | [0.5711855068706249, 1.4116174539976054] | [0.22721730708983995, 1.1452437416408006] |
| v1_10000 | 0:41.02/83.73, 1:55.75/106.49, 2:45.91/74.30 | 0.000000 | 0.11486486486486487, 0.953125, 0.11764705882352941 | 110.736 | 0.6829268292682927 | [0.3638899338474145, 1.3216518678689733] | [0.19050827505764456, 1.1735006987260581] |
| 5000 | 0:38.69/90.15, 1:55.47/106.60, 2:45.85/74.48 | 0.000000 | 0.12837837837837837, 0.9609375, 0.11764705882352941 | 128.963 | 0.4146341463414634 | [0.40018181873881825, 1.2166440923589532] | [0.1735581310361726, 0.9010842540012067] |
| 7500 | 0:40.82/92.24, 1:57.49/107.21, 2:45.78/74.08 | 0.000000 | 0.12837837837837837, 0.9609375, 0.11764705882352941 | 114.544 | 0.5121951219512195 | [0.33186265939643067, 1.1146498193374255] | [0.14446867857455276, 0.8644106856183664] |
| 10000 | 0:41.06/91.77, 1:59.48/108.53, 2:45.31/74.85 | 0.000000 | 0.12162162162162163, 0.9609375, 0.11764705882352941 | 108.157 | 0.6829268292682927 | [0.2972253394085055, 1.0553446034209453] | [0.14967116875598874, 0.903585441815229] |
| 12500 | 0:43.50/91.11, 1:59.16/110.15, 2:44.81/74.28 | 0.000000 | 0.12162162162162163, 0.9609375, 0.11764705882352941 | 105.396 | 0.6829268292682927 | [0.24427152430677418, 1.008584984984985] | [0.1530193253240238, 0.8604525514807774] |
| 15000 | 0:43.50/92.04, 1:57.47/111.73, 2:44.73/73.34 | 0.000000 | 0.12162162162162163, 0.9609375, 0.11764705882352941 | 104.536 | 0.7317073170731707 | [0.23387613730355677, 0.9855597317027894] | [0.16605062573551677, 0.9004428596021956] |

## Training curve

| Step | Flow MSE | L_align | Step seconds | ETA seconds | LR |
|---:|---:|---:|---:|---:|---:|
| 1000 | 0.076528952 | 0.92957711 | 0.309945 | 4339.2 | 9.9708068e-05 |
| 2500 | 0.057034027 | 0.80391473 | 0.315182 | 3913.6 | 9.5383319e-05 |
| 5000 | 0.07270474 | 0.68448609 | 0.319077 | 3160.8 | 7.8068319e-05 |
| 7500 | 0.07500492 | 0.70893574 | 0.319820 | 2380.0 | 5.2717763e-05 |
| 10000 | 0.061427772 | 0.56438774 | 0.317093 | 1586.3 | 2.658915e-05 |
| 12500 | 0.079276226 | 0.55295491 | 0.316494 | 792.8 | 7.1627272e-06 |
| 15000 | 0.065189876 | 0.55278045 | 0.318425 | 0.0 | 1.1735558e-12 |

Recommended checkpoint: `10000`
Recommendation rule input: orig phase-0 C1 WP1 p50 39.769 mm; maximum allowed 42.769 mm.
- Training: 15000 steps, batch 256, alignment batch 64, lambda 1.0; checkpoints (5000, 7500, 10000, 12500, 15000).

## Contact sheet

![v2 sim/real contact sheet preview](/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/sim_pair_v3/contact_sheet_v2_preview.png)
Full contact sheet: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/sim_pair_v3/contact_sheet_v2.png`.

## Implementation errors

- G1 preflight initially recomputed robot FK for phase-0/phase-2 targets, which depend only on the fixed root pose; narrowed FK to phase 1 and resumed before any v2 outputs were published.
- G1 first reported 100% phase-0 outside-table because parcel half extents were measured from the box origin; changed v2 extents to be centered on the parcel spawn center and kept world-XY/table-frame and box-frame extents separate.
- sim_tokens_v2 initially labeled its summary stage as sim_tokens; corrected the metadata and done-marker hash without rerunning token encoding.
- gc_align_v2 attempt 1 was systemd-oomd killed after loading both 5.82 GB token caches into pinned host memory; v2 now reads both caches through read-only memmaps and gathers only each batch, preserving token values and training loss.
- gc_align_v2 training completed 15,000 steps and wrote all five checkpoints, but finalization initially targeted the v1 summary path; corrected it to use the active settings train directory and recovered v2 bookkeeping without rerunning training.
