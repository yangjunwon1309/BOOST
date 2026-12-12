# BOOST gray v3 — GC head sim-paired alignment (gc_align)

## Stage time and render checks

| Stage | seconds | Details |
|---|---:|---|
| sim_views | 1212.586 | 19338/19338 rendered; P1 aggregate IoU 0.999706 |
| sim_tokens | 83.830 | cache `/home/yjw/data/boost/derived/prep_gray_v1/policy_v3/head_tokens_sim/tokens.npy`; 5821820928 bytes; P2 pool max abs 0.006398648 |
| gc_align | 1490.478 | train 1452.250s; peak GPU allocated 1280662528 bytes |
| check_gc_align | 83.746 | 378 held-out decisions |

## sim_views

- pelvis world xyz: `[0.0, 0.0, 0.7767012891001929]` m; quaternion wxyz `[1.0, 0.0, 0.0, 0.0]`
- table dz: 0.00997 m; real table height: -0.02473128909998676 m
- phase frames: {'0': 7685, '1': 6839, '2': 4814}; rendered: 19338; unlinked: 0
- phase 0 outside table: 7685; phase 2 clamped: 4814; median fallback trials: 1
- calibration SHA256: `3553d23d4df723d242f1e59c5b5f7c84623ab69bccda0b3fbfed57992ffe723c`; model signature: `7d7ddc11b815b87328997f2497bc20f00b7e71c79084377d47ff6fc946fe5363`
- P1 validation frames: 15; aggregate IoU: 0.999706

## sim_tokens P2

- cache: `/home/yjw/data/boost/derived/prep_gray_v1/policy_v3/head_tokens_sim/tokens.npy`; shape `[19338, 196, 768]`; dtype `float16`; bytes 5821820928; SSD fallback False
- 8-frame pool max absolute difference: 0.006398648

## GC alignment training

| Step | Flow MSE | L_align | Step seconds | ETA seconds |
|---:|---:|---:|---:|---:|
| 1000 | 0.077665061 | 0.93003345 | 0.059782 | 1434.8 |
| 2500 | 0.05396935 | 0.83373398 | 0.057899 | 1319.7 |
| 5000 | 0.069772936 | 0.68572921 | 0.057908 | 1165.6 |
| 7500 | 0.076032087 | 0.63134682 | 0.059530 | 1027.2 |
| 10000 | 0.064217173 | 0.54951578 | 0.057893 | 877.4 |
| 12500 | 0.081428088 | 0.52469784 | 0.057799 | 729.5 |
| 15000 | 0.07053972 | 0.41412961 | 0.057875 | 582.8 |
| 17500 | 0.063074894 | 0.45508692 | 0.057847 | 436.6 |
| 20000 | 0.065561205 | 0.38240695 | 0.057859 | 290.9 |
| 22500 | 0.072621398 | 0.40362561 | 0.057788 | 145.3 |
| 25000 | 0.086224049 | 0.44006431 | 0.057657 | 0.0 |

L_align start/end: 0.9300334453582764 / 0.44006431102752686
Token preload modes: real `pinned_cpu_fp16`, sim `pinned_cpu_fp16`.

## C1–C3 checkpoint evaluation

| Checkpoint | C1 held-out WP1 pos p50/p90 by phase (mm) | C1 IK failure | C1 grip-close | C2 sim/real h²/var | C3 sim | C3 real upper bound |
|---|---|---:|---|---:|---|---|
| orig | 0:39.77/88.61, 1:55.65/106.03, 2:45.69/76.01 | 0.000000 | [0.12162162162162163, 0.9609375, 0.11764705882352941] | 260.065 | [0.5711855068706249, 1.4116174539976054] / start=0.0 | [0.22721730708983995, 1.1452437416408006] / start=0.6829268292682927 |
| 5000 | 0:40.01/87.58, 1:55.78/108.54, 2:46.12/74.94 | 0.000000 | [0.11486486486486487, 0.9609375, 0.11764705882352941] | 131.169 | [0.49109447614329704, 1.405153593130288] / start=0.3170731707317073 | [0.19784109696063767, 1.1523156676185298] / start=0.6829268292682927 |
| 10000 | 0:41.02/83.73, 1:55.75/106.49, 2:45.91/74.30 | 0.000000 | [0.11486486486486487, 0.953125, 0.11764705882352941] | 110.736 | [0.3638899338474145, 1.3216518678689733] / start=0.6829268292682927 | [0.19050827505764456, 1.1735006987260581] / start=0.7073170731707317 |
| 15000 | 0:41.48/83.92, 1:55.54/107.94, 2:46.98/73.82 | 0.000000 | [0.11486486486486487, 0.953125, 0.11764705882352941] | 108.717 | [0.3292331907133474, 1.340945109800528] / start=0.6585365853658537 | [0.21278316657107038, 1.2879227064290222] / start=0.6829268292682927 |
| 20000 | 0:41.75/87.15, 1:56.55/109.36, 2:47.30/74.24 | 0.000000 | [0.11486486486486487, 0.953125, 0.11764705882352941] | 112.376 | [0.3199357685982239, 1.4091560164925003] / start=0.6829268292682927 | [0.2732651185257617, 1.2872863128625316] / start=0.5853658536585366 |
| 25000 | 0:41.83/88.65, 1:56.97/110.31, 2:47.15/74.88 | 0.000000 | [0.11486486486486487, 0.953125, 0.10784313725490197] | 116.499 | [0.29191525842793253, 1.405701202655662] / start=0.5853658536585366 | [0.2980324303827271, 1.3313995156554141] / start=0.5609756097560976 |

## Contact sheet

Path: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/sim_pair_v3/contact_sheet.png`.

### Three-cell preview

![Three phase representative real/sim paired tiles](/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/sim_pair_v3/contact_sheet_preview.png)

## Implementation error appendix

- Before stage execution, matched GC alignment label shape to the existing 65-slot labels (64 candidates plus the existing MAP slot); no prior artifacts were modified.
- sim_views publish attempt 1: the SSD contact-sheet parent was missing; added parent creation and recovered the completed local frame cache without rerendering.
- sim_views publish attempt 2: os.replace cannot cross the internal and SSD filesystems; added SSD-local temporary copy plus atomic rename and completed recovery without rerendering.
- First gc_align client startup: the V2 identity-output hard gate compared the fine-tuned GC checkpoint against the original GC output and rejected it (max 17.685 mm, 5.509°, 0.16894 rad). V2 is now record-only for gc_align checkpoints; V1, V3, and V4 remain hard checks. Offline startup recheck passed.
