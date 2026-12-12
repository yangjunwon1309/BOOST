# BOOST gray sim — finger-pad reference and table height correction

## Alignment reference

- align_ref_v1: `/home/yjw/data/boost/derived/prep_gray_v1/policy_v3/align_ref.json` (unchanged)
- align_ref_v2: `/home/yjw/data/boost/derived/prep_gray_v1/policy_v3/align_ref_v2.json`
- trial count: 103
- finger center definition: `pad_geom_mid`
- o_f_tip (m): `[0.10663971746800636, -4.7595858189772725e-05, 1.2174919827136817e-08]`; norm=0.106639728
- jaw max offset difference: 0.000000 mm; ≤1 mm=True
- c_parcel: 12.141458 mm
- h_table_real: -2.473129 cm

### Reference points (m; pelvis frame)

| point | axis | median | p10 | p90 |
|---|---|---:|---:|---:|
| g_tip | x | 0.363163 | 0.334961 | 0.393629 |
| g_tip | y | -0.228728 | -0.275012 | -0.190618 |
| g_tip | z | -0.012590 | -0.027764 | 0.003007 |
| b_tip | x | 0.342523 | 0.319382 | 0.365693 |
| b_tip | y | 0.052757 | 0.016025 | 0.081493 |
| b_tip | z | 0.150778 | 0.110774 | 0.177489 |
| start_hand_p | x | 0.243064 | 0.240012 | 0.245601 |
| start_hand_p | y | -0.146354 | -0.154909 | -0.140977 |
| start_hand_p | z | 0.071101 | 0.063497 | 0.077039 |

### Reference points v1 / v2

| point | axis | v1 hand-base median (m) | v2 pad-center median (m) | delta (mm) |
|---|---|---:|---:|---:|
| grasp ref | x | 0.272544 | 0.363163 | 90.618 |
| grasp ref | y | -0.228626 | -0.228728 | -0.102 |
| grasp ref | z | 0.044403 | -0.012590 | -56.993 |
| release ref | x | 0.282929 | 0.342523 | 59.594 |
| release ref | y | -0.030701 | 0.052757 | 83.459 |
| release ref | z | 0.165647 | 0.150778 | -14.869 |
| start hand base | x | 0.243064 | 0.243064 | 0.000 |
| start hand base | y | -0.146354 | -0.146354 | 0.000 |
| start hand base | z | 0.071101 | 0.071101 | 0.000 |

- grasp yaw (deg): median=4.207321, p10=-10.073246, p90=15.102481

## Table dz offline checks

| dz (m) | tabletop Δ err (mm) | box floor Δ err (mm) | leg bottom max Δ (mm) | floor geom pos Δ (mm) | pad center err (mm) | marker error (mm) | parcel spawn err (mm) | F5 | signature | pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 0.000 | 0.000000 | 0.000000 | 0.000000 | 0.000000000 | 0.000000000 | 0.000000000 | -0.000000 | True (0.0000 mm; release in box=True) | 964f4166ae0c | True |
| 0.050 | 0.000000 | 0.000000 | 0.000000 | 0.000000000 | 0.000000000 | 0.000000000 | -0.000000 | True (0.0000 mm; release in box=True) | 352f33e811ce | True |
| -0.030 | -0.000000 | -0.000000 | 0.000000 | 0.000000000 | 0.000000000 | 0.000000000 | -0.000000 | True (0.0000 mm; release in box=True) | a51084a31509 | True |

### Client compile path

- mocked hello `table_dz_m`: 0.050 m
- server/client model signature match: True

### Headless stand recommendation

- seed 0; `table_dz=0`; recommendation measured after 3.0 s of DreamWaQ stand
- sim tabletop top relative to pelvis: `-3.5 cm`
- real table estimate: `-2.473129 cm`
- recommended `--table-dz`: `+1.0 cm` (`+0.00997 m`)
- run was stopped after the recommendation was printed; no client connected


## Appendix: implementation corrections

- The previous finger reference averaged finger-link body origins, which coincide with the hand-base origin. The v2 reference uses the two finger-pad geom centers.
- The old align_ref.json was read for comparison only and was not modified.
