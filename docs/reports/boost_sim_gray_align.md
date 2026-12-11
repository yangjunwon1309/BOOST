# BOOST gray sim — real-data alignment display and parcel placement

- reference input: `/home/yjw/data/boost/derived/prep_gray_v1/policy_v2/data/rows.npz`
- eligible trials: 103

## Finger center offset

| o_f x (cm) | o_f y (cm) | o_f z (cm) | max jaw-state delta (mm) | ≤1 mm |
| ---: | ---: | ---: | ---: | --- |
| 0.0000 | 0.0000 | 0.0000 | 0.000000 | True |

## Real pelvis-frame reference coordinates

Values are centimeters; each row is one pelvis-frame axis.

### grasp point g

| axis | median | p10 | p90 |
| --- | ---: | ---: | ---: |
| x | 27.2544 | 24.5184 | 30.4899 |
| y | -22.8626 | -26.6581 | -20.8494 |
| z | 4.4403 | 2.3837 | 6.0744 |

### release point b

| axis | median | p10 | p90 |
| --- | ---: | ---: | ---: |
| x | 28.2929 | 26.4883 | 30.0694 |
| y | -3.0701 | -6.4312 | -0.3472 |
| z | 16.5647 | 13.3350 | 18.5984 |

### starting hand position

| axis | median | p10 | p90 |
| --- | ---: | ---: | ---: |
| x | 24.3064 | 24.0012 | 24.5601 |
| y | -14.6354 | -15.4909 | -14.0977 |
| z | 7.1101 | 6.3497 | 7.7039 |

## Offline checks

### Aligned placement

| pose | placed | center error XY (mm) | min height error (mm) | contact check | pass |
| --- | --- | ---: | ---: | --- | --- |
| default_release_aligned | True | 0.000000 | -0.000000 | passed | True |
| yaw_plus_15_deg | True | 0.000000 | -0.000000 | passed | True |
| x_minus_5_cm | True | 0.000000 | -0.000000 | passed | True |

### Rejection and display

- box-overlap placement rejected and restored: True
- box-overlap reason / contacts: parcel_penetrates_non_table_geom / 166
- rollback max vertex delta: 0.000000000 mm
- sim initial-pose target XY (world): [0.2725442349910736, -0.22862611711025238] m; outside-tabletop request rejected: True
- outside-tabletop target rejected: True
- overlay provider finite and read-only: True
- viewer-only markers provided/added: 105 / 105
- head and right-wrist camera bytes equal before/after provider call: `{'head_camera_left': True, 'right_wrist_camera': True}`

## Appendix: implementation corrections

- No code corrections were required by the offline checks.
- At the simulator's initial pelvis origin, the real grasp target is outside tabletop bounds and F5 is expected to reject it. The valid-pose placement checks put the real release point at the box center, then apply yaw +15° and world X −5 cm; this matches the viewer instruction to walk the blue marker into the box first.
