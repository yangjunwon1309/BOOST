# BOOST gray sim — fixed right flap, F5 placement, grasp assist

- Branch: `gray-abs-v1`
- Starting commit: `8d27997`
- Tests: 8/8 passed, headless/offline; no user-launched simulator was used.
- Grasp threshold: `4.602489590644836 rad` from `/media/yjw/Extreme SSD/boost_eval_in_gray_v3/real_config.json`.
- Assist defaults: enabled, radius `0.020 m`, close window `0.500 s`.

## T1 — gray compile geometry

| table-dz (m) | right-wall gap (mm) | tabletop gap (mm) | wing/table or box contacts |
|---:|---:|---:|---:|
| 0.00 | 0.500 | 1.500 | 0 |
| 0.05 | 0.500 | 1.500 | 0 |

Both compiled models have no `box_flap_right_hinge`; the two flap geoms remain. The shared `world.xml` was byte-identical before and after the check.

## T2 — gray headless physics, 2 seconds

| simulated time (s) | wing position max change (m) | wing quaternion max change | finite qpos/qvel |
|---:|---:|---:|---|
| 2.000000 | 0 | 0 | yes |

## T3 — orange compile unchanged

| pre-change signature | post-change signature | match |
|---|---|---|
| `99fcf25f131df0eee8266afb0275ea0b6791a5ee9ac85b36fa16f5593e63b950` | `99fcf25f131df0eee8266afb0275ea0b6791a5ee9ac85b36fa16f5593e63b950` | yes |

## T4 — queued F5 placement

| check | result |
|---|---|
| accepted modes | NORMAL, HOLD, EPISODE |
| RELEASE ignored | yes |
| rejected collision restores previous object state | yes |
| attached assist detached before F5 placement | yes |
| successful placement sequence/time advanced | yes; sequence +1 and time set to `data.time` |
| maximum object DOF speed after placement | 0 m/s |

## T5 — grasp assist lift, release, and settle

| metric | value |
|---|---:|
| attaches | 1 |
| center rise | 115.518 mm |
| maximum attached node tracking error | 1.12e-13 mm |
| attached duration | 1.000 s |
| max non-pad robot contact normal force | 0.179 N |
| center speed 1 s after release | 0.0138 m/s |
| center z at start / peak / end | 0.769642 / 0.869659 / 0.016043 m |
| peak time | 1.000 s |
| finite qpos/qvel through release | yes |

![Parcel center z over the T5 lift and release](boost_sim_gray_flap_f5run_t5.svg)

## T6–T8 — distance, time window, and client telemetry

| test | result |
|---|---|
| T6: surface distance at close | 30.000 mm; no attach |
| T7: approach after 0.6 s close | attach rejected; open/reclose then attached, sequence 1 |
| T8: F5 reply handling | replacement recorded; event baseline reset |
| T8: replacement / attach counts | 1 / 1 |
| T8: attached duration / first attach time | 0.200 / 0.040 s |

## Implemented settings and telemetry

| item | value |
|---|---|
| gray right flap body pose | `pos="0.1025 0 0.1135"`, `quat="0.70710678 0 0.70710678 0"`; hinge removed from temporary gray compile XML |
| assist object and hand | `parcel_gray` flex vertices; `right_dex1_base_link`; midpoint of the two right finger pad geoms |
| attach distance | nearest vertex-to-pad-midpoint distance minus flex radius, threshold `0.020 m` |
| F5 modes | NORMAL, HOLD, EPISODE; queued and applied at the next main-loop boundary before physics |
| episode telemetry | replacement sequence/time, attached state/sequence/distance; cycle-level sequence and state; run summary counts/duration/first attach |

## Appendix — corrections during implementation and checks

- F5 rejection now restores the parcel state from immediately before the request. The earlier implementation restored the saved spawn state after a rejected placement.
- The T5 fixture’s test-only pelvis weld needed the relative pose in MuJoCo equality data slots `[3:10]`; its first fixture target was outside the arm IK’s reachable region. The fixture was corrected to keep the existing production IK and parcel geometry.
- The T6 fixture initially missed the requested distance because the closest vertex changed after translation. It now iterates placement until the measured surface distance is 30 mm.
- The test runner now exits nonzero when any T1–T8 assertion fails.
- Matplotlib is unavailable in the configured sim environment; the T5 plot is an SVG generated from the recorded test trace using Python’s standard library. No dependency was added.

