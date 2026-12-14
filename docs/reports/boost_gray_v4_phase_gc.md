# BOOST gray v4 phase GC — run status

## Stage status

| Stage | Status | Result |
|---|---|---|
| `v4_sim_wrist` | complete | 19,338 frames rendered; 0 unlinked; 1,796.96 s total; 1,476.58 s rendering |
| `v4_rules` | stopped at input consistency check | 94 train trials; 1 trial has no phase-1 row |
| `v4_phase`–`v4_check` | not run | — |

## Data gate

| Trial | Split | Rows | Phase 0 | Phase 1 | Phase 2 |
|---|---:|---:|---:|---:|---:|
| `path_wrist_experiment_013` | train | 393 | 393 | 0 | 0 |

The color-fit input requires the first phase-1 row from every train trial. This trial has no such row, so no real/sim color model, thresholds, or masks were produced. G1, K1–K4, and I1–I3 were not evaluated.

## Completed render inputs

- Root pose source: `20261214_004727_013763/episode_0_r01_cycles.npz`
- Output: `/home/yjw/data/boost/derived/prep_gray_v1/policy_v3/phase_v4/sim_wrist/`
- Model signature: `7d7ddc11b815b87328997f2497bc20f00b7e71c79084377d47ff6fc946fe5363`

## Implementation fixes

- Promoted the complete wrist-render directory atomically and retained the frame memmap on execution errors for resume.
- Imported `model_signature` from `sim_eval_v2_common`.
- Unit checks for `PhaseEstimator`: 5 passed before the stage run.
