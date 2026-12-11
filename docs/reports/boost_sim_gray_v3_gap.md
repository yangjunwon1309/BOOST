# BOOST gray sim vs real — v3 latent gap and action difference

- real rows: 22435
- token frames: 19338
- token cache: /home/yjw/data/boost/derived/prep_gray_v1/policy_v3/head_tokens/tokens.npy
- token cache SHA-256: e91235be5d001f03b27c66f7e5309caa89fff753e43238944572c92db2dececb
- diag_ref seconds: 81.8222
- device: cuda:0

## diag_ref: other-trial nearest distance by phase

| feature | phase | n | p50 | p90 |
| --- | --- | --- | --- | --- |
| h_bc | 잡기 전 | 8929 | 7.6332 | 9.2394 |
| h_bc | 잡는 중 | 7905 | 6.2964 | 7.8224 |
| h_bc | 놓은 뒤 | 5601 | 7.6653 | 8.8824 |
| h_gc | 잡기 전 | 8929 | 8.6662 | 10.003 |
| h_gc | 잡는 중 | 7905 | 9.3591 | 10.646 |
| h_gc | 놓은 뒤 | 5601 | 9.4949 | 10.742 |
| tiny_head | 잡기 전 | 8929 | 5.9257 | 7.2437 |
| tiny_head | 잡는 중 | 7905 | 7.0556 | 8.4899 |
| tiny_head | 놓은 뒤 | 5601 | 7.6589 | 8.8262 |
| tokens | 잡기 전 | 802 | 0.093557 | 0.14183 |
| tokens | 잡는 중 | 690 | 0.13493 | 0.18373 |
| tokens | 놓은 뒤 | 508 | 0.15452 | 0.19226 |
| wrist | 잡기 전 | 8929 | 5.296 | 6.6815 |
| wrist | 잡는 중 | 7905 | 6.5102 | 8.1239 |
| wrist | 놓은 뒤 | 5601 | 5.3424 | 7.8395 |

- token nearest sample: n=2000, seed=0

## U1 cached head latent check

| policy | pass | max abs diff | limit |
| --- | --- | --- | --- |
| bc_v3 | False | 0.0072027445 | 0.0001 |
| gc_v3 | False | 0.016180813 | 0.0001 |

### U1 input-path comparison

- direct batch: 1
- cache generation batch: 256
- local/bundle Theia weights equal: True
| trial | global row | frame | view equal | batch1 token fp16 equals cache | batch1 token max abs | BC h max abs | GC h max abs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| path_wrist_experiment_024 | 6540 | 5513 | True | False | 0.0104773 | 0.007203281 | 0.01618057 |
| path_wrist_experiment_039 | 10168 | 8618 | True | False | 0.008960605 | 0.005315796 | 0.006650448 |
| path_wrist_experiment_076 | 16654 | 14203 | True | False | 0.01175869 | 0.004678607 | 0.01390386 |
| path_wrist_experiment_106 | 21736 | 18756 | True | False | 0.01091266 | 0.004483216 | 0.008001626 |

- All four decoded head views match `views.npy` byte-for-byte; local and bundle Theia weights have the same SHA-256.
- Direct batch-1 token outputs differ from cached fp16 tokens in all four rows. The cache was generated with batch 256; exact batch-256 recomputation has not been run while a GC v3 simulator client occupies the GPU.

## U2 identity action check

| policy | pass | max wp1 position mm | max wp1 rotation deg | max grip error rad |
| --- | --- | --- | --- | --- |
| bc_v3 | True | 0.07512947 | 0.01207792 | 0.0002007484 |
| gc_v3 | True | 0.1944817 | 0.03653543 | 0.0004873276 |

- U1 tolerance 1e-4 failed; U2 completed, but the four real baselines were not run.

## Sample status and support

| label | source | status | active client count | record |
| --- | --- | --- | --- | --- |
| current_pose | — | skipped | 1 | an existing gc_walk_client process was present; no simulator request was sent |

## P(s): same grip state, one closest hand row per trial

| sample | trial | row | phase | hand position mm | hand rotation deg | grip q rad |
| --- | --- | --- | --- | --- | --- | --- |

## Latent gap

| sample | feature | reference phase | d_sim | d_real | ratio_P | d_nn | ratio_nn |
| --- | --- | --- | --- | --- | --- | --- | --- |

## Action difference

| sample | policy | Δboth pos p50 mm | Δboth rot p50 deg | Δboth grip p50 rad | Δhead pos p50 mm | Δwrist pos p50 mm | Δreal pos p50 mm | Δchunk both p50 mm | Δchunk real p50 mm | sim move mm | sim/data cosine p50 | real/data cosine p50 | m_data mm p50 | sim grip rad | real grip p50 rad |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Panels

| sample | panel |
| --- | --- |

## Current pose not sampled

- current_pose skipped; active client process(es): PID 1921361: /home/yjw/BOOST/.pixi/envs/sim/bin/python -m boost.sim.mujoco.gc_walk_client --scene gray --policy gc_v3; record /media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/sim_real_gap_v3/20261212_000743_541920_current_pose/diag.json.

## Implementation notes

- Fixed: CUDA memory-fraction setter now uses the selected device index.
- Fixed: token-cache byte validation compares array nbytes with summary cache_bytes; .npy header bytes are outside array nbytes.
- Fixed: real identity diagnostics provide normalized wrist features and U2 uses the same RGB head view as inference.
- Fixed: report artifacts publish with exclusive claims and atomic rename on ExFAT.
- U1 result is recorded as measured; the 1e-4 criterion was not relaxed.
- Simulator commands issued by this diagnostic: none (current pose skipped)
