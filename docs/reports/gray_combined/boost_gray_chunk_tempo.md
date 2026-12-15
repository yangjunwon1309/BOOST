# BOOST gray combined 진단 — chunk 길이·라벨 온도·추론 샘플링

## 실행 정보

- branch: `gray-abs-v1` @ `21c51f12abcd1c6c5eca315fba06930ebb6eac2e`
- variant: `gray_combined`; training runs: 0; label regeneration runs: 0
- Part L: 30.33 s
- Part P: 14.26 s
- held-out inference rows: 2453 across 10 trials; samples/state/policy: 33
- 전체 stage: 50.33 s; max PSS: 1.976 GiB
- GPU peak: BC 0.145 GiB allocated, GC-obj 0.145 GiB allocated

### 입력 경로

- `BC_checkpoint`: `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/bc/ema_100000.pt`
- `GC_obj_checkpoint`: `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/gc_obj/ema_100000.pt`
- `LABEL_OBJ_DIR`: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_combined_v1/policy_v3_gc_obj/labels_cmd_obj`
- `READOUT_DIR`: `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/readout`
- `V1_ROOT`: `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v1`
- `V2_ROOT`: `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v2`
- `V3_ROOT`: `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3`
- `figures`: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_combined_v1/chunk_tempo`
- `head_token_cache`: `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/head_tokens/tokens.npy`
- `summary`: `/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v3/diag_chunk_tempo/summary.json`

## Part L — labels (CPU)

### L1 — chunk length, lead, speed ratio

단위: 길이·선행 mm, ρ 무차원. 각 셀은 p50 / p90 / N입니다.

| policy | source | phase | L p50 / p90 / N | A p50 / p90 / N | ρ p50 / p90 / N |
|---|---|---:|---:|---:|---:|
| 공통 | 자기 시연 Y(r) | 0 | 65.1463 / 181.4347 / 17338 | 54.5605 / 83.3556 / 17338 | 1.0000 / 1.0000 / 17088 |
| 공통 | 자기 시연 Y(r) | 1 | 126.2308 / 269.8269 / 13391 | 75.9023 / 146.1704 / 13391 | 1.0000 / 1.0000 / 13391 |
| 공통 | 자기 시연 Y(r) | 2 | 91.0488 / 192.9842 / 9687 | 59.8990 / 94.6655 / 9687 | 1.0000 / 1.0000 / 9160 |
| 공통 | BC 목표 Y(r+5) | 0 | 68.3660 / 211.0431 / 17328 | 60.3312 / 95.0456 / 17328 | 1.0000 / 1.0000 / 17088 |
| 공통 | BC 목표 Y(r+5) | 1 | 125.9486 / 254.2701 / 13391 | 94.8094 / 187.8002 / 13391 | 1.0000 / 1.0000 / 13391 |
| 공통 | BC 목표 Y(r+5) | 2 | 85.1538 / 183.9680 / 8932 | 80.2996 / 136.9034 / 8932 | 1.0000 / 1.0000 / 8405 |
| GC | label max-weight | 0 | 78.4579 / 191.2786 / 17338 | 64.8543 / 161.2547 / 17338 | 1.1337 / 2.8583 / 17088 |
| GC | label max-weight | 1 | 171.6686 / 357.2052 / 13391 | 95.5983 / 171.0370 / 13391 | 1.2447 / 2.8979 / 13391 |
| GC | label max-weight | 2 | 92.1141 / 174.2460 / 9687 | 70.2899 / 125.8949 / 9687 | 0.9776 / 1.6008 / 9160 |
| GC | label weighted expected | 0 | 77.4812 / 186.5297 / 17338 | 64.6028 / 161.3839 / 17338 | 1.1186 / 2.7921 / 17088 |
| GC | label weighted expected | 1 | 173.7428 / 356.8929 / 13391 | 95.9195 / 171.3319 / 13391 | 1.2522 / 2.9030 / 13391 |
| GC | label weighted expected | 2 | 91.9040 / 173.9458 / 9687 | 70.1432 / 125.9057 / 9687 | 0.9732 / 1.5905 / 9160 |
| GC-obj | label max-weight | 0 | 78.4579 / 191.2786 / 17338 | 88.5190 / 198.9515 / 17338 | 1.1337 / 2.8583 / 17088 |
| GC-obj | label max-weight | 1 | 171.6686 / 357.2051 / 13391 | 85.6454 / 167.8167 / 13391 | 1.2447 / 2.8979 / 13391 |
| GC-obj | label max-weight | 2 | 92.1141 / 174.2460 / 9687 | 70.2899 / 125.8949 / 9687 | 0.9776 / 1.6008 / 9160 |
| GC-obj | label weighted expected | 0 | 77.4812 / 186.5298 / 17338 | 87.2644 / 197.3566 / 17338 | 1.1186 / 2.7921 / 17088 |
| GC-obj | label weighted expected | 1 | 173.7428 / 356.8929 / 13391 | 85.6709 / 168.7239 / 13391 | 1.2522 / 2.9030 / 13391 |
| GC-obj | label weighted expected | 2 | 91.9040 / 173.9458 / 9687 | 70.1432 / 125.9057 / 9687 | 0.9732 / 1.5905 / 9160 |

ρ 제외 행 수 (같은 시작의 시연 chunk L < 10 mm):

| policy | source | excluded rows |
|---|---|---:|
| GC | 자기 시연 Y(r) | 777 |
| GC | BC 목표 Y(r+5) | 767 |
| GC | GC label max-weight | 777 |
| GC | GC label weighted expected | 777 |
| GC_obj | 자기 시연 Y(r) | 777 |
| GC_obj | BC 목표 Y(r+5) | 767 |
| GC_obj | GC_obj label max-weight | 777 |
| GC_obj | GC_obj label weighted expected | 777 |

MAP/expected labels use physical (unnormalized) cmd goals. The BC target uses `chunks[future_indices]`.

### L2 — energy, candidate, and source-speed structure

| metric | phase | N | p50 | p90 |
|---|---:|---:|---:|---:|
| energy_gap | 0 | 16437 | 0.9944 | 5.2105 |
| energy_gap | 1 | 11484 | 1.3040 | 6.2621 |
| energy_gap | 2 | 8115 | 1.7236 | 3.9509 |
| finite_candidate_count | 0 | 17338 | 48.0000 | 64.0000 |
| finite_candidate_count | 1 | 13391 | 14.0000 | 42.0000 |
| finite_candidate_count | 2 | 9687 | 13.0000 | 35.0000 |
| map_weight | 0 | 13396 | 0.5187 | 0.7461 |
| map_weight | 1 | 9433 | 0.6540 | 0.9203 |
| map_weight | 2 | 7568 | 0.7245 | 0.9328 |
| max_weight | 0 | 17338 | 0.5728 | 1.0000 |
| max_weight | 1 | 13391 | 0.7730 | 1.0000 |
| max_weight | 2 | 9687 | 0.7983 | 1.0000 |
| n_eff | 0 | 17338 | 2.2545 | 4.2009 |
| n_eff | 1 | 13391 | 1.5861 | 2.4259 |
| n_eff | 2 | 9687 | 1.5295 | 2.5529 |
| node_cost_range | 0 | 17338 | 150.0000 | 270.0000 |
| node_cost_range | 1 | 13391 | 30.0000 | 60.0000 |
| node_cost_range | 2 | 9687 | 5.0000 | 15.0000 |
| top_remaining_ratio | 0 | 17338 | 0.7769 | 1.2836 |
| top_remaining_ratio | 1 | 13391 | 0.8439 | 1.1960 |
| top_remaining_ratio | 2 | 9687 | 1.0000 | 1.9490 |
| top_trial_length_ratio | 0 | 17338 | 0.7787 | 1.2763 |
| top_trial_length_ratio | 1 | 13391 | 0.7950 | 1.1754 |
| top_trial_length_ratio | 2 | 9687 | 1.0000 | 1.5789 |

MAP and top-weight slot fractions:

| metric | phase | rows | value |
|---|---:|---:|---:|
| map_weight_ge_0_5_fraction | 0 | 17338 | 0.4352 |
| map_weight_ge_0_5_fraction | 1 | 13391 | 0.6149 |
| map_weight_ge_0_5_fraction | 2 | 9687 | 0.6968 |
| map_slot_fraction | 0 | 17338 | 0.7726 |
| map_slot_fraction | 1 | 13391 | 0.7044 |
| map_slot_fraction | 2 | 9687 | 0.7813 |

Top-weight slot type fractions:

| type | phase | rows | fraction |
|---|---:|---:|---:|
| MAP | 0 | 17338 | 0.7722 |
| MAP | 1 | 13391 | 0.7038 |
| MAP | 2 | 9687 | 0.7810 |
| other_trial | 0 | 17338 | 0.1848 |
| other_trial | 1 | 13391 | 0.2031 |
| other_trial | 2 | 9687 | 0.1133 |
| same_trial | 0 | 17338 | 0.0430 |
| same_trial | 1 | 13391 | 0.0931 |
| same_trial | 2 | 9687 | 0.1056 |

Same-trial candidate row offsets:

| phase | rows N/p50/p90 | seconds N/p50/p90 |
|---:|---:|---:|
| 0 | 15540 / 5.0000 / 70.0000 | 15540 / 0.2000 / 2.8000 |
| 1 | 9639 / 3.0000 / 10.0000 | 9639 / 0.1200 / 0.4000 |
| 2 | 4254 / 2.0000 / 8.0000 | 4254 / 0.0800 / 0.3200 |

### L3 — temperature sweep

T=1 hard-check maximum weight difference: GC 0.00000366, GC-obj 0.00000366.

| policy | T (rows) | phase | metric | N | p50 | p90 |
|---|---:|---:|---|---:|---:|---:|
| GC | 1 | 0 | expected_lead_mm | 17338 | 66.5756 | 162.5440 |
| GC | 1 | 1 | expected_lead_mm | 13391 | 96.9680 | 171.5726 |
| GC | 1 | 2 | expected_lead_mm | 9687 | 71.3593 | 126.4135 |
| GC | 1 | 0 | expected_length_mm | 17338 | 82.9055 | 191.2431 |
| GC | 1 | 1 | expected_length_mm | 13391 | 175.7192 | 359.7516 |
| GC | 1 | 2 | expected_length_mm | 9687 | 93.0399 | 175.1550 |
| GC | 1 | 0 | expected_speed_ratio | 17088 | 1.1969 | 2.9088 |
| GC | 1 | 1 | expected_speed_ratio | 13391 | 1.2698 | 2.9422 |
| GC | 1 | 2 | expected_speed_ratio | 9160 | 0.9858 | 1.6222 |
| GC | 1 | 0 | label_width_mm | 17338 | 13.3054 | 30.1619 |
| GC | 1 | 1 | label_width_mm | 13391 | 6.6218 | 20.7246 |
| GC | 1 | 2 | label_width_mm | 9687 | 7.2847 | 18.0084 |
| GC | 1 | 0 | n_eff | 17338 | 2.2545 | 4.2009 |
| GC | 1 | 1 | n_eff | 13391 | 1.5861 | 2.4259 |
| GC | 1 | 2 | n_eff | 9687 | 1.5295 | 2.5529 |
| GC | 25 | 0 | expected_lead_mm | 17338 | 76.8543 | 151.1139 |
| GC | 25 | 1 | expected_lead_mm | 13391 | 102.8207 | 173.2630 |
| GC | 25 | 2 | expected_lead_mm | 9687 | 78.3080 | 125.1815 |
| GC | 25 | 0 | expected_length_mm | 17338 | 103.5532 | 160.3961 |
| GC | 25 | 1 | expected_length_mm | 13391 | 156.8537 | 277.1457 |
| GC | 25 | 2 | expected_length_mm | 9687 | 98.4379 | 172.6791 |
| GC | 25 | 0 | expected_speed_ratio | 17088 | 1.3821 | 2.9829 |
| GC | 25 | 1 | expected_speed_ratio | 13391 | 1.1819 | 2.3489 |
| GC | 25 | 2 | expected_speed_ratio | 9160 | 1.0043 | 1.6635 |
| GC | 25 | 0 | label_width_mm | 17338 | 59.2026 | 84.1181 |
| GC | 25 | 1 | label_width_mm | 13391 | 53.0743 | 88.8022 |
| GC | 25 | 2 | label_width_mm | 9687 | 41.5896 | 54.6929 |
| GC | 25 | 0 | n_eff | 17338 | 23.6430 | 58.9522 |
| GC | 25 | 1 | n_eff | 13391 | 12.2772 | 34.5001 |
| GC | 25 | 2 | n_eff | 9687 | 13.4543 | 34.8806 |
| GC | 5 | 0 | expected_lead_mm | 17338 | 71.2393 | 160.9659 |
| GC | 5 | 1 | expected_lead_mm | 13391 | 99.4689 | 170.6309 |
| GC | 5 | 2 | expected_lead_mm | 9687 | 76.4422 | 124.7078 |
| GC | 5 | 0 | expected_length_mm | 17338 | 97.8546 | 173.5851 |
| GC | 5 | 1 | expected_length_mm | 13391 | 172.8557 | 340.2445 |
| GC | 5 | 2 | expected_length_mm | 9687 | 97.6522 | 171.5638 |
| GC | 5 | 0 | expected_speed_ratio | 17088 | 1.3394 | 2.9661 |
| GC | 5 | 1 | expected_speed_ratio | 13391 | 1.3094 | 2.7788 |
| GC | 5 | 2 | expected_speed_ratio | 9160 | 1.0000 | 1.6335 |
| GC | 5 | 0 | label_width_mm | 17338 | 42.8060 | 66.1665 |
| GC | 5 | 1 | label_width_mm | 13391 | 38.0039 | 63.1014 |
| GC | 5 | 2 | label_width_mm | 9687 | 35.3890 | 47.5778 |
| GC | 5 | 0 | n_eff | 17338 | 13.1220 | 36.4475 |
| GC | 5 | 1 | n_eff | 13391 | 4.8974 | 12.6832 |
| GC | 5 | 2 | n_eff | 9687 | 8.5123 | 21.3653 |
| GC | inf | 0 | expected_lead_mm | 17338 | 87.3249 | 150.6357 |
| GC | inf | 1 | expected_lead_mm | 13391 | 105.4920 | 172.4566 |
| GC | inf | 2 | expected_lead_mm | 9687 | 79.5690 | 126.2298 |
| GC | inf | 0 | expected_length_mm | 17338 | 82.6082 | 131.4101 |
| GC | inf | 1 | expected_length_mm | 13391 | 145.3839 | 235.3189 |
| GC | inf | 2 | expected_length_mm | 9687 | 97.9372 | 172.6551 |
| GC | inf | 0 | expected_speed_ratio | 17088 | 1.2087 | 2.3510 |
| GC | inf | 1 | expected_speed_ratio | 13391 | 1.0897 | 2.1277 |
| GC | inf | 2 | expected_speed_ratio | 9160 | 1.0052 | 1.6706 |
| GC | inf | 0 | label_width_mm | 17338 | 69.6236 | 108.5941 |
| GC | inf | 1 | label_width_mm | 13391 | 55.5098 | 97.3559 |
| GC | inf | 2 | label_width_mm | 9687 | 43.3196 | 60.0824 |
| GC | inf | 0 | n_eff | 17338 | 49.0000 | 65.0000 |
| GC | inf | 1 | n_eff | 13391 | 14.0000 | 43.0000 |
| GC | inf | 2 | n_eff | 9687 | 14.0000 | 36.0000 |
| GC_obj | 1 | 0 | expected_lead_mm | 17338 | 92.5907 | 200.3705 |
| GC_obj | 1 | 1 | expected_lead_mm | 13391 | 86.6037 | 169.3715 |
| GC_obj | 1 | 2 | expected_lead_mm | 9687 | 71.3593 | 126.4135 |
| GC_obj | 1 | 0 | expected_length_mm | 17338 | 82.9055 | 191.2431 |
| GC_obj | 1 | 1 | expected_length_mm | 13391 | 175.7192 | 359.7516 |
| GC_obj | 1 | 2 | expected_length_mm | 9687 | 93.0399 | 175.1550 |
| GC_obj | 1 | 0 | expected_speed_ratio | 17088 | 1.1969 | 2.9088 |
| GC_obj | 1 | 1 | expected_speed_ratio | 13391 | 1.2698 | 2.9422 |
| GC_obj | 1 | 2 | expected_speed_ratio | 9160 | 0.9858 | 1.6222 |
| GC_obj | 1 | 0 | label_width_mm | 17338 | 16.2030 | 47.4105 |
| GC_obj | 1 | 1 | label_width_mm | 13391 | 6.2919 | 20.8565 |
| GC_obj | 1 | 2 | label_width_mm | 9687 | 7.2847 | 18.0084 |
| GC_obj | 1 | 0 | n_eff | 17338 | 2.2545 | 4.2009 |
| GC_obj | 1 | 1 | n_eff | 13391 | 1.5861 | 2.4259 |
| GC_obj | 1 | 2 | n_eff | 9687 | 1.5295 | 2.5529 |
| GC_obj | 25 | 0 | expected_lead_mm | 17338 | 104.2376 | 185.3061 |
| GC_obj | 25 | 1 | expected_lead_mm | 13391 | 92.0263 | 172.2085 |
| GC_obj | 25 | 2 | expected_lead_mm | 9687 | 78.3080 | 125.1815 |
| GC_obj | 25 | 0 | expected_length_mm | 17338 | 103.5532 | 160.3961 |
| GC_obj | 25 | 1 | expected_length_mm | 13391 | 156.8537 | 277.1457 |
| GC_obj | 25 | 2 | expected_length_mm | 9687 | 98.4379 | 172.6791 |
| GC_obj | 25 | 0 | expected_speed_ratio | 17088 | 1.3821 | 2.9829 |
| GC_obj | 25 | 1 | expected_speed_ratio | 13391 | 1.1819 | 2.3489 |
| GC_obj | 25 | 2 | expected_speed_ratio | 9160 | 1.0043 | 1.6635 |
| GC_obj | 25 | 0 | label_width_mm | 17338 | 68.3972 | 98.1483 |
| GC_obj | 25 | 1 | label_width_mm | 13391 | 51.3262 | 88.5613 |
| GC_obj | 25 | 2 | label_width_mm | 9687 | 41.5896 | 54.6929 |
| GC_obj | 25 | 0 | n_eff | 17338 | 23.6430 | 58.9522 |
| GC_obj | 25 | 1 | n_eff | 13391 | 12.2772 | 34.5001 |
| GC_obj | 25 | 2 | n_eff | 9687 | 13.4543 | 34.8806 |
| GC_obj | 5 | 0 | expected_lead_mm | 17338 | 100.6659 | 195.7942 |
| GC_obj | 5 | 1 | expected_lead_mm | 13391 | 90.3653 | 169.3772 |
| GC_obj | 5 | 2 | expected_lead_mm | 9687 | 76.4422 | 124.7078 |
| GC_obj | 5 | 0 | expected_length_mm | 17338 | 97.8546 | 173.5851 |
| GC_obj | 5 | 1 | expected_length_mm | 13391 | 172.8557 | 340.2445 |
| GC_obj | 5 | 2 | expected_length_mm | 9687 | 97.6522 | 171.5638 |
| GC_obj | 5 | 0 | expected_speed_ratio | 17088 | 1.3394 | 2.9661 |
| GC_obj | 5 | 1 | expected_speed_ratio | 13391 | 1.3094 | 2.7788 |
| GC_obj | 5 | 2 | expected_speed_ratio | 9160 | 1.0000 | 1.6335 |
| GC_obj | 5 | 0 | label_width_mm | 17338 | 55.3780 | 86.6933 |
| GC_obj | 5 | 1 | label_width_mm | 13391 | 34.6660 | 67.0209 |
| GC_obj | 5 | 2 | label_width_mm | 9687 | 35.3890 | 47.5778 |
| GC_obj | 5 | 0 | n_eff | 17338 | 13.1220 | 36.4475 |
| GC_obj | 5 | 1 | n_eff | 13391 | 4.8974 | 12.6832 |
| GC_obj | 5 | 2 | n_eff | 9687 | 8.5123 | 21.3653 |
| GC_obj | inf | 0 | expected_lead_mm | 17338 | 111.3100 | 186.2801 |
| GC_obj | inf | 1 | expected_lead_mm | 13391 | 92.8451 | 172.4410 |
| GC_obj | inf | 2 | expected_lead_mm | 9687 | 79.5690 | 126.2298 |
| GC_obj | inf | 0 | expected_length_mm | 17338 | 82.6082 | 131.4101 |
| GC_obj | inf | 1 | expected_length_mm | 13391 | 145.3839 | 235.3189 |
| GC_obj | inf | 2 | expected_length_mm | 9687 | 97.9372 | 172.6551 |
| GC_obj | inf | 0 | expected_speed_ratio | 17088 | 1.2087 | 2.3510 |
| GC_obj | inf | 1 | expected_speed_ratio | 13391 | 1.0897 | 2.1277 |
| GC_obj | inf | 2 | expected_speed_ratio | 9160 | 1.0052 | 1.6706 |
| GC_obj | inf | 0 | label_width_mm | 17338 | 78.3338 | 113.8734 |
| GC_obj | inf | 1 | label_width_mm | 13391 | 54.0137 | 92.9437 |
| GC_obj | inf | 2 | label_width_mm | 9687 | 43.3196 | 60.0824 |
| GC_obj | inf | 0 | n_eff | 17338 | 49.0000 | 65.0000 |
| GC_obj | inf | 1 | n_eff | 13391 | 14.0000 | 43.0000 |
| GC_obj | inf | 2 | n_eff | 9687 | 14.0000 | 36.0000 |

## Part P — held-out policy inference (GPU)

| policy | mode | s | Δ | phase | metric | N | p50 | p90 / value |
|---|---|---:|---:|---:|---|---:|---:|---:|
| BC | P1 | — | — | 0 | length_mm | 859 | 76.4526 | 214.6264 |
| BC | P1 | — | — | 1 | length_mm | 822 | 132.7746 | 272.8053 |
| BC | P1 | — | — | 2 | length_mm | 772 | 71.1478 | 181.6428 |
| BC | P1 | — | — | 0 | lead_mm | 859 | 64.4831 | 84.5696 |
| BC | P1 | — | — | 1 | lead_mm | 822 | 79.3538 | 185.7210 |
| BC | P1 | — | — | 2 | lead_mm | 772 | 80.6352 | 140.4111 |
| BC | P1 | — | — | 0 | speed_ratio | 839 | 1.0354 | 1.7456 |
| BC | P1 | — | — | 1 | speed_ratio | 822 | 0.9379 | 1.3433 |
| BC | P1 | — | — | 2 | speed_ratio | 683 | 0.9308 | 1.3302 |
| BC | P1 | — | — | 0 | waypoint0_position_error_mm | 859 | 17.5358 | 46.1406 |
| BC | P1 | — | — | 1 | waypoint0_position_error_mm | 822 | 30.5575 | 62.8537 |
| BC | P1 | — | — | 2 | waypoint0_position_error_mm | 722 | 23.6447 | 44.3961 |
| BC | P1 | — | 1 | 0 | J_mm | 859 | 6.7513 | 16.2957 |
| BC | P1 | — | 1 | 0 | reversal_fraction (valid=859, excluded=0) | 859 | 0.0023 | — |
| BC | P1 | — | 1 | 1 | J_mm | 822 | 8.2930 | 18.8362 |
| BC | P1 | — | 1 | 1 | reversal_fraction (valid=822, excluded=0) | 822 | 0.0000 | — |
| BC | P1 | — | 1 | 2 | J_mm | 762 | 6.1485 | 13.3671 |
| BC | P1 | — | 1 | 2 | reversal_fraction (valid=762, excluded=0) | 762 | 0.0013 | — |
| BC | P1 | — | 4 | 0 | J_mm | 859 | 14.7368 | 38.9226 |
| BC | P1 | — | 4 | 0 | reversal_fraction (valid=859, excluded=0) | 859 | 0.0175 | — |
| BC | P1 | — | 4 | 1 | J_mm | 822 | 18.7199 | 44.9318 |
| BC | P1 | — | 4 | 1 | reversal_fraction (valid=822, excluded=0) | 822 | 0.0061 | — |
| BC | P1 | — | 4 | 2 | J_mm | 732 | 13.9957 | 29.9394 |
| BC | P1 | — | 4 | 2 | reversal_fraction (valid=732, excluded=0) | 732 | 0.0041 | — |
| BC | P2 | 0.5 | — | 0 | same_state_spread_mm | 859 | 0.5308 | 0.8817 |
| BC | P2 | 0.5 | — | 1 | same_state_spread_mm | 822 | 0.6536 | 1.0685 |
| BC | P2 | 0.5 | — | 2 | same_state_spread_mm | 772 | 0.3992 | 0.7604 |
| BC | P2 | 0.5 | — | 0 | sample_chunk_length_mm | 13744 | 76.4814 | 215.4757 |
| BC | P2 | 0.5 | — | 1 | sample_chunk_length_mm | 13152 | 132.6435 | 272.7970 |
| BC | P2 | 0.5 | — | 2 | sample_chunk_length_mm | 12352 | 71.3281 | 181.6528 |
| BC | P2 | 0.5 | — | 0 | sample_speed_ratio | 13424 | 1.0375 | 1.7481 |
| BC | P2 | 0.5 | — | 1 | sample_speed_ratio | 13152 | 0.9371 | 1.3440 |
| BC | P2 | 0.5 | — | 2 | sample_speed_ratio | 10928 | 0.9291 | 1.3336 |
| BC | P2 fresh ε | 0.5 | 1 | 0 | J_mm | 859 | 6.7241 | 16.4938 |
| BC | P2 fresh ε | 0.5 | 1 | 1 | J_mm | 822 | 8.3803 | 18.4799 |
| BC | P2 fresh ε | 0.5 | 1 | 2 | J_mm | 762 | 6.2646 | 13.4286 |
| BC | P2 fresh ε | 0.5 | 4 | 0 | J_mm | 859 | 14.7769 | 39.0730 |
| BC | P2 fresh ε | 0.5 | 4 | 1 | J_mm | 822 | 18.7896 | 45.4980 |
| BC | P2 fresh ε | 0.5 | 4 | 2 | J_mm | 732 | 14.0314 | 29.8755 |
| BC | P2 | 1.0 | — | 0 | same_state_spread_mm | 859 | 1.0448 | 1.6924 |
| BC | P2 | 1.0 | — | 1 | same_state_spread_mm | 822 | 1.3632 | 2.2620 |
| BC | P2 | 1.0 | — | 2 | same_state_spread_mm | 772 | 0.8346 | 1.5446 |
| BC | P2 | 1.0 | — | 0 | sample_chunk_length_mm | 13744 | 76.4142 | 214.4902 |
| BC | P2 | 1.0 | — | 1 | sample_chunk_length_mm | 13152 | 132.5058 | 272.3725 |
| BC | P2 | 1.0 | — | 2 | sample_chunk_length_mm | 12352 | 71.4980 | 181.1292 |
| BC | P2 | 1.0 | — | 0 | sample_speed_ratio | 13424 | 1.0379 | 1.7490 |
| BC | P2 | 1.0 | — | 1 | sample_speed_ratio | 13152 | 0.9360 | 1.3478 |
| BC | P2 | 1.0 | — | 2 | sample_speed_ratio | 10928 | 0.9267 | 1.3354 |
| BC | P2 fresh ε | 1.0 | 1 | 0 | J_mm | 859 | 6.7916 | 16.2440 |
| BC | P2 fresh ε | 1.0 | 1 | 1 | J_mm | 822 | 8.2294 | 19.4611 |
| BC | P2 fresh ε | 1.0 | 1 | 2 | J_mm | 762 | 6.2395 | 13.2209 |
| BC | P2 fresh ε | 1.0 | 4 | 0 | J_mm | 859 | 14.8817 | 38.8003 |
| BC | P2 fresh ε | 1.0 | 4 | 1 | J_mm | 822 | 18.7013 | 45.0116 |
| BC | P2 fresh ε | 1.0 | 4 | 2 | J_mm | 732 | 13.9579 | 29.4412 |
| BC | P3 selected | 0.5 | 1 | 0 | lead_mm | 859 | 64.5129 | 84.4660 |
| BC | P3 selected | 0.5 | 1 | 1 | lead_mm | 822 | 79.3886 | 185.2538 |
| BC | P3 selected | 0.5 | 1 | 2 | lead_mm | 772 | 81.1748 | 141.3968 |
| BC | P3 selected | 0.5 | 1 | 0 | length_mm | 859 | 76.4796 | 214.7030 |
| BC | P3 selected | 0.5 | 1 | 1 | length_mm | 822 | 132.1055 | 270.8707 |
| BC | P3 selected | 0.5 | 1 | 2 | length_mm | 772 | 70.9128 | 180.4305 |
| BC | P3 selected | 0.5 | 1 | 0 | speed_ratio | 839 | 1.0369 | 1.7412 |
| BC | P3 selected | 0.5 | 1 | 1 | speed_ratio | 822 | 0.9350 | 1.3409 |
| BC | P3 selected | 0.5 | 1 | 2 | speed_ratio | 683 | 0.9295 | 1.3294 |
| BC | P3 selected | 0.5 | 1 | 0 | waypoint0_position_error_mm | 859 | 17.6351 | 46.1048 |
| BC | P3 selected | 0.5 | 1 | 1 | waypoint0_position_error_mm | 822 | 30.5276 | 63.1038 |
| BC | P3 selected | 0.5 | 1 | 2 | waypoint0_position_error_mm | 722 | 23.6093 | 44.7269 |
| BC | P3 selected | 0.5 | 1 | 0 | J_mm | 859 | 6.3881 | 15.8555 |
| BC | P3 selected | 0.5 | 1 | 0 | reversal_fraction (valid=859, excluded=0) | 859 | 0.0023 | — |
| BC | P3 selected | 0.5 | 1 | 1 | J_mm | 822 | 7.7469 | 17.8559 |
| BC | P3 selected | 0.5 | 1 | 1 | reversal_fraction (valid=822, excluded=0) | 822 | 0.0000 | — |
| BC | P3 selected | 0.5 | 1 | 2 | J_mm | 762 | 5.8907 | 13.2044 |
| BC | P3 selected | 0.5 | 1 | 2 | reversal_fraction (valid=762, excluded=0) | 762 | 0.0013 | — |
| BC | P3 selected | 0.5 | 4 | 0 | lead_mm | 218 | 63.4798 | 83.5895 |
| BC | P3 selected | 0.5 | 4 | 1 | lead_mm | 207 | 78.5609 | 181.7069 |
| BC | P3 selected | 0.5 | 4 | 2 | lead_mm | 204 | 78.9560 | 141.0740 |
| BC | P3 selected | 0.5 | 4 | 0 | length_mm | 218 | 75.4900 | 205.8786 |
| BC | P3 selected | 0.5 | 4 | 1 | length_mm | 207 | 135.4089 | 266.6918 |
| BC | P3 selected | 0.5 | 4 | 2 | length_mm | 204 | 65.5950 | 178.1190 |
| BC | P3 selected | 0.5 | 4 | 0 | speed_ratio | 213 | 1.0681 | 1.6638 |
| BC | P3 selected | 0.5 | 4 | 1 | speed_ratio | 207 | 0.9137 | 1.3293 |
| BC | P3 selected | 0.5 | 4 | 2 | speed_ratio | 170 | 0.9373 | 1.2991 |
| BC | P3 selected | 0.5 | 4 | 0 | waypoint0_position_error_mm | 218 | 17.4749 | 45.7968 |
| BC | P3 selected | 0.5 | 4 | 1 | waypoint0_position_error_mm | 207 | 32.2572 | 64.1876 |
| BC | P3 selected | 0.5 | 4 | 2 | waypoint0_position_error_mm | 180 | 23.4746 | 42.3167 |
| BC | P3 selected | 0.5 | 4 | 0 | J_mm | 218 | 15.0719 | 37.2224 |
| BC | P3 selected | 0.5 | 4 | 0 | reversal_fraction (valid=218, excluded=0) | 218 | 0.0183 | — |
| BC | P3 selected | 0.5 | 4 | 1 | J_mm | 207 | 17.9636 | 45.1604 |
| BC | P3 selected | 0.5 | 4 | 1 | reversal_fraction (valid=207, excluded=0) | 207 | 0.0097 | — |
| BC | P3 selected | 0.5 | 4 | 2 | J_mm | 183 | 13.4735 | 29.2458 |
| BC | P3 selected | 0.5 | 4 | 2 | reversal_fraction (valid=183, excluded=0) | 183 | 0.0055 | — |
| BC | P3 selected | 1.0 | 1 | 0 | lead_mm | 859 | 64.1982 | 84.4844 |
| BC | P3 selected | 1.0 | 1 | 1 | lead_mm | 822 | 79.7438 | 184.9309 |
| BC | P3 selected | 1.0 | 1 | 2 | lead_mm | 772 | 81.0915 | 143.0224 |
| BC | P3 selected | 1.0 | 1 | 0 | length_mm | 859 | 76.3873 | 212.7083 |
| BC | P3 selected | 1.0 | 1 | 1 | length_mm | 822 | 132.9495 | 269.5782 |
| BC | P3 selected | 1.0 | 1 | 2 | length_mm | 772 | 71.3367 | 179.8892 |
| BC | P3 selected | 1.0 | 1 | 0 | speed_ratio | 839 | 1.0386 | 1.7336 |
| BC | P3 selected | 1.0 | 1 | 1 | speed_ratio | 822 | 0.9354 | 1.3398 |
| BC | P3 selected | 1.0 | 1 | 2 | speed_ratio | 683 | 0.9256 | 1.3293 |
| BC | P3 selected | 1.0 | 1 | 0 | waypoint0_position_error_mm | 859 | 17.5471 | 45.9544 |
| BC | P3 selected | 1.0 | 1 | 1 | waypoint0_position_error_mm | 822 | 30.5184 | 63.6526 |
| BC | P3 selected | 1.0 | 1 | 2 | waypoint0_position_error_mm | 722 | 23.8010 | 44.6342 |
| BC | P3 selected | 1.0 | 1 | 0 | J_mm | 859 | 6.0470 | 15.0800 |
| BC | P3 selected | 1.0 | 1 | 0 | reversal_fraction (valid=859, excluded=0) | 859 | 0.0023 | — |
| BC | P3 selected | 1.0 | 1 | 1 | J_mm | 822 | 7.4324 | 17.0515 |
| BC | P3 selected | 1.0 | 1 | 1 | reversal_fraction (valid=822, excluded=0) | 822 | 0.0000 | — |
| BC | P3 selected | 1.0 | 1 | 2 | J_mm | 762 | 5.6517 | 12.6396 |
| BC | P3 selected | 1.0 | 1 | 2 | reversal_fraction (valid=762, excluded=0) | 762 | 0.0026 | — |
| BC | P3 selected | 1.0 | 4 | 0 | lead_mm | 218 | 63.8464 | 84.1707 |
| BC | P3 selected | 1.0 | 4 | 1 | lead_mm | 207 | 79.6722 | 182.7721 |
| BC | P3 selected | 1.0 | 4 | 2 | lead_mm | 204 | 79.2082 | 140.2800 |
| BC | P3 selected | 1.0 | 4 | 0 | length_mm | 218 | 75.3887 | 203.7066 |
| BC | P3 selected | 1.0 | 4 | 1 | length_mm | 207 | 136.2249 | 265.4583 |
| BC | P3 selected | 1.0 | 4 | 2 | length_mm | 204 | 66.4371 | 177.2401 |
| BC | P3 selected | 1.0 | 4 | 0 | speed_ratio | 213 | 1.0746 | 1.7010 |
| BC | P3 selected | 1.0 | 4 | 1 | speed_ratio | 207 | 0.9188 | 1.3283 |
| BC | P3 selected | 1.0 | 4 | 2 | speed_ratio | 170 | 0.9393 | 1.3075 |
| BC | P3 selected | 1.0 | 4 | 0 | waypoint0_position_error_mm | 218 | 17.3935 | 46.0584 |
| BC | P3 selected | 1.0 | 4 | 1 | waypoint0_position_error_mm | 207 | 32.4760 | 64.1359 |
| BC | P3 selected | 1.0 | 4 | 2 | waypoint0_position_error_mm | 180 | 23.6662 | 41.5707 |
| BC | P3 selected | 1.0 | 4 | 0 | J_mm | 218 | 14.3711 | 36.2217 |
| BC | P3 selected | 1.0 | 4 | 0 | reversal_fraction (valid=218, excluded=0) | 218 | 0.0183 | — |
| BC | P3 selected | 1.0 | 4 | 1 | J_mm | 207 | 16.8572 | 43.2486 |
| BC | P3 selected | 1.0 | 4 | 1 | reversal_fraction (valid=207, excluded=0) | 207 | 0.0097 | — |
| BC | P3 selected | 1.0 | 4 | 2 | J_mm | 183 | 12.7086 | 28.9232 |
| BC | P3 selected | 1.0 | 4 | 2 | reversal_fraction (valid=183, excluded=0) | 183 | 0.0055 | — |
| GC_obj | P1 | — | — | 0 | length_mm | 859 | 67.2480 | 166.5117 |
| GC_obj | P1 | — | — | 1 | length_mm | 822 | 149.9453 | 318.7563 |
| GC_obj | P1 | — | — | 2 | length_mm | 772 | 83.7319 | 179.8617 |
| GC_obj | P1 | — | — | 0 | lead_mm | 859 | 66.2544 | 197.5800 |
| GC_obj | P1 | — | — | 1 | lead_mm | 822 | 71.7172 | 147.8343 |
| GC_obj | P1 | — | — | 2 | lead_mm | 772 | 70.9201 | 121.2993 |
| GC_obj | P1 | — | — | 0 | speed_ratio | 843 | 0.8941 | 2.5204 |
| GC_obj | P1 | — | — | 1 | speed_ratio | 818 | 0.9542 | 1.9147 |
| GC_obj | P1 | — | — | 2 | speed_ratio | 733 | 0.8634 | 1.6115 |
| GC_obj | P1 | — | — | 0 | waypoint0_position_error_mm | 859 | 62.4328 | 164.2275 |
| GC_obj | P1 | — | — | 1 | waypoint0_position_error_mm | 822 | 46.2785 | 89.7500 |
| GC_obj | P1 | — | — | 2 | waypoint0_position_error_mm | 772 | 33.9384 | 66.0907 |
| GC_obj | P1 | — | 1 | 0 | J_mm | 859 | 21.7961 | 51.7544 |
| GC_obj | P1 | — | 1 | 0 | reversal_fraction (valid=859, excluded=0) | 859 | 0.0105 | — |
| GC_obj | P1 | — | 1 | 1 | J_mm | 822 | 21.2546 | 55.0002 |
| GC_obj | P1 | — | 1 | 1 | reversal_fraction (valid=822, excluded=0) | 822 | 0.0061 | — |
| GC_obj | P1 | — | 1 | 2 | J_mm | 762 | 17.8954 | 43.6694 |
| GC_obj | P1 | — | 1 | 2 | reversal_fraction (valid=762, excluded=0) | 762 | 0.0000 | — |
| GC_obj | P1 | — | 4 | 0 | J_mm | 859 | 39.2660 | 83.8136 |
| GC_obj | P1 | — | 4 | 0 | reversal_fraction (valid=859, excluded=0) | 859 | 0.0268 | — |
| GC_obj | P1 | — | 4 | 1 | J_mm | 822 | 39.9198 | 96.5337 |
| GC_obj | P1 | — | 4 | 1 | reversal_fraction (valid=822, excluded=0) | 822 | 0.0122 | — |
| GC_obj | P1 | — | 4 | 2 | J_mm | 732 | 30.5395 | 64.8411 |
| GC_obj | P1 | — | 4 | 2 | reversal_fraction (valid=732, excluded=0) | 732 | 0.0000 | — |
| GC_obj | P2 | 0.5 | — | 0 | same_state_spread_mm | 859 | 10.6268 | 18.9974 |
| GC_obj | P2 | 0.5 | — | 1 | same_state_spread_mm | 822 | 5.1989 | 11.7576 |
| GC_obj | P2 | 0.5 | — | 2 | same_state_spread_mm | 772 | 5.6880 | 8.7934 |
| GC_obj | P2 | 0.5 | — | 0 | sample_chunk_length_mm | 13744 | 68.3227 | 171.3446 |
| GC_obj | P2 | 0.5 | — | 1 | sample_chunk_length_mm | 13152 | 152.0579 | 322.1323 |
| GC_obj | P2 | 0.5 | — | 2 | sample_chunk_length_mm | 12352 | 85.1093 | 181.7339 |
| GC_obj | P2 | 0.5 | — | 0 | sample_speed_ratio | 13488 | 0.9264 | 2.5893 |
| GC_obj | P2 | 0.5 | — | 1 | sample_speed_ratio | 13088 | 0.9618 | 1.9488 |
| GC_obj | P2 | 0.5 | — | 2 | sample_speed_ratio | 11728 | 0.8760 | 1.6506 |
| GC_obj | P2 fresh ε | 0.5 | 1 | 0 | J_mm | 859 | 27.1777 | 60.9892 |
| GC_obj | P2 fresh ε | 0.5 | 1 | 1 | J_mm | 822 | 22.7079 | 62.3475 |
| GC_obj | P2 fresh ε | 0.5 | 1 | 2 | J_mm | 762 | 20.3369 | 46.5527 |
| GC_obj | P2 fresh ε | 0.5 | 4 | 0 | J_mm | 859 | 44.1995 | 88.0808 |
| GC_obj | P2 fresh ε | 0.5 | 4 | 1 | J_mm | 822 | 40.3249 | 101.0799 |
| GC_obj | P2 fresh ε | 0.5 | 4 | 2 | J_mm | 732 | 31.3731 | 67.5633 |
| GC_obj | P2 | 1.0 | — | 0 | same_state_spread_mm | 859 | 26.7372 | 49.4535 |
| GC_obj | P2 | 1.0 | — | 1 | same_state_spread_mm | 822 | 12.0689 | 29.4700 |
| GC_obj | P2 | 1.0 | — | 2 | same_state_spread_mm | 772 | 13.3882 | 20.5418 |
| GC_obj | P2 | 1.0 | — | 0 | sample_chunk_length_mm | 13744 | 71.3848 | 180.9189 |
| GC_obj | P2 | 1.0 | — | 1 | sample_chunk_length_mm | 13152 | 153.5705 | 323.0582 |
| GC_obj | P2 | 1.0 | — | 2 | sample_chunk_length_mm | 12352 | 85.4919 | 182.7637 |
| GC_obj | P2 | 1.0 | — | 0 | sample_speed_ratio | 13488 | 0.9762 | 2.7318 |
| GC_obj | P2 | 1.0 | — | 1 | sample_speed_ratio | 13088 | 0.9646 | 2.0137 |
| GC_obj | P2 | 1.0 | — | 2 | sample_speed_ratio | 11728 | 0.8835 | 1.6775 |
| GC_obj | P2 fresh ε | 1.0 | 1 | 0 | J_mm | 859 | 41.8476 | 96.7703 |
| GC_obj | P2 fresh ε | 1.0 | 1 | 1 | J_mm | 822 | 27.4236 | 68.0894 |
| GC_obj | P2 fresh ε | 1.0 | 1 | 2 | J_mm | 762 | 25.5106 | 57.9554 |
| GC_obj | P2 fresh ε | 1.0 | 4 | 0 | J_mm | 859 | 53.1601 | 117.4906 |
| GC_obj | P2 fresh ε | 1.0 | 4 | 1 | J_mm | 822 | 43.6985 | 105.4536 |
| GC_obj | P2 fresh ε | 1.0 | 4 | 2 | J_mm | 732 | 36.6196 | 72.3581 |
| GC_obj | P3 selected | 0.5 | 1 | 0 | lead_mm | 859 | 65.0779 | 204.1667 |
| GC_obj | P3 selected | 0.5 | 1 | 1 | lead_mm | 822 | 73.1657 | 148.6907 |
| GC_obj | P3 selected | 0.5 | 1 | 2 | lead_mm | 772 | 69.6388 | 119.4669 |
| GC_obj | P3 selected | 0.5 | 1 | 0 | length_mm | 859 | 68.0842 | 169.5531 |
| GC_obj | P3 selected | 0.5 | 1 | 1 | length_mm | 822 | 152.5314 | 316.6097 |
| GC_obj | P3 selected | 0.5 | 1 | 2 | length_mm | 772 | 83.2308 | 182.5376 |
| GC_obj | P3 selected | 0.5 | 1 | 0 | speed_ratio | 843 | 0.8864 | 2.6253 |
| GC_obj | P3 selected | 0.5 | 1 | 1 | speed_ratio | 818 | 0.9493 | 1.9704 |
| GC_obj | P3 selected | 0.5 | 1 | 2 | speed_ratio | 733 | 0.8697 | 1.5925 |
| GC_obj | P3 selected | 0.5 | 1 | 0 | waypoint0_position_error_mm | 859 | 63.1604 | 169.6725 |
| GC_obj | P3 selected | 0.5 | 1 | 1 | waypoint0_position_error_mm | 822 | 45.9969 | 88.1854 |
| GC_obj | P3 selected | 0.5 | 1 | 2 | waypoint0_position_error_mm | 772 | 33.7218 | 65.0265 |
| GC_obj | P3 selected | 0.5 | 1 | 0 | J_mm | 859 | 15.7006 | 40.8582 |
| GC_obj | P3 selected | 0.5 | 1 | 0 | reversal_fraction (valid=859, excluded=0) | 859 | 0.0128 | — |
| GC_obj | P3 selected | 0.5 | 1 | 1 | J_mm | 822 | 16.8257 | 44.6226 |
| GC_obj | P3 selected | 0.5 | 1 | 1 | reversal_fraction (valid=822, excluded=0) | 822 | 0.0036 | — |
| GC_obj | P3 selected | 0.5 | 1 | 2 | J_mm | 762 | 13.3177 | 35.4320 |
| GC_obj | P3 selected | 0.5 | 1 | 2 | reversal_fraction (valid=762, excluded=0) | 762 | 0.0000 | — |
| GC_obj | P3 selected | 0.5 | 4 | 0 | lead_mm | 218 | 66.9453 | 190.1649 |
| GC_obj | P3 selected | 0.5 | 4 | 1 | lead_mm | 207 | 71.9954 | 145.6287 |
| GC_obj | P3 selected | 0.5 | 4 | 2 | lead_mm | 204 | 67.3909 | 117.1508 |
| GC_obj | P3 selected | 0.5 | 4 | 0 | length_mm | 218 | 68.9643 | 139.5047 |
| GC_obj | P3 selected | 0.5 | 4 | 1 | length_mm | 207 | 151.4214 | 304.9225 |
| GC_obj | P3 selected | 0.5 | 4 | 2 | length_mm | 204 | 74.4540 | 183.5567 |
| GC_obj | P3 selected | 0.5 | 4 | 0 | speed_ratio | 214 | 0.9001 | 2.6310 |
| GC_obj | P3 selected | 0.5 | 4 | 1 | speed_ratio | 206 | 0.9252 | 2.0367 |
| GC_obj | P3 selected | 0.5 | 4 | 2 | speed_ratio | 183 | 0.8693 | 1.4885 |
| GC_obj | P3 selected | 0.5 | 4 | 0 | waypoint0_position_error_mm | 218 | 64.9582 | 154.7752 |
| GC_obj | P3 selected | 0.5 | 4 | 1 | waypoint0_position_error_mm | 207 | 48.5030 | 90.2548 |
| GC_obj | P3 selected | 0.5 | 4 | 2 | waypoint0_position_error_mm | 204 | 33.5249 | 62.4069 |
| GC_obj | P3 selected | 0.5 | 4 | 0 | J_mm | 218 | 31.2832 | 69.2237 |
| GC_obj | P3 selected | 0.5 | 4 | 0 | reversal_fraction (valid=218, excluded=0) | 218 | 0.0183 | — |
| GC_obj | P3 selected | 0.5 | 4 | 1 | J_mm | 207 | 32.5789 | 77.3424 |
| GC_obj | P3 selected | 0.5 | 4 | 1 | reversal_fraction (valid=207, excluded=0) | 207 | 0.0145 | — |
| GC_obj | P3 selected | 0.5 | 4 | 2 | J_mm | 183 | 25.3774 | 58.2978 |
| GC_obj | P3 selected | 0.5 | 4 | 2 | reversal_fraction (valid=183, excluded=0) | 183 | 0.0000 | — |
| GC_obj | P3 selected | 1.0 | 1 | 0 | lead_mm | 859 | 66.5494 | 205.9583 |
| GC_obj | P3 selected | 1.0 | 1 | 1 | lead_mm | 822 | 72.1223 | 146.6287 |
| GC_obj | P3 selected | 1.0 | 1 | 2 | lead_mm | 772 | 70.0409 | 118.8745 |
| GC_obj | P3 selected | 1.0 | 1 | 0 | length_mm | 859 | 69.7154 | 168.1169 |
| GC_obj | P3 selected | 1.0 | 1 | 1 | length_mm | 822 | 154.3625 | 313.1577 |
| GC_obj | P3 selected | 1.0 | 1 | 2 | length_mm | 772 | 86.1257 | 183.9231 |
| GC_obj | P3 selected | 1.0 | 1 | 0 | speed_ratio | 843 | 0.9269 | 2.6779 |
| GC_obj | P3 selected | 1.0 | 1 | 1 | speed_ratio | 818 | 0.9457 | 1.9489 |
| GC_obj | P3 selected | 1.0 | 1 | 2 | speed_ratio | 733 | 0.8843 | 1.6382 |
| GC_obj | P3 selected | 1.0 | 1 | 0 | waypoint0_position_error_mm | 859 | 63.4996 | 177.4998 |
| GC_obj | P3 selected | 1.0 | 1 | 1 | waypoint0_position_error_mm | 822 | 46.8867 | 91.6185 |
| GC_obj | P3 selected | 1.0 | 1 | 2 | waypoint0_position_error_mm | 772 | 34.4007 | 66.7902 |
| GC_obj | P3 selected | 1.0 | 1 | 0 | J_mm | 859 | 16.7753 | 36.8300 |
| GC_obj | P3 selected | 1.0 | 1 | 0 | reversal_fraction (valid=859, excluded=0) | 859 | 0.0081 | — |
| GC_obj | P3 selected | 1.0 | 1 | 1 | J_mm | 822 | 16.0301 | 39.2754 |
| GC_obj | P3 selected | 1.0 | 1 | 1 | reversal_fraction (valid=822, excluded=0) | 822 | 0.0036 | — |
| GC_obj | P3 selected | 1.0 | 1 | 2 | J_mm | 762 | 12.7435 | 29.8681 |
| GC_obj | P3 selected | 1.0 | 1 | 2 | reversal_fraction (valid=762, excluded=0) | 762 | 0.0000 | — |
| GC_obj | P3 selected | 1.0 | 4 | 0 | lead_mm | 218 | 65.4867 | 207.1595 |
| GC_obj | P3 selected | 1.0 | 4 | 1 | lead_mm | 207 | 70.6653 | 146.8043 |
| GC_obj | P3 selected | 1.0 | 4 | 2 | lead_mm | 204 | 66.0750 | 114.4732 |
| GC_obj | P3 selected | 1.0 | 4 | 0 | length_mm | 218 | 71.6265 | 136.3583 |
| GC_obj | P3 selected | 1.0 | 4 | 1 | length_mm | 207 | 152.0482 | 302.8795 |
| GC_obj | P3 selected | 1.0 | 4 | 2 | length_mm | 204 | 77.8864 | 177.2614 |
| GC_obj | P3 selected | 1.0 | 4 | 0 | speed_ratio | 214 | 0.9572 | 2.7584 |
| GC_obj | P3 selected | 1.0 | 4 | 1 | speed_ratio | 206 | 0.9243 | 1.9310 |
| GC_obj | P3 selected | 1.0 | 4 | 2 | speed_ratio | 183 | 0.8766 | 1.5072 |
| GC_obj | P3 selected | 1.0 | 4 | 0 | waypoint0_position_error_mm | 218 | 64.4942 | 180.2880 |
| GC_obj | P3 selected | 1.0 | 4 | 1 | waypoint0_position_error_mm | 207 | 47.1915 | 86.2516 |
| GC_obj | P3 selected | 1.0 | 4 | 2 | waypoint0_position_error_mm | 204 | 34.7738 | 65.0535 |
| GC_obj | P3 selected | 1.0 | 4 | 0 | J_mm | 218 | 26.4634 | 59.4725 |
| GC_obj | P3 selected | 1.0 | 4 | 0 | reversal_fraction (valid=218, excluded=0) | 218 | 0.0229 | — |
| GC_obj | P3 selected | 1.0 | 4 | 1 | J_mm | 207 | 29.7124 | 69.3619 |
| GC_obj | P3 selected | 1.0 | 4 | 1 | reversal_fraction (valid=207, excluded=0) | 207 | 0.0097 | — |
| GC_obj | P3 selected | 1.0 | 4 | 2 | J_mm | 183 | 22.1903 | 49.4346 |
| GC_obj | P3 selected | 1.0 | 4 | 2 | reversal_fraction (valid=183, excluded=0) | 183 | 0.0000 | — |

ρ 제외 행/표본 수 (시연 chunk L < 10 mm):

| policy | mode | s | excluded count |
|---|---|---:|---:|
| BC | P1 | — | 59 |
| BC | P2 | 0.5 | 944 |
| BC | P2 | 1.0 | 944 |
| BC | P3 Δ=1 | 0.5 | 59 |
| BC | P3 Δ=4 | 0.5 | 15 |
| BC | P3 Δ=1 | 1.0 | 59 |
| BC | P3 Δ=4 | 1.0 | 15 |
| GC_obj | P1 | — | 59 |
| GC_obj | P2 | 0.5 | 944 |
| GC_obj | P2 | 1.0 | 944 |
| GC_obj | P3 Δ=1 | 0.5 | 59 |
| GC_obj | P3 Δ=4 | 0.5 | 26 |
| GC_obj | P3 Δ=1 | 1.0 | 59 |
| GC_obj | P3 Δ=4 | 1.0 | 26 |

### Figures

![length_by_source.png](</media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_combined_v1/chunk_tempo/length_by_source.png>)
![label_temperature.png](</media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_combined_v1/chunk_tempo/label_temperature.png>)
![replan_jump.png](</media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_combined_v1/chunk_tempo/replan_jump.png>)
![example_trial.png](</media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_combined_v1/chunk_tempo/example_trial.png>)

### Interpretation table (not a gate)

| policy | s | S p50 | P1 J p50 (Δ=1) | single-modal rule | P1 J p50 | P3 J p50 | J reduction | P1 wp0 p50 | P3 wp0 p50 | useful-selection rule |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| BC | 0.5 | 0.5372 | 7.0471 | yes | 7.0471 | 6.6450 | 0.0571 | 23.3755 | 23.3695 | no |
| BC | 1.0 | 1.0922 | 7.0471 | yes | 7.0471 | 6.2895 | 0.1075 | 23.3755 | 23.3621 | no |
| GC_obj | 0.5 | 6.7385 | 20.4601 | yes | 20.4601 | 15.4387 | 0.2454 | 46.0980 | 46.4630 | no |
| GC_obj | 1.0 | 15.6237 | 20.4601 | no | 20.4601 | 15.4771 | 0.2435 | 46.0980 | 46.9571 | no |

기준 문구:

- S p50 < P1 J p50의 절반이면: 정책이 상태마다 거의 단봉입니다. 튐은 상태에 따라 모드가 바뀌어서 생기고, N개 선택으로는 줄이기 어렵습니다. 해결 수단은 라벨(L3)입니다.
- P3이 J를 30% 이상 줄이면서 wp0 오차 증가가 10% 이하이면: 학습 없는 N개 선택이 쓸 만한 후보입니다.

## Stage resources

| part | seconds | max PSS GiB | GPU allocated GiB |
|---|---:|---:|---:|
| Part L | 30.33 | 1.976 | — |
| BC v3 inference | 2.16 | 1.976 | 0.145 |
| GC-obj inference | 2.20 | 1.976 | 0.145 |
| Stage total | 50.33 | 1.976 | — |

### Appendix — implementation notes

- Label arrays were read as NumPy memmaps and processed in bounded row blocks; no labels were regenerated.
- The Δ-aligned jump compares a replanned waypoint to interpolation of the prior chunk at the same absolute row time.
- Noise draws used one shared seed-0 ε tensor for BC and GC-obj.
- The first GPU-free unit run exposed an axis-indexing error in the interpolated jump helper; it was corrected to select valid waypoints within each chunk. The hand-computed regression test passes.
- The runner environment has no pytest or matplotlib; tests use Python unittest and figures use the existing OpenCV runtime, without adding dependencies.
- The first Part L attempt incorrectly required GC-obj translated goal tensors to equal the source GC goals. The check now requires only shared row/weight/energy/candidate arrays to match; a regression test covers translated goals.
- The second Part L attempt expected the same per-row metrics dictionary shape for label sources and computed labels. Label-source excluded-row counts now derive from the corresponding demo-chunk lengths.
- The first policy checkpoint load mapped the display name `BC` to the GC model. The explicit name-to-model mapping now selects the 220-D BC flow and 228-D GC-obj flow; both saved checkpoint dimensions match their summaries.
- The first report-render pass indexed phase keys with integers instead of strings; the lookup was corrected and the report was rendered from the saved stage summary without rerunning analysis.
