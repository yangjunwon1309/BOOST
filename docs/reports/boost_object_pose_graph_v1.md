# BOOST object pose graph v1 — P2 checkpoint

## P2 FK diagnostics

Valid rows per link: 35,178. Position residual is FK minus recorded pose, expressed in the recorded wrist frame; vector scatter is `sqrt(sum(std_xyz²))`, with population standard deviation (`ddof=0`). Rotation error is geodesic magnitude; rotation residual scatter is computed from local rotation-vector components.

| Link | Position error p50 / p90 / max (mm) | Rotation error p50 / p90 / max (°) | Local position offset mean (mm) | Local position std xyz (mm) | Position vector scatter / norm std (mm) | Local rotation offset mean (°) | Local rotation std xyz (°) | Rotation vector scatter / norm std (°) | Median gate | Constant offset gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| left_wrist_yaw_link | 7.1113 / 8.3705 / 13.0340 | 1.2869 / 1.6154 / 3.4515 | 5.2542, -4.1580, -1.7593 | 0.8141, 1.6630, 1.4014 | 2.3221 / 0.8461 | 0.7327, 0.6823, -0.6103 | 0.3392, 0.3562, 0.3649 | 0.6125 / 0.2882 | false | false |
| left_dex1_base_link | 47.0995 / 47.9930 / 50.8440 | 1.2869 / 1.6154 / 3.4515 | 46.7472, -4.5970, -2.2562 | 0.8152, 1.8853, 1.6229 | 2.6177 / 0.7118 | 0.7327, 0.6823, -0.6103 | 0.3392, 0.3562, 0.3649 | 0.6125 / 0.2882 | false | false |
| right_wrist_yaw_link | 10.2261 / 13.4805 / 21.8195 | 1.4046 / 2.1739 / 6.8506 | 5.4994, 2.0781, -5.3027 | 3.1656, 5.3038, 3.1548 | 6.9357 / 2.6188 | 0.9542, 0.3415, 0.2647 | 0.6254, 0.7358, 0.7024 | 1.1941 / 0.5597 | false | false |
| right_dex1_base_link | 47.7274 / 51.5411 / 58.2325 | 1.4046 / 2.1739 / 6.8506 | 46.9917, 2.2716, -5.5485 | 3.1670, 5.5142, 3.5069 | 7.2619 / 2.9286 | 0.9542, 0.3415, 0.2647 | 0.6254, 0.7358, 0.7024 | 1.1941 / 0.5597 | false | false |

`data.csv` `wrist_pos/rot` source: measured `latest_robot_q` arm FK with waist and legs locked at identity; teleop command fields are stored separately (`command_wrist_*`).

P5 gate: false. P4–P7 execution count: 0.
