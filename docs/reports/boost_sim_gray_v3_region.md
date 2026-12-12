# BOOST gray sim v3 region diagnosis

## 오프라인 점검

| 항목 | 결과 |
|---|---:|
| 기준 행 1 | `path_wrist_experiment_024`, row 10, u=0.10000000, phase 0 |
| 기준 행 2 | `path_wrist_experiment_039`, row 10, u=0.10752688, phase 0 |
| A3 토큰 동일 | pass, exact=true, pool 최대 절대차=0 |
| A4 pool 최대 절대차 (sim 자리) | 0.000001013279 (허용치 0.00001) |
| A4 pool 최대 절대차 (r0 자리) | 0.000000774860 (허용치 0.00001) |
| T_sim 최근접 u p50 | 0.05750165 |
| T_sim margin | 10.70400324 |
| T_r0 최근접 u p50 | 0.13383263 |
| T_r0 margin | 10.90385174 |
| k_half(margin) | 49, threshold=10.80392749 |
| 구역 수 | 49 |
| 평균 attention 지도 cosine(sim, r0) | 0.84646252 |
| 접근량 | 생략, offline parcel pose 없음 |
| offline 자원 제한 | MemoryMax=MemAvailable의 55%, 스레드 1, CUDA 메모리 fraction=0.5 |

## 현재 sim 진단

| 확인 | 결과 |
|---|---|
| 다른 `gc_walk_client` 프로세스 | 없음 |
| sim 프로세스 | 없음 |
| TCP 5591 listener | 없음 |
| 요청 전송 | 없음 |
| A1, A2, live A3/A4 및 그림 | 미실행 |

## 수정 부록

- offline/standalone 로더가 SSD 번들 경로에서 `norm_cmd.npz`와 Theia-base를 찾던 문제를 로컬 `policy_v3/` checkpoint·정규화와 `/home/yjw/data/boost/models/theia-base` 경로로 수정.
- `diag-region` 콘솔 명령과 `--diag-only --diag-kind region` 경로 추가.
- `py_compile`, 런처 `bash -n`, `git diff --check` 통과.

## 사용자 실행 명령

```bash
bash scripts/run_gc_walk_eval.sh client-gray --policy gc_v3 --head-cam-calib auto --diag-only --diag-kind region --label start_f5
# 또는 일반 client 콘솔에서: diag-region --label start_f5
```
