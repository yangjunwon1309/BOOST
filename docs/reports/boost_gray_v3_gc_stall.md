# BOOST 진단 — GC가 끝까지 내려가 잡지 못하는 원인

## Part 1 — GC run 로그 분석

| run | checkpoint | cycles/decisions | assist | IK failures | d_now min (s, mm; horiz/vert mm; grip rad) | d_now last 2 s mean mm | d_cmd min (s, mm) | d_cmd last 2 s mean mm | tracking p50/p90 mm | grip min (rad @ s) | grip min − θ rad | grip < θ fraction |
|---|---|---:|---:|---:|---|---:|---|---:|---|---|---:|---:|
| `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/gc_walk_gray/20261213_123817_887033` | `/home/yjw/data/boost/derived/prep_gray_v1/policy_v3/gc_align_v2/ema_10000.pt` | 284/57 | False | 0 | 0.120, 62.683; 48.913/39.202; 5.371634 | 112.453 | 0.200, 77.687 | 113.068 | 10.011/21.586 | 5.323782 @ 8.200 | 0.721292 | 0.000000 |
| `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/gc_walk_gray/20261212_180248_995018` | `/home/yjw/data/boost/derived/prep_gray_v1/policy_v3/gc/ema_100000.pt` | 71/15 | False | 0 | 0.120, 77.387; 64.566/42.661; 5.313042 | 93.291 | 1.200, 92.474 | 98.181 | 11.619/18.215 | 5.147837 @ 0.000 | 0.545347 | 0.000000 |

그림: `/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/gc_v3_stall/20261213_160844/run_20261213_160844.png`

판정 문장:
- 정책 명령이 parcel까지 내려가지 않음
- grip 명령이 한 번도 닫힘 기준을 넘지 않음
- 정책 명령이 parcel까지 내려가지 않음
- grip 명령이 한 번도 닫힘 기준을 넘지 않음

## Part 2 — BC trajectory shadow

K1 held-out rows=30 (phase별 10); action max abs diff orig/align={'orig': 0.0009780973196029663, 'align': 0.0008287429809570312}; tolerance=0.0001; pass=False.
K1 current encoder=cuda:0; head-token abs diff max/p99=0.015625/0.002197265625; nonzero fraction=0.8265753436791383.
K2 report files pass=True; rows=30; json=`/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/gc_v3_stall/k1_k2_20261213_162535/shadow.json`; png=`/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/gc_v3_stall/k1_k2_20261213_162535/shadow.png`.
Head-token cache input SHA256 stored/current=fc998512cd6437e03b0c6d998fcbe6e802e88ca5ed0182ee8245c0079992ede3/fc998512cd6437e03b0c6d998fcbe6e802e88ca5ed0182ee8245c0079992ede3; match=True.
Cache-generation self-check: 8 frames; max FP16 token diff=0.0 (stored verification).
K1 정합성 검사 실패: 같은 real view 재인코딩 토큰과 저장 FP16 토큰이 다르며, 현재 입력 hash는 head_tokens 완료 marker의 입력 hash와 비교해 기록했습니다.
K1 환경/입력 대조: 현재 실행은 torch 2.9.1+cu128, CUDA 12.8, `cuda:0`; 현재와 저장 marker의 head-token 입력 SHA256이 일치합니다. 로컬·번들 Theia weight/config와 remote source 파일 hash도 일치합니다. head-token 생성 marker에는 생성 당시 torch/CUDA/runtime 버전이 없어 세션 간 수치 차이의 더 구체적인 원인은 산출물만으로 특정할 수 없습니다.
실제 BC shadow 기록은 사용자 실행 대기 중.

## 부록 — 구현 오류 수정

- plot backend: Matplotlib이 sim 환경에 없어 OpenCV PNG 그리기로 변경.
- grip threshold key: `grasp_close_threshold_rad`를 번들에 실제 존재하는 `grip_close_threshold_rad`로 수정.
- shadow JSON: `write_json_atomic` import 누락을 수정.
