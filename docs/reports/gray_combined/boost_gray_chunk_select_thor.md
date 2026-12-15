# GC-obj chunk 연속성 선택 · Thor 점검

2026-12-15에 Thor에서 GC-obj combined v3의 100k EMA 체크포인트를 검사했다. `--chunk-select continuity`는 50 Hz waypoint 확인을 사용하는 GC v3 raw track에서 동작한다. 기본값은 `off`다.

연속성 선택을 켜면 초기값이 0인 기준 chunk 1개와 가우시안 노이즈 크기 1.0의 후보 16개를 한 배치로 계산한다. 최초 결정에서는 기준 chunk에 가장 가까운 후보를 고른다. 이후에는 실행기가 마지막으로 수락한 chunk의 Dex1 pad 위치를 새 관측 시각에 맞춰 보간하고, 겹치는 waypoint의 평균 위치 오차가 최소인 후보를 고른다. 세션 변경이나 복구 재개 시 기준 chunk를 초기화한다. 파지 복구, waypoint 선택, IK의 기존 판정 규칙을 사용한다.

## 시험

CPU에서 **87개 시험을 통과했다**. 손계산과 노트북 진단식, 중첩 경계, 옵션 유효성, 기본 추론 회귀, 선택 결과의 실행기 전달, IK 실패 시 기준 유지, 세션 변경 시 초기화를 확인했다. 기존 track rate, chunk executor, raw, 파지 복구, parcel 이동 복구, 에피소드 기록 시험을 함께 실행했다.

## 오프라인 점검

`--check-artifacts`에서 동일한 100k 체크포인트로 기존 단일 출력과 17개 배치 출력을 검사했다. 160 ms 간격의 연속성 경로를 100회 반복했다.

```text
[GC_V3] features=(192,), output=(5, 10), finite=True
[chunk-select] batch=(17, 5, 10), output=(5, 10), finite=True, mode=first, overlap_k=[]
[chunk-select] batch=(17, 5, 10), output=(5, 10), finite=True, mode=continuity, overlap_k=[0, 1, 2, 3]
[chunk-select] 100 batches and selections: p50=11.452 ms, p95=12.229 ms
```

17개 Flow 출력과 선택 계산의 **p95는 12.229 ms**로, 실기 CLI 제공 기준인 50 ms를 통과했다. 이 수치는 시각 인코딩, IK, PATH 발행을 제외한 오프라인 계측이다. 실기에서의 성공률과 움직임은 별도 시연에서 확인한다.
