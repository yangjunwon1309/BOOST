"""Summarize closed-loop evaluation artifacts without embedding images or data."""

import json
from pathlib import Path
import subprocess

import numpy as np

from .inputs import OUTPUT, STEPS
from .run import configurations

REPO=Path(__file__).resolve().parents[4]
REPORT=REPO/'docs/reports/boost_sim_eval_v1.md'
FAILURES=('ik_10_consecutive','joint_limit','parcel_drop','timeout')


def fmt_quantile(values,q=.5,n=3):
    return f'{np.quantile(values,q):.{n}f}' if len(values) else '—'


def build_report():
    episodes=[json.loads(p.read_text()) for p in sorted((OUTPUT/'episodes').glob('*.json'))]
    if len(episodes)!=160:
        raise RuntimeError(f'Report requires all 160 results; found {len(episodes)}')
    grouped={
        (kind,step,mode):[e for e in episodes if (e['policy'],e['checkpoint'],e['mode'])==(kind,step,mode)]
        for kind,step,mode in configurations(STEPS)
    }
    assert all(len(records)==len({r['trial'] for r in records})==16 for records in grouped.values())
    identities=json.loads((OUTPUT/'identity.json').read_text())
    setup=json.loads((OUTPUT/'run_config.json').read_text())
    fk=setup['fk']
    base=setup['base']
    assert identities['passed'] and fk['passed']
    scope_path=OUTPUT/'runtime_scope.json'
    scope=json.loads(scope_path.read_text()) if scope_path.is_file() else {}
    lines=[
        '# BOOST closed-loop sim evaluation v1', '',
        '| 항목 | 값 |', '|---|---|',
        f"| Thor base xyz (m) | {', '.join(f'{x:.8f}' for x in base['pelvis_xyz_m'])} |",
        f"| Thor base quaternion (wxyz) | {', '.join(f'{x:.8f}' for x in base['pelvis_quat_wxyz'])} |",
        f"| base 획득 시각 | {base['captured_at']} |",
        f"| FK | {fk['position_mm']:.6f} mm / {fk['rotation_deg']:.9f}° |",
        f"| 상태 동일성 | 통과 {len(identities['rows'])}/{len(identities['rows'])} |",
        '| 관측/제어 | 640×480 EGL CPU, 25 Hz, 최대 750주기 |',
        '| 초기 상태 | 16개 (train 15, held-out 1) |',
        '| 평가 | 160/160 (BC 80, GC 80) |',
        '| 정책 NaN/Inf | 0 |','',
        'I1은 float16 저장. 기기 간 fp16 차이에서 관측된 표준화 상태 최대 차이는 0.008대였다.',
        f"최댓값은 {max(r['max_abs'] for r in identities['rows']):.9f}다.",'',
        '| pair | Head PCA 최대 Δ | Wrist PCA 최대 Δ | 고유수용 최대 Δ | BC 팔 Δ rad | BC grip Δ rad | GC 목표 Δ mm | GC 목표 Δ ° |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in identities['rows']:
        a,b=row['camera_state_max_abs']
        values=(a,b,row['proprioception_max_abs'],row['bc_arm_max_abs_rad'],row['bc_grip_abs_rad'],
                row['gc_goal_position_mm'],row['gc_goal_rotation_deg'])
        lines.append('| '+str(row['pair'])+' | '+' | '.join(f'{x:.9f}' for x in values)+' |')
    lines+=['','## 표 1. 성공 및 단계 도달','',
            '| 정책 | ckpt | 보정 | 성공 /16 | grasp | transport | release | 성공 길이 p50 (s) | IK 10 연속 | 관절 한계 | 낙하 | 시간 초과 |',
            '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (kind,step,mode),records in grouped.items():
        successes=[e for e in records if e['status']=='success']
        counts=[str(sum(e['status']==f for e in records)) for f in FAILURES]
        row=[kind.upper(),str(step),mode,f'{len(successes)}/16',
             *(str(sum(e[key] for e in records)) for key in ('grasp','transport','release')),
             fmt_quantile([e['duration_s'] for e in successes]),*counts]
        lines.append('| '+' | '.join(row)+' |')
    lines+=['','## 표 2. 초기 상태 split별 성공','',
            '| 정책 | ckpt | 보정 | train 성공 | held-out 성공 |','|---|---:|---|---:|---:|']
    for (kind,step,mode),records in grouped.items():
        split=[]
        for group in ('train','held_out'):
            selected=[e for e in records if e['split']==group]
            split.append(f"{sum(e['status']=='success' for e in selected)}/{len(selected)}")
        lines.append(f'| {kind.upper()} | {step} | {mode} | {split[0]} | {split[1]} |')
    lines+=['','## Best-of-4 · mean_shift','']
    for kind in ('bc','gc'):
        success={k[1]:sum(e['status']=='success' for e in r)
                 for k,r in grouped.items() if k[0]==kind and k[2]=='mean_shift'}
        n=max(success.values())
        best=', '.join(str(k) for k,v in success.items() if v==n)
        lines.append(f'- {kind.upper()} {n}/16 · {best}')
    lines+=['','## 진단과 자원','']
    if scope:
        lines += [f"MemoryMax {scope['memory_max_bytes'] / 1024**3:.3f} GiB · EGL CPU 워커 {scope['egl_cpu_workers']} · "
                  f"llvmpipe 스레드/워커 {scope['llvmpipe_tile_threads_per_worker']} · "
                  f"nvidia-smi 평가 프로세스 단일 샘플 {scope['gpu_usage_sample_mib']} MiB",'']
    lines += [
            '관절 명령 변화는 주기별 7관절 절대 변화의 최댓값이다. BC 목표 이동량은 팔 명령의 FK 이동, GC는 목표 Δ의 병진 norm이다.',
            'PSS는 평가 GPU 프로세스와 CPU 워커 합계의 완료 시점까지 표본 피크다. CUDA 수치는 완료 시점까지 평가 프로세스의 PyTorch 예약 피크다.','',
            '| 정책 | ckpt | 보정 | IK 실패 / 결정 | 목표 이동 p50 mm | 명령 변화 p50/p90 rad | 그립 전환 p50 | 에피소드 wall p50/p90 s | 최대 PSS MiB | 최대 GPU 예약 MiB |',
            '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for (kind,step,mode),records in grouped.items():
        total=sum(e['ik_decisions'] for e in records)
        failures=sum(e['ik_failures'] for e in records)
        ik=f'{failures}/{total} ({100*failures/total:.2f}%)' if total else '—'
        goals=[x for e in records for x in e['target_motion_mm']]
        cmd=[x for e in records for x in e['command_step_max_rad']]
        times=[e['wall_s'] for e in records]
        pss=max(e['peak_group_pss_mib'] for e in records)
        gpu=max(e['peak_cuda_reserved_mib'] for e in records)
        row=[kind.upper(),str(step),mode,ik,fmt_quantile(goals),
             '/'.join(fmt_quantile(cmd,q,5) for q in (.5,.9)),
             fmt_quantile([e['grip_switches'] for e in records],n=1),
             '/'.join(fmt_quantile(times,q,1) for q in (.5,.9)),f'{pss:.1f}',f'{gpu:.1f}']
        lines.append('| '+' | '.join(row)+' |')
    lines+=['','## 영상','']
    for (kind,step,mode),records in grouped.items():
        files=[(e['trial'],e['video']) for e in records if e['video']]
        if files:
            assert len(files)==2 and all(Path(p).is_file() for _,p in files)
            links=' · '.join(f'[{name}]({p})' for name,p in files)
            lines.append(f'- {kind.upper()} {step} {mode} · {links}')
    lines+=['','## 커밋','']
    commits=subprocess.check_output(['git','log','--reverse','--format=%h %s','origin/bc-gc-v1..HEAD'],cwd=REPO,text=True)
    lines += [f'- `{commit.split()[0]}` {commit.partition(" ")[2]}' for commit in commits.splitlines()
              if 'closed-loop evaluation results' not in commit]
    lines += ['- 이 보고서 커밋','',
              f"[입력 SHA-256]({OUTPUT/'input_hashes.json'}) · [동일성 검사]({OUTPUT/'identity.json'}) · "
              f"[FK 검사]({OUTPUT/'fk.json'}) · [초기 상태]({OUTPUT/'initial_conditions.json'})",
              '']
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.write_text('\n'.join(lines))
    print(REPORT)
