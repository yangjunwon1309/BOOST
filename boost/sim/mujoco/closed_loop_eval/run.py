"""Evaluate all v2 checkpoints with one GPU process and up to four CPU workers."""

from collections import deque
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np

DT=.04
MAX_TICKS=750
GC_INTERVAL=5


def write_json(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


class Video:
    def __init__(self,path):
        self.path=path
        self.temp=path.with_suffix('.part.mp4')
        self.process=subprocess.Popen([
            'ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
            '-video_size','1280x480','-framerate','25','-i','-','-an',
            '-c:v','libx264','-preset','ultrafast','-threads','1','-pix_fmt','yuv420p',str(self.temp)
        ],stdin=subprocess.PIPE)

    def append(self,images):
        self.process.stdin.write(np.hstack(images).tobytes())

    def close(self,save):
        self.process.stdin.close()
        if self.process.wait()!=0:
            raise RuntimeError('ffmpeg failed to encode episode preview')
        if save:
            self.temp.replace(self.path)


def worker(conn,base,contact):
    try:
        import cv2
        from scipy.spatial.transform import Rotation
        from boost.perception.policy_learning.ik import G1Dex1Model
        from .sim import GRIP_EDGE_RAD,Scene
        cv2.setNumThreads(1)
        scene=Scene(base,contact)
        kin=G1Dex1Model()
        plan=None
        while True:
            job=conn.recv()
            if job is None:
                return
            scene.start(job['initial'])
            started=time.monotonic()
            iterations=0
            fail_run=0
            failures=0
            goals=[]
            q_delta=[]
            flips=0
            prev_ee=None
            previous=np.zeros(7,dtype=np.float32)
            status=None
            video=Video(Path(job['video'])) if job['video'] else None
            try:
                for tick in range(MAX_TICKS):
                    q,ee,jaw,proprio=scene.observe()
                    images=scene.frames()
                    if video:
                        video.append(images)
                    pixels=[cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA) for im in images]
                    gripped=scene.last_command[7]<GRIP_EDGE_RAD
                    decision=job['policy']=='bc' or tick%GC_INTERVAL==0
                    if decision and prev_ee is not None:
                        motion=np.linalg.inv(prev_ee)@ee
                        previous=np.r_[motion[:3,3],Rotation.from_matrix(motion[:3,:3]).as_rotvec(),scene.last_command[7]]
                    conn.send(dict(images=pixels,proprio=proprio,decision=decision,
                                   previous=previous,mprev=prev_ee is not None))
                    outputs=conn.recv()
                    if job['policy']=='bc':
                        command=np.asarray(outputs,dtype=float)
                        endpoint=kin.forward(np.r_[q[:22],np.clip(command[:7],kin.arm_lower,kin.arm_upper)])
                        goals.append(float(np.linalg.norm(ee[:3,3]-endpoint[:3,3])*1000))
                    else:
                        if decision:
                            prev_ee=ee.copy()
                            z=np.asarray(outputs,dtype=float)
                            delta=np.eye(4)
                            delta[:3,:3]=Rotation.from_rotvec(z[3:6]).as_matrix()
                            delta[:3,3]=z[:3]
                            goal=ee@delta
                            goals.append(float(np.linalg.norm(z[:3])*1000))
                            solution=kin.ik_right_arm(q,goal)
                            iterations+=1
                            failures+=int(solution.failed)
                            fail_run=fail_run+1 if solution.failed else 0
                            if fail_run>=10:
                                status='ik_10_consecutive'
                                break
                            fraction=np.arange(1,GC_INTERVAL+1)[:,None]/GC_INTERVAL
                            prev_arm=scene.last_command[:7]
                            plan=np.column_stack((prev_arm+fraction*(solution.q_arm7-prev_arm),np.full(GC_INTERVAL,z[6])))
                        command=plan[tick%GC_INTERVAL]
                    before=scene.last_command.copy()
                    status=scene.step(command)
                    q_delta.append(float(np.max(np.abs(scene.last_command[:7]-before[:7]))))
                    flips+=int(gripped!=(scene.last_command[7]<GRIP_EDGE_RAD))
                    if status is not None:
                        break
                status=status or 'timeout'
                if video:
                    video.close(save=True)
                    video=None
                result={k:job[k] for k in ('policy','checkpoint','mode','video','signature','contact')}
                result.update(trial=job['initial']['trial'],split=job['initial']['split'],
                              pair_id=job['initial']['pair_id'],status=status,steps=len(q_delta),
                              duration_s=len(q_delta)*DT,grasp=scene.grasp,transport=scene.transport,
                              release=status=='success',ik_decisions=iterations,ik_failures=failures,
                              target_motion_mm=goals,command_step_max_rad=q_delta,grip_switches=flips,
                              wall_s=time.monotonic()-started,worker_pid=os.getpid())
                conn.send({'result':result})
            finally:
                if video:
                    try:
                        video.close(save=False)
                    except (BrokenPipeError,RuntimeError):
                        pass
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send({'error':traceback.format_exc()})
    finally:
        conn.close()


def pss_mib(pids):
    total=0
    for pid in pids:
        try:
            for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines():
                if line.startswith('Pss:'):
                    total+=int(line.split()[1])
        except (FileNotFoundError,ProcessLookupError):
            continue
    return total/1024


def configurations(steps):
    return [(kind,step,'mean_shift') for step in steps for kind in ('bc','gc')]+[
        ('bc',25_000,'raw'),('gc',100_000,'raw')
    ]


def case_paths(folder,kind,step,mode,trial):
    name=f'{kind}_{step}_{mode}_{trial}'
    return folder/'episodes'/f'{name}.json',folder/'videos'/f'{name}.mp4'


def run(workers,limit=None,contact='v0'):
    from .inputs import HardCheckError, INPUT, OUTPUT, POLICY, STEPS, preflight_files
    from .policy import Policy
    from .sim import fk_check

    hashes=preflight_files()
    identity=json.loads((OUTPUT/'identity.json').read_text())
    if not identity['passed']:
        raise HardCheckError('The four-row v2 identity gate has not passed')
    if contact not in ('v0','soft'):
        raise ValueError(f'Unknown contact mode: {contact}')
    initials=json.loads((OUTPUT/'initial_conditions.json').read_text())
    base=json.loads((INPUT/'live_base.json').read_text())
    fk=fk_check(initials[0]['q29'])
    write_json(OUTPUT/'fk.json',{'trial':initials[0]['trial'],**fk})
    if not fk['passed']:
        raise HardCheckError(f'MuJoCo to Pinocchio FK exceeds the limits: {fk}')
    print('Hard FK gate',fk,flush=True)
    contact_probe=Scene(base,contact)
    contact_settings=contact_probe.contact_report
    del contact_probe
    write_json(OUTPUT/'contact_settings.json',contact_settings)
    for part in ('episodes','videos'):
        (OUTPUT/part).mkdir(exist_ok=True)
    video_ids={next(i['trial'] for i in initials if i['split']==split) for split in ('train','held_out')}
    signature=hashlib.sha256(json.dumps(
        dict(hashes=hashes,base=base,initials=initials,dt=DT,max_ticks=MAX_TICKS,contact=contact),
        sort_keys=True,
    ).encode()).hexdigest()
    pending=[]
    skipped=0
    for kind,step,mode in configurations(STEPS):
        group=[]
        for initial in initials:
            dst,video=case_paths(OUTPUT,kind,step,mode,initial['trial'])
            if dst.is_file():
                record=json.loads(dst.read_text())
                if record.get('signature')!=signature:
                    raise RuntimeError(f'Episode configuration differs from {dst}')
                if not record.get('video') or Path(record['video']).is_file():
                    skipped+=1
                    continue
            group.append((dst,dict(policy=kind,checkpoint=step,mode=mode,initial=initial,signature=signature,
                                   contact=contact,
                                   video=str(video) if mode=='mean_shift' and initial['trial'] in video_ids else None)))
        if group:
            pending.append(((kind,step,mode),group))
    print(f'Completed {skipped}/160 on disk; running {160-skipped}.',flush=True)
    if not pending:
        return
    Path(OUTPUT/'run_config.json').write_text(json.dumps(dict(base=base,fk=fk,signature=signature,contact=contact,
                                                            nominal_count=160,timestep_s=DT,max_ticks=MAX_TICKS),indent=2)+'\n')
    policy=Policy()
    context=mp.get_context('spawn')
    pool=[]
    completed=0
    peak_pss=0.
    try:
        for _ in range(workers):
            parent,child=context.Pipe()
            process=context.Process(target=worker,args=(child,base,contact))
            process.start()
            child.close()
            pool.append((parent,process))
        for (kind,step,mode),jobs in pending:
            if limit is not None:
                jobs=jobs[:max(0,limit-completed)]
                if not jobs:
                    break
            policy.prepare(kind,step)
            waiting=deque(jobs)
            active={}
            for conn,_ in pool:
                if waiting:
                    active[conn]=waiting.popleft()
                    conn.send(active[conn][1])
            iterations=0
            while active:
                observations=[]
                for conn in list(active):
                    message=conn.recv()
                    if 'error' in message:
                        raise RuntimeError(message['error'])
                    if 'result' not in message:
                        observations.append((conn,message))
                        continue
                    dst,_=active.pop(conn)
                    result=message['result']
                    result.update(peak_group_pss_mib=peak_pss,peak_cuda_reserved_mib=policy.peak_cuda_mib())
                    write_json(dst,result)
                    completed+=1
                    print(f'{completed+skipped}/160 {dst.stem}: {result["status"]} {result["steps"]} ticks {result["wall_s"]:.1f}s',flush=True)
                    if waiting:
                        active[conn]=waiting.popleft()
                        conn.send(active[conn][1])
                if observations:
                    outputs=policy.batch([obs for _,obs in observations],mode)
                    for (conn,_),output in zip(observations,outputs,strict=True):
                        conn.send(output)
                iterations+=1
                if iterations%25==1:
                    peak_pss=max(peak_pss,pss_mib([os.getpid(),*(p.pid for _,p in pool)]))
    finally:
        for conn,process in pool:
            if process.is_alive():
                process.terminate()
            conn.close()
            process.join()
    write_json(OUTPUT/'resources.json',{'peak_group_pss_mib':peak_pss,
                                        'peak_cuda_reserved_mib':policy.peak_cuda_mib()})
