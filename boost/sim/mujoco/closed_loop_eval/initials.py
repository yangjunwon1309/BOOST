"""Restore the 16 earliest replay pairs and their original parcel orientations."""

from pathlib import Path
import json
import os

import numpy as np


def write_initial_conditions(data_root):
    # The recorded pairs store only xyz. Reuse the exact tag solve from the
    # companion replay that emitted pairs.json to recover its orientation.
    import sys
    replay_dir = data_root / 'theia_sim_real_check/adaptation'
    sys.path.insert(0, str(replay_dir))
    from build_pairs import Replay, read_trial

    policy = Path(os.environ.get('BOOST_EVAL_INPUT', data_root/'boost_eval_in'))/'policy_v2'
    split = json.loads((policy/'split.json').read_text())
    records = json.loads((replay_dir/'pairs.json').read_text())
    replay = Replay()
    found = {}
    try:
        for row in sorted(records,key=lambda row:(row['trial'],row['elapsed_s'])):
            trial = row['trial']
            if trial in found or row['phase'] not in ('early_open','late_open'):
                continue
            source, phases = read_trial(int(trial.rsplit('_',1)[-1]))
            frame = next(item for item in phases[row['phase']] if item[-1]==row['sequences'])
            result = replay.pair(frame,row['phase'],source)
            if result is None:
                raise ValueError(f"Archived replay could not restore {trial}/{row['id']}")
            recovered = replay.data.joint('parcel_orange_free').qpos.copy()
            if np.max(np.abs(recovered[:3]-row['parcel_xyz_m'])) > 1e-6:
                raise ValueError(f"Archived pose differs from pairs.json in {trial}/{row['id']}")
            partition = ('held_out' if trial in split['held_out_trials'] else 'train'
                         if trial in split['train_trials'] else None)
            if partition is None:
                raise ValueError(f'Trial {trial} is missing from the recorded split')
            found[trial] = {
                'trial': trial, 'split': partition, 'pair_id': row['id'], 'q29': frame[1].tolist(),
                'gripper_rad': frame[2], 'parcel_xyz_m': row['parcel_xyz_m'],
                'parcel_quat_wxyz': recovered[3:].tolist(),
            }
    finally:
        replay.renderer.close()
    if len(found)!=16:
        raise ValueError(f'Expected 16 distinct first open frames, got {len(found)}')
    output = Path(os.environ.get('BOOST_EVAL_OUTPUT', data_root/'boost_sim_eval_v1'))
    output.mkdir(parents=True,exist_ok=True)
    (output/'initial_conditions.json').write_text(json.dumps(list(found.values()),indent=2)+'\n')
    print(f'Restored {len(found)} initial conditions including {sum(row["split"]=="held_out" for row in found.values())} held-out.')


if __name__=='__main__':
    write_initial_conditions(Path(os.environ.get('BOOST_EVAL_DATA','/home/url/data/boost')))
