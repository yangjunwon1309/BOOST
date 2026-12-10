"""Record contact parameters and run a two-second no-policy settling check."""

import json
from pathlib import Path

import numpy as np

from .inputs import INPUT, OUTPUT, ROOT
from .run import write_json
from .sim import DT, LOCKED_COUNT, Scene


SUPPORTS = {
    'floor': {'room_floor_collision'},
    'tabletop': {'tabletop'},
    'box': {'box_floor', 'box_wall_left', 'box_wall_right', 'box_wall_front', 'box_wall_rear'},
}


def static_check(base, initial, contact='soft', seconds=2.0):
    scene = Scene(base, contact)
    scene.start(initial)
    model, data = scene.model, scene.data
    parcel_body = model.body('parcel_orange').id
    parcel_geoms = {i for i in range(model.ngeom)
                    if model.geom_bodyid[i] == parcel_body
                    and model.geom(i).name.startswith('parcel_orange_col')}
    supports = {label: {model.geom(name).id for name in names}
                for label, names in SUPPORTS.items()}
    hold = np.r_[initial['q29'][LOCKED_COUNT:], initial['gripper_rad'][1]]
    ticks = round(seconds / DT)
    points = []
    penetration = {label: 0.0 for label in supports}
    finite = True
    completed_ticks = 0
    for _ in range(ticks):
        scene.step(hold)
        completed_ticks += 1
        point = data.body('parcel_orange').xpos.copy()
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                and np.isfinite(data.qacc).all() and np.isfinite(point).all()):
            finite = False
            break
        points.append(point)
        for contact_index in range(data.ncon):
            item = data.contact[contact_index]
            if item.geom1 in parcel_geoms:
                parcel_geom, other_geom = item.geom1, item.geom2
            elif item.geom2 in parcel_geoms:
                parcel_geom, other_geom = item.geom2, item.geom1
            else:
                continue
            del parcel_geom
            depth = max(0.0, -float(item.dist))
            for label, geom_ids in supports.items():
                if other_geom in geom_ids:
                    penetration[label] = max(penetration[label], depth)

    positions = np.asarray(points, dtype=float)
    if len(positions):
        center = np.median(positions, axis=0)
        deviation = np.linalg.norm(positions - center, axis=1)
        p90_mm = float(np.quantile(deviation, .9) * 1000)
        displacement_mm = float(np.linalg.norm(positions[-1] - positions[0]) * 1000)
        start = positions[0].tolist()
        end = positions[-1].tolist()
    else:
        p90_mm = displacement_mm = None
        start = end = None
    return {
        'contact': contact,
        'trial': initial['trial'],
        'duration_requested_s': float(seconds),
        'duration_simulated_s': completed_ticks * DT,
        'policy_enabled': False,
        'arm_and_gripper_setpoints_held': True,
        'sample_count_at_25hz': len(points),
        'finite_state': finite,
        'diverged_nan_or_inf': not finite,
        'parcel_body_origin_start_m': start,
        'parcel_body_origin_end_m': end,
        'parcel_displacement_over_2s_mm': displacement_mm,
        'parcel_position_jitter_p90_mm': p90_mm,
        'jitter_definition': 'p90 of parcel body-origin distance from the component-wise median across 25 Hz samples',
        'maximum_contact_penetration_mm': {key: value * 1000 for key, value in penetration.items()},
    }


def main(contact='soft', seconds=2.0):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    initial_path = OUTPUT / 'initial_conditions.json'
    if not initial_path.is_file():
        initial_path = ROOT / 'contact_v0/initial_conditions.json'
    initials = json.loads(initial_path.read_text())
    initial = initials[0]
    run_config = initial_path.parent / 'run_config.json'
    if run_config.is_file():
        base = json.loads(run_config.read_text())['base']
    else:
        base = json.loads((INPUT / 'live_base.json').read_text())
    scene = Scene(base, contact)
    write_json(OUTPUT / 'contact_settings.json', scene.contact_report)
    del scene
    result = static_check(base, initial, contact, seconds)
    write_json(OUTPUT / 'contact_static_check.json', result)
    print(json.dumps(result, indent=2))
    print(f"Saved {OUTPUT/'contact_settings.json'} and {OUTPUT/'contact_static_check.json'}")
