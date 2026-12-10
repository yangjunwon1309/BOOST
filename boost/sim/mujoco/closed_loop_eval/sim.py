"""Kinematic initialization and isolated 25 Hz MuJoCo episode simulation."""

from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from boost.perception.policy_learning.ik import JOINT_NAMES_29, RIGHT_ARM_JOINT_NAMES, G1Dex1Model

REPO = Path(__file__).resolve().parents[4]
SCENE = REPO / 'boost/sim/mujoco/scene_29dof_with_dex1_box_parcel.xml'
CAMERAS = ('head_camera_left', 'right_wrist_camera')
DT = .04
CLOSED_M, OPEN_M = -.020, .0245
STROKE = (OPEN_M - CLOSED_M) / 5.4
GRIP_EDGE_RAD = 2.7
LOCKED_COUNT = 22
CONTACT_SOFT = {
    'condim': 6,
    'friction': [1.5, 0.02, 0.002],
    'solref': [0.02, 1.0],
    'solimp': [0.8, 0.95, 0.003, 0.5, 2.0],
    'margin': 0.002,
}
RIGHT_FINGER_GEOMS = {'right_dex1_finger_pad_1', 'right_dex1_finger_pad_2'}


def hand_transform(data):
    pelvis = data.body('pelvis')
    hand = data.body('right_dex1_base_link')
    base = pelvis.xmat.reshape(3, 3)
    result = np.eye(4)
    result[:3, :3] = base.T @ hand.xmat.reshape(3, 3)
    result[:3, 3] = base.T @ (hand.xpos - pelvis.xpos)
    return result


def fk_check(qpos):
    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)
    for name, value in zip(JOINT_NAMES_29, qpos, strict=True):
        data.joint(name).qpos[0] = value
    mj.mj_kinematics(model, data)
    measured = hand_transform(data)
    expected = G1Dex1Model().forward(np.asarray(qpos))
    pos = np.linalg.norm(measured[:3, 3] - expected[:3, 3]) * 1000
    rot = np.rad2deg(Rotation.from_matrix(measured[:3, :3].T @ expected[:3, :3]).magnitude())
    return {'position_mm': float(pos), 'rotation_deg': float(rot),
            'passed': bool(pos <= 1 and rot <= .5)}


def duplicate_visuals(model):
    """Find repeated opaque draws of the same mesh on the same body."""
    seen=set()
    duplicate=[]
    for i in range(model.ngeom):
        if (model.geom_group[i]>4 or model.geom_type[i]!=mj.mjtGeom.mjGEOM_MESH
                or model.geom_rgba[i,3]!=1):
            continue
        key=(model.geom_bodyid[i],model.geom_dataid[i],model.geom_matid[i],
             model.geom_pos[i].tobytes(),model.geom_quat[i].tobytes(),
             model.geom_size[i].tobytes(),model.geom_rgba[i].tobytes())
        if key in seen:
            duplicate.append(i)
        seen.add(key)
    return duplicate


def view_planes(model, camera):
    """Conservative perspective frustum with extra margin for principal offset."""
    if not np.all(model.cam_sensorsize[camera]>0):
        raise ValueError('Evaluation camera requires calibrated sensor size')
    upper=(model.cam_sensorsize[camera]/2 + abs(model.cam_intrinsic[camera,2:]))/model.cam_intrinsic[camera,:2]
    x,y=upper*1.06
    normals=np.array([[1,0,x],[-1,0,x],[0,1,y],[0,-1,y],[0,0,1]],dtype=float)
    return normals/np.linalg.norm(normals,axis=1)[:,None]


def make_spec(base):
    spec = mj.MjSpec.from_file(str(SCENE))
    pelvis = spec.body('pelvis')
    pelvis.pos = base['pelvis_xyz_m']
    pelvis.quat = base['pelvis_quat_wxyz']
    spec.add_equality(name='eval_pelvis', type=mj.mjtEq.mjEQ_WELD, objtype=mj.mjtObj.mjOBJ_BODY,
                      name1='pelvis', data=[0.]*10+[1., 1.],
                      solref=[.004, 1], solimp=[.999, .9999, .0005, .5, 2])
    for name in JOINT_NAMES_29[:LOCKED_COUNT]:
        spec.add_equality(name=f'eval_lock_{name}', type=mj.mjtEq.mjEQ_JOINT,
                          objtype=mj.mjtObj.mjOBJ_JOINT, name1=name, data=[0.]*12,
                          solref=[.004, 1], solimp=[.999, .9999, .0005, .5, 2])
    gains = yaml.safe_load((REPO/'configs/sim/dreamwaq_g1_mujoco.yaml').read_text())
    for i, name in enumerate(RIGHT_ARM_JOINT_NAMES, LOCKED_COUNT):
        actuator = spec.actuator(name.removesuffix('_joint'))
        actuator.forcerange = actuator.ctrlrange.copy()
        actuator.ctrlrange = [0.,0.]
        actuator.forcelimited = True
        actuator.set_to_position(kp=gains['kps'][i], kv=gains['kds'][i], inheritrange=True)
    for side in ('left','right'):
        actuator = spec.actuator(f'{side}_dex1_motor')
        actuator.forcerange = actuator.ctrlrange.copy()
        actuator.ctrlrange = [0.,0.]
        actuator.forcelimited = True
        actuator.set_to_position(kp=500., kv=8., inheritrange=True)
    return spec


def _geom_contact_values(model, geom_id):
    return {
        'condim': int(model.geom_condim[geom_id]),
        'friction': model.geom_friction[geom_id].tolist(),
        'solref': model.geom_solref[geom_id].tolist(),
        'solimp': model.geom_solimp[geom_id].tolist(),
        'margin': float(model.geom_margin[geom_id]),
    }


def configure_contact(model, contact):
    if contact not in ('v0', 'soft'):
        raise ValueError(f'Unknown contact mode: {contact}')
    cone_before = int(model.opt.cone)
    noslip_before = int(model.opt.noslip_iterations)
    integrator_before = int(model.opt.integrator)
    enableflags_before = int(model.opt.enableflags)
    parcel_body = model.body('parcel_orange').id
    parcel_geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] == parcel_body
                    and model.geom(i).name.startswith('parcel_orange_col')]
    finger_geoms = [model.geom(name).id for name in sorted(RIGHT_FINGER_GEOMS)]
    if len(parcel_geoms) != 24 or len(finger_geoms) != 2:
        raise RuntimeError(f'Expected 24 parcel and two right Dex1 finger collision geoms; '
                           f'found {len(parcel_geoms)} and {len(finger_geoms)}')
    changed = []
    for geom_id in (*parcel_geoms, *finger_geoms):
        name = model.geom(geom_id).name
        before = _geom_contact_values(model, geom_id)
        if contact == 'soft':
            model.geom_condim[geom_id] = CONTACT_SOFT['condim']
            model.geom_friction[geom_id] = CONTACT_SOFT['friction']
            model.geom_solref[geom_id] = CONTACT_SOFT['solref']
            model.geom_solimp[geom_id] = CONTACT_SOFT['solimp']
            model.geom_margin[geom_id] = CONTACT_SOFT['margin']
        after = _geom_contact_values(model, geom_id)
        changed.append({'name': name, 'before': before, 'after': after})
    if contact == 'soft':
        model.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        model.opt.noslip_iterations = 3
        primal_flag = getattr(mj.mjtEnableBit, 'mjENBL_PRIMALNOSLIP', None)
        if primal_flag is None:
            raise RuntimeError('Soft contact with the box sponge flex requires MuJoCo 4.1+ '
                               'for primal NoSlip under the discrete integrator')
        if model.opt.solver not in (mj.mjtSolver.mjSOL_NEWTON, mj.mjtSolver.mjSOL_CG):
            model.opt.solver = mj.mjtSolver.mjSOL_NEWTON
        model.opt.enableflags |= int(primal_flag)
    jaw = model.actuator('right_dex1_motor').id
    parcel = model.body('parcel_orange').id
    return {
        'mode': contact,
        'global': {
            'cone_before': cone_before,
            'cone_after': int(model.opt.cone),
            'noslip_iterations_before': noslip_before,
            'noslip_iterations_after': int(model.opt.noslip_iterations),
            'integrator_before': integrator_before,
            'integrator_after': int(model.opt.integrator),
            'solver': int(model.opt.solver),
            'enableflags_before': enableflags_before,
            'enableflags_after': int(model.opt.enableflags),
            'primal_noslip': bool(contact == 'soft'),
        },
        'parcel_mass_kg': float(model.body_mass[parcel]),
        'parcel_inertia_kg_m2': model.body_inertia[parcel].tolist(),
        'parcel_inertial_pos_m': model.body_ipos[parcel].tolist(),
        'right_dex1_actuator': {
            'name': 'right_dex1_motor',
            'kp': float(model.actuator_gainprm[jaw, 0]),
            'forcerange': model.actuator_forcerange[jaw].tolist(),
            'ctrlrange': model.actuator_ctrlrange[jaw].tolist(),
        },
        'changed_geoms': changed,
    }


class Scene:
    def __init__(self, base, contact='v0'):
        self.model = make_spec(base).compile()
        self.contact_report = configure_contact(self.model, contact)
        self.data = mj.MjData(self.model)
        self.renderer = None
        self.substeps = round(DT/self.model.opt.timestep)
        if abs(DT-self.substeps*self.model.opt.timestep)>1e-10:
            raise ValueError('25 Hz must be an exact multiple of scene timestep')
        self.scene_options = mj.MjvOption()
        self.scene_options.geomgroup[5] = 0
        self.qadr = [self.model.joint(n).qposadr[0] for n in JOINT_NAMES_29]
        self.vadr = [self.model.joint(n).dofadr[0] for n in JOINT_NAMES_29]
        self.eq = [self.model.equality(f'eval_lock_{n}').id for n in JOINT_NAMES_29[:LOCKED_COUNT]]
        self.ctrl = [self.model.actuator(n.removesuffix('_joint')).id for n in RIGHT_ARM_JOINT_NAMES]
        self.jaws = [[self.model.joint(f'{side}_dex1_finger_joint_{i}').qposadr[0] for i in (1,2)]
                     for side in ('left','right')]
        self.jaw_ctrl = [self.model.actuator(f'{side}_dex1_motor').id for side in ('left','right')]
        self.right_jaw_vel = int(self.model.joint('right_dex1_finger_joint_1').dofadr[0])
        self.arm_range = np.stack([self.model.joint(n).range for n in RIGHT_ARM_JOINT_NAMES])
        self.parcel_qadr = int(self.model.joint('parcel_orange_free').qposadr[0])
        self.draw_groups=self.model.geom_group.copy()
        self.render_groups=self.draw_groups.copy()
        self.render_groups[duplicate_visuals(self.model)]=5
        self.mesh_ids=np.flatnonzero((self.model.geom_type==mj.mjtGeom.mjGEOM_MESH)&(self.render_groups<5))
        self.cameras=[self.model.camera(name).id for name in CAMERAS]
        self.planes=[view_planes(self.model,i) for i in self.cameras]

    def start(self, initial):
        m,d = self.model,self.data
        mj.mj_resetData(m,d)
        d.qpos[self.qadr] = initial['q29']
        m.eq_data[self.eq,0] = d.qpos[self.qadr[:LOCKED_COUNT]]-m.qpos0[self.qadr[:LOCKED_COUNT]]
        d.qpos[self.parcel_qadr:self.parcel_qadr+7] = [*initial['parcel_xyz_m'], *initial['parcel_quat_wxyz']]
        self.right_initial = float(initial['gripper_rad'][1])
        self.last_command = np.array([*initial['q29'][LOCKED_COUNT:], self.right_initial])
        for pos, cmd, motor in zip(self.jaws,self.jaw_ctrl,initial['gripper_rad'],strict=True):
            d.qpos[pos] = CLOSED_M+STROKE*np.clip(motor,0,5.4)
            d.ctrl[cmd] = d.qpos[pos[0]]
        d.ctrl[self.ctrl] = self.last_command[:7]
        mj.mj_forward(m,d)
        self.initial_height = d.body('parcel_orange').xipos[2]
        self.grasp = False
        self.transport = False
        self.release_ticks = 0

    def observe(self):
        d=self.data
        arm=d.qpos[self.qadr]
        speed=d.qvel[self.vadr]
        ee=hand_transform(d)
        jaw=float((d.qpos[self.jaws[1][0]]-CLOSED_M)/STROKE)
        jaw_speed=float(d.qvel[self.right_jaw_vel]/STROKE)
        raw=np.r_[arm[LOCKED_COUNT:],speed[LOCKED_COUNT:],arm[12:15],jaw,jaw_speed,ee[:3,3],ee[:3,:2].T.ravel()]
        return arm,ee,jaw,raw.astype(np.float32)

    def frames(self, *, cull=True):
        if self.renderer is None:
            self.renderer=mj.Renderer(self.model,width=640,height=480)
        images=[]
        try:
            for camera,planes in zip(self.cameras,self.planes,strict=True):
                if cull:
                    self.model.geom_group[:]=self.render_groups
                    R=self.data.cam_xmat[camera].reshape(3,3)
                    local=(self.data.geom_xpos[self.mesh_ids]-self.data.cam_xpos[camera])@R
                    local[:,2] *= -1
                    extent=self.model.geom_rbound[self.mesh_ids,None]+.02
                    outside=np.any(local@planes.T < -extent,axis=1)
                    self.model.geom_group[self.mesh_ids[outside]]=5
                self.renderer.update_scene(self.data,camera=camera,scene_option=self.scene_options)
                images.append(self.renderer.render())
        finally:
            self.model.geom_group[:]=self.draw_groups
        return images

    def step(self, command):
        d,m=self.data,self.model
        d.ctrl[self.ctrl] = np.clip(command[:7],self.arm_range[:,0],self.arm_range[:,1])
        d.ctrl[self.jaw_ctrl[1]] = CLOSED_M + STROKE*np.clip(command[7],0,5.4)
        self.last_command=np.r_[d.ctrl[self.ctrl],np.clip(command[7],0,5.4)]
        mj.mj_step(m,d,nstep=self.substeps)
        return self.outcome()

    def outcome(self):
        d=self.data
        parcel=d.body('parcel_orange').xipos
        box=d.body('fixed_open_cardboard_box')
        local=box.xmat.reshape(3,3).T @ (parcel-box.xpos)
        horizontal=abs(local[0])<=.096 and abs(local[1])<=.1145
        jaw=(d.qpos[self.jaws[1][0]]-CLOSED_M)/STROKE
        self.grasp |= bool(self.last_command[7] < GRIP_EDGE_RAD and parcel[2]-self.initial_height>=.03)
        self.transport |= bool(self.grasp and horizontal and local[2]>=.099)
        released=horizontal and .0245<=local[2]<=.099 and jaw>=GRIP_EDGE_RAD and self.last_command[7]>=GRIP_EDGE_RAD
        self.release_ticks = self.release_ticks+1 if released else 0
        if self.release_ticks>=round(1/DT):
            return 'success'
        q=d.qpos[self.qadr[LOCKED_COUNT:]]
        if np.any(q<=self.arm_range[:,0]+.001) or np.any(q>=self.arm_range[:,1]-.001):
            return 'joint_limit'
        floor=d.geom('room_floor_collision')
        if not horizontal and (parcel-floor.xpos)@floor.xmat.reshape(3,3)[:,2]<=.07:
            return 'parcel_drop'
        return None
