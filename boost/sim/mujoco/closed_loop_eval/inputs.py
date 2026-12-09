import csv
import hashlib
import json
import os
from pathlib import Path
from subprocess import check_output
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from transformers import AutoModel
from boost.perception.image_graph_theia_t.embedding import _prepare_image, _forward_batch, _read_image_index
from boost.perception.image_graph_theia_t.common import GPU_BATCH_SIZE
from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField, flow_sample

ROOT = Path(os.environ.get('BOOST_EVAL_DATA', '/home/url/data/boost'))
INPUT = Path(os.environ.get('BOOST_EVAL_INPUT', ROOT / 'boost_eval_in'))
OUTPUT = Path(os.environ.get('BOOST_EVAL_OUTPUT', ROOT / 'boost_sim_eval_v1'))
DATA = ROOT / 'path_wrist_experiments/box_parcel_orange'
JPEGTRAN = INPUT / 'preflight_tools/local/usr/bin/jpegtran'
POLICY = INPUT / 'policy_v2'
CAMERAS = ('head', 'right_wrist')
PAIRS = ROOT / 'theia_sim_real_check/adaptation/pairs.json'
STEPS = (25_000, 50_000, 75_000, 100_000)


class HardCheckError(RuntimeError):
    pass


def preflight_files():
    required = [POLICY / p for p in ('norm.npz', 'split.json', 'sim_calib/params.npz')]
    required += [INPUT / 'pca' / f'pca_{c}.npz' for c in CAMERAS]
    required += [INPUT / 'pca/features_mu_sigma.npz', PAIRS]
    required += [POLICY / policy / f'ema_{n}.pt' for policy in ('bc','gc') for n in STEPS]
    available = [p for p in (*required, POLICY / 'data/rows.npz', POLICY / 'sim_data/pair_map.npz') if p.is_file()]
    missing = [str(p) for p in required if p not in available]
    hashes = {}
    for p in available:
        with p.open('rb') as f:
            hashes[str(p)] = hashlib.file_digest(f,'sha256').hexdigest()
    expected = {}
    for marker in ('state.done.json','bc_training.done.json','gc_training.done.json','sim_calib.done.json'):
        path = POLICY / marker
        if path.is_file():
            expected.update({str(POLICY / p): v for p,v in json.loads(path.read_text()).get('outputs',{}).items()})
    state_summary = POLICY / 'data/summary.json'
    if state_summary.is_file():
        for p,v in json.loads(state_summary.read_text()).get('input_hashes',{}).items():
            if Path(p).name == 'split.json':
                expected[str(POLICY / 'split.json')] = v
    expected_pairs = POLICY / 'report.md'
    if expected_pairs.is_file():
        for line in expected_pairs.read_text().splitlines():
            if line.startswith('| pairs.json |'):
                expected[str(PAIRS)] = line.split('|')[3].strip()
    compared={p: hashes[p]==v for p,v in expected.items() if p in hashes}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/'input_hashes.json').write_text(json.dumps({'sha256':hashes,'notebook_hash_match':compared,'missing':missing},indent=2)+'\n')
    if missing or not all(compared.values()):
        raise HardCheckError(f'Input gate failed. Missing: {missing}; differing SHA-256: {[p for p,v in compared.items() if not v]}')
    return hashes

def training_sequences(index, time_ns):
    out = {}
    for camera in CAMERAS:
        frames = [row for row in index if row['camera'] == camera]
        capture = np.array([int(row['capture_monotonic_time_ns']) for row in frames])
        receive = np.array([int(row['receive_monotonic_ns']) for row in frames])
        offset = 0 if camera == 'head' else int((receive-capture).min())
        linked = [row for row, t in zip(frames, capture + offset) if 0 <= time_ns - t <= 100_000_000]
        out[camera] = max(linked, key=lambda r: (int(r['capture_monotonic_time_ns']), int(r['sequence'])))
    return out

def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def read_batch(path, camera, sequence):
    indexed = _read_image_index(path/'images_index.csv')[camera]
    location = next(i for i,row in enumerate(indexed) if row['frame_sequence']==sequence)
    start = location // GPU_BATCH_SIZE * GPU_BATCH_SIZE
    prepared = []
    for row in indexed[start:start+GPU_BATCH_SIZE]:
        image = path / row['image_file']
        payload = (check_output([str(JPEGTRAN),'-rotate','180','-perfect','-copy','all',str(image)])
                   if camera=='head' else image.read_bytes())
        decoded = cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
        temp = _prepare_image(decoded,camera)
        assert temp is not None, image
        prepared.append(temp)
    return prepared, location-start

def main():
    preflight_files()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    pairs = json.loads(PAIRS.read_text())
    with np.load(POLICY/'data/rows.npz') as f:
        rows = {k:f[k] for k in ('states','state_raw','row_times_ns','row_ids','row_trial','trial_names','zhat_raw','mprev')}
    norm = dict(np.load(POLICY/'norm.npz'))
    eye_scales = dict(np.load(INPUT/'pca/features_mu_sigma.npz'))
    # The graph exports the projected mean for each image block in the shared full-graph order.
    means = np.split(eye_scales['mu'],np.cumsum(eye_scales['component_dims'])[:-1])
    pca = {c:dict(np.load(INPUT/'pca'/f'pca_{c}.npz')) for c in CAMERAS}
    pair_rows = np.load(POLICY/'sim_data/pair_map.npz')
    selected = []
    for pair in pairs:
        k=int(pair_rows['row_global'][pair['id']])
        trial=pair['trial']
        assert rows['trial_names'][rows['row_trial'][k]] == trial
        path=DATA/trial
        indexed=training_sequences(read_rows(path/'images_index.csv'), int(rows['row_times_ns'][k]))
        if any(int(indexed[c]['sequence']) != pair['sequences'][c] for c in CAMERAS):
            continue
        selected.append((pair,k,path,indexed))
        if '--all' not in sys.argv:
            break
    assert selected, 'No matching declared frame sequence'
    model = AutoModel.from_pretrained(
        ROOT/'theia_sim_real_check/model', trust_remote_code=True, feature_reduce_method=None,
        use_safetensors=True,
    ).eval().to('cuda')
    result=[]
    vectors=[]
    for pair,k,path,indexed in selected:
        batches = [read_batch(path,c,int(indexed[c]['sequence'])) for c in CAMERAS]
        pooled = np.array([_forward_batch(model, images)[idx] for images,idx in batches],dtype=np.float32)
        projections=[]
        for i, c in enumerate(CAMERAS):
            s=pca[c]
            assert s['components'].shape==(64,768)
            normalized=((pooled[i]-s['mean'])/s['std']).astype(np.float32)
            projections.append((normalized @ s['components'].T).astype(np.float32)-means[[2,4][i]])
        raw=np.r_[*projections,rows['state_raw'][k,128:]].astype(np.float32)
        state=(raw-norm['state_mean'])/norm['state_std']
        delta=np.abs(state-rows['states'][k])
        vectors.append((k,state,rows['states'][k]))
        result.append(dict(pair=pair['id'], trial=pair['trial'],source_row=int(rows['row_ids'][k]), global_row=k,
                           exact_training_sequences={c:int(x['sequence']) for c,x in indexed.items()},
                           camera_state_max_abs=[float(np.max(v)) for v in (delta[:64],delta[64:128])],
                           proprioception_max_abs=float(np.max(delta[128:])),
                           batch_sizes=[len(images) for images,_ in batches],opencv=cv2.__version__,
                           torch=torch.__version__,max_abs=float(delta.max())))
    del model
    def infer(policy,step,features):
        model=ConditionalFlowVectorField(156 if policy=='bc' else 164,8 if policy=='bc' else 7).to('cuda')
        model.load_state_dict(torch.load(POLICY/policy/f'ema_{step}.pt',map_location='cuda',weights_only=True),strict=True)
        model.eval()
        return flow_sample(model,torch.as_tensor(features,dtype=torch.float32,device='cuda'),steps=10).cpu().numpy()
    states=np.asarray([s for _,thor,notebook in vectors for s in (notebook,thor)])
    bc=infer('bc',25000,states)*norm['action_std']+norm['action_mean']
    gc_features=[]
    for k,thor,notebook in vectors:
        prev=int(rows['mprev'][k]); zprev=(rows['zhat_raw'][k]-norm['z_mean'])/norm['z_std'] if prev else np.zeros(7)
        gc_features.extend(np.r_[s,zprev,prev] for s in (notebook,thor))
    gc=infer('gc',100000,np.asarray(gc_features))*norm['z_std']+norm['z_mean']
    # The two policies share the same measured pose per row. Left multiplication
    # by that T_EE preserves the position norm and the relative rotation angle.
    if not (np.isfinite(bc).all() and np.isfinite(gc).all()):
        raise ArithmeticError('Non-finite policy output')
    for i,row in enumerate(result):
        a,b=2*i,2*i+1
        action=np.abs(bc[a]-bc[b]); rel=Rotation.from_rotvec(gc[a,3:6]).inv()*Rotation.from_rotvec(gc[b,3:6])
        row.update(bc_arm_max_abs_rad=float(action[:7].max()),bc_grip_abs_rad=float(action[7]),
                   gc_goal_position_mm=float(1000*np.linalg.norm(gc[a,:3]-gc[b,:3])),
                   gc_goal_rotation_deg=float(np.rad2deg(rel.magnitude())))
    thresholds=dict(max_abs=.05,bc_arm_max_abs_rad=.005,bc_grip_abs_rad=.01,gc_goal_position_mm=1.,gc_goal_rotation_deg=.5)
    payload=dict(rows=result,thresholds=thresholds,passed=all(r[k]<=v for r in result for k,v in thresholds.items()))
    print(json.dumps(payload,indent=2))
    (OUTPUT/'identity.json').write_text(json.dumps(payload,indent=2)+'\n')
    np.savez_compressed(OUTPUT/'identity_states.npz',notebook=states[::2],thor=states[1::2])
    if not payload['passed']:
        raise HardCheckError('State or policy output identity gate failed. See identity.json for row-wise maxima.')

if __name__=='__main__':
    main()
