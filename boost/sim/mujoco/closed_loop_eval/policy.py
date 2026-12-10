"""Frozen v2 graph PCA and deterministic BC/GC inference on the single GPU."""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

from boost.perception.image_graph_theia_t.embedding import _forward_batch
from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField
from boost.perception.policy_learning.gc_v2_inference import (
    gc_condition, load_arrays as load_npz, project_camera, sample_flow,
)
from .inputs import CAMERAS, INPUT, POLICY, ROOT, HardCheckError


class Policy:
    def __init__(self):
        torch.set_num_threads(1)
        self.device=torch.device('cuda')
        if not torch.cuda.is_available():
            raise RuntimeError('Thor CUDA is unavailable for the v2 network')
        self.encoder=AutoModel.from_pretrained(
            ROOT/'theia_sim_real_check/model',trust_remote_code=True,
            feature_reduce_method=None,use_safetensors=True,
        ).eval().to(self.device)
        self.norm=load_npz(POLICY/'norm.npz')
        self.calib=load_npz(POLICY/'sim_calib/params.npz')
        self.pca=[load_npz(INPUT/'pca'/f'pca_{cam}.npz') for cam in CAMERAS]
        graph=load_npz(INPUT/'pca/features_mu_sigma.npz')
        self.centers=[np.split(graph['mu'],np.cumsum(graph['component_dims'])[:-1])[i].astype(np.float32)
                      for i in (2,4)]
        self.model=None
        self.loaded=None

    def prepare(self, kind, checkpoint):
        if self.loaded==(kind,checkpoint):
            return
        dims=(156,8) if kind=='bc' else (164,7)
        self.model=ConditionalFlowVectorField(*dims).to(self.device)
        self.model.load_state_dict(torch.load(
            POLICY/kind/f'ema_{checkpoint}.pt',map_location=self.device,weights_only=True
        ),strict=True)
        self.model.eval()
        self.loaded=(kind,checkpoint)

    def batch(self, observations, mode):
        imgs=[im for obs in observations for im in obs['images']]
        pooled=_forward_batch(self.encoder,imgs).astype(np.float32).reshape(len(observations),2,768)
        image_features=[]
        for i,cam in enumerate(CAMERAS):
            features=pooled[:,i,:]
            if mode=='mean_shift':
                features=features+self.calib[f'{cam}_mu_real']-self.calib[f'{cam}_mu_sim']
            image_features.append(project_camera(features,self.pca[i],self.centers[i]))
        raw=np.concatenate((*image_features,np.asarray([o['proprio'] for o in observations])),axis=1)
        states=(raw-self.norm['state_mean'])/self.norm['state_std']
        if not np.all(np.isfinite(states)):
            raise HardCheckError('Non-finite normalized policy observation')
        active=[i for i,o in enumerate(observations) if o['decision']]
        result=[None]*len(observations)
        if not active:
            return result
        states=states[active]
        if self.loaded[0]=='gc':
            previous=np.asarray([observations[i]['previous'] for i in active])
            valid=[observations[i]['mprev'] for i in active]
            states=gc_condition(states,previous,valid,self.norm)
            prefix='z'
        else:
            prefix='action'
        try:
            y=sample_flow(self.model,states,self.norm,self.device,prefix)
        except ValueError as exc:
            raise HardCheckError(f'{self.loaded[0]} {self.loaded[1]}: {exc}') from exc
        for i,values in zip(active,y,strict=True):
            result[i]=values
        return result

    def peak_cuda_mib(self):
        return torch.cuda.max_memory_reserved(self.device)/1024**2
