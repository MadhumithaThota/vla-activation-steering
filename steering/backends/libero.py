"""LIBERO environment factory with deterministic reset/replay branching."""
import os
import random
import numpy as np
from ..interfaces import Step, vector
from ..replay_sim import ReplaySimulator
from .common import Episode, observation_encoder, target_vector
from .openvla import load_policy


def preprocess(image,crop=True):
    from PIL import Image
    image=image.transpose(Image.Transpose.ROTATE_180)
    if crop:
        w,h=image.size; side=np.sqrt(.9); dx=w*(1-side)/2; dy=h*(1-side)/2
        image=image.crop((round(dx),round(dy),round(w-dx),round(h-dy)))
    return image.resize((224,224),Image.Resampling.BICUBIC)


def libero_action(action):
    a=vector(action,7).copy()
    # OpenVLA LIBERO gripper: [0,1] -> signed command with inverted convention.
    a[-1]=1. if a[-1]<.5 else -1.
    return a


class LiberoFactory:
    def __init__(self,cfg):
        self.cfg=cfg
        from libero.libero import benchmark
        self.suite=benchmark.get_benchmark_dict()[cfg.get('suite','libero_spatial')]()
        self.policy=load_policy(cfg,image_transform=lambda im:preprocess(im,cfg.get('center_crop',True)))
    def episode(self,task_id,seed,initial_id):
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        c=self.cfg; task_id=int(task_id); task=self.suite.get_task(task_id)
        states=self.suite.get_task_init_states(task_id)
        if not 0<=initial_id<len(states): raise ValueError(f'initial_id must be in [0,{len(states)-1}]')
        initial=np.asarray(states[initial_id]).copy()
        env=OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path('bddl_files'),task.problem_folder,task.bddl_file),camera_heights=256,camera_widths=256)
        def reset():
            random.seed(seed); np.random.seed(seed); env.seed(seed); env.reset(); obs=env.set_init_state(initial.copy())
            for _ in range(c.get('warmup',10)):
                obs,_,done,_=env.step([0.,0.,0.,0.,0.,0.,-1.])
                if done: raise RuntimeError('Task terminated during warmup')
            return obs
        def step(action):
            obs,r,done,info=env.step(libero_action(action).tolist())
            # LIBERO's sparse task reward is 1 on success; do not treat timeout as success.
            success=bool(env.check_success()) if callable(getattr(env,'check_success',None)) else bool(r>=1.)
            return Step(obs,float(r),bool(done or success),success)
        try:
            sim=ReplaySimulator(reset,step); sim.restore(sim.snapshot())
            encode=observation_encoder(c.get('state_keys',['robot0_eef_pos','robot0_gripper_qpos']),c.get('state_scale'))
            target=target_vector(c.get('targets',{}).get(str(task_id),c.get('target')),encode,sim.observe())
            return Episode(sim,self.policy,task.language,encode,target,lambda s:bool(s.success),env.close,{'suite':c.get('suite','libero_spatial'),'task':task_id,'initial_id':initial_id,'layer':self.policy.layer_name,'checkpoint_revision':self.policy.checkpoint_revision},lambda obs:np.asarray(obs[c.get('image_key','agentview_image')])[::-1,::-1].copy())
        except BaseException:
            env.close(); raise
