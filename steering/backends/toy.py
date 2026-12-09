"""Laptop CPU benchmark: point robot and frozen synthetic vision/language policy."""
import numpy as np
from ..toy import PointRobot,FrozenVisualPolicy,PROMPTS,encode
from .common import Episode

class ToyFactory:
    def __init__(self,cfg):
        self.cfg=cfg
        if cfg['name']=='mini':
            from ..mini_vla import load_mini
            self.policy=load_mini(cfg['checkpoint'])
        else: self.policy=FrozenVisualPolicy(cfg.get('policy_seed',5))
    def episode(self,task_id,seed,initial_id):
        prompt={'green':'move to the green marker','blue':'move to the blue marker'}.get(task_id,task_id)
        if prompt not in PROMPTS: raise ValueError('Toy task must be green or blue')
        # initial_id changes the starting position deterministically; seed controls process noise.
        threshold=self.cfg.get('success_distance',.20)
        env=PointRobot(seed,prompt,self.cfg.get('noise',0.),success_distance=threshold)
        if initial_id:
            env.x[:2]+=np.random.default_rng(initial_id).uniform(-.2,.2,2)
        target=np.r_[PROMPTS[prompt],0.,0.]
        return Episode(env,self.policy,prompt,encode,target,lambda s:bool(np.linalg.norm(s.observation['state'][:2]-target[:2])<=threshold),lambda:None,{'task':task_id,'initial_id':initial_id,'noise':env.noise},lambda obs:obs['image'])
