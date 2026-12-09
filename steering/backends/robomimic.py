"""Feed-forward deterministic RoboMimic BC adapter (not a language VLA)."""
import copy
import random
import numpy as np
from ..interfaces import Step
from ..replay_sim import ReplaySimulator
from ..torch_adapter import HookedPolicy
from .common import Episode, observation_encoder, target_vector


def _enabled(cfg,name):
    return bool(getattr(getattr(cfg.algo,name,None),'enabled',False))


class RoboMimicFactory:
    def __init__(self,cfg):
        import torch
        from robomimic.utils import file_utils as F
        self.cfg=cfg; self.F=F
        device=torch.device(cfg.get('device','cpu'))
        # Checkpoints may contain pickled Python objects. Only load trusted files.
        if not cfg.get('trust_checkpoint',False): raise ValueError('Review checkpoint and set trust_checkpoint=true')
        rollout,ckpt=F.policy_from_checkpoint(ckpt_path=cfg['checkpoint'],device=device,verbose=False)
        config,_=F.config_from_checkpoint(ckpt_dict=ckpt)
        if config.algo_name!='bc' or any(_enabled(config,k) for k in ('rnn','transformer','gmm','gaussian','vae')):
            raise ValueError('Only deterministic feed-forward BC checkpoints supported; stateful/stochastic policies need snapshot-aware policy state')
        self.ckpt=ckpt; self.rollout=rollout
        model=rollout.policy.nets
        requested=cfg.get('layer','auto'); site=cfg.get('site','output')
        if requested=='auto':
            layers=[(name,m) for name,m in model.named_modules() if isinstance(m,torch.nn.Linear)]
            if len(layers)<2: raise ValueError('No suitable hidden linear layer; specify layer')
            name,module=layers[-2]
        else: name=requested; module=model.get_submodule(name)
        dim=cfg.get('activation_dim') or getattr(module,'in_features' if site=='input' else 'out_features',None)
        if not dim: raise ValueError('Specify activation_dim for non-linear modules')
        def decode(obs,prompt): return np.asarray(rollout(ob=obs),dtype=float).reshape(-1)
        self.policy=HookedPolicy(model,module,int(dim),decode,tokens=cfg.get('tokens','last'),site=site)
        self.policy.layer_name=name
    def episode(self,task_id,seed,initial_id):
        c=self.cfg; self.rollout.start_episode()
        env,_=self.F.env_from_checkpoint(ckpt_dict=self.ckpt,env_name=c.get('env_name'),render=False,render_offscreen=bool(c.get('render_offscreen',False)),verbose=False)
        close=getattr(env,'close',None) or getattr(getattr(env,'env',None),'close',None) or (lambda:None)
        def seeded_reset():
            random.seed(seed+initial_id); np.random.seed(seed+initial_id); return env.reset()
        try:
            seeded_reset(); initial=copy.deepcopy(env.get_state())
            def reset():
                seeded_reset(); return env.reset_to(copy.deepcopy(initial))
            def step(a):
                obs,r,done,_=env.step(a); success=bool(env.is_success()['task'])
                return Step(obs,float(r),bool(done or success),success)
            sim=ReplaySimulator(reset,step); sim.restore(sim.snapshot())
            encode=observation_encoder(c.get('state_keys',['robot0_eef_pos','robot0_gripper_qpos']),c.get('state_scale'))
            target=target_vector(c.get('targets',{}).get(str(task_id),c.get('target')),encode,sim.observe())
            return Episode(sim,self.policy,str(task_id),encode,target,lambda s:bool(s.success),close,{'task':str(task_id),'initial_id':initial_id,'layer':self.policy.layer_name,'checkpoint':c['checkpoint']},None)
        except BaseException:
            close(); raise
