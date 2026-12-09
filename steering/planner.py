"""Receding-horizon activation steering with simulator branching."""
from dataclasses import dataclass, field
from typing import Callable
import numpy as np
from .interfaces import vector
from .subspace import probe_subspace
from .dynamics import collect_observations, collect_transitions, fit_dynamics
from .control import make_candidates, controllability_matrix

@dataclass(frozen=True)
class Config:
    probes: int=16
    subspace_rank: int=3
    probe_epsilon: float=.12
    probe_observations: int=3
    train_branches: int=16
    validation_branches: int=5
    identification_steps: int=8
    radius: float=1.5
    ridge: float=1e-5
    horizon: int=8
    option_rank: int=3
    amplitudes: tuple=(.5,1.,2.)
    discount: float=.98
    intervention_penalty: float=0.
    q: float=1.
    r: float=.15
    def __post_init__(self):
        ints=(self.probes,self.subspace_rank,self.probe_observations,self.train_branches,self.validation_branches,self.identification_steps,self.horizon,self.option_rank)
        if min(ints)<1 or min(self.radius,self.probe_epsilon,self.q,self.r)<=0 or not 0<self.discount<=1 or self.ridge<0 or self.intervention_penalty<0 or not self.amplitudes or min(self.amplitudes)<=0:
            raise ValueError('Invalid planner configuration')

@dataclass
class Plan:
    selected: str
    scores: dict
    first_control: np.ndarray
    first_delta: np.ndarray
    subspace: object
    model: object
    diagnostics: dict


def rollout(sim,policy,prompt,encode,subspace,candidate,cfg):
    """Score discounted simulator rewards from the current state; restore on exit."""
    root=sim.snapshot(); total=0.
    try:
        obs=sim.observe()
        for t in range(cfg.horizon):
            u=candidate.input(t,vector(encode(obs)),cfg.radius)
            step=sim.step(policy.action(obs,prompt,subspace.lift(u)))
            total+=cfg.discount**t*(float(step.reward)-cfg.intervention_penalty*float(u@u))
            obs=step.observation
            if step.done: break
    finally: sim.restore(root)
    if not np.isfinite(total): raise ValueError('Nonfinite simulator return')
    return total

class SteeringPlanner:
    def __init__(self,policy,sim,prompt,encode:Callable,target,config=None,seed=0,*,Q=None,R=None,action_scale=None):
        self.policy=policy; self.sim=sim; self.prompt=prompt; self.encode=encode
        self.target=vector(target).copy(); self.cfg=config or Config(); self.rng=np.random.default_rng(seed)
        self.Q=Q; self.R=R; self.action_scale=action_scale

    def plan(self):
        c=self.cfg; p=self.policy; s=self.sim; prompt=self.prompt; encode=self.encode
        root=s.snapshot()
        try:
            obs=s.observe(); x0=vector(encode(obs),self.target.size).copy()
            observations=collect_observations(s,p,prompt,c.probe_observations)
            sub=probe_subspace(p,observations,prompt,rank=c.subspace_rank,probes=c.probes,epsilon=c.probe_epsilon,rng=self.rng,action_scale=self.action_scale)
            kwargs=dict(steps=c.identification_steps,radius=c.radius,rng=self.rng)
            train=collect_transitions(s,p,prompt,encode,sub,branches=c.train_branches,**kwargs)
            val=collect_transitions(s,p,prompt,encode,sub,branches=c.validation_branches,**kwargs)
            model=fit_dynamics(*train,ridge=c.ridge,validation=val)
            n,m=model.B.shape
            Q=np.eye(n)*c.q if self.Q is None else self.Q
            R=np.eye(m)*c.r if self.R is None else self.R
            candidates,diag=make_candidates(model,x0,self.target,horizon=c.horizon,rank=c.option_rank,radius=c.radius,amplitudes=c.amplitudes,Q=Q,R=R)
            scores={candidate.name:rollout(s,p,prompt,encode,sub,candidate,c) for candidate in candidates}
            # Baseline is first, so exact ties choose no intervention.
            best=max(candidates,key=lambda candidate:scores[candidate.name])
            u=best.input(0,x0,c.radius)
            diag.update(controllability_rank=int(np.linalg.matrix_rank(controllability_matrix(model.A,model.B,c.horizon))),state_dim=n,input_dim=m,train_samples=len(train[0]),validation_samples=len(val[0]))
            return Plan(best.name,scores,u,sub.lift(u),sub,model,diag)
        finally: s.restore(root)

    def execute(self,plan):
        """Commit one action only. Call plan() again before the next action."""
        obs=self.sim.observe()
        return self.sim.step(self.policy.action(obs,self.prompt,plan.first_delta))
