"""Experiment-grade planner: adaptive probing, ablations, diagnostics and budgets."""
from dataclasses import dataclass
import time
import numpy as np
from .planner import Config
from .interfaces import vector
from .subspace import Subspace
from .audit import adaptive_subspace, audit_neurons, NoResponse
from .budget import CountedPolicy, BudgetExceeded
from .dynamics import collect_observations, collect_transitions, fit_dynamics
from .control import controllability_matrix
from .research_control import METHODS, options

@dataclass(frozen=True)
class ResearchConfig(Config):
    method: str='combined'
    basis: str='pss'
    difference: str='central'
    epsilon_multipliers: tuple=(1.,2.,4.)
    audit_count: int=0
    audit_keep: int=8
    q_weights: tuple=()
    action_scale: tuple=()
    terminal_weight: float=3.
    shaping_weight: float=0.
    finite_hybrid: bool=True
    random_candidates: int=6
    height_axis: int | None=None
    height_kp: float=1.
    height_ki: float=.1
    height_kd: float=.1
    height_dt: float=1.
    height_integral_limit: float=2.
    query_budget: int=0 # zero means unlimited; committed action is not included
    refit_interval: int=1
    max_model_drift: float=0. # zero disables drift-triggered refit
    strict: bool=False
    max_validation_rmse: float=0. # zero disables the optional model-quality gate
    def __post_init__(self):
        super().__post_init__()
        if self.method not in METHODS or self.basis not in ('pss','random') or self.difference not in ('central','forward'):
            raise ValueError('Unknown method, basis or difference scheme')
        if not self.epsilon_multipliers or min(self.epsilon_multipliers)<=0 or self.audit_count<0 or self.audit_keep<1 or self.query_budget<0 or self.refit_interval<1 or self.max_model_drift<0 or self.max_validation_rmse<0 or self.random_candidates<1:
            raise ValueError('Invalid research budget')
        if self.terminal_weight<0 or self.shaping_weight<0 or self.height_dt<=0 or self.height_integral_limit<0 or any(x<0 for x in (self.height_kp,self.height_ki,self.height_kd)):
            raise ValueError('Invalid controller cost or gain')
        if any(x<=0 for x in self.action_scale) or any(x<0 for x in self.q_weights): raise ValueError('Invalid scales or weights')


def score_rollout(sim,policy,prompt,encode,sub,candidate,cfg,target):
    root=sim.snapshot(); score=raw=0.; length=0
    if hasattr(candidate,'reset'): candidate.reset()
    try:
        obs=sim.observe()
        for t in range(cfg.horizon):
            x=vector(encode(obs)); u=candidate.input(t,x,cfg.radius)
            step=sim.step(policy.action(obs,prompt,sub.lift(u)))
            r=float(step.reward); raw+=cfg.discount**t*r
            shaping=0.
            if cfg.shaping_weight:
                phi=-np.linalg.norm(x-target)
                next_phi=0. if step.done else -np.linalg.norm(vector(encode(step.observation))-target)
                shaping=cfg.shaping_weight*(cfg.discount*next_phi-phi)
            score+=cfg.discount**t*(r+shaping-cfg.intervention_penalty*float(u@u)); length+=1
            obs=step.observation
            if step.done: break
    finally:
        if hasattr(candidate,'reset'): candidate.reset()
        sim.restore(root)
    if not np.isfinite(score): raise ValueError('Nonfinite rollout score')
    return {'score':float(score),'raw_discounted_return':float(raw),'length':length}


class ModelRejected(ValueError): pass


class ResearchPlanner:
    def __init__(self,policy,sim,prompt,encode,target,cfg,seed):
        self.policy=policy if isinstance(policy,CountedPolicy) else CountedPolicy(policy)
        self.sim=sim; self.prompt=prompt; self.encode=encode; self.target=vector(target); self.cfg=cfg
        self.rng=np.random.default_rng(seed); self.cache=None; self.t=0

    def _fit(self,x):
        c=self.cfg; p=self.policy; s=self.sim
        obs=collect_observations(s,p,self.prompt,c.probe_observations)
        diag={}; coords=None
        if c.audit_count:
            audit=audit_neurons(p,obs,self.prompt,count=c.audit_count,epsilon=c.probe_epsilon,rng=self.rng,action_scale=c.action_scale or None)
            coords=audit.indices[:c.audit_keep]; diag['audit']={'indices':audit.indices,'scores':audit.scores,'queries':audit.queries}
        if c.basis=='random':
            ids=np.arange(p.activation_dim) if coords is None else coords
            r=min(c.subspace_rank,len(ids)); basis=np.zeros((p.activation_dim,r)); basis[ids]=np.linalg.qr(self.rng.normal(size=(len(ids),r)),mode='reduced')[0]
            sub=Subspace(basis,np.array([]),float('nan'),0); attempts=[]
        else:
            sub,attempts=adaptive_subspace(p,obs,self.prompt,rank=c.subspace_rank,probes=c.probes,epsilons=[c.probe_epsilon*v for v in c.epsilon_multipliers],rng=self.rng,coordinates=coords,action_scale=c.action_scale or None,difference=c.difference)
        args=dict(steps=c.identification_steps,radius=c.radius,rng=self.rng)
        train=collect_transitions(s,p,self.prompt,self.encode,sub,branches=c.train_branches,**args)
        val=collect_transitions(s,p,self.prompt,self.encode,sub,branches=c.validation_branches,**args)
        model=fit_dynamics(*train,ridge=c.ridge,validation=val)
        diag.update(probe_attempts=attempts,pss_energy_fraction=sub.explained_fraction,singular_values=sub.singular_values,train_rmse=model.train_rmse,validation_rmse=model.validation_rmse,design_rank=model.design_rank,design_condition=model.design_condition,train_samples=len(train[0]),validation_samples=len(val[0]),state_dim=model.A.shape[0],input_dim=model.B.shape[1],controllability_rank=int(np.linalg.matrix_rank(controllability_matrix(model.A,model.B,c.horizon))))
        self.cache=(self.t,x.copy(),sub,model,diag)

    def plan(self):
        c=self.cfg; p=self.policy; s=self.sim; start=time.perf_counter(); before=p.calls
        if c.method=='baseline': return np.zeros(p.activation_dim),{'selected':'baseline','planning_queries':0,'planning_seconds':0.,'candidates':{}}
        root=s.snapshot(); p.limit=before+c.query_budget if c.query_budget else None
        diagnostics={}; scores={}; selected='baseline'; delta=np.zeros(p.activation_dim)
        try:
            x=vector(self.encode(s.observe()),self.target.size)
            if self.cache is None or self.t-self.cache[0]>=c.refit_interval or (c.max_model_drift and np.linalg.norm(x-self.cache[1])>c.max_model_drift):
                self._fit(x)
            fitted_at,_,sub,model,diag=self.cache
            diagnostics.update(diag); diagnostics['model_age']=self.t-fitted_at
            if c.max_validation_rmse and model.validation_rmse>c.max_validation_rmse:
                raise ModelRejected(f'Validation RMSE {model.validation_rmse:.4g} exceeds threshold {c.max_validation_rmse:.4g}')
            candidates,control_diag=options(model,x,self.target,c,self.rng)
            lqr=control_diag.pop('lqr',None); diagnostics.update(control_diag)
            if lqr is not None: diagnostics.update(lqr_residual=lqr.residual,lqr_spectral_radius=lqr.spectral_radius,lqr_iterations=lqr.iterations)
            if len(candidates)==1:
                diagnostics['unavailable_controller']=c.method
                if c.strict: raise RuntimeError(f'No feasible {c.method} candidate')
            for candidate in candidates:
                scores[candidate.name]=score_rollout(s,p,self.prompt,self.encode,sub,candidate,c,self.target)
            best=max(candidates,key=lambda a:scores[a.name]['score']); selected=best.name
            u=best.input(0,x,c.radius); delta=sub.lift(u); diagnostics['first_control']=u
            if hasattr(best,'reset'): best.reset()
        except (NoResponse,BudgetExceeded,ModelRejected) as exc:
            self.cache=None; diagnostics['fallback_reason']=str(exc)
            if isinstance(exc,NoResponse): diagnostics['probe_attempts']=exc.attempts
            if c.strict: raise
        finally:
            p.limit=None; s.restore(root)
        diagnostics.update(selected=selected,candidates=scores,planning_queries=p.calls-before,planning_seconds=time.perf_counter()-start,delta_norm=float(np.linalg.norm(delta)))
        return delta,diagnostics

    def execute(self,delta):
        self.last_action=self.policy.action(self.sim.observe(),self.prompt,delta).copy()
        result=self.sim.step(self.last_action); self.t+=1; return result
