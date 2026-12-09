"""Controller families for controlled ablation experiments."""
from dataclasses import dataclass
import numpy as np
from .interfaces import bounded
from .control import Candidate, make_candidates
from .finite import finite_tracking

METHODS=('baseline','random','pss','lqr','hybrid','finite','pid','combined')

@dataclass(frozen=True)
class FiniteCandidate:
    name: str
    tracking: object
    def input(self,t,x,radius): return bounded(self.tracking.input(t,x),radius)

@dataclass
class HeightCandidate:
    name: str
    direction: np.ndarray
    axis: int
    target: float
    kp: float
    ki: float
    kd: float
    dt: float
    integral_limit: float
    integral: float=0.
    previous: float | None=None
    def reset(self): self.integral=0.; self.previous=None
    def input(self,t,x,radius):
        error=self.target-x[self.axis]
        self.integral=float(np.clip(self.integral+error*self.dt,-self.integral_limit,self.integral_limit))
        derivative=0. if self.previous is None else (error-self.previous)/self.dt
        self.previous=error
        return bounded(self.direction*(self.kp*error+self.ki*self.integral+self.kd*derivative),radius)


def options(model,x,target,cfg,rng):
    c=cfg; n,m=model.B.shape; Q=np.diag(c.q_weights) if c.q_weights else np.eye(n)*c.q
    R=np.eye(m)*c.r
    if Q.shape!=(n,n): raise ValueError('q_weights must match encoded state dimension')
    zero=Candidate('baseline',np.zeros((c.horizon,m)))
    if c.method=='random':
        opts=[zero]
        for i in range(c.random_candidates):
            seq=np.stack([bounded(rng.normal(size=m),1.)*c.radius for _ in range(c.horizon)])
            opts.append(Candidate(f'random-{i}',seq))
        return opts,{}
    opts,diag=make_candidates(model,x,target,horizon=c.horizon,rank=c.option_rank,radius=c.radius,amplitudes=c.amplitudes,Q=Q,R=R)
    if c.method in ('hybrid','combined') and diag.get('lqr') is not None:
        # A distinct target-directed hybrid: principal feedforward plus target LQR.
        # The original hybrid candidates instead track their nominal trajectories.
        lqr_opt=next(o for o in opts if o.name=='lqr')
        for opt in list(opts):
            if opt.name.startswith('principal-'):
                opts.append(Candidate('hybrid-target-'+opt.name,opt.sequence+lqr_opt.sequence,lqr_opt.gain,lqr_opt.reference))
    if c.method in ('finite','combined'):
        track=finite_tracking(model.A,model.B,model.c,np.tile(target,(c.horizon+1,1)),Q,R,Q*c.terminal_weight)
        opts.append(FiniteCandidate('finite',track))
        if c.method=='combined' and c.finite_hybrid:
            for opt in list(opts):
                if not opt.name.startswith('principal-'): continue
                ref=[x.copy()]
                for u in opt.sequence: ref.append(model.predict(ref[-1],u))
                tr=finite_tracking(model.A,model.B,model.c,np.stack(ref),Q,R,Q*c.terminal_weight,opt.sequence)
                opts.append(FiniteCandidate('finite-hybrid-'+opt.name,tr))
    if c.method=='pid' or (c.method=='combined' and c.height_axis is not None):
        axis=c.height_axis
        if axis is None or not 0<=axis<n: raise ValueError('height_axis must index encoded state')
        row=model.B[axis]; norm=np.linalg.norm(row)
        if norm>1e-10:
            opts.append(HeightCandidate('height-pid',row/norm,axis,float(target[axis]),c.height_kp,c.height_ki,c.height_kd,c.height_dt,c.height_integral_limit))
    prefix={'pss':'principal-','lqr':'lqr','hybrid':'hybrid-','finite':'finite','pid':'height-pid'}.get(c.method)
    if prefix: opts=[o for o in opts if o.name=='baseline' or o.name.startswith(prefix)]
    return opts,diag
