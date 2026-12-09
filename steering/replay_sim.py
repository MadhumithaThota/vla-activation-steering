"""Deterministic reset/replay adapter for simulators lacking complete snapshots."""
import copy
from dataclasses import dataclass
import numpy as np
from .interfaces import Step, vector


def same_observation(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(same_observation(a[k],b[k]) for k in a)
    try:
        aa,bb=np.asarray(a),np.asarray(b)
        if aa.shape!=bb.shape: return False
        if aa.dtype.kind in 'fc' and bb.dtype.kind in 'fc': return bool(np.allclose(aa,bb,rtol=1e-6,atol=1e-7))
        return bool(np.array_equal(aa,bb))
    except (ValueError,TypeError): return False

@dataclass(frozen=True)
class ReplaySnapshot:
    actions: tuple
    observation: object
    done: bool

class ReplaySimulator:
    """reset() must recreate the identical seeded initial state (including warmup).

    Uses reset/replay rather than assuming physics state captures controller,
    wrapper, RNG and task bookkeeping. Rejects observable nondeterminism.
    It is intentionally slow; a validated native snapshot is preferable.
    step_fn(action) must return Step. A successful replay check is necessary,
    not sufficient, evidence that all hidden state is restored.
    """
    def __init__(self,reset,step_fn,compare=same_observation):
        self.reset_fn=reset; self.step_fn=step_fn; self.compare=compare
        self.observation=copy.deepcopy(reset()); self.actions=[]; self.done=False
    def observe(self): return copy.deepcopy(self.observation)
    def snapshot(self): return ReplaySnapshot(tuple(a.copy() for a in self.actions),self.observe(),self.done)
    def restore(self,snapshot):
        self.observation=copy.deepcopy(self.reset_fn()); self.actions=[]; self.done=False
        for action in snapshot.actions: self.step(action)
        if self.done!=snapshot.done or not self.compare(self.observation,snapshot.observation):
            raise RuntimeError('Replay does not reproduce snapshot; simulator is not deterministic enough for branching')
    def step(self,action):
        if self.done: raise RuntimeError('Cannot step a terminated simulator')
        a=vector(action).copy(); s=self.step_fn(a.copy()); self.actions.append(a)
        self.observation=copy.deepcopy(s.observation); self.done=bool(s.done)
        return Step(self.observe(),float(s.reward),self.done,s.success)
