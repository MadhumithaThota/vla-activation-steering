"""Fit local affine dynamics using simulator transitions and ridge regression."""
from dataclasses import dataclass
import numpy as np
from .interfaces import vector, bounded

@dataclass(frozen=True)
class Dynamics:
    A: np.ndarray
    B: np.ndarray
    c: np.ndarray
    train_rmse: float
    validation_rmse: float
    design_rank: int
    design_condition: float
    def predict(self, x, u):
        return self.A @ vector(x, self.A.shape[0]) + self.B @ vector(u, self.B.shape[1]) + self.c


def fit_dynamics(x, u, y, *, ridge=1e-5, validation=None):
    x, u, y = map(lambda a: np.asarray(a, dtype=float), (x,u,y))
    if x.ndim != 2 or u.ndim != 2 or x.shape != y.shape or len(x) != len(u) or not len(x) or ridge < 0:
        raise ValueError('Invalid transition arrays or ridge')
    if not all(np.all(np.isfinite(z)) for z in (x,u,y)): raise ValueError('Nonfinite transitions')
    z = np.column_stack((x,u)); mean = z.mean(0); ym = y.mean(0)
    zc = z-mean; yc = y-ym
    if ridge:
        # Augmented least squares avoids explicitly forming normal equations.
        coef = np.linalg.lstsq(np.vstack((zc, np.sqrt(ridge)*np.eye(z.shape[1]))),
                               np.vstack((yc, np.zeros((z.shape[1], y.shape[1])))), rcond=None)[0]
    else:
        coef = np.linalg.lstsq(zc,yc,rcond=None)[0]
    n = x.shape[1]; c = ym-mean@coef
    rmse = lambda pred, actual: float(np.sqrt(np.mean((pred-actual)**2)))
    train = rmse(z@coef+c,y)
    val = float('nan')
    if validation is not None:
        xv,uv,yv = validation
        val = rmse(np.column_stack((xv,uv))@coef+c,yv)
    return Dynamics(coef[:n].T,coef[n:].T,c,train,val,int(np.linalg.matrix_rank(zc)),float(np.linalg.cond(zc)))


def collect_transitions(sim, policy, prompt, encode, subspace, *, branches, steps,
                        radius, rng):
    """Explore from the current simulator snapshot, restoring even on errors."""
    if branches < 1 or steps < 1 or radius <= 0: raise ValueError('Invalid exploration budget')
    root = sim.snapshot(); xs=[]; us=[]; ys=[]
    m = subspace.basis.shape[1]
    try:
        for _ in range(branches):
            sim.restore(root)
            obs = sim.observe()
            for _ in range(steps):
                x = vector(encode(obs)).copy()
                # Uniform direction and radius, with occasional zero intervention.
                v = rng.normal(size=m); v /= max(np.linalg.norm(v), 1e-15)
                u = v * radius * rng.uniform(.15, 1.) if rng.random() > .15 else np.zeros(m)
                result = sim.step(policy.action(obs, prompt, subspace.lift(u)))
                xs.append(x); us.append(u); ys.append(vector(encode(result.observation),x.size).copy())
                obs = result.observation
                if result.done: break
    finally:
        sim.restore(root)
    return tuple(np.stack(a) for a in (xs,us,ys))


def collect_observations(sim, policy, prompt, count):
    """Collect nominal observations for response probes, without committing steps."""
    import copy
    if count < 1: raise ValueError('Need at least one observation')
    root=sim.snapshot(); observations=[]
    try:
        obs=sim.observe()
        for i in range(count):
            observations.append(copy.deepcopy(obs))
            if i+1 == count: break
            step=sim.step(policy.action(obs,prompt)); obs=step.observation
            if step.done: break
    finally: sim.restore(root)
    return observations
