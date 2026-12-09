"""Coordinate response audit and adaptive principal-subspace identification."""
from dataclasses import dataclass
import numpy as np
from .interfaces import vector
from .subspace import Subspace

@dataclass(frozen=True)
class Audit:
    indices: np.ndarray
    scores: np.ndarray
    queries: int


def audit_neurons(policy, observations, prompt, *, count, epsilon, rng, action_scale=None):
    """Rank sampled coordinates by RMS central-difference action sensitivity.

    This is an independent heuristic, not CTRL-STEER's learned neuron selector.
    """
    d=policy.activation_dim
    if count<1 or epsilon<=0 or not observations: raise ValueError('Invalid audit budget')
    ids=np.sort(rng.choice(d,min(count,d),replace=False)); scores=[]
    for j in ids:
        delta=np.zeros(d); delta[j]=epsilon; energy=0.
        for obs in observations:
            a=vector(policy.action(obs,prompt,delta)); b=vector(policy.action(obs,prompt,-delta),a.size)
            response=(a-b)/(2*epsilon)
            if action_scale is not None:
                scale=vector(action_scale,a.size)
                if np.any(scale<=0): raise ValueError('Invalid action scale')
                response/=scale
            energy+=response@response
        scores.append(np.sqrt(energy/len(observations)))
    scores=np.asarray(scores); order=np.argsort(-scores,kind='stable')
    return Audit(ids[order],scores[order],2*len(ids)*len(observations))


class NoResponse(ValueError):
    def __init__(self,attempts):
        self.attempts=attempts
        super().__init__('No measurable action response at any configured probe magnitude')


def adaptive_subspace(policy, observations, prompt, *, rank, probes, epsilons, rng,
                      coordinates=None, action_scale=None, difference='central', rtol=1e-6):
    """Use the same orthonormal sketch for all epsilon attempts; log zero responses.

    Forward and central finite differences supported. No artificial noise is
    injected into a zero Gramian. For quantized actions increase epsilon or
    select a different intervention layer.
    """
    d=policy.activation_dim
    ids=np.arange(d) if coordinates is None else np.asarray(coordinates,dtype=int)
    if not len(ids) or len(np.unique(ids))!=len(ids) or np.any(ids<0) or np.any(ids>=d): raise ValueError('Invalid coordinate mask')
    if min(rank,probes)<1 or not observations or difference not in ('central','forward'): raise ValueError('Invalid probe configuration')
    p=min(probes,len(ids)); D=np.zeros((d,p))
    D[ids]=np.eye(len(ids)) if p==len(ids) else np.linalg.qr(rng.normal(size=(len(ids),p)),mode='reduced')[0]
    attempts=[]; queries=0
    for eps in epsilons:
        if eps<=0: raise ValueError('Probe epsilon must be positive')
        blocks=[]
        for obs in observations:
            base=vector(policy.action(obs,prompt)) if difference=='forward' else None
            queries+=int(base is not None); cols=[]
            for v in D.T:
                a=vector(policy.action(obs,prompt,eps*v)); queries+=1
                b=base if base is not None else vector(policy.action(obs,prompt,-eps*v),a.size)
                queries+=int(base is None)
                response=(a-b)/(eps if base is not None else 2*eps)
                if action_scale is not None:
                    scale=vector(action_scale,a.size)
                    if np.any(scale<=0): raise ValueError('Invalid action scale')
                    response/=scale
                cols.append(response)
            blocks.append(np.column_stack(cols))
        J=np.vstack(blocks)/np.sqrt(len(blocks)); _,s,vt=np.linalg.svd(J,full_matrices=False)
        attempts.append({'epsilon':float(eps),'response_norm':float(np.linalg.norm(J)), 'queries_so_far':queries})
        if len(s) and s[0]>1e-10:
            r=min(rank,int(np.count_nonzero(s>rtol*s[0])))
            return Subspace(D@vt[:r].T,s[:r],float(np.sum(s[:r]**2)/np.sum(s**2)),queries),attempts
    raise NoResponse(attempts)
