from dataclasses import dataclass
from typing import Callable
import numpy as np
from ..interfaces import vector

@dataclass
class Episode:
    sim: object
    policy: object
    prompt: str
    encode: Callable
    target: np.ndarray | None
    success: Callable # (Step) -> bool
    close: Callable
    metadata: dict
    image: Callable | None=None


def observation_encoder(keys,scale=None):
    if not keys: raise ValueError('state_keys cannot be empty')
    def encode(obs):
        missing=[k for k in keys if k not in obs]
        if missing: raise KeyError(f'Missing state keys {missing}; available: {list(obs)}')
        x=vector(np.concatenate([np.asarray(obs[k],dtype=float).reshape(-1) for k in keys]))
        if scale is not None:
            s=vector(scale,x.size)
            if np.any(s<=0): raise ValueError('state_scale must be positive')
            x=x/s
        return x
    return encode


def target_vector(raw,encode,obs):
    if raw is None: return None
    return vector(raw,encode(obs).size).copy()
