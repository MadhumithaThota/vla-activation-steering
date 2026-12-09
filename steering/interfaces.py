"""Contracts for a frozen policy and a branchable simulator."""
from typing import Any, Protocol
from dataclasses import dataclass
import numpy as np

Array = np.ndarray

@dataclass(frozen=True)
class Step:
    observation: Any
    reward: float
    done: bool = False
    success: bool | None = None

class Policy(Protocol):
    activation_dim: int
    def action(self, observation: Any, prompt: str, delta: Array | None = None) -> Array: ...

class Simulator(Protocol):
    def observe(self) -> Any: ...
    def snapshot(self) -> Any: ...
    def restore(self, snapshot: Any) -> None: ...
    def step(self, action: Array) -> Step: ...


def vector(x, size=None):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or not np.all(np.isfinite(a)) or (size is not None and a.size != size):
        raise ValueError(f"Expected finite vector of length {size}, got {a.shape}")
    return a


def bounded(u, radius):
    u = vector(u)
    norm = np.linalg.norm(u)
    return u * min(1.0, radius / max(norm, 1e-15))
