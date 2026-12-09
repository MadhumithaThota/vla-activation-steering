"""Action-response principal subspace of the hidden activation intervention."""
from dataclasses import dataclass
import numpy as np
from .interfaces import vector

@dataclass(frozen=True)
class Subspace:
    basis: np.ndarray  # activation_dim x rank; orthonormal columns
    singular_values: np.ndarray
    explained_fraction: float
    queries: int
    def lift(self, u):
        return self.basis @ vector(u, self.basis.shape[1])


def probe_subspace(policy, observations, prompt, *, rank=3, probes=16, epsilon=.08,
                   rng=None, action_scale=None, rtol=1e-6):
    """Stack central-difference action Jacobians on a random orthonormal sketch.

    When probes >= activation_dim, uses every coordinate exactly. Otherwise
    the result is principal only within the sampled sketch. Actions are the
    decoded policy outputs; scale them if their physical units differ.
    """
    if rank < 1 or probes < 1 or epsilon <= 0 or not observations:
        raise ValueError('Need positive rank, probes, epsilon and observations')
    rng = np.random.default_rng() if rng is None else rng
    d = policy.activation_dim
    if d < 1:
        raise ValueError('Invalid activation dimension')
    p = min(probes, d)
    D = np.eye(d) if p == d else np.linalg.qr(rng.standard_normal((d, p)), mode='reduced')[0]
    blocks = []
    for obs in observations:
        cols = []
        for v in D.T:
            plus = vector(policy.action(obs, prompt, epsilon*v))
            minus = vector(policy.action(obs, prompt, -epsilon*v), plus.size)
            derivative = (plus-minus)/(2*epsilon)
            if action_scale is not None:
                scale = vector(action_scale, plus.size)
                if np.any(scale <= 0): raise ValueError('Action scales must be positive')
                derivative = derivative / scale
            cols.append(derivative)
        blocks.append(np.column_stack(cols))
    J = np.vstack(blocks) / np.sqrt(len(blocks))
    _, s, vt = np.linalg.svd(J, full_matrices=False)
    if not s.size or s[0] < 1e-10:
        raise ValueError('No measurable decoded-action response: change layer, epsilon or probe directions')
    r = min(rank, int(np.count_nonzero(s > rtol*s[0])))
    basis = D @ vt[:r].T
    return Subspace(basis, s[:r], float(np.sum(s[:r]**2)/np.sum(s**2)), 2*p*len(blocks))
