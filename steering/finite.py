"""Finite-horizon affine LQT via backward dynamic programming (NumPy)."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Tracking:
    gains: np.ndarray
    offsets: np.ndarray
    def input(self, t, x):
        return self.offsets[t] - self.gains[t] @ x


def finite_tracking(A, B, c, reference, Q, R, terminal_Q=None, nominal=None):
    """Minimize sum ||x_t-ref_t||_Q² + ||u_t-nom_t||_R² + terminal cost.

    reference has H+1 rows, nominal has H rows. Affine dynamics are exact in
    this recursion. No input constraints here; caller applies norm bounds.
    """
    A,B,c,reference,Q,R = map(lambda x: np.asarray(x,dtype=float),(A,B,c,reference,Q,R))
    n,m=B.shape; H=len(reference)-1
    F=Q if terminal_Q is None else np.asarray(terminal_Q,dtype=float)
    nominal=np.zeros((H,m)) if nominal is None else np.asarray(nominal,dtype=float)
    if H<1 or reference.shape!=(H+1,n) or nominal.shape!=(H,m) or c.shape!=(n,) or A.shape!=(n,n):
        raise ValueError('Invalid tracking dimensions')
    for M,dim,strict in ((Q,n,False),(F,n,False),(R,m,True)):
        if M.shape!=(dim,dim) or not np.allclose(M,M.T) or (np.linalg.eigvalsh(M).min() <= 0 if strict else np.linalg.eigvalsh(M).min() < -1e-10):
            raise ValueError('Invalid cost matrices')
    P=F.copy(); p=-F@reference[-1]; K=[]; offsets=[]
    for t in range(H-1,-1,-1):
        G=R+B.T@P@B; L=B.T@P@A; z=P@c+p
        g=B.T@z-R@nominal[t]
        k=np.linalg.solve(G,L); offset=-np.linalg.solve(G,g)
        p=-Q@reference[t]+A.T@z+L.T@offset
        P=Q+A.T@P@A-L.T@k; P=(P+P.T)/2
        K.append(k); offsets.append(offset)
    return Tracking(np.stack(K[::-1]),np.stack(offsets[::-1]))
