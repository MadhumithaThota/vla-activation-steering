"""Controllability geometry and discrete Riccati iteration, NumPy only."""
from dataclasses import dataclass
import numpy as np
from .interfaces import bounded, vector


def controllability_matrix(A,B,horizon):
    if horizon < 1: raise ValueError('Positive horizon required')
    terms=[np.asarray(B,dtype=float)]
    for _ in range(1,horizon): terms.append(A@terms[-1])
    return np.column_stack(terms)

@dataclass(frozen=True)
class Mode:
    eigenvalue: float
    sequence: np.ndarray  # chronological (horizon, input_dim)


def principal_options(A,B,horizon,rank,rtol=1e-8):
    """Eigenpairs of C.T C via SVD (same nonzero eigenpairs, better conditioning)."""
    C=controllability_matrix(A,B,horizon)
    _,s,vt=np.linalg.svd(C,full_matrices=False)
    if not s.size or s[0] <= 1e-12: return []
    m=B.shape[1]
    # C=[B,AB,...] acts on reversed chronological input blocks.
    return [Mode(float(s[i]**2),(s[i]*vt[i]).reshape(horizon,m)[::-1].copy())
            for i in range(min(rank,len(s))) if s[i]>rtol*s[0]]

@dataclass(frozen=True)
class LQR:
    K: np.ndarray
    P: np.ndarray
    residual: float
    spectral_radius: float
    iterations: int


def solve_lqr(A,B,Q,R,*,tol=1e-10,max_iterations=5000):
    """Solve DARE by fixed point iteration; reject non-stabilizing solutions."""
    A,B,Q,R=map(lambda a:np.asarray(a,dtype=float),(A,B,Q,R))
    n,m=B.shape
    if A.shape!=(n,n) or Q.shape!=(n,n) or R.shape!=(m,m): raise ValueError('Matrix shape mismatch')
    if not all(np.all(np.isfinite(z)) for z in (A,B,Q,R)): raise ValueError('Nonfinite matrices')
    if not np.allclose(Q,Q.T) or not np.allclose(R,R.T) or np.min(np.linalg.eigvalsh(Q)) < -1e-10 or np.min(np.linalg.eigvalsh(R)) <= 0:
        raise ValueError('Q must be PSD and R PD, both symmetric')
    P=Q.copy()
    for i in range(1,max_iterations+1):
        K=np.linalg.solve(R+B.T@P@B,B.T@P@A)
        nxt=Q+A.T@P@A-A.T@P@B@K; nxt=(nxt+nxt.T)/2
        if not np.all(np.isfinite(nxt)): raise ValueError('Riccati iteration diverged')
        if np.linalg.norm(nxt-P,'fro') <= tol*(1+np.linalg.norm(nxt,'fro')):
            P=nxt; break
        P=nxt
    else: raise ValueError('Riccati iteration did not converge')
    K=np.linalg.solve(R+B.T@P@B,B.T@P@A)
    res=float(np.linalg.norm(P-(Q+A.T@P@A-A.T@P@B@K),'fro'))
    rho=float(np.max(np.abs(np.linalg.eigvals(A-B@K))))
    if rho>=1: raise ValueError(f'Non-stabilizing LQR solution (spectral radius {rho:.6g})')
    return LQR(K,P,res,rho,i)


def equilibrium_input(model,target):
    """Minimum-norm feedforward input and residual for a desired fixed point."""
    target=vector(target,model.A.shape[0]); rhs=target-model.A@target-model.c
    u=np.linalg.lstsq(model.B,rhs,rcond=None)[0]
    return u,float(np.linalg.norm(model.B@u-rhs))

@dataclass(frozen=True)
class Candidate:
    name: str
    sequence: np.ndarray
    gain: np.ndarray | None = None
    reference: np.ndarray | None = None
    def input(self,t,x,radius):
        u=self.sequence[t].copy()
        if self.gain is not None: u-=self.gain@(x-self.reference[t])
        return bounded(u,radius)


def make_candidates(model, x0, target, *, horizon, rank, radius, amplitudes, Q, R):
    m=model.B.shape[1]; zero=np.zeros((horizon,m)); candidates=[Candidate('baseline',zero)]
    modes=principal_options(model.A,model.B,horizon,rank)
    try:
        lqr=solve_lqr(model.A,model.B,Q,R); lqr_error=None
    except (ValueError,np.linalg.LinAlgError) as exc:
        lqr=None; lqr_error=str(exc)
    eq,eq_error=equilibrium_input(model,target)
    if lqr is not None:
        candidates.append(Candidate('lqr',np.tile(eq,(horizon,1)),lqr.K,np.tile(target,(horizon,1))))
    for i,mode in enumerate(modes):
        # Retain sqrt(lambda) scaling; amplitude sweeps and norm bounds limit extrapolation.
        for amp in amplitudes:
            for sign in (-1,1):
                seq=np.stack([bounded(sign*amp*u,radius) for u in mode.sequence])
                name=f'principal-{i+1}-{sign:+d}-{amp:g}'
                candidates.append(Candidate(name,seq))
                if lqr is not None:
                    # Track the predicted trajectory while retaining the principal feedforward.
                    ref=[]; x=x0.copy()
                    for u in seq: ref.append(x); x=model.predict(x,u)
                    candidates.append(Candidate('hybrid-'+name,seq,lqr.K,np.stack(ref)))
    return candidates, {'lqr':lqr,'lqr_error':lqr_error,'equilibrium_residual':eq_error,
                        'equilibrium_input_norm':float(np.linalg.norm(eq)),
                        'eigenvalues':[mode.eigenvalue for mode in modes]}
