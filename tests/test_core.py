import numpy as np
import pytest
from steering.subspace import probe_subspace
from steering.dynamics import fit_dynamics, collect_transitions
from steering.control import controllability_matrix, principal_options, solve_lqr, equilibrium_input, make_candidates
from steering.planner import SteeringPlanner, Config, rollout
from steering.toy import FrozenVisualPolicy, PointRobot, PROMPTS, encode
from examples.demo import run

class LinearPolicy:
    activation_dim=4
    M=np.array([[3.,0.,0.,0.],[0.,1.,0.,0.]])
    def action(self,o,p,delta=None): return self.M@(np.zeros(4) if delta is None else delta)


def test_response_subspace():
    s=probe_subspace(LinearPolicy(),[None,None],'',rank=2,probes=4)
    np.testing.assert_allclose(s.singular_values,[3.,1.])
    np.testing.assert_allclose(s.basis@s.basis.T,np.diag([1,1,0,0]),atol=1e-12)
    assert s.explained_fraction==1 and s.queries==16


def test_sketch_is_orthonormal():
    s=probe_subspace(LinearPolicy(),[None],'',rank=2,probes=3,rng=np.random.default_rng(2))
    np.testing.assert_allclose(s.basis.T@s.basis,np.eye(2),atol=1e-12)


def test_zero_response_fails_explicitly():
    class Zero(LinearPolicy): M=np.zeros((2,4))
    with pytest.raises(ValueError,match='No measurable'): probe_subspace(Zero(),[None],'',probes=4)


def test_affine_identification():
    rng=np.random.default_rng(2); A=np.array([[.8,.2],[0,.9]]); B=np.array([[.4],[.2]]); c=np.array([.03,-.02])
    x=rng.normal(size=(120,2)); u=rng.normal(size=(120,1)); y=x@A.T+u@B.T+c
    model=fit_dynamics(x[:100],u[:100],y[:100],ridge=0,validation=(x[100:],u[100:],y[100:]))
    for v,w in ((model.A,A),(model.B,B),(model.c,c)): np.testing.assert_allclose(v,w,atol=1e-12)
    assert model.validation_rmse<1e-12 and model.design_rank==3


def test_controllability_sequence_order_and_scaling():
    A=np.array([[.8,.4],[0,.5]]); B=np.array([[0.],[1.]])
    C=controllability_matrix(A,B,4); modes=principal_options(A,B,4,2)
    eig=np.linalg.eigvalsh(C.T@C)[::-1]
    for i,mode in enumerate(modes):
        assert mode.eigenvalue==pytest.approx(eig[i]); v=mode.sequence[::-1].reshape(-1)
        assert np.linalg.norm(v)==pytest.approx(np.sqrt(eig[i]))
        np.testing.assert_allclose(C.T@C@v,eig[i]*v,atol=1e-10)
        x=np.zeros(2)
        for u in mode.sequence: x=A@x+B@u
        np.testing.assert_allclose(x,C@v,atol=1e-12)


def test_scalar_dare_analytic():
    A=B=Q=R=np.ones((1,1)); lqr=solve_lqr(A,B,Q,R)
    phi=(1+np.sqrt(5))/2
    assert lqr.P.item()==pytest.approx(phi); assert lqr.K.item()==pytest.approx(phi/(1+phi))
    assert lqr.residual<1e-8 and lqr.spectral_radius<1


def test_lqr_unstabilizable_rejected():
    with pytest.raises(ValueError): solve_lqr(np.array([[1.1]]),np.zeros((1,1)),np.eye(1),np.eye(1),max_iterations=50)


def test_affine_target_and_hybrid_candidates():
    from steering.dynamics import Dynamics
    model=Dynamics(np.array([[.8]]),np.array([[.5]]),np.array([.1]),0,0,2,1)
    target=np.array([2.]); u,res=equilibrium_input(model,target)
    np.testing.assert_allclose(model.predict(target,u),target); assert res<1e-12
    options,diag=make_candidates(model,np.array([0.]),target,horizon=3,rank=1,radius=.2,amplitudes=(1.,),Q=np.eye(1),R=np.eye(1))
    assert {o.name for o in options}=={'baseline','lqr','principal-1--1-1','principal-1-+1-1','hybrid-principal-1--1-1','hybrid-principal-1-+1-1'}
    for o in options: assert np.linalg.norm(o.input(0,np.array([9.]),.2))<=.2+1e-12


def test_snapshot_restoration_and_commit():
    p=FrozenVisualPolicy(); e=PointRobot(seed=1,noise=.01); prompt='move to the green marker'
    planner=SteeringPlanner(p,e,prompt,encode,np.r_[PROMPTS[prompt],0,0],Config(),seed=8)
    root=e.snapshot(); plan=planner.plan(); after=e.snapshot()
    np.testing.assert_array_equal(root[0],after[0]); assert root[1:]==after[1:]
    assert plan.scores[plan.selected]>=plan.scores['baseline']; assert np.linalg.norm(plan.first_delta)<=planner.cfg.radius+1e-12
    planner.execute(plan); assert e.t==1


def test_restore_on_error():
    p=FrozenVisualPolicy(); e=PointRobot(); prompt='move to the green marker'
    sub=probe_subspace(p,[e.observe()],prompt,rank=2,probes=12)
    def broken(o):
        if e.t: raise RuntimeError('bad encoder')
        return encode(o)
    root=e.snapshot()
    with pytest.raises(RuntimeError): collect_transitions(e,p,prompt,broken,sub,branches=2,steps=3,radius=1,rng=np.random.default_rng(1))
    np.testing.assert_array_equal(e.x,root[0]); assert e.t==root[1]


def test_end_to_end():
    result=run(20,7,0)
    assert result['weights_unchanged']; assert result['steered_return']>result['baseline_return']
    assert result['steered_final_distance']<result['baseline_final_distance']


def test_replay_adapter():
    from steering.replay_sim import ReplaySimulator
    env=PointRobot(seed=4,noise=.02)
    def reset():
        nonlocal env
        env=PointRobot(seed=4,noise=.02); return env.observe()
    sim=ReplaySimulator(reset,lambda a:env.step(a))
    sim.step(np.array([.1,.2])); snap=sim.snapshot()
    expected=sim.step(np.array([.5,-.5])); sim.restore(snap)
    actual=sim.step(np.array([.5,-.5])); np.testing.assert_array_equal(expected.observation['state'],actual.observation['state']); assert expected.reward==actual.reward


def test_replay_rejects_nondeterminism():
    from steering.replay_sim import ReplaySimulator
    from steering.interfaces import Step
    count=0
    def reset():
        nonlocal count
        count+=1; return np.array([count])
    sim=ReplaySimulator(reset,lambda a:Step(a,0.))
    with pytest.raises(RuntimeError,match='does not reproduce'): sim.restore(sim.snapshot())
