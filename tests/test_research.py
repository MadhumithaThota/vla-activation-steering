import json
from dataclasses import replace
import numpy as np
import pytest
from steering.audit import adaptive_subspace,audit_neurons,NoResponse
from steering.finite import finite_tracking
from steering.research_planner import ResearchPlanner,ResearchConfig,score_rollout
from steering.research_control import options,HeightCandidate
from steering.control import Candidate
from steering.dynamics import Dynamics
from steering.toy import PointRobot,FrozenVisualPolicy,PROMPTS,encode
from steering.subspace import Subspace
from steering.metrics import summarize,jsonable
from steering.configuration import Experiment,load_config
from steering.cli import apply_target_file
from steering.backends.common import observation_encoder
from steering.backends.libero import libero_action,preprocess
from steering.experiment import run_experiment

class Linear:
    activation_dim=3
    def action(self,o,p,delta=None): return np.diag([4.,2.,0.])@(np.zeros(3) if delta is None else delta)


def test_finite_tracking_matches_direct_least_squares():
    A=np.array([[.9,.1],[0,.8]]); B=np.array([[.2],[.4]]); c=np.array([.05,-.1]); x0=np.array([.4,.1]); H=4
    ref=np.array([[.5,.4],[.6,.5],[.7,.6],[.8,.7],[.9,.8]]); nom=np.array([[.1],[-.1],[.2],[.3]])
    Q=np.diag([2.,1.]); R=np.array([[.3]]); F=3*Q
    tr=finite_tracking(A,B,c,ref,Q,R,F,nom)
    def residual(us):
        x=x0.copy(); rows=[]
        for t,u in enumerate(us):
            rows.extend(np.sqrt(np.diag(Q))*(x-ref[t])); rows.append(np.sqrt(R[0,0])*(u-nom[t,0])); x=A@x+B[:,0]*u+c
        rows.extend(np.sqrt(np.diag(F))*(x-ref[-1])); return np.array(rows)
    z=residual(np.zeros(H)); M=np.column_stack([residual(v)-z for v in np.eye(H)]); expected=np.linalg.lstsq(M,-z,rcond=None)[0]
    x=x0.copy(); actual=[]
    for t in range(H):
        u=tr.input(t,x); actual.append(u.item()); x=A@x+B@u+c
    np.testing.assert_allclose(actual,expected,atol=1e-10)


def test_finite_tracking_tracks_feasible_nominal_exactly():
    A=np.array([[.9]]); B=np.array([[.2]]); c=np.array([.1]); u=np.array([[.4],[-.2]]); x=[np.array([.3])]
    for a in u: x.append(A@x[-1]+B@a+c)
    tr=finite_tracking(A,B,c,np.stack(x),np.eye(1),np.eye(1),nominal=u)
    for t in range(2): np.testing.assert_allclose(tr.input(t,x[t]),u[t],atol=1e-12)


def test_audit_ranks_neurons():
    a=audit_neurons(Linear(),[None],'',count=3,epsilon=.1,rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a.indices,[0,1,2]); np.testing.assert_allclose(a.scores,[4,2,0]); assert a.queries==6


def test_adaptive_probe_recovers_quantized_response():
    class Quantized(Linear):
        def action(self,o,p,delta=None): return np.round(super().action(o,p,delta))
    s,attempts=adaptive_subspace(Quantized(),[None],'',rank=2,probes=3,epsilons=[.01,.2,1.],rng=np.random.default_rng(0))
    assert attempts[0]['response_norm']==0 and attempts[-1]['response_norm']>0
    assert s.queries==12


def test_forward_probe_and_mask():
    s,attempts=adaptive_subspace(Linear(),[None],'',rank=2,probes=3,epsilons=[.1],rng=np.random.default_rng(0),coordinates=[1,2],difference='forward')
    assert s.queries==3; assert s.basis.shape==(3,1); np.testing.assert_allclose(np.abs(s.basis[:,0]),[0,1,0])


def test_no_response_does_not_invent_basis():
    with pytest.raises(NoResponse) as e:
        adaptive_subspace(Linear(),[None],'',rank=1,probes=1,epsilons=[.1,1.],rng=np.random.default_rng(0),coordinates=[2])
    assert len(e.value.attempts)==2


def fixture(cfg):
    p=FrozenVisualPolicy(); e=PointRobot(seed=7,noise=.01); prompt='move to the green marker'
    return e,ResearchPlanner(p,e,prompt,encode,np.r_[PROMPTS[prompt],0,0],cfg,7)


def small(**kwargs):
    return replace(ResearchConfig(probes=8,subspace_rank=2,probe_observations=1,train_branches=5,validation_branches=2,identification_steps=4,horizon=3,option_rank=1,amplitudes=(1.,)),**kwargs)


def test_budget_fallback_restores_and_commits_one_action():
    e,p=fixture(small(query_budget=2)); root=e.snapshot(); d,diag=p.plan()
    assert diag['planning_queries']==2 and diag['selected']=='baseline' and 'budget' in diag['fallback_reason']
    assert not np.any(d); np.testing.assert_array_equal(e.x,root[0]); assert e.t==0 and p.policy.limit is None
    p.execute(d); assert e.t==1 and p.policy.calls==3


def test_strict_budget_raises_and_restores():
    from steering.budget import BudgetExceeded
    e,p=fixture(small(query_budget=1,strict=True))
    with pytest.raises(BudgetExceeded): p.plan()
    assert e.t==0 and p.policy.limit is None


def test_model_cache_and_refit():
    e,p=fixture(small(refit_interval=2,method='pss')); d,a=p.plan(); p.execute(d); d,b=p.plan(); p.execute(d); _,c=p.plan()
    assert [a['model_age'],b['model_age'],c['model_age']]==[0,1,0]
    assert b['planning_queries']<a['planning_queries'] and e.t==2


def test_baseline_zero_planning_calls():
    e,p=fixture(small(method='baseline')); d,diag=p.plan(); assert diag['planning_queries']==0 and not np.any(d); p.execute(d); assert p.policy.calls==1


def test_random_basis_and_quality_gate():
    e,p=fixture(small(basis='random',max_validation_rmse=1e-15)); d,diag=p.plan()
    assert 'Validation RMSE' in diag['fallback_reason'] and not np.any(d) and e.t==0


@pytest.mark.parametrize('method,prefix',[('pss','principal-'),('lqr','lqr'),('hybrid','hybrid-'),('finite','finite'),('random','random-'),('pid','height-pid')])
def test_ablation_only_selects_allowed_candidates(method,prefix):
    model=Dynamics(np.array([[.8]]),np.array([[.5]]),np.array([.1]),0,0,2,1)
    candidates,_=options(model,np.array([0.]),np.array([1.]),small(method=method,height_axis=0),np.random.default_rng(0))
    assert len(candidates)>1 and candidates[0].name=='baseline'
    assert all(c.name.startswith(prefix) for c in candidates[1:])


def test_pid_reset_and_anti_windup():
    p=HeightCandidate('pid',np.array([1.]),0,1.,1.,1.,1.,1.,.5)
    first=p.input(0,np.array([0.]),10.); p.input(1,np.array([0.]),10.); assert p.integral==.5
    p.reset(); np.testing.assert_allclose(p.input(0,np.array([0.]),10.),first)


def test_shaping_and_raw_returns_are_distinct():
    e,p=fixture(small(shaping_weight=1.)); root=e.snapshot(); sub=Subspace(np.eye(12)[:,:1],np.ones(1),1,0)
    cand=Candidate('baseline',np.zeros((3,1))); r=score_rollout(e,p.policy,p.prompt,encode,sub,cand,p.cfg,p.target)
    assert r['length']==3 and r['score']!=r['raw_discounted_return']; np.testing.assert_array_equal(e.x,root[0]); assert e.t==0


def test_metrics_pair_and_error_accounting():
    def row(method,seed,ret,status='ok'):
        return dict(method=method,task='x',seed=seed,initial_id=0,status=status,success=ret>0,**{'return':ret},final_distance=1.,policy_queries=1,planning_seconds=0.,fallback_steps=0)
    s=summarize([row('baseline',1,-1),row('baseline',2,-2),row('lqr',1,1),row('lqr',2,0,'error')])['lqr']
    assert s['success_rate']==1 and s['success_rate_all_attempts']==.5 and s['paired_n']==1 and s['paired_return_delta_mean_ci95']==[2.,None,None]
    assert jsonable(np.array([np.nan,np.inf]))==[None,None]


def test_encoder_scaling_and_gripper():
    e=observation_encoder(['a','b'],[2,4,1]); np.testing.assert_allclose(e({'a':[2,8],'b':3}),[1,2,3])
    np.testing.assert_allclose(libero_action(np.r_[np.zeros(6),.2])[-1],1.)
    np.testing.assert_allclose(libero_action(np.r_[np.zeros(6),.8])[-1],-1.)
    with pytest.raises(KeyError): e({'a':[1,2]})


def test_target_file_rejects_calibration_leak(tmp_path):
    cfg=Experiment(backend={'name':'libero','suite':'libero_spatial','state_keys':['a']},tasks=(0,),initial_ids=(1,))
    f=tmp_path/'target.json'; f.write_text(json.dumps(dict(backend='libero',suite='libero_spatial',state_keys=['a'],task='0',seed=7,initial_id=1,target=[1.])))
    with pytest.raises(ValueError,match='disjoint'): apply_target_file(cfg,f)
    updated=apply_target_file(replace(cfg,initial_ids=(2,)),f); assert updated.backend['targets']=={'0':[1.]}


def test_experiment_artifacts(tmp_path):
    cfg=Experiment(backend={'name':'toy'},planner=small(),methods=('baseline','pss'),steps=2,save_arrays=True,video=True)
    out=tmp_path/'run'; s=run_experiment(cfg,out); assert s['pss']['completed']==1
    assert (out/'episodes.csv').exists() and (out/'returns.png').exists() and len(list(out.glob('*.gif')))==2
    assert list((out/'traces').glob('*.npz'))
    row=json.loads((out/'traces/0001-pss.jsonl').read_text().splitlines()[0]); assert 'action' in row and 'first_control' in row
    with pytest.raises(FileExistsError): run_experiment(cfg,out)


def test_config_unknown_fields_rejected(tmp_path):
    p=tmp_path/'bad.json'; p.write_text('{"backend":{"name":"toy"},"planner":{"typo":3}}')
    with pytest.raises(TypeError): load_config(p)
