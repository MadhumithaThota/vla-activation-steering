"""Run from project root: python -m examples.demo --steps 20"""
import argparse, json
from pathlib import Path
import numpy as np
from steering import Config, SteeringPlanner
from steering.toy import PointRobot, FrozenVisualPolicy, PROMPTS, encode

def run(steps,seed,noise):
    prompt='move to the green marker'; policy=FrozenVisualPolicy(); env=PointRobot(seed,prompt,noise)
    baseline=PointRobot(seed,prompt,noise); target=np.r_[PROMPTS[prompt],0.,0.]
    controller=SteeringPlanner(policy,env,prompt,encode,target,Config(),seed,Q=np.diag([5.,5.,.5,.5]))
    weights=[policy.W.copy(),policy.D.copy()]; rows=[]; baseline_total=steered_total=0.
    for t in range(steps):
        b=baseline.step(policy.action(baseline.observe(),prompt)); baseline_total+=b.reward
        plan=controller.plan(); s=controller.execute(plan); steered_total+=s.reward
        lqr=plan.diagnostics['lqr']
        rows.append({'step':t,'selected':plan.selected,'lookahead_returns':plan.scores,'reward':s.reward,'baseline_reward':b.reward,'state':env.x.tolist(),'baseline_state':baseline.x.tolist(),'heldout_rmse':plan.model.validation_rmse,'design_rank':plan.model.design_rank,'controllability_rank':plan.diagnostics['controllability_rank'],'pss_energy_fraction':plan.subspace.explained_fraction,'lqr_spectral_radius':None if lqr is None else lqr.spectral_radius,'lqr_error':plan.diagnostics['lqr_error'],'eigenvalues':plan.diagnostics['eigenvalues']})
        if s.done or b.done: break
    return {'seed':seed,'steps':len(rows),'noise':noise,'baseline_return':baseline_total,'steered_return':steered_total,'baseline_final_distance':float(np.linalg.norm(baseline.x[:2]-target[:2])),'steered_final_distance':float(np.linalg.norm(env.x[:2]-target[:2])),'weights_unchanged':bool(np.array_equal(weights[0],policy.W) and np.array_equal(weights[1],policy.D)),'trace':rows}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=20); p.add_argument('--seed',type=int,default=7); p.add_argument('--noise',type=float,default=0.); p.add_argument('--output',default='results/demo.json'); args=p.parse_args()
    if args.steps<1 or args.noise<0: p.error('steps must be positive and noise nonnegative')
    result=run(args.steps,args.seed,args.noise); path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='trace'},indent=2)); print(f'Trace: {path}')
if __name__=='__main__': main()
