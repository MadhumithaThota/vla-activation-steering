"""Optional GPU example. Not part of the CPU-verified benchmark.

Run with --help for required checkpoint/layer/task-specific target coordinates.
Uses official LIBERO and Hugging Face APIs, no VLA-Steering dependency.
"""
import argparse, os, json
import numpy as np
from steering import Config, SteeringPlanner, Step
from steering.replay_sim import ReplaySimulator
from steering.torch_adapter import openvla_policy


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--layer',required=True)
    p.add_argument('--suite',default='libero_spatial'); p.add_argument('--unnorm-key',required=True); p.add_argument('--task',type=int,default=0); p.add_argument('--initial-state',type=int,default=0)
    p.add_argument('--state-keys',nargs='+',default=['robot0_eef_pos','robot0_gripper_qpos']); p.add_argument('--target',nargs='+',type=float,required=True)
    p.add_argument('--seed',type=int,default=7); p.add_argument('--steps',type=int,default=3); p.add_argument('--device',default='cuda'); p.add_argument('--epsilon',type=float,default=2.); p.add_argument('--radius',type=float,default=5.); p.add_argument('--probes',type=int,default=12); p.add_argument('--crop',action='store_true'); p.add_argument('--warmup',type=int,default=10)
    args=p.parse_args()
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite=benchmark.get_benchmark_dict()[args.suite](); task=suite.get_task(args.task)
    initial=suite.get_task_init_states(args.task)[args.initial_state]; initial=np.asarray(initial)
    path=os.path.join(get_libero_path('bddl_files'),task.problem_folder,task.bddl_file)
    env=OffScreenRenderEnv(bddl_file_name=path,camera_heights=256,camera_widths=256)
    def reset():
        np.random.seed(args.seed); env.seed(args.seed); env.reset(); obs=env.set_init_state(initial.copy())
        for _ in range(args.warmup):
            obs,_,done,_=env.step([0.,0.,0.,0.,0.,0.,-1.])
            if done: raise RuntimeError('Task terminated during warmup')
        return obs
    def step(a):
        a=np.asarray(a,dtype=float).copy()
        if a.shape!=(7,): raise ValueError('LIBERO expects seven action coordinates')
        # OpenVLA LIBERO checkpoints use [0,1] for the gripper; LIBERO uses a signed command.
        a[-1]=1. if a[-1]<.5 else -1.
        obs,reward,done,_=env.step(a.tolist())
        return Step(obs,float(reward),bool(done))
    def encode(obs): return np.concatenate([np.asarray(obs[k],dtype=float).ravel() for k in args.state_keys])
    def image_transform(image):
        from PIL import Image
        image=image.transpose(Image.Transpose.ROTATE_180)
        if args.crop:
            w,h=image.size; side=np.sqrt(.9); dx=w*(1-side)/2; dy=h*(1-side)/2
            image=image.crop((round(dx),round(dy),round(w-dx),round(h-dy)))
        return image.resize((224,224),Image.Resampling.BICUBIC)
    try:
        sim=ReplaySimulator(reset,step); sim.restore(sim.snapshot())
        policy=openvla_policy(args.checkpoint,args.layer,args.unnorm_key,device=args.device,image_key='agentview_image',image_transform=image_transform)
        target=np.asarray(args.target,dtype=float)
        if target.size!=encode(sim.observe()).size: raise ValueError('Target must have same size and order as state keys')
        cfg=Config(probes=args.probes,probe_epsilon=args.epsilon,radius=args.radius,subspace_rank=2,probe_observations=1,train_branches=8,validation_branches=2,identification_steps=4,horizon=4,option_rank=2,amplitudes=(1.,))
        planner=SteeringPlanner(policy,sim,task.language,encode,target,cfg,args.seed)
        for t in range(args.steps):
            plan=planner.plan(); result=planner.execute(plan)
            print(json.dumps({'step':t,'selected':plan.selected,'scores':plan.scores,'reward':result.reward,'done':result.done,'validation_rmse':plan.model.validation_rmse,'design_rank':plan.model.design_rank,'lqr_error':plan.diagnostics['lqr_error']}),flush=True)
            if result.done: break
    finally: env.close()
if __name__=='__main__': main()
