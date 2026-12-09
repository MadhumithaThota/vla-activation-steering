"""CLI for reproducible experiments, diagnostics, calibration and sweeps."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
import importlib.util
import json
import platform
import sys
import numpy as np
from .configuration import load_config,factory_for
from .experiment import run_experiment
from .metrics import jsonable,write_json,save_csv
from .replay_sim import same_observation
from .research_control import METHODS


def print_json(x): print(json.dumps(jsonable(x),indent=2,allow_nan=False))


def doctor():
    data={'python':sys.version,'platform':platform.platform(),'packages':{p:importlib.util.find_spec(p) is not None for p in ('numpy','pytest','matplotlib','torch','transformers','libero','robomimic','mujoco','bitsandbytes')}}
    if data['packages']['torch']:
        import torch
        data['torch']=torch.__version__; data['cuda_available']=torch.cuda.is_available()
        if torch.cuda.is_available():
            data['gpus']=[{'name':torch.cuda.get_device_name(i),'vram_gib':round(torch.cuda.get_device_properties(i).total_memory/2**30,2)} for i in range(torch.cuda.device_count())]
    print_json(data)


def inspect_backend(cfg,task,seed,initial):
    ep=factory_for(cfg.backend).episode(task,seed,initial)
    try:
        obs=ep.sim.observe(); root=ep.sim.snapshot(); a=ep.policy.action(obs,ep.prompt); b=ep.policy.action(obs,ep.prompt)
        if not np.allclose(a,b,rtol=1e-6,atol=1e-7): raise RuntimeError('Policy is not deterministic at this observation')
        try:
            one=ep.sim.step(a); ep.sim.restore(root); two=ep.sim.step(a)
            if not same_observation(one.observation,two.observation) or one.reward!=two.reward or one.done!=two.done or one.success!=two.success:
                raise RuntimeError('Simulator branch replay failed')
        finally: ep.sim.restore(root)
        info={'prompt':ep.prompt,'metadata':ep.metadata,'state':ep.encode(obs),'target':ep.target,'action':a,'activation_dim':ep.policy.activation_dim,'replay_check':'passed (one action)'}
        if isinstance(obs,dict): info['observation_shapes']={k:list(np.asarray(v).shape) for k,v in obs.items()}
        if hasattr(ep.policy,'capture'):
            _,h=ep.policy.capture(obs,ep.prompt); info['activation_capture_shape']=h.shape; info['activation_rms']=float(np.sqrt(np.mean(h*h)))
            info['linear_layers']=[{'name':n,'in':getattr(m,'in_features',None),'out':getattr(m,'out_features',None)} for n,m in ep.policy.model.named_modules() if hasattr(m,'in_features')]
        print_json(info)
    finally: ep.close()


def calibrate(cfg,task,seed,initial,steps,out):
    ep=factory_for(cfg.backend).episode(task,seed,initial)
    try:
        obs=ep.sim.observe()
        for t in range(steps):
            step=ep.sim.step(ep.policy.action(obs,ep.prompt)); obs=step.observation
            if ep.success(step):
                value={'target':ep.encode(obs),'task':str(task),'seed':seed,'initial_id':initial,'backend':cfg.backend['name'],'suite':cfg.backend.get('suite'),'state_keys':cfg.backend.get('state_keys'),'state_scale':cfg.backend.get('state_scale'),'steps':t+1,'source':'successful nominal calibration rollout'}
                out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
                if out.exists(): raise FileExistsError(out)
                write_json(out,value); print_json(value); return
            if step.done: break
        raise RuntimeError('Calibration did not succeed; no target written. Use a successful demonstration or specify a task-specific target.')
    finally: ep.close()


def apply_target_file(cfg,path):
    d=json.loads(Path(path).read_text()); backend=dict(cfg.backend)
    if d['backend']!=backend['name'] or d.get('suite')!=backend.get('suite') or d.get('state_keys')!=backend.get('state_keys') or d.get('state_scale')!=backend.get('state_scale'):
        raise ValueError('Target file backend/suite/encoding mismatch')
    if str(d['task']) not in {str(t) for t in cfg.tasks}: raise ValueError('Target file task not in experiment')
    if backend['name']=='libero' and d['initial_id'] in cfg.initial_ids:
        raise ValueError('Use disjoint LIBERO calibration and evaluation initial-state IDs')
    if backend['name']=='robomimic' and any(s+i==d['seed']+d['initial_id'] for s,i in product(cfg.seeds,cfg.initial_ids)):
        raise ValueError('Use disjoint RoboMimic calibration and evaluation reset seeds')
    backend['targets']={**backend.get('targets',{}),str(d['task']):d['target']}
    backend['target_provenance']=d
    return replace(cfg,backend=backend)


def main(argv=None):
    p=argparse.ArgumentParser(prog='vla-steer'); sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('doctor')
    train=sub.add_parser('train-mini'); train.add_argument('--output',default='checkpoints/mini.pt'); train.add_argument('--seed',type=int,default=7); train.add_argument('--samples',type=int,default=4096); train.add_argument('--epochs',type=int,default=30)
    def config_args(parser): parser.add_argument('--config',required=True)
    def episode_args(parser):
        config_args(parser); parser.add_argument('--task'); parser.add_argument('--seed',type=int); parser.add_argument('--initial-id',type=int)
    ins=sub.add_parser('inspect'); episode_args(ins)
    cal=sub.add_parser('calibrate'); episode_args(cal); cal.add_argument('--steps',type=int,default=250); cal.add_argument('--output',required=True)
    run=sub.add_parser('run'); config_args(run); run.add_argument('--output',required=True); run.add_argument('--methods',nargs='+',choices=METHODS); run.add_argument('--tasks',nargs='+'); run.add_argument('--seeds',nargs='+',type=int); run.add_argument('--initial-ids',nargs='+',type=int); run.add_argument('--steps',type=int); run.add_argument('--target-file'); run.add_argument('--keep-going',action='store_true'); run.add_argument('--video',action='store_true')
    sweep=sub.add_parser('sweep'); config_args(sweep); sweep.add_argument('--grid',required=True,help='JSON mapping of planner fields to value lists'); sweep.add_argument('--output',required=True); sweep.add_argument('--keep-going',action='store_true')
    args=p.parse_args(argv)
    if args.cmd=='doctor': doctor(); return
    if args.cmd=='train-mini':
        from .mini_vla import train_mini
        print_json(train_mini(args.output,args.seed,args.samples,args.epochs)); return
    cfg=load_config(args.config)
    if args.cmd in ('inspect','calibrate'):
        task=cfg.tasks[0] if args.task is None else args.task; seed=cfg.seeds[0] if args.seed is None else args.seed; initial=cfg.initial_ids[0] if args.initial_id is None else args.initial_id
        if args.cmd=='inspect': inspect_backend(cfg,task,seed,initial)
        else:
            if args.steps<1: p.error('steps must be positive')
            calibrate(cfg,task,seed,initial,args.steps,args.output)
        return
    if args.cmd=='run':
        overrides={k:getattr(args,k) for k in ('methods','tasks','seeds','initial_ids','steps') if getattr(args,k) is not None}
        if args.video: overrides['video']=True
        cfg=replace(cfg,**overrides)
        if args.target_file: cfg=apply_target_file(cfg,args.target_file)
        summary=run_experiment(cfg,args.output,keep_going=args.keep_going); print_json(summary)
        if any(v['errors'] for v in summary.values()): raise SystemExit(1)
        return
    grid=json.loads(Path(args.grid).read_text()); keys=list(grid)
    if not keys or any(not isinstance(v,list) or not v for v in grid.values()): p.error('grid must map planner fields to nonempty lists')
    out=Path(args.output)
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True); rows=[]
    for i,values in enumerate(product(*(grid[k] for k in keys))):
        params=dict(zip(keys,values)); trial=replace(cfg,planner=replace(cfg.planner,**params)); name=f'grid-{i:03d}'
        summary=run_experiment(trial,out/name,keep_going=args.keep_going)
        for method,metrics in summary.items(): rows.append({'run':name,'method':method,'parameters':json.dumps(params),**metrics})
        save_csv(out/'sweep.csv',rows)
    if any(r['errors'] for r in rows): raise SystemExit(1)

if __name__=='__main__': main()
