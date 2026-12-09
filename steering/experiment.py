"""Paired, seeded experiments with per-step traces and failure accounting."""
from dataclasses import asdict,replace
from pathlib import Path
from itertools import product
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import traceback
import numpy as np
from .configuration import factory_for
from .research_planner import ResearchPlanner
from .budget import CountedPolicy
from .metrics import jsonable,write_json,save_csv,summarize,plot_summary


def fingerprint(policy):
    h=hashlib.sha256()
    if hasattr(policy,'model'):
        for name,p in policy.model.named_parameters():
            h.update(name.encode()); h.update(str(p._version).encode())
        # Parameter version counters avoid copying a 7B checkpoint to host memory.
        # They detect standard in-place changes, not all .data mutations.
        return h.hexdigest(),'torch_parameter_versions'
    for name in ('W','D'):
        if hasattr(policy,name): h.update(np.asarray(getattr(policy,name)).tobytes())
    return h.hexdigest(),'numpy_weight_bytes'


def manifest(cfg):
    packages={}
    for name in ('numpy','torch','transformers','robomimic','robosuite','libero','mujoco','matplotlib','bitsandbytes'):
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    backend=dict(cfg.backend)
    ckpt=backend.get('checkpoint'); digest=None
    if ckpt and Path(ckpt).is_file():
        h=hashlib.sha256()
        with open(ckpt,'rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
        digest=h.hexdigest()
    return {'config':asdict(cfg),'python':sys.version,'platform':platform.platform(),'packages':packages,'checkpoint_sha256':digest}


def run_episode(ep,cfg,method,seed,steps,trace_path,video_path=None,save_arrays=False):
    if method!='baseline' and ep.target is None: raise ValueError('Steering requires target or targets; run calibrate on a separate initial state')
    x=ep.encode(ep.sim.observe()); target=ep.target if ep.target is not None else np.zeros_like(x)
    policy=CountedPolicy(ep.policy); controller=ResearchPlanner(policy,ep.sim,ep.prompt,ep.encode,target,replace(cfg,method=method),seed)
    before,kind=fingerprint(ep.policy); total=0.; success=False; fallback=0; planning=0.; frames=[]; selections={}; t0=time.perf_counter()
    if video_path is not None and ep.image is not None: frames.append(ep.image(ep.sim.observe()))
    with Path(trace_path).open('w',encoding='utf-8') as f:
        for t in range(steps):
            delta,diag=controller.plan()
            if save_arrays and controller.cache is not None:
                fit_step,_,sub,model,_=controller.cache
                artifact=Path(trace_path).with_name(f'{Path(trace_path).stem}-fit-{fit_step:04d}.npz')
                if not artifact.exists(): np.savez_compressed(artifact,A=model.A,B=model.B,c=model.c,basis=sub.basis,singular_values=sub.singular_values,target=target)
                diag['model_artifact']=artifact.name
            result=controller.execute(delta); total+=result.reward
            x=ep.encode(result.observation); success=success or ep.success(result)
            fallback+=int('fallback_reason' in diag or 'unavailable_controller' in diag); planning+=diag['planning_seconds']
            name=diag['selected']; selections[name]=selections.get(name,0)+1
            row={'step':t,'reward':result.reward,'return_so_far':total,'success':success,'done':result.done,'state':x,'action':controller.last_action,'distance':float(np.linalg.norm(x-target)) if ep.target is not None else None,'policy_queries_so_far':policy.calls,'delta_norm':float(np.linalg.norm(delta)),**diag}
            f.write(json.dumps(jsonable(row),allow_nan=False)+'\n'); f.flush()
            if video_path is not None and ep.image is not None: frames.append(ep.image(result.observation))
            if result.done or success: break
    after,_=fingerprint(ep.policy)
    if before!=after: raise RuntimeError('Policy parameter fingerprint changed during steering')
    if frames:
        from PIL import Image
        ims=[Image.fromarray(np.asarray(im,dtype=np.uint8)).convert('RGB') for im in frames]
        ims[0].save(video_path,save_all=True,append_images=ims[1:],duration=100,loop=0)
    return {'status':'ok','steps':t+1,'return':float(total),'success':bool(success),'final_distance':float(np.linalg.norm(x-target)) if ep.target is not None else None,'policy_queries':policy.calls,'planning_seconds':planning,'elapsed_seconds':time.perf_counter()-t0,'fallback_steps':fallback,'parameter_fingerprint_unchanged':True,'fingerprint_kind':kind,'selected_counts':json.dumps(selections,sort_keys=True)}


def run_experiment(cfg,out,*,keep_going=False):
    out=Path(out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output directory {out} is not empty; choose a new run directory')
    out.mkdir(parents=True,exist_ok=True); (out/'traces').mkdir(); write_json(out/'manifest.json',manifest(cfg))
    factory=factory_for(cfg.backend); rows=[]
    for i,(task,seed,initial,method) in enumerate(product(cfg.tasks,cfg.seeds,cfg.initial_ids,cfg.methods)):
        key=f'{i:04d}-{method}'; row={'task':task,'seed':seed,'initial_id':initial,'method':method,'trace':f'traces/{key}.jsonl'}; ep=None
        try:
            ep=factory.episode(task,seed,initial); row.update(metadata=json.dumps(jsonable(ep.metadata),sort_keys=True))
            row.update(run_episode(ep,cfg.planner,method,seed,cfg.steps,out/row['trace'],out/f'{key}.gif' if cfg.video else None,cfg.save_arrays))
        except Exception as exc:
            row.update(status='error',error=f'{type(exc).__name__}: {exc}'); (out/f'{key}.error.txt').write_text(traceback.format_exc())
            rows.append(row); save_csv(out/'episodes.csv',rows); write_json(out/'summary.json',summarize(rows))
            if not keep_going: raise
            print(f'{key}: {row["error"]}',flush=True); continue
        finally:
            if ep is not None: ep.close()
        rows.append(row); save_csv(out/'episodes.csv',rows); write_json(out/'summary.json',summarize(rows))
        print(f'{key} task={task} seed={seed} return={row["return"]:.4f} success={row["success"]} queries={row["policy_queries"]}',flush=True)
    summary=summarize(rows); plot_summary(summary,out); return summary
