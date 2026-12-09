"""Paired comparisons, uncertainty, CSV output and reproducible plots."""
import csv
import json
from pathlib import Path
import numpy as np


def jsonable(x):
    if isinstance(x,np.ndarray): return jsonable(x.tolist())
    if isinstance(x,np.generic): return jsonable(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    if isinstance(x,dict): return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [jsonable(v) for v in x]
    return x


def write_json(path,value): Path(path).write_text(json.dumps(jsonable(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def bootstrap_mean(values,seed=123,n_boot=2000):
    x=np.asarray(values,dtype=float)
    if not len(x): return None
    if len(x)<2: return [float(x.mean()),None,None]
    rng=np.random.default_rng(seed); means=np.mean(rng.choice(x,(n_boot,len(x)),replace=True),axis=1)
    lo,hi=np.quantile(means,[.025,.975]); return [float(x.mean()),float(lo),float(hi)]


def summarize(rows):
    """Pair by task/seed/initial state; never treat missing/failed runs as successes."""
    keys=lambda r:(str(r['task']),int(r['seed']),int(r['initial_id']))
    methods=sorted({r['method'] for r in rows}); base={keys(r):r for r in rows if r['method']=='baseline' and r['status']=='ok'}
    out={}
    for method in methods:
        allrows=[r for r in rows if r['method']==method]; good=[r for r in allrows if r['status']=='ok']
        pairs=[(r,base[keys(r)]) for r in good if keys(r) in base]
        out[method]={'episodes':len(allrows),'completed':len(good),'errors':len(allrows)-len(good),
                     'success_rate':float(np.mean([r['success'] for r in good])) if good else None,
                     'success_rate_all_attempts':sum(bool(r['success']) for r in good)/len(allrows),
                     'mean_return':float(np.mean([r['return'] for r in good])) if good else None,
                     'mean_final_distance':float(np.mean([r['final_distance'] for r in good if r['final_distance'] is not None])) if any(r['final_distance'] is not None for r in good) else None,
                     'mean_policy_queries':float(np.mean([r['policy_queries'] for r in good])) if good else None,
                     'mean_planning_seconds':float(np.mean([r['planning_seconds'] for r in good])) if good else None,
                     'fallback_steps':sum(r['fallback_steps'] for r in good), 'paired_n':len(pairs),
                     'paired_return_delta_mean_ci95':bootstrap_mean([r['return']-b['return'] for r,b in pairs]),
                     'paired_success_delta_mean_ci95':bootstrap_mean([int(r['success'])-int(b['success']) for r,b in pairs])}
    return out


def save_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def plot_summary(summary,out):
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    out=Path(out); names=list(summary)
    for key,label,file in [('mean_return','Mean episode return','returns.png'),('success_rate_all_attempts','Success rate (all attempts)','success.png'),('mean_policy_queries','Mean policy queries / completed episode','queries.png')]:
        valid=[n for n in names if summary[n][key] is not None]
        if not valid: continue
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar(valid,[summary[n][key] for n in valid]); ax.set_ylabel(label); ax.tick_params(axis='x',rotation=25); fig.tight_layout(); fig.savefig(out/file,dpi=140); plt.close(fig)
