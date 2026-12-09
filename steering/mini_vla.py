"""Small trainable image + instruction + proprioception policy for CPU experiments.

This is a synthetic supervised imitation-learning fixture, not a pretrained
foundation VLA. Training is separate from steering; evaluation freezes weights.
"""
from pathlib import Path
import json
import numpy as np
from .toy import PROMPTS
from .torch_adapter import HookedPolicy


def model_class():
    import torch
    class MiniVLA(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.fc=torch.nn.Linear(6,32); self.hidden=torch.nn.Tanh(); self.head=torch.nn.Linear(32,2)
        def forward(self,x): return torch.tanh(self.head(self.hidden(self.fc(x))))
    return MiniVLA


def features(obs,prompt):
    # Vision frontend extracts red marker pixel location; language selects goal.
    y,x=np.unravel_index(np.argmax(obs['image'][:,:,0]),obs['image'].shape[:2]); pos=np.array([x,y])/10-2
    task=np.array([float(prompt==p) for p in PROMPTS]); return np.r_[pos,obs['state'][2:],task].astype('float32')


def train_mini(path,seed=7,samples=4096,epochs=30):
    import torch
    if samples<100 or epochs<1: raise ValueError('Need at least 100 samples and one epoch')
    torch.manual_seed(seed); torch.set_num_threads(1); rng=np.random.default_rng(seed)
    pos=np.round(rng.uniform(-1.5,1.5,(samples,2))*10)/10; vel=rng.uniform(-.5,.5,(samples,2)); task=rng.integers(0,2,samples)
    goals=np.stack(list(PROMPTS.values()))[task]; x=np.c_[pos,vel,np.eye(2)[task]].astype('float32')
    y=np.clip(.65*(goals-pos)-.8*vel,-1,1).astype('float32')
    perm=rng.permutation(samples); n=int(.8*samples); tr,va=perm[:n],perm[n:]
    x=torch.from_numpy(x); y=torch.from_numpy(y); model=model_class()(); opt=torch.optim.Adam(model.parameters(),lr=.005)
    for _ in range(epochs):
        order=rng.permutation(tr)
        for i in range(0,len(order),128):
            b=order[i:i+128]; loss=(model(x[b])-y[b]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): rmse=float((model(x[va])-y[va]).square().mean().sqrt())
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); torch.save(model.state_dict(),path)
    result={'seed':seed,'samples':samples,'epochs':epochs,'heldout_action_rmse':rmse,'checkpoint':str(path)}
    path.with_suffix('.json').write_text(json.dumps(result,indent=2)); return result


def load_mini(path):
    import torch
    torch.set_num_threads(1); model=model_class()(); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); model.eval()
    def decode(obs,prompt): return model(torch.from_numpy(features(obs,prompt))[None]).numpy()[0]
    return HookedPolicy(model,model.hidden,32,decode)
