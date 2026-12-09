"""Independent CPU fixture: image+language policy and 2-D point robot."""
import copy
import numpy as np
from .interfaces import Step, vector

PROMPTS={'move to the green marker':np.array([1.,.7]),'move to the blue marker':np.array([-.8,.9])}

class PointRobot:
    def __init__(self,seed=0,prompt='move to the green marker',noise=0.,success_distance=None):
        self.success_distance=success_distance
        self.rng=np.random.default_rng(seed); self.goal=PROMPTS[prompt].copy(); self.noise=noise
        self.x=np.array([-.7,-.6,0.,0.]); self.t=0
    def observe(self):
        image=np.zeros((41,41,3),dtype=np.uint8)
        def pixel(p): return np.clip(np.rint((p+2)*10),0,40).astype(int)
        px,py=pixel(self.x[:2]); gx,gy=pixel(self.goal)
        image[gy,gx,1]=255; image[py,px,0]=255
        return {'image':image,'state':self.x.copy()}
    def snapshot(self): return (self.x.copy(),self.t,copy.deepcopy(self.rng.bit_generator.state))
    def restore(self,snapshot):
        self.x=snapshot[0].copy(); self.t=snapshot[1]; self.rng.bit_generator.state=copy.deepcopy(snapshot[2])
    def step(self,action):
        a=np.clip(vector(action,2),-1.,1.); v=.77*self.x[2:]+.20*a+np.array([-.025,.018])
        if self.noise: v+=self.rng.normal(0,self.noise,2)
        self.x=np.r_[self.x[:2]+.28*v,v]; self.t+=1
        distance=np.linalg.norm(self.x[:2]-self.goal)
        reward=-distance-.12*np.linalg.norm(v)-.015*(a@a)
        success=None if self.success_distance is None else bool(distance<=self.success_distance)
        return Step(self.observe(),float(reward),self.t>=100 or bool(success),success)

class FrozenVisualPolicy:
    """Hand-designed toy neural policy; no training, no pretrained VLA claim."""
    activation_dim=12
    def __init__(self,seed=5):
        rng=np.random.default_rng(seed)
        self.W=rng.normal(size=(12,4))*.45
        self.D=rng.normal(size=(2,12))*.25
        for a in (self.W,self.D): a.flags.writeable=False
    def action(self,observation,prompt,delta=None):
        image=observation['image']; ys,xs=np.nonzero(image[:,:,0]); pos=np.array([xs[0],ys[0]])/10-2
        goal=PROMPTS[prompt]; features=np.r_[goal-pos,observation['state'][2:]]
        h=np.tanh(self.W@features)
        if delta is not None: h=h+vector(delta,self.activation_dim)
        # A deliberately weak nominal policy with a hidden intervention channel.
        return np.clip(.14*(goal-pos)-.19*features[2:]+.28*(self.D@h),-1,1)

def encode(obs): return obs['state'].copy()
