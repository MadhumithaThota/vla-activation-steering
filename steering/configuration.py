"""Strict JSON experiment configuration and explicit overrides."""
from dataclasses import dataclass,field,replace
from pathlib import Path
import json
from .research_planner import ResearchConfig
from .research_control import METHODS

@dataclass(frozen=True)
class Experiment:
    backend: dict
    planner: ResearchConfig=field(default_factory=ResearchConfig)
    tasks: tuple=('green',)
    seeds: tuple=(7,)
    initial_ids: tuple=(0,)
    methods: tuple=('baseline','pss','lqr','hybrid','combined')
    steps: int=20
    video: bool=False
    save_arrays: bool=False
    def __post_init__(self):
        if self.backend.get('name') not in ('toy','mini','libero','robomimic'): raise ValueError('Unknown backend.name')
        if not self.tasks or not self.seeds or not self.initial_ids or not self.methods or self.steps<1: raise ValueError('Empty experiment or invalid step count')
        if any(m not in METHODS for m in self.methods): raise ValueError('Unknown method')
        for seq in (self.tasks,self.seeds,self.initial_ids,self.methods):
            if len(set(seq))!=len(seq): raise ValueError('Duplicate experiment coordinates')
        if any(not isinstance(s,int) or s<0 for s in (*self.seeds,*self.initial_ids)): raise ValueError('Seeds and initial IDs must be nonnegative integers')


def load_config(path):
    raw=json.loads(Path(path).read_text()); planner=ResearchConfig(**raw.pop('planner',{}))
    return Experiment(planner=planner,**raw)


def factory_for(cfg):
    name=cfg['name']
    if name in ('toy','mini'):
        from .backends.toy import ToyFactory
        return ToyFactory(cfg)
    if name=='libero':
        from .backends.libero import LiberoFactory
        return LiberoFactory(cfg)
    from .backends.robomimic import RoboMimicFactory
    return RoboMimicFactory(cfg)
