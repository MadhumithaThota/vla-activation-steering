"""Official Hugging Face OpenVLA model interface; no reference-repo imports."""
import re
import numpy as np
from ..torch_adapter import HookedPolicy


def choose_layer(model,requested,site):
    if requested not in (None,'auto'): return requested,model.get_submodule(requested)
    suffix=r'\.layers\.(\d+)\.mlp\.down_proj$' if site=='input' else r'\.layers\.(\d+)$'
    candidates=[]
    for name,module in model.named_modules():
        match=re.search(suffix,name)
        if match: candidates.append((int(match.group(1)),name,module))
    if not candidates: raise ValueError('Cannot auto-select intervention layer; set backend.layer to a named module')
    candidates.sort(key=lambda x:x[0]); _,name,module=candidates[(len(candidates)*3)//4]
    return name,module


def load_policy(cfg,*,image_transform=None,action_transform=None):
    import torch
    from PIL import Image
    from transformers import AutoModelForVision2Seq, AutoProcessor
    device=cfg.get('device','cuda'); model_id=cfg['checkpoint']; site=cfg.get('site','input')
    if device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use a GPU/WSL or the toy CPU backend')
    if not cfg.get('trust_remote_code',False): raise ValueError('OpenVLA needs custom checkpoint code; review the checkpoint and explicitly enable trust_remote_code')
    dtype_name=cfg.get('dtype','bfloat16' if device.startswith('cuda') else 'float32')
    dtype={'bfloat16':torch.bfloat16,'float16':torch.float16,'float32':torch.float32}[dtype_name]
    revision=cfg.get('revision'); common={'trust_remote_code':True}
    if revision: common['revision']=revision
    processor=AutoProcessor.from_pretrained(model_id,**common)
    kwargs=dict(common,torch_dtype=dtype,low_cpu_mem_usage=True,attn_implementation=cfg.get('attention','eager'))
    quant=cfg.get('quantization',0)
    if quant:
        if quant not in (4,8) or not device.startswith('cuda'): raise ValueError('Quantization must be 4 or 8 on CUDA')
        from transformers import BitsAndBytesConfig
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=quant==4,load_in_8bit=quant==8,bnb_4bit_compute_dtype=dtype),device_map={'':device})
    model=AutoModelForVision2Seq.from_pretrained(model_id,**kwargs)
    if not quant: model=model.to(device)
    model.eval(); name,layer=choose_layer(model,cfg.get('layer','auto'),site)
    text=getattr(model.config,'text_config',model.config)
    dim=cfg.get('activation_dim') or (getattr(layer,'in_features',None) if site=='input' else getattr(layer,'out_features',None)) or text.hidden_size
    unnorm=cfg['unnorm_key']; image_key=cfg.get('image_key','agentview_image')
    if hasattr(model,'norm_stats') and unnorm not in model.norm_stats:
        raise ValueError(f'Invalid unnorm_key {unnorm!r}; available: {list(model.norm_stats)}')
    def decode(obs,prompt):
        image=Image.fromarray(np.asarray(obs[image_key],dtype=np.uint8)).convert('RGB')
        if image_transform is not None: image=image_transform(image)
        inputs=processor(f'In: What action should the robot take to {prompt.lower()}?\nOut:',image).to(device,dtype=dtype)
        a=np.asarray(model.predict_action(**inputs,unnorm_key=unnorm,do_sample=False),dtype=float).reshape(-1)
        return a if action_transform is None else action_transform(a)
    policy=HookedPolicy(model,layer,int(dim),decode,tokens=cfg.get('tokens','last'),site=site)
    policy.layer_name=name; policy.checkpoint_revision=getattr(model.config,'_commit_hash',None) or revision
    return policy
