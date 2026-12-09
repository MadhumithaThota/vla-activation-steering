"""PyTorch activation intervention and inspection, independent of model architecture."""
import numpy as np
from .interfaces import vector

class HookedPolicy:
    """Output residual or input/FFN-coefficient intervention on one module.

    Every invocation of the module in one decode is intercepted, including
    autoregressive generation. Last/all token semantics are explicit. The
    adapter is single-threaded and assumes deterministic, stateless decoding.
    """
    def __init__(self,model,module,activation_dim,decode,*,tokens='last',site='output'):
        if tokens not in ('last','all') or site not in ('input','output') or activation_dim<1: raise ValueError('Invalid hook settings')
        self.model=model.eval(); self.module=module; self.activation_dim=activation_dim
        self.decode=decode; self.tokens=tokens; self.site=site
        for param in model.parameters(): param.requires_grad_(False)
    def _run(self,observation,prompt,delta=None,capture=False):
        import torch
        if delta is not None: delta=vector(delta,self.activation_dim)
        if not capture and (delta is None or not np.any(delta)):
            with torch.inference_mode(): return vector(self.decode(observation,prompt)),[]
        calls=0; captured=[]
        def transform(h):
            nonlocal calls
            calls+=1
            if not isinstance(h,torch.Tensor) or h.ndim not in (2,3) or h.shape[-1]!=self.activation_dim:
                raise ValueError('Selected module must expose [B,D] or [B,T,D] activations of configured width')
            if capture:
                selected=h[:,-1,:] if h.ndim==3 and self.tokens=='last' else h.reshape(-1,h.shape[-1])
                captured.append(selected.detach().float().mean(0).cpu().numpy().copy())
            if delta is None or not np.any(delta): return h
            perturb=torch.as_tensor(delta,device=h.device,dtype=h.dtype); changed=h.clone()
            if h.ndim==3 and self.tokens=='last': changed[:,-1,:]+=perturb
            else: changed+=perturb
            return changed
        def out_hook(module,args,output):
            return (transform(output[0]),*output[1:]) if isinstance(output,tuple) else transform(output)
        def in_hook(module,args):
            if not args: raise ValueError('Selected module has no positional tensor input')
            return (transform(args[0]),*args[1:])
        handle=self.module.register_forward_pre_hook(in_hook) if self.site=='input' else self.module.register_forward_hook(out_hook)
        try:
            with torch.inference_mode(): result=vector(self.decode(observation,prompt))
            if not calls: raise RuntimeError('Selected intervention module was never called')
            return result,captured
        finally: handle.remove()
    def action(self,observation,prompt,delta=None): return self._run(observation,prompt,delta)[0]
    def capture(self,observation,prompt):
        """Return action and one activation vector per module invocation."""
        action,rows=self._run(observation,prompt,capture=True)
        return action,np.stack(rows)


def openvla_policy(model_id,layer_name,unnorm_key,*,device='cuda',image_key='image',tokens='last',image_transform=None,action_transform=None):
    """Compatibility wrapper for the original example."""
    from .backends.openvla import load_policy
    return load_policy(dict(checkpoint=model_id,layer=layer_name,unnorm_key=unnorm_key,device=device,image_key=image_key,tokens=tokens,site='output',trust_remote_code=True),image_transform=image_transform,action_transform=action_transform)
