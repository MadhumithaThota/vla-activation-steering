import numpy as np
import pytest
torch=pytest.importorskip('torch')
from steering.torch_adapter import HookedPolicy


def test_hook_changes_actions_without_weights_or_hook_leak():
    model=torch.nn.Sequential(torch.nn.Linear(3,3,bias=False),torch.nn.Linear(3,2,bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(3)); model[1].weight.copy_(torch.tensor([[1.,0,0],[0,1.,0]]))
    before=[p.detach().clone() for p in model.parameters()]
    def decode(o,p): return model(torch.tensor(o,dtype=torch.float32)[None]).cpu().numpy()[0]
    policy=HookedPolicy(model,model[0],3,decode)
    np.testing.assert_allclose(policy.action([1,2,3],''),[1,2]); np.testing.assert_allclose(policy.action([1,2,3],'',np.array([.5,-.5,2.])),[1.5,1.5])
    np.testing.assert_allclose(policy.action([1,2,3],''),[1,2]); assert not model[0]._forward_hooks
    assert all(torch.equal(a,b) for a,b in zip(before,model.parameters()))


def test_tuple_last_token_and_cleanup_on_failure():
    class Layer(torch.nn.Module):
        def forward(self,x): return x,'metadata'
    module=Layer(); model=torch.nn.Sequential(module)
    def decode(o,p):
        h,meta=model(torch.zeros((1,2,3))); assert meta=='metadata'
        if p=='error': raise RuntimeError('decode failed')
        return h.reshape(-1).numpy()
    policy=HookedPolicy(model,module,3,decode,tokens='last')
    np.testing.assert_allclose(policy.action(None,'',np.ones(3)),[0,0,0,1,1,1])
    with pytest.raises(RuntimeError): policy.action(None,'error',np.ones(3))
    assert not module._forward_hooks


def test_ffn_input_coefficient_hook_and_capture():
    layer=torch.nn.Linear(3,2,bias=False)
    with torch.no_grad(): layer.weight.copy_(torch.tensor([[1.,0,0],[0,2.,0]]))
    def decode(o,p): return layer(torch.tensor([[1.,2.,3.]])).numpy()[0]
    policy=HookedPolicy(layer,layer,3,decode,site='input')
    np.testing.assert_allclose(policy.action(None,'',np.array([1.,-1.,0.])),[2,2])
    a,h=policy.capture(None,''); np.testing.assert_allclose(a,[1,4]); np.testing.assert_allclose(h,[[1,2,3]])
    assert not layer._forward_pre_hooks and not layer.weight.requires_grad


def test_auto_layer_selection():
    from steering.backends.openvla import choose_layer
    class Block(torch.nn.Module):
        def __init__(self): super().__init__(); self.mlp=torch.nn.Module(); self.mlp.down_proj=torch.nn.Linear(8,4)
    m=torch.nn.Module(); m.model=torch.nn.Module(); m.model.layers=torch.nn.ModuleList([Block() for _ in range(4)])
    name,layer=choose_layer(m,'auto','input'); assert name=='model.layers.3.mlp.down_proj' and layer.in_features==8


def test_mini_training_and_frozen_inference(tmp_path):
    from steering.mini_vla import train_mini,load_mini
    from steering.toy import PointRobot
    p=tmp_path/'mini.pt'; report=train_mini(p,seed=1,samples=256,epochs=2); assert np.isfinite(report['heldout_action_rmse'])
    policy=load_mini(p); env=PointRobot(); obs=env.observe(); prompt='move to the green marker'
    a=policy.action(obs,prompt); b=policy.action(obs,prompt,np.ones(32)*.5)
    assert a.shape==(2,) and not np.allclose(a,b) and all(not w.requires_grad for w in policy.model.parameters())
