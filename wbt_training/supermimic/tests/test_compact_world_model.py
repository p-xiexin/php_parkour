"""Format11 contracts for the complete reference dynamics/termination model."""
import copy
from types import SimpleNamespace

import pytest
import torch

from wbt_training.supermimic.world_model import (
    MODEL_FORMAT_VERSION,ReferenceStateSpec,WorldModel,from_reference_state,masked_world_loss,
    model_context,normalize_context,prepare_world_batch,quat_mul,quat_rotate,
    to_reference_state,vector_quat,
)


def network(terrain_dim=39):
    torch.manual_seed(217)
    result=WorldModel(71,29,terrain_dim,33,hidden=(32,24),nominal_dof_pos=torch.linspace(-.2,.2,29).tolist())
    with torch.no_grad():
        result.dynamics.mlp.net[-1].weight.normal_(std=.02);result.dynamics.mlp.net[-1].bias.normal_(std=.01)
    return result


def samples(leading=(4,),terrain_dim=39):
    torch.manual_seed(29)
    state=torch.randn(*leading,71)*.1;state[...,2]+=.8
    state[...,3:7]=vector_quat(torch.randn(*leading,3)*.2)
    action=torch.randn(*leading,29)*.2;terrain=torch.randn(*leading,terrain_dim)*.3
    context=torch.randn(*leading,33)*.003;context[...,0]+=.75
    nxt=from_reference_state(ReferenceStateSpec().integrate(to_reference_state(state),torch.randn(*leading,70)*.01))
    return state,action,terrain,context,nxt


def test_context33_converts_local_calibration_to_reference_encoder_bias():
    context=torch.zeros(2,33);context[:,0]=.75;context[:,1:30]=.01;context[:,30:33]=-.05
    normalized=normalize_context(context)
    torch.testing.assert_close(normalized[:,0],torch.zeros(2))
    torch.testing.assert_close(normalized[:,1:30],-torch.ones(2,29))
    torch.testing.assert_close(normalized[:,30:33],-torch.ones(2,3))
    assert model_context({'context':context}) is context
    with pytest.raises(ValueError,match='33D'):model_context({'context':torch.zeros(2,830)})


@pytest.mark.parametrize('leading',[(4,),(2,3),()])
def test_complete_world_model_has_original_parameter_tree_and_no_custom_force_path(leading):
    model=network();state,action,terrain,context,_=samples(leading)
    assert model.dynamics.mlp.net[0].in_features==133+39 and model.dynamics.mlp.net[-1].out_features==70
    assert model.term_head.net[0].in_features==6 and model.term_head.net[-1].out_features==1
    assert [m.out_features for m in model.term_head.net if isinstance(m,torch.nn.Linear)]==[64,64,1]
    assert not any(isinstance(m,torch.nn.LayerNorm) for m in model.modules())
    assert not any('contact' in name for name in model.state_dict())
    assert not hasattr(model,'update_statistics') and not hasattr(model,'refit_preserving_function')
    predicted=model(state,action,terrain,context)
    assert isinstance(predicted,torch.Tensor) and predicted.shape==state.shape
    torch.testing.assert_close(from_reference_state(to_reference_state(state)),state,atol=2e-7,rtol=1e-6)


def test_zero_dynamics_uses_constant_velocity_integration():
    model=WorldModel(71,29,0,33,hidden=(16,8),dt=.03)
    state,action,terrain,context,_=samples(terrain_dim=0)
    predicted=model(state,action,terrain,context)
    torch.testing.assert_close(predicted[:,:3],state[:,:3]+.03*state[:,7:10])
    torch.testing.assert_close(predicted[:,13:42],state[:,13:42]+.03*state[:,42:])
    torch.testing.assert_close(predicted[:,7:10],state[:,7:10])
    torch.testing.assert_close(predicted[:,10:13],state[:,10:13],atol=1e-7,rtol=1e-6)


def test_failure_head_scales_errors_and_keeps_state_input_gradient():
    model=network();state,action,terrain,context,_=samples();action.requires_grad_(True)
    predicted=model(state,action,terrain,context)
    errors=torch.stack((predicted[:,:3].norm(dim=-1),predicted[:,3].abs(),predicted[:,13:16].norm(dim=-1)),-1)
    logits=model.termination_logits(errors)
    torch.testing.assert_close(logits,model.termination_logits(tuple(errors.unbind(-1))))
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor([0.,1.,0.,1.]))
    dynamics_grad,action_grad,head_grad=torch.autograd.grad(loss,(model.dynamics.mlp.net[0].weight,action,model.term_head.net[0].weight))
    assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in (dynamics_grad,action_grad,head_grad))
    torch.testing.assert_close(model.term_scale,1/torch.tensor([.5,.8,.5]))


def test_global_yaw_changes_physical_state_but_not_local_dynamics():
    model=network();state,action,terrain,context,_=samples()
    yaw=vector_quat(torch.tensor([[0.,0.,1.2]]).expand(4,-1))
    def rotate(s):
        return torch.cat((quat_rotate(yaw,s[...,:3]),quat_mul(yaw,s[...,3:7]),
            quat_rotate(yaw,s[...,7:10]),quat_rotate(yaw,s[...,10:13]),s[...,13:]),-1)
    torch.testing.assert_close(model(rotate(state),action,terrain,context),rotate(model(state,action,terrain,context)),atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize('version',[7,8,9,10,10.5,None])
def test_all_previous_formats_rejected_before_parameter_load(version):
    model=network();before={k:v.clone() for k,v in model.state_dict().items()};saved=copy.deepcopy(before)
    if version is None:saved.pop('format_version')
    else:saved['format_version']=torch.tensor(version)
    saved['dynamics.mlp.net.0.weight'].zero_()
    with pytest.raises(ValueError,match='format 11'):model.load_state_dict(saved)
    for name,value in model.state_dict().items():torch.testing.assert_close(value,before[name],atol=0,rtol=0)
    assert MODEL_FORMAT_VERSION==11


def test_fullgraph_dynamics_termination_bce_and_input_gradients_match_eager():
    model=network();state,action,terrain,context,nxt=samples((2,))
    for value in (state,action,terrain,context):value.requires_grad_(True)
    def loss(s,a,t,c):
        pred=model(s,a,t,c)
        errors=torch.stack((pred[:,:3].norm(dim=-1),pred[:,3].abs(),pred[:,13:16].norm(dim=-1)),-1)
        bce=torch.nn.functional.binary_cross_entropy_with_logits(model.termination_logits(errors),torch.tensor([0.,1.]))
        return model.state_error(pred,nxt).square().sum(-1).mean()+bce
    expected=loss(state,action,terrain,context)
    expected_grad=torch.autograd.grad(expected,(state,action,terrain,context))
    compiled=torch.compile(loss,fullgraph=True,backend='aot_eager');actual=compiled(state,action,terrain,context)
    actual_grad=torch.autograd.grad(actual,(state,action,terrain,context))
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
    for a,b in zip(actual_grad,expected_grad):
        assert torch.isfinite(a).all();torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-4)


def test_masked_loss_uses_prepared_php_reference_and_true_failure_bce_without_padding():
    model=network();state,action,_,context,nxt=samples((2,3));seen=[]
    def reference_sequence(frame,origin,horizon):
        assert horizon==0
        return {'frame':frame[None],'origin':origin[None]}
    def terrain(pred,origin,frame):
        seen.append(frame.clone())
        return pred[:,:1].expand(-1,39)*.01+origin[:,:1]+frame[:,None]*.001
    def tracking_errors(pred,reference,com,relative):
        assert reference['frame'].shape==(2,) and com.shape==(2,32,3)
        target=relative[0][:,0]
        return torch.stack(((pred[:,:3]-target).norm(dim=-1),pred[:,3].abs(),pred[:,13:16].norm(dim=-1)),-1)
    task=SimpleNamespace(reference_sequence=reference_sequence,world_terrain=terrain,tracking_errors=tracking_errors)
    batch={'current/state':state,'current/context':context,'current/env_origin':torch.zeros(2,3,3),
        'current/frame':torch.tensor([[3,4,5],[10,11,12]]),'next/frame':torch.tensor([[3,4,5],[10,11,12]]),
        'current/relative_body_target_pos':torch.ones(2,3,14,3),'current/relative_body_target_quat':torch.zeros(2,3,14,4),
        'next/state':nxt,'next/terminated':torch.tensor([[False,True,False],[False,True,True]]),
        'next/controller/joint_control/_applied_position_targets':action,'mask':torch.tensor([[1.,1.,0.],[1.,0.,0.]]),
        'env_id':torch.tensor([1,3])}
    com=torch.randn(4,32,3);prepare_world_batch(task,com,batch)
    torch.testing.assert_close(batch['com_offsets'],com[[1,3]])
    assert batch['references']['frame'].shape==(2,3)
    first=masked_world_loss(model,task,batch)
    assert [x.tolist() for x in seen]==[[3,10],[4,10],[4,10]]
    changed={key:value.clone() if isinstance(value,torch.Tensor) else value for key,value in batch.items()}
    masked=batch['mask']==0
    for key in ('next/controller/joint_control/_applied_position_targets','current/context','current/env_origin','current/relative_body_target_pos'):
        changed[key][masked]=999.
    changed['current/frame'][masked]=999;changed['next/terminated'][masked]=False
    prepare_world_batch(task,com,changed);second=masked_world_loss(model,task,changed)
    torch.testing.assert_close(second,first,atol=0,rtol=0)
    grads=torch.autograd.grad(first,tuple(model.parameters()),retain_graph=True)
    other=torch.autograd.grad(second,tuple(model.parameters()))
    for a,b in zip(other,grads):torch.testing.assert_close(a,b,atol=0,rtol=0)
