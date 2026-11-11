"""Independent complete pinned WorldModel, including original BCE training code.

Retained source files execute unchanged. The only test shims replace optional
mjlab math primitives and supply the PHP/box task boundary, without importing
our production quaternion, StateSpec, dynamics or termination implementation.
"""
import ast
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from wbt_training.supermimic.world_model import WorldModel,vector_quat


def _matrix(q):
    w,x,y,z=F.normalize(q,dim=-1).unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)


def _multiply(a,b):
    aw,ax,ay,az=a.unbind(-1);bw,bx,by,bz=b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,
        aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw),-1)


def _apply(q,v):return (_matrix(q)@v.unsqueeze(-1)).squeeze(-1)
def _inverse_apply(q,v):return (_matrix(q).transpose(-1,-2)@v.unsqueeze(-1)).squeeze(-1)
def _conjugate(q):return q*q.new_tensor([1.,-1.,-1.,-1.])

def _unexercised(*args,**kwargs):
    raise AssertionError('The complete model oracle used an unexpected extra mjlab primitive')


def _extract_function(path,name,namespace):
    node=next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),namespace)
    return namespace[name]


@pytest.fixture(scope='module')
def reference():
    root=Path(__file__).resolve().parents[1]/'reference/yhx1203-supermimic-parkour'
    assert 'f398519453a25b3f10722626b7356266d8b7f875' in (root/'REVISION').read_text()
    names=['mjlab','mjlab.utils','mjlab.utils.lab_api','mjlab.utils.lab_api.math']
    previous={name:sys.modules.get(name) for name in names}
    for name in names:sys.modules[name]=types.ModuleType(name)
    primitive=sys.modules[names[-1]]
    for name in ['matrix_from_quat','quat_apply','quat_apply_inverse','quat_conjugate','quat_error_magnitude',
                 'quat_from_angle_axis','quat_inv','quat_mul','yaw_quat']:
        setattr(primitive,name,{'matrix_from_quat':_matrix,'quat_apply':_apply,'quat_apply_inverse':_inverse_apply,
            'quat_conjugate':_conjugate,'quat_inv':_conjugate,'quat_mul':_multiply}.get(name,_unexercised))
    package='_pinned_yhx_complete_world_test';pkg=types.ModuleType(package);pkg.__path__=[str(root)];sys.modules[package]=pkg
    core=types.ModuleType(package+'.core');core.__path__=[str(root/'core')];sys.modules[core.__name__]=core
    modules={}
    def load(name,path):
        spec=importlib.util.spec_from_file_location(package+'.'+name,path)
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);modules[name]=mod
        return mod
    try:
        for name in ['rotations','state_spec','dynamics']:load('core.'+name,root/'core'/f'{name}.py')
        rotations=load('rotations',root/'rotations.py')
        mdp=types.ModuleType(package+'.mdp');mdp.NUM_J=29;mdp.XI_DIM=33
        mdp.__dict__.update(torch=torch,yaw_mat=rotations.yaw_mat,mat_to_6d=rotations.mat_to_6d,quat_to_mat=rotations.quat_to_mat)
        for name in ['terrain_features','normalize_xi']:_extract_function(root/'mdp.py',name,mdp.__dict__)
        sys.modules[mdp.__name__]=mdp;modules['mdp']=mdp
        load('networks',root/'networks.py')
    finally:
        for name,value in previous.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    modules['root']=root
    return modules


def _source_state(x):
    q=torch.cat((x[...,6:7],x[...,3:6]),-1)
    return x[...,:3],_matrix(q),x[...,7:10],x[...,10:13],x[...,13:42],x[...,42:]


def _flatten_source(S,rotations,php=True):
    p,R,v,w,q,qd=S;quat=rotations.mat_to_quat(R)
    if php:quat=torch.cat((quat[...,1:],quat[...,:1]),-1)
    return torch.cat((p,quat,v,w,q,qd),-1)


def _proxy_errors(x):
    # Shared task-interface fixture: only state->three errors is supplied by the
    # adapter; complete source and production WorldModels compute their own head.
    position=x[...,:3].norm(dim=-1)
    tilt=(1-2*(x[...,3].square()+x[...,4].square())-.9).abs()
    ee=x[...,13:19].reshape(*x.shape[:-1],2,3).norm(dim=-1).amax(-1)
    return torch.stack((position,tilt,ee),-1)


@pytest.mark.parametrize('boxes',[0,3,15])
def test_complete_original_world_model_values_bce_and_all_input_gradients(reference,boxes):
    torch.manual_seed(623);rotations=reference['rotations'];mdp=reference['mdp']
    nominal=torch.linspace(-.3,.2,29);scales=torch.linspace(.7,1.3,29);thresholds=(.4,.7,.35)
    model=WorldModel(71,29,13*boxes,33,hidden=(32,24),nominal_dof_pos=nominal.tolist(),
        action_scales=scales.tolist(),termination_thresholds=thresholds)
    with torch.no_grad():model.dynamics.mlp.net[-1].weight.normal_(std=.02);model.dynamics.mlp.net[-1].bias.normal_(std=.01)
    original=reference['networks'].WorldModel(terrain_dim=13*boxes,hidden=(32,24),termination_thresholds=thresholds)
    original.dynamics.load_state_dict(model.dynamics.state_dict())
    original.term_head.load_state_dict(model.term_head.state_dict())
    state=torch.randn(6,71)*.3;state[:,2]+=.9;state[:,3:7]=vector_quat(torch.randn(6,3)*.5)
    state[0,3:7]*=-1
    target=torch.randn(6,29)*.3;context=torch.randn(6,33)*.002;context[:,0]+=.75
    raw_boxes=torch.randn(6,boxes,10)*.3
    if boxes:
        raw_boxes[...,2]+=.8;raw_boxes[...,3:7]=F.normalize(torch.randn(6,boxes,4),dim=-1);raw_boxes[...,7:]=raw_boxes[...,7:].abs()+.1
        raw_boxes[:,-1,2]=-50;raw_boxes[:,-1,7:]=0
    for x in (state,target,raw_boxes,context):x.requires_grad_(True)
    S=_source_state(state);xi=torch.cat((context[:,:1],-context[:,1:30],context[:,30:],raw_boxes.flatten(-2)),-1)
    xi_normalized=mdp.normalize_xi(xi);action=(target-(nominal+context[:,1:30]))/scales
    terrain=mdp.terrain_features(S,xi_normalized)
    torch.testing.assert_close(model.inputs(state,target,terrain,context),original.inputs(S,action,xi_normalized),atol=5e-7,rtol=3e-6)
    expected_S=original.step(S,action,xi_normalized);expected=_flatten_source(expected_S,rotations)
    actual=model(state,target,terrain,context)
    torch.testing.assert_close(actual,expected,atol=7e-7,rtol=5e-6)
    errors=torch.randn(6,3,requires_grad=True)*.3
    expected_logits=original.termination_logits(tuple(errors.unbind(-1)));actual_logits=model.termination_logits(errors)
    torch.testing.assert_close(actual_logits,expected_logits,atol=0,rtol=0)
    expected_head_grad,=torch.autograd.grad(expected_logits.sum(),errors,retain_graph=True)
    actual_head_grad,=torch.autograd.grad(actual_logits.sum(),errors,retain_graph=True)
    torch.testing.assert_close(actual_head_grad,expected_head_grad,atol=0,rtol=0)
    labels=torch.tensor([0.,1.,0.,0.,1.,1.])
    expected_bce=F.binary_cross_entropy_with_logits(original.termination_logits(tuple(_proxy_errors(expected).unbind(-1))),labels)
    actual_bce=F.binary_cross_entropy_with_logits(model.termination_logits(_proxy_errors(actual)),labels)
    torch.testing.assert_close(actual_bce,expected_bce,atol=1e-7,rtol=1e-6)
    weights=torch.randn_like(actual)
    inputs=(state,target,raw_boxes,context)
    expected_grads=torch.autograd.grad((expected*weights).sum()+expected_bce,inputs,retain_graph=True)
    actual_grads=torch.autograd.grad((actual*weights).sum()+actual_bce,inputs,retain_graph=True)
    for a,b in zip(actual_grads,expected_grads):
        assert torch.isfinite(a).all();torch.testing.assert_close(a,b,atol=4e-6,rtol=5e-5)
    # Execute the original nested _wm_err unchanged, not a recreated loss formula.
    def unflatten(x):
        return x[...,:3],rotations.quat_to_mat(x[...,3:7]),x[...,7:10],x[...,10:13],x[...,13:42],x[...,42:]
    original_task=types.SimpleNamespace(termination_errors=lambda S,f:tuple(_proxy_errors(_flatten_source(S,rotations)).unbind(-1)))
    namespace={'torch':torch,'wm':original,'unflatten_state':unflatten,'mdp':original_task,
        'motion':types.SimpleNamespace(clip_id=torch.zeros(100,dtype=torch.long),clip_end=torch.tensor([99]))}
    wm_err=_extract_function(reference['root']/'train.py','_wm_err',namespace)
    truth=state.detach().clone();truth[...,:3]+=.01;truth[...,7:]+=.02
    source_truth=_flatten_source(_source_state(truth),rotations,php=False).reshape(2,3,71)
    shape_S=tuple(x.reshape(2,3,*x.shape[1:]) for x in expected_S)
    mask=torch.tensor([[1.,1.,0.],[1.,0.,0.]])
    expected_loss,_,_=wm_err(shape_S,source_truth,mask,torch.arange(6).reshape(2,3),labels.reshape(2,3))
    sq=model.state_error(actual,truth).square().sum(-1).reshape(2,3)
    bce=F.binary_cross_entropy_with_logits(model.termination_logits(_proxy_errors(actual)),labels,reduction='none').reshape(2,3)
    actual_loss=((sq+bce)*mask).sum()/mask.sum()
    torch.testing.assert_close(actual_loss,expected_loss,atol=4e-6,rtol=2e-5)
    actual_grad,=torch.autograd.grad(actual_loss,target,retain_graph=True)
    expected_grad,=torch.autograd.grad(expected_loss,target)
    torch.testing.assert_close(actual_grad,expected_grad,atol=4e-6,rtol=4e-5)
