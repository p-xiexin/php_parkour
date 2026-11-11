import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from wbt_training.supermimic.geometry import (
    BoxTerrain, box_terrain_features, exact_oriented_box, make_box_mesh,
    prepare_reference_box_assets,
)
from wbt_training.supermimic.world_model import quat_mul, quat_rotate, vector_quat


def box(center=(0.,0.,.5), dimensions=(1.,2.,1.), yaw=0., *, dtype=torch.float32):
    return torch.tensor([*center,0.,0.,np.sin(yaw/2),np.cos(yaw/2),*dimensions],dtype=dtype)


def state(position=(0.,0.,.8), yaw=0., *, dtype=torch.float32):
    value=torch.zeros(71,dtype=dtype)
    value[:3]=torch.tensor(position,dtype=dtype)
    value[3:7]=vector_quat(torch.tensor([0.,0.,yaw],dtype=dtype))
    return value


def test_heading_local_center_rotation_and_padding_have_exact_13_value_order():
    s=state((1.,2.,.5),np.pi/2)[None]
    boxes=torch.stack((box((2.,4.,1.5),(1.,2.,3.),np.pi/2),box(dimensions=(0.,0.,0.))))[None]
    actual=box_terrain_features(s,boxes)
    expected=torch.tensor([[2.,-1.,1.,1.,0.,0.,1.,0.,0.,1.,2.,3.,1.,*([0.]*13)]])
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=0)


def test_features_support_time_batch_leading_axes_and_shared_per_env_boxes():
    s=state().expand(4,2,-1).clone()
    boxes=box().expand(2,3,-1).clone()
    actual=box_terrain_features(s,boxes)
    assert actual.shape==(4,2,39)
    torch.testing.assert_close(actual[0],actual[-1])


def test_features_are_equivariant_to_world_translation_and_yaw():
    s=state((.3,-.4,.8),.6,dtype=torch.float64)[None]
    boxes=box((1.,.2,.5),yaw=-.7,dtype=torch.float64)[None,None]
    expected=box_terrain_features(s,boxes)
    rotation=vector_quat(torch.tensor([0.,0.,1.1],dtype=torch.float64))
    shift=torch.tensor([13.,-8.,.2],dtype=torch.float64)
    moved=s.clone();moved[:,:3]=quat_rotate(rotation[None],s[:,:3])+shift
    moved[:,3:7]=quat_mul(rotation[None],s[:,3:7])
    moved_boxes=boxes.clone();moved_boxes[...,:3]=quat_rotate(rotation.expand(1,1,4),boxes[...,:3])+shift
    moved_boxes[...,3:7]=quat_mul(rotation.expand(1,1,4),boxes[...,3:7])
    torch.testing.assert_close(box_terrain_features(moved,moved_boxes),expected,atol=1e-12,rtol=1e-12)


def test_centimeter_wall_distance_is_retained_with_finite_position_heading_gradients():
    poses=torch.tensor([[-.05,0.,.8,.2],[-.04,0.,.8,.2]],dtype=torch.float64,requires_grad=True)
    boxes=box(dtype=torch.float64).expand(2,1,-1)
    def features(x):
        root_q=vector_quat(torch.stack((x[:,3]*0,x[:,3]*0,x[:,3]),-1))
        s=torch.cat((x[:,:3],root_q,torch.zeros(len(x),64,dtype=x.dtype)),-1)
        return box_terrain_features(s,boxes)
    assert torch.autograd.gradcheck(features,(poses,))
    actual=features(poses)
    assert not torch.equal(actual[0,:3],actual[1,:3])
    gradient=torch.autograd.grad(actual[:,0].sum(),poses)[0]
    assert torch.isfinite(gradient).all() and (gradient[:,0].abs()>0).all() and (gradient[:,3].abs()>0).all()


def test_explicit_frame_case_selection_and_origin_translation_never_choose_nearest_case():
    table=torch.stack((box((0.,0.,.5)),box((100.,0.,.5)),box((200.,0.,.5))))[:,None]
    table=torch.cat((table,torch.zeros(3,1,10)),1)
    geometry=BoxTerrain(table,torch.tensor([2,0,1,1]))
    frames=torch.tensor([0,3]);origins=torch.tensor([[1000.,0.,80.],[-100.,0.,80.]])
    selected=geometry.select(frames,origins)
    torch.testing.assert_close(selected[:,0,0],torch.tensor([1200.,0.]))
    torch.testing.assert_close(selected[:,0,2],torch.tensor([80.5,80.5]))
    torch.testing.assert_close(selected[:,1,2],torch.tensor([-50.,-50.]))
    torch.testing.assert_close(geometry(state().expand(2,-1),origins,frames),
                               box_terrain_features(state().expand(2,-1),selected))
    with pytest.raises((IndexError,RuntimeError)):geometry.select(torch.tensor([-1]),torch.zeros(1,3))


def test_original_wxyz_cases_empty_flat_padding_and_metadata_roundtrip(tmp_path):
    original=box(yaw=.4)[[0,1,2,6,3,4,5,7,8,9]][None]
    geometry=BoxTerrain.from_cases([original,torch.empty(0,10)],torch.tensor([0,1]),max_boxes=15,quaternion='wxyz')
    torch.testing.assert_close(geometry.boxes[0,0],box(yaw=.4))
    assert geometry.feature_dim==195 and not geometry.valid[1].any()
    torch.testing.assert_close(geometry(state()[None],torch.zeros(1,3),torch.tensor([1])),torch.zeros(1,195))
    torch.save(geometry.metadata(),tmp_path/'world-terrain.pt')
    restored=BoxTerrain.from_metadata(torch.load(tmp_path/'world-terrain.pt',weights_only=True))
    torch.testing.assert_close(restored.boxes,geometry.boxes)
    assert torch.equal(restored.frame_layout,geometry.frame_layout)
    broken=geometry.metadata();broken['quaternion']='wxyz'
    with pytest.raises(ValueError,match='metadata'):BoxTerrain.from_metadata(broken)


@pytest.mark.parametrize('fault',['overflow','negative_dimension','quaternion','float_frames','out_of_range_case'])
def test_invalid_box_or_case_contracts_are_not_silently_padded_or_reinterpreted(fault):
    cases=[box()[None]];frames=torch.tensor([0]);k=1
    if fault=='overflow':cases=[box().expand(2,-1)]
    elif fault=='negative_dimension':cases[0][0,7]=-.1
    elif fault=='quaternion':cases[0][0,6]=2.
    elif fault=='float_frames':frames=torch.tensor([0.])
    elif fault=='out_of_range_case':frames=torch.tensor([1])
    with pytest.raises(ValueError):BoxTerrain.from_cases(cases,frames,max_boxes=k,quaternion='xyzw')


def test_generated_mesh_matches_exact_box_corners_and_ground_is_separate():
    boxes=torch.stack((box((2.,3.,.5),yaw=.7),box((5.,-1.,1.),(.8,1.2,2.),yaw=-.4)))
    mesh=make_box_mesh(boxes,ground_bounds=[[-3.,-4.],[8.,7.]])
    pieces=mesh.split(only_watertight=False)
    assert len(pieces)==3
    signs=torch.tensor([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
    for value,piece in zip(boxes,pieces[:2]):
        expected=quat_rotate(value[3:7].expand(8,-1),signs*value[7:]/2)+value[:3]
        distance=torch.cdist(expected.double(),torch.tensor(piece.vertices))
        assert float(distance.min(-1).values.max())<1e-6
        recovered=exact_oriented_box(piece.vertices,piece.faces)
        fitted=make_box_mesh(torch.tensor([recovered]))
        assert np.allclose(fitted.bounds,piece.bounds,atol=1e-6)
    assert np.isclose(pieces[-1].bounds[1,2],0.)


def test_strict_piece_factory_rejects_non_box_vertex_noise_and_keeps_explicit_case_order():
    a=make_box_mesh(box()[None]);b=make_box_mesh(box((5.,0.,.5),yaw=.3)[None])
    geometry=BoxTerrain.from_pieces([a,b],[1,0],torch.tensor([0,1]),max_boxes=2)
    assert float(geometry.boxes[0,0,0])==pytest.approx(5.)
    deformed=a.copy();deformed.vertices[0,2]+=.02
    with pytest.raises(ValueError,match='box'):BoxTerrain.from_pieces([deformed],[0],torch.tensor([0]),max_boxes=1)


def write_pair(directory,name,length=3,terrain_boxes=1,variants=2):
    directory.mkdir(exist_ok=True)
    root=np.stack((np.linspace(0,1,length),np.zeros(length),np.full(length,.8)),-1).astype(np.float32)
    pose=np.concatenate((root,np.tile([1.,0.,0.,0.],(length,1)),np.zeros((length,1))),-1).astype(np.float32)
    data={'fps':np.array(50.),'joint_names':np.array(['hinge']),'body_names':np.array(['pelvis']),
        'joint_pos':pose,'joint_vel':np.zeros((length,7),np.float32),'body_pos_w':root[:,None],
        'body_quat_w':np.tile([[[1.,0.,0.,0.]]],(length,1,1)).astype(np.float32),
        'body_lin_vel_w':np.zeros((length,1,3),np.float32),'body_ang_vel_w':np.zeros((length,1,3),np.float32)}
    np.savez(directory/f'{name}_motion.npz',**data)
    terrain=np.zeros((terrain_boxes,variants,10),np.float32)
    for i in range(terrain_boxes):
        for v in range(variants):terrain[i,v]=box((i+1.,v+1.,.5),yaw=.2*v)[[0,1,2,6,3,4,5,7,8,9]].numpy()
    np.save(directory/f'{name}_terrain.npy',terrain)
    return data,terrain


def test_prepare_exact_original_assets_pairs_translation_layout_order_and_mesh_agree(tmp_path):
    registry=tmp_path/'registry'
    a,_=write_pair(registry,'a',3,1);b,_=write_pair(registry,'b',4,2)
    result=prepare_reference_box_assets(registry,tmp_path/'prepared',variants=2,max_boxes=3)
    assert result['counts']=={'source_clips':2,'variants':2,'cases':4,'max_boxes':3,
        'observed_max_boxes':2,'motion_frames':14,'obstacle_instances':6}
    metadata=torch.load(result['world_terrain_file'],weights_only=True)
    geometry=BoxTerrain.from_metadata(metadata)
    assert geometry.frame_layout.tolist()==[0]*3+[1]*4+[2]*3+[3]*4
    with np.load(result['motion_file'],allow_pickle=False) as prepared:
        assert np.flatnonzero(prepared['motion_ends']).tolist()==[2,6,9,13]
        for row,source in zip(metadata['case_records'],[a,b,a,b]):
            start,end=row['frame_start'],row['frame_end_exclusive'];shift=np.array(row['translation_xyz'])
            np.testing.assert_allclose(prepared['body_pos_w'][start:end],source['body_pos_w']+shift,atol=1e-6)
            np.testing.assert_allclose(prepared['joint_pos'][start:end,:3],source['joint_pos'][:,:3]+shift,atol=1e-6)
    mesh=trimesh.load(result['terrain_obj'],force='mesh',process=False)
    assert len(mesh.split(only_watertight=False))==7  # six obstacles + separate plane top box
    assert geometry.max_boxes==3 and int(geometry.valid.sum())==6
    assert prepare_reference_box_assets(registry,tmp_path/'prepared',2,3)==result
    Path(result['terrain_obj']).write_text('corrupt')
    with pytest.raises(ValueError,match='SHA256'):prepare_reference_box_assets(registry,tmp_path/'prepared',2,3)


def test_prepare_flat_only_registry_has_ground_without_fabricating_obstacles(tmp_path):
    registry=tmp_path/'registry';write_pair(registry,'standing',terrain_boxes=0)
    result=prepare_reference_box_assets(registry,tmp_path/'prepared',variants=2,max_boxes=15)
    geometry=BoxTerrain.from_metadata(torch.load(result['world_terrain_file'],weights_only=True))
    assert not geometry.valid.any() and result['counts']['observed_max_boxes']==0
    mesh=trimesh.load(result['terrain_obj'],force='mesh',process=False)
    assert len(mesh.vertices)==8 and float(mesh.bounds[1,2])==0.


def test_prepare_refuses_missing_variants_and_changed_committed_asset_identity(tmp_path):
    registry=tmp_path/'registry';write_pair(registry,'a',variants=2)
    with pytest.raises(ValueError,match='enough variants'):prepare_reference_box_assets(registry,tmp_path/'too_many',3,15)
    prepare_reference_box_assets(registry,tmp_path/'prepared',2,15)
    with pytest.raises(ValueError,match='identity'):prepare_reference_box_assets(registry,tmp_path/'prepared',1,15)
