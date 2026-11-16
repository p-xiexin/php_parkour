"""Box terrain, height queries and forward kinematics."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
import yaml

from wbt_training.supermimic import environment
from wbt_training.supermimic.data import (
    build_reference_scene,
    make_box_mesh,
    prepare_box_cases,
    prepare_kinematics,
    reference_scene,
)
from wbt_training.supermimic.geometry import (
    BoxTerrain,
    Kinematics,
    TerrainScanner,
    quat_mul,
    quat_rotate,
    vector_quat,
)
from wbt_training.supermimic.tests.fk_reference import SerialKinematics


def test_level_batched_fk_preserves_branching_com_velocities_and_state_gradients():
    urdf = '''<robot name="branching">
      <link name="root"/><link name="left"/><link name="right"/>
      <link name="fixed_tip"/><link name="moving_tip"/>
      <joint name="a" type="revolute"><parent link="root"/><child link="left"/>
        <origin xyz="0 .2 -.1" rpy=".1 .2 .3"/><axis xyz="1 0 0"/></joint>
      <joint name="b" type="revolute"><parent link="root"/><child link="right"/>
        <origin xyz="0 -.2 -.1"/><axis xyz="0 1 0"/></joint>
      <joint name="fixed" type="fixed"><parent link="left"/><child link="fixed_tip"/>
        <origin xyz=".2 0 .1"/></joint>
      <joint name="c" type="revolute"><parent link="right"/><child link="moving_tip"/>
        <origin xyz="-.2 0 -.1"/><axis xyz="0 0 1"/></joint></robot>'''
    fk = Kinematics(**prepare_kinematics(urdf, ["a", "b", "c"], ["moving_tip", "root", "fixed_tip", "right"]))
    torch.manual_seed(17)
    state = torch.randn(12, 19)
    state[:, :3] *= 100
    state[:, 3:7] = vector_quat(torch.randn(12, 3)*.4)
    state.requires_grad_(True)
    randomized_com = torch.randn(12, 5, 3)*.1
    serial = SerialKinematics(urdf, ["a", "b", "c"], ["moving_tip", "root", "fixed_tip", "right"])(state, randomized_com)
    batched = fk.forward(state, randomized_com)
    weights = [torch.randn_like(value) for value in serial]
    for a, b in zip(serial, batched):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    loss_a = sum((value*weight).sum() for value, weight in zip(serial, weights))
    loss_b = sum((value*weight).sum() for value, weight in zip(batched, weights))
    grad_a = torch.autograd.grad(loss_a, state)[0]
    grad_b = torch.autograd.grad(loss_b, state)[0]
    torch.testing.assert_close(grad_a, grad_b, atol=1e-5, rtol=1e-5)
    compiled = torch.compile(fk.forward, fullgraph=True, backend="eager")
    for a, b in zip(batched, compiled(state, randomized_com)):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_level_batched_fk_supports_an_all_fixed_tree():
    urdf = '''<robot name="fixed"><link name="root"/><link name="tip"/>
      <joint name="fixed" type="fixed"><parent link="root"/><child link="tip"/>
      <origin xyz="1 0 0"/></joint></robot>'''
    fk = Kinematics(**prepare_kinematics(urdf, [], ["root", "tip"]))
    state = torch.zeros(2, 13)
    state[:, 6] = 1
    state[:, 12] = 2
    for a, b in zip(SerialKinematics(urdf, [], ["root", "tip"])(state), fk.forward(state)):
        torch.testing.assert_close(a, b)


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
    actual=BoxTerrain(boxes,torch.arange(len(boxes)))(s,torch.zeros_like(s[...,:3]),torch.arange(len(boxes)))
    expected=torch.tensor([[2.,-1.,1.,1.,0.,0.,1.,0.,0.,1.,2.,3.,1.,*([0.]*13)]])
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=0)


def test_features_support_time_batch_leading_axes_and_shared_per_env_boxes():
    s=state().expand(4,2,-1).clone()
    boxes=box().expand(2,3,-1).clone()
    actual=BoxTerrain(boxes,torch.arange(2))(s,torch.zeros(2,3),torch.arange(2))
    assert actual.shape==(4,2,39)
    torch.testing.assert_close(actual[0],actual[-1])


def test_features_are_equivariant_to_world_translation_and_yaw():
    s=state((.3,-.4,.8),.6,dtype=torch.float64)[None]
    boxes=box((1.,.2,.5),yaw=-.7,dtype=torch.float64)[None,None]
    expected=BoxTerrain(boxes,torch.tensor([0]))(s,torch.zeros_like(s[:,:3]),torch.tensor([0]))
    rotation=vector_quat(torch.tensor([0.,0.,1.1],dtype=torch.float64))
    shift=torch.tensor([13.,-8.,.2],dtype=torch.float64)
    moved=s.clone();moved[:,:3]=quat_rotate(rotation[None],s[:,:3])+shift
    moved[:,3:7]=quat_mul(rotation[None],s[:,3:7])
    moved_boxes=boxes.clone();moved_boxes[...,:3]=quat_rotate(rotation.expand(1,1,4),boxes[...,:3])+shift
    moved_boxes[...,3:7]=quat_mul(rotation.expand(1,1,4),boxes[...,3:7])
    torch.testing.assert_close(BoxTerrain(moved_boxes,torch.tensor([0]))(moved,torch.zeros_like(moved[:,:3]),torch.tensor([0])),expected,atol=1e-12,rtol=1e-12)


def test_centimeter_wall_distance_is_retained_with_finite_position_heading_gradients():
    poses=torch.tensor([[-.05,0.,.8,.2],[-.04,0.,.8,.2]],dtype=torch.float64,requires_grad=True)
    boxes=box(dtype=torch.float64).expand(2,1,-1)
    def features(x):
        root_q=vector_quat(torch.stack((x[:,3]*0,x[:,3]*0,x[:,3]),-1))
        s=torch.cat((x[:,:3],root_q,torch.zeros(len(x),64,dtype=x.dtype)),-1)
        return BoxTerrain(boxes,torch.arange(len(boxes)))(s,torch.zeros_like(s[:,:3]),torch.arange(len(boxes)))
    assert torch.autograd.gradcheck(features,(poses,))
    actual=features(poses)
    assert not torch.equal(actual[0,:3],actual[1,:3])
    gradient=torch.autograd.grad(actual[:,0].sum(),poses)[0]
    assert torch.isfinite(gradient).all() and (gradient[:,0].abs()>0).all() and (gradient[:,3].abs()>0).all()


def test_explicit_frame_case_selection_and_origin_translation_never_choose_nearest_case():
    table=torch.stack((box((0.,0.,.5)),box((100.,0.,.5)),box((200.,0.,.5))))[:,None]
    padding=torch.zeros(3,1,10);padding[...,2]=-50.;padding[...,6]=1.
    table=torch.cat((table,padding),1)
    geometry=BoxTerrain(table,torch.tensor([2,0,1,1]))
    frames=torch.tensor([0,3]);origins=torch.tensor([[1000.,0.,80.],[-100.,0.,80.]])
    actual=geometry(state().expand(2,-1),origins,frames).reshape(2,2,13)
    torch.testing.assert_close(actual[:,0,0],torch.tensor([1200.,0.]))
    torch.testing.assert_close(actual[:,0,2],torch.tensor([79.7,79.7]))
    assert actual[:,1].eq(0).all()
    with pytest.raises((IndexError,RuntimeError)):
        geometry(state()[None],torch.zeros(1,3),torch.tensor([-1]))


def test_prepared_wxyz_cases_and_empty_flat_padding():
    original=box(yaw=.4)[[0,1,2,6,3,4,5,7,8,9]][None]
    geometry=BoxTerrain(*prepare_box_cases([original,torch.empty(0,10)],torch.tensor([0,1]),max_boxes=15,quaternion='wxyz'))
    torch.testing.assert_close(geometry.boxes[0,0],box(yaw=.4))
    assert geometry.feature_dim==195 and not geometry.valid[1].any()
    torch.testing.assert_close(geometry(state()[None],torch.zeros(1,3),torch.tensor([1])),torch.zeros(1,195))


def test_box_preparation_rejects_capacity_overflow():
    with pytest.raises(ValueError, match="exceeding"):
        prepare_box_cases([box().expand(2,-1)], torch.tensor([0]), max_boxes=1, quaternion='xyzw')


@pytest.mark.parametrize('fault', ['negative_dimension', 'quaternion'])
def test_dataset_rejects_invalid_geometry_before_runtime(tmp_path, fault):
    registry=tmp_path/'registry'
    write_pair(registry, 'a')
    path=registry/'a_terrain.npy'
    terrain=np.load(path)
    terrain[0,0,7 if fault=='negative_dimension' else 3]=-1. if fault=='negative_dimension' else 2.
    np.save(path,terrain)
    with pytest.raises(ValueError, match='original boxes'):
        build_reference_scene(registry,2,15)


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
    assert np.isclose(pieces[-1].bounds[1,2],0.)


def write_pair(directory,name,length=3,terrain_boxes=1,variants=2,max_boxes=15):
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


def test_dataset_scene_preserves_translation_layout_and_creates_no_files(tmp_path):
    registry=tmp_path/'registry'
    a,_=write_pair(registry,'a',3,1);b,_=write_pair(registry,'b',4,2)
    before=set(tmp_path.rglob('*'))
    prepared,mesh,boxes,frame_layout,clip_ids,variant_ids=build_reference_scene(registry,variants=2,max_boxes=3)
    geometry=BoxTerrain(boxes,frame_layout)
    assert geometry.frame_layout.tolist()==[0]*3+[1]*4+[2]*3+[3]*4
    assert np.flatnonzero(prepared['motion_ends']).tolist()==[2,6,9,13]
    for i,source in enumerate([a,b,a,b]):
        ids=(frame_layout==i).nonzero().flatten()
        start,end=int(ids[0]),int(ids[-1])+1
        shift=prepared['body_pos_w'][start,0]-source['body_pos_w'][0,0]
        np.testing.assert_allclose(prepared['body_pos_w'][start:end],source['body_pos_w']+shift,atol=1e-6)
        np.testing.assert_allclose(prepared['joint_pos'][start:end,:3],source['joint_pos'][:,:3]+shift,atol=1e-6)
    assert len(mesh.split(only_watertight=False))==7
    assert geometry.max_boxes==3 and int(geometry.valid.sum())==6
    again,mesh_again,boxes_again,frames_again,clips_again,variants_again=build_reference_scene(registry,2,3)
    for key in prepared:np.testing.assert_array_equal(prepared[key],again[key])
    np.testing.assert_array_equal(mesh.vertices,mesh_again.vertices)
    assert set(tmp_path.rglob('*'))==before


def test_dataset_flat_scene_has_ground_without_fabricating_obstacles(tmp_path):
    registry=tmp_path/'registry';write_pair(registry,'standing',terrain_boxes=0)
    _,mesh,boxes,frame_layout,_,_=build_reference_scene(registry,variants=2,max_boxes=15)
    geometry=BoxTerrain(boxes,frame_layout)
    assert not geometry.valid.any()
    assert len(mesh.vertices)==8 and float(mesh.bounds[1,2])==0.


def test_dataset_scene_refuses_missing_variants(tmp_path):
    registry=tmp_path/'registry';write_pair(registry,'a',variants=2,max_boxes=15)
    with pytest.raises(ValueError,match='enough variants'):build_reference_scene(registry,3,15)


def test_terrain_step_query_updates_with_predicted_position():
    verts = torch.tensor([[-5., -5., 0.], [5., -5., 0.], [5., 5., 0.], [-5., 5., 0.],
                          [1., -1., .76], [2., -1., .76], [2., 1., .76], [1., 1., .76]])
    faces = torch.tensor([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    scanner = TerrainScanner(verts, faces, torch.tensor([[0., 0., 20.]]))
    s = torch.zeros(3, 71)
    s[:, 6] = 1
    s[:, 2] = .8
    s[:, 0] = torch.tensor([.9, 1.5, 2.1])
    pos, hit = scanner(s)
    torch.testing.assert_close(hit[:, 0, 2], torch.tensor([0., .76, 0.]))
    torch.testing.assert_close(pos[:, 2], torch.full((3,), .8))


def test_kinematic_joint_rotation_and_com_velocity():
    urdf = '''<robot name="test"><link name="root"/><link name="tip">
      <inertial><origin xyz="1 0 0"/></inertial></link>
      <joint name="hinge" type="revolute"><parent link="root"/><child link="tip"/>
      <origin xyz="0 0 1"/><axis xyz="0 0 1"/></joint></robot>'''
    fk = Kinematics(**prepare_kinematics(urdf, ["hinge"], ["root", "tip"]))
    s = torch.zeros(1, 15)
    s[:, 6] = 1
    s[:, 13] = torch.pi/2
    s[:, 14] = 2
    pos, quat, vel, ang = fk(s)
    torch.testing.assert_close(pos[0, 1], torch.tensor([0., 0., 1.]))
    torch.testing.assert_close(vel[0, 1], torch.tensor([-2., 0., 0.]), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(ang[0, 1], torch.tensor([0., 0., 2.]))


def test_terrain_piecewise_gradient_follows_selected_triangle():
    verts = torch.tensor([[-5., -5., -5.], [5., -5., 5.], [0., 5., 0.]])
    scanner = TerrainScanner(verts, torch.tensor([[0, 1, 2]]), torch.tensor([[0., 0., 20.]]))
    s = torch.zeros(1, 71)
    s[:, 6] = 1
    s.requires_grad_(True)
    _, hits = scanner(s)
    hits[..., 2].sum().backward()
    torch.testing.assert_close(s.grad[:, 0], torch.ones(1))
    assert torch.isfinite(s.grad).all()


def test_eager_terrain_chunking_preserves_all_positions_and_piecewise_gradients():
    vertices = torch.tensor([[-5.,-5.,-5.],[5.,-5.,5.],[0.,5.,0.]])
    scanner = TerrainScanner(vertices,torch.tensor([[0,1,2]]),torch.tensor([[0.,0.,20.]]))
    state = torch.zeros(257,71)
    state[:,0] = torch.linspace(-.4,.4,257)
    state[:,6] = 1
    state.requires_grad_(True)
    positions,hits = scanner(state)
    torch.testing.assert_close(positions,state[:,:3])
    torch.testing.assert_close(hits[:,0,2],state[:,0])
    hits[...,2].sum().backward()
    torch.testing.assert_close(state.grad[:,0],torch.ones(257))
    assert torch.isfinite(state.grad).all()


def test_terrain_does_not_expand_top_face_across_near_edge_ray():
    # Frozen failing live ray: the upper face's barycentric v is -6.74e-7.
    # A permissive -1e-6 bound incorrectly raises the hit by 5.5 cm.
    vertices = torch.tensor([
        [-74.00041961669922, .8730297088623047, .7341815829277039],
        [-75.12682342529297, .20151296257972717, .7216028571128845],
        [-74.04898071289062, .1534160077571869, .7304622530937195],
        [-74.58222198486328, .9312910437583923, .7963346838951111],
        [-74.53287506103516, -.2063019722700119, .7673213481903076],
        [-73.81385040283203, -.1572570502758026, .7815573215484619],
    ])
    scanner = TerrainScanner(vertices, torch.tensor([[0, 1, 2], [3, 4, 5]]), torch.tensor([[0., 0., 20.]]))
    state = torch.zeros(1, 71)
    state[:, :3] = torch.tensor([-74.55828094482422, .3793678283691406, 1.])
    state[:, 6] = 1
    _, hits = scanner(state)
    torch.testing.assert_close(hits[:, 0, 2], torch.tensor([.7272108793258667]), atol=1e-6, rtol=0)


def test_terrain_ray_matches_isaac_yaw_at_large_coordinates_on_steep_face():
    # Frozen actual Isaac sensor hit: a one-ULP XY change caused 1.11 mm Z error.
    vertices=torch.tensor([[185.85427856445312,117.42131042480469,0.],
        [185.8502655029297,117.12055969238281,0.],
        [185.85671997070312,117.14237213134766,.4498688280582428]])
    scanner=TerrainScanner(vertices,torch.tensor([[0,1,2]]),torch.tensor([[.7,.8,20.]]))
    state=torch.zeros(1,71)
    state[0,:7]=torch.tensor([184.86090087890625,116.76212310791016,.7275741100311279,
        .023312339559197426,-.022920051589608192,.23694461584091187,-.9709729552268982])
    _,hits=scanner(state)
    expected=torch.tensor([185.85108947753906,117.1488265991211,.03260993957519531])
    torch.testing.assert_close(hits[0,0],expected,atol=1e-5,rtol=0.)


def test_training_uses_temporary_inputs_and_evaluation_rebuilds_after_cleanup(tmp_path):
    registry=tmp_path/'registry';write_pair(registry,'a',variants=2,max_boxes=15)
    run=tmp_path/'run';record=tmp_path/'inputs.json'
    script='''
import json,sys
from pathlib import Path
from wbt_training.supermimic.environment import make_environment_config
cfg,_,_,_,_=make_environment_config('low-climb-76',2,42,Path(sys.argv[2]),registry=sys.argv[1],variants=2,max_boxes=15)
Path(sys.argv[2]).mkdir(parents=True,exist_ok=True)
cfg.save_config(str(Path(sys.argv[2])/'resolved-config.yaml'))
motion=cfg.command.setup_terms['motion_command'].params['motion_config']
paths=[motion['motion_file'] if isinstance(motion,dict) else motion.motion_file,cfg.terrain.terrain_term.obj_file_path]
assert all(Path(p).is_file() for p in paths)
Path(sys.argv[3]).write_text(json.dumps(paths))
'''
    subprocess.run([sys.executable,'-c',script,str(registry),str(run),str(record)],check=True,capture_output=True,text=True)
    paths=json.loads(record.read_text())
    assert all(not Path(path).exists() for path in paths)
    assert {path.name for path in run.iterdir()}=={'resolved-config.yaml'}
    # No live simulator or archived scene is required to reconstruct the input.
    from holosoma.config_types.experiment import ExperimentConfig
    cfg=ExperimentConfig(**yaml.safe_load((run/'resolved-config.yaml').read_text()))
    data,mesh,boxes,frame_layout=reference_scene(cfg)
    assert len(data['motion_ends'])==6 and len(boxes)==2 and len(frame_layout)==6
    assert len(mesh.vertices)>0


def test_scene_frame_ids_preserve_source_variant_holdouts_for_unequal_clips(tmp_path):
    registry = tmp_path / "registry"
    lengths = [2, 5, 3, 7, 4, 6]
    variants = 7
    for i, length in enumerate(lengths):
        write_pair(registry, str(i), length=length, variants=variants)
    payload, _, _, case_ids, clip_ids, variant_ids = build_reference_scene(registry, variants, 15)

    ends = torch.as_tensor(payload["motion_ends"], dtype=torch.long)
    old_case_ids = torch.cumsum(ends, 0) - ends
    n_clips = int(ends.sum()) // variants
    old_clips = old_case_ids.remainder(n_clips)
    old_variants = old_case_ids.div(n_clips, rounding_mode="floor")
    assert torch.equal(case_ids, old_case_ids)
    assert torch.equal(clip_ids, old_clips)
    assert torch.equal(variant_ids, old_variants)
    assert torch.equal(case_ids, variant_ids * len(lengths) + clip_ids)
    assert len(case_ids) == sum(lengths) * variants
    assert torch.equal((clip_ids % 5 != 0) & (variant_ids % 5 != 0),
                       (old_clips % 5 != 0) & (old_variants % 5 != 0))
    assert torch.equal((clip_ids % 5 == 0) & (variant_ids % 5 == 0),
                       (old_clips % 5 == 0) & (old_variants % 5 == 0))
    assert ((clip_ids % 5 != 0) & (variant_ids % 5 != 0)).any()
    assert ((clip_ids % 5 == 0) & (variant_ids % 5 == 0)).any()


def test_environment_prepares_scene_once_and_php_hook_still_rebuilds_independently(tmp_path, monkeypatch):
    from wbt_training.utils.checkpoint import apply_preprocess_hook

    registry = tmp_path / "registry"
    write_pair(registry, "a", length=3, variants=2)
    write_pair(registry, "b", length=5, variants=2)
    calls = []

    def prepare(*args):
        scene = build_reference_scene(*args)
        calls.append(scene)
        return scene

    monkeypatch.setattr(environment, "build_reference_scene", prepare)
    cfg, boxes, case_ids, clip_ids, variant_ids = environment.make_environment_config(
        "low-climb-76", 2, 42, tmp_path / "run", registry=str(registry), variants=2, max_boxes=15,
    )
    assert len(calls) == 1
    for actual, expected in zip((boxes, case_ids, clip_ids, variant_ids), calls[0][2:]):
        assert actual is expected
    motion = cfg.command.setup_terms["motion_command"].params["motion_config"]
    with np.load(motion.motion_file, allow_pickle=False) as stored:
        assert set(stored.files) == set(calls[0][0])
        for name, expected in calls[0][0].items():
            np.testing.assert_array_equal(stored[name], expected)

    # 独立 PHP 评估只能得到 cfg；钩子仍能从原数据集准备临时输入。
    rebuilt = apply_preprocess_hook(cfg)
    new_motion = rebuilt.command.setup_terms["motion_command"].params["motion_config"]
    assert new_motion.motion_file != motion.motion_file
    with np.load(new_motion.motion_file, allow_pickle=False) as stored:
        for name, expected in calls[0][0].items():
            np.testing.assert_array_equal(stored[name], expected)
    assert cfg.training.preprocess_hook == rebuilt.training.preprocess_hook
