"""Height maps, physical terrain and forward kinematics."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
import yaml

from wbt_training.config_values.depth_distillation import depth_cam_term
from wbt_training.supermimic.env import environment
from wbt_training.supermimic.env.data import build_reference_scene, make_box_mesh, prepare_kinematics, prepare_heightmap, reference_scene
from wbt_training.supermimic.env.geometry import HeightMap, Kinematics, quat_rotate, vector_quat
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


def plane_map(dtype=torch.float32):
    axis = torch.arange(-2., 2.001, .05, dtype=dtype)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    heights = (.2*x+.3*y)[None]
    return HeightMap(heights, torch.ones_like(heights, dtype=torch.bool),
                     torch.tensor([[-2., -2.]], dtype=dtype), torch.zeros(4, dtype=torch.long))


def test_heightmap_uses_body_height_yaw_and_xy_image_order():
    geometry = plane_map()
    s = state((.1, -.2, .8), np.pi/2)[None]
    actual = geometry(s, torch.zeros(1, 3), torch.tensor([0]))
    assert actual.shape == (1, 2, 15, 23)
    y, x = torch.meshgrid(torch.arange(-7, 8)*.05, torch.arange(-11, 12)*.05, indexing="ij")
    expected = .2*(.1-y)+.3*(-.2+x)-.8
    torch.testing.assert_close(actual[0, 0], expected, atol=2e-6, rtol=0)
    torch.testing.assert_close(actual[0, 1], torch.ones(15, 23))


def test_heightmap_supports_time_batch_axes_and_environment_translation():
    geometry = plane_map()
    s = state().expand(4, 2, -1).clone()
    expected = geometry(s, torch.zeros(2, 3), torch.tensor([0, 1]))
    assert expected.shape == (4, 2, 2, 15, 23)
    origin = torch.tensor([[10., -12., 3.], [-7., 8., -2.]])
    s[..., :3] += origin
    torch.testing.assert_close(geometry(s, origin, torch.tensor([0, 1])), expected, atol=2e-6, rtol=0)


def test_heightmap_position_and_heading_gradients_and_compilation():
    geometry = plane_map(torch.float64)
    pose = torch.tensor([[.137, .213, .8, .2]], dtype=torch.float64, requires_grad=True)
    def sample(x):
        quat = vector_quat(torch.stack((x[:, 3]*0, x[:, 3]*0, x[:, 3]), -1))
        s = torch.cat((x[:, :3], quat, torch.zeros(len(x), 64, dtype=x.dtype)), -1)
        return geometry(s, torch.zeros_like(x[:, :3]), torch.zeros(len(x), dtype=torch.long))
    assert torch.autograd.gradcheck(sample, (pose,))
    expected = sample(pose)
    g = torch.autograd.grad(expected[0, 0, 0, 0], pose)[0]
    assert torch.isfinite(g).all() and g.abs().min() > 0
    compiled = torch.compile(sample, fullgraph=True, backend="aot_eager")
    actual = compiled(pose)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual[0, 0, 0, 0], pose)[0], g)


def test_heightmap_selects_reference_case_and_invalid_queries_stay_finite():
    heights = torch.stack((torch.ones(41, 41), torch.full((41, 41), 2.)))
    valid = torch.ones_like(heights, dtype=torch.bool)
    geometry = HeightMap(heights, valid, torch.tensor([[-1., -1.], [99., -1.]]), torch.tensor([1, 0]))
    s = state().expand(3, -1).clone()
    s[:, 0] = torch.tensor([100., 0., -100.])
    s.requires_grad_()
    actual = geometry(s, torch.zeros(3, 3), torch.tensor([0, 1, 1]))
    torch.testing.assert_close(actual[:2, 0].mean((1, 2)), torch.tensor([1.2, .2]))
    assert actual[2].eq(0).all()
    actual.sum().backward()
    assert torch.isfinite(s.grad).all()
    valid[0].zero_()
    assert geometry(s[1:2], torch.zeros(1, 3), torch.tensor([1])).eq(0).all()


def test_heightmap_rejects_partially_valid_bilinear_footprints():
    heights = torch.ones(1, 2, 2)
    valid = torch.tensor([[[True, True], [True, False]]])
    geometry = HeightMap(heights, valid, torch.zeros(1, 2), torch.tensor([0]), shape=(1, 1))
    s = state((.025, .025, .8))[None]
    assert geometry(s, torch.zeros(1, 3), torch.tensor([0])).eq(0).all()
    s[:, :2] = 0.
    actual = geometry(s, torch.zeros(1, 3), torch.tensor([0]))
    torch.testing.assert_close(actual.flatten(), torch.tensor([.2, 1.]))


def test_heightmap_preparation_uses_mesh_top_surface_without_changing_collision():
    mesh = make_box_mesh(box((0., 0., .5), dimensions=(1., 1., 1.))[None],
                         ground_bounds=[[-2., -2.], [2., 2.]])
    before = mesh.vertices.copy(), mesh.faces.copy()
    positions = torch.tensor([[0., 0., .8], [1., 0., .8]])
    layout = torch.zeros(2, dtype=torch.long)
    heights, valid, origins = prepare_heightmap(mesh, positions, layout, margin=.5)
    geometry = HeightMap(heights, valid, origins, layout, shape=(1, 1))
    s = state().expand(2, -1).clone()
    s[:, :3] = positions
    actual = geometry(s, torch.zeros(2, 3), torch.arange(2))
    torch.testing.assert_close(actual[:, 0, 0, 0], torch.tensor([.2, -.8]))
    torch.testing.assert_close(actual[:, 1, 0, 0], torch.ones(2))
    np.testing.assert_array_equal(mesh.vertices, before[0])
    np.testing.assert_array_equal(mesh.faces, before[1])


def reference_heightmap(mesh, reference_positions, frame_layout, resolution=.05, margin=2.):
    """替换前的 CPU 栅格基准，仅用于核对官方射线的边缘与无命中结果。"""
    positions = torch.as_tensor(reference_positions).detach().cpu().numpy()
    layout = torch.as_tensor(frame_layout).detach().cpu().numpy()
    count = int(layout.max())+1
    lower, upper = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(lower, layout, positions[:, :2])
    np.maximum.at(upper, layout, positions[:, :2])
    lower = np.floor((lower-margin)/resolution)*resolution
    upper = np.ceil((upper+margin)/resolution)*resolution
    sizes = np.rint((upper-lower)/resolution).astype(np.int64)+1
    cols, rows = sizes.max(0)
    heights = np.full((count, rows, cols), -np.inf, dtype=np.float32)
    triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    a, b, c = triangles.transpose(1, 0, 2)
    det = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    triangles = triangles[np.abs(det)>1e-10]
    tri_lo, tri_hi = triangles[:, :, :2].min(1), triangles[:, :, :2].max(1)
    for case in range(count):
        overlapping = (tri_hi>=lower[case]).all(1)&(tri_lo<=upper[case]).all(1)
        for triangle in triangles[overlapping]:
            a, b, c = triangle
            first = np.maximum(np.ceil((triangle[:, :2].min(0)-lower[case])/resolution-1e-7).astype(int), 0)
            last = np.minimum(np.floor((triangle[:, :2].max(0)-lower[case])/resolution+1e-7).astype(int), sizes[case]-1)
            if (first>last).any():
                continue
            x = lower[case, 0]+np.arange(first[0], last[0]+1)*resolution
            y = lower[case, 1]+np.arange(first[1], last[1]+1)*resolution
            dx, dy = x[None]-a[0], y[:, None]-a[1]
            ab, ac = b-a, c-a
            det = ab[0]*ac[1]-ab[1]*ac[0]
            u, v = (dx*ac[1]-dy*ac[0])/det, (ab[0]*dy-ab[1]*dx)/det
            inside = (u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
            h = np.where(inside, a[2]+u*ab[2]+v*ac[2], -np.inf)
            patch = heights[case, first[1]:last[1]+1, first[0]:last[0]+1]
            np.maximum(patch, h, out=patch)
    valid = np.isfinite(heights)
    heights[~valid] = 0.
    return torch.from_numpy(heights), torch.from_numpy(valid), torch.as_tensor(lower, dtype=torch.float32)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize("yaw, offset", [(0., (0., 0.)), (.37, (184., -75.))])
def test_official_heightmap_matches_reference_at_edges_misses_and_padding(device, yaw, offset):
    mesh = make_box_mesh(box((0., 0., .5), dimensions=(1., 1., 1.), yaw=yaw)[None],
                         ground_bounds=[[-2., -2.], [2., 2.]])
    mesh.apply_translation([*offset, 0.])
    positions = torch.tensor([[-1., -1., .8], [1., 1., .8], [.5, .5, .8]], device=device)
    positions[:, :2] += positions.new_tensor(offset)
    layout = torch.tensor([0, 0, 1])
    expected = reference_heightmap(mesh, positions, layout, resolution=.125, margin=1.5)
    actual = prepare_heightmap(mesh, positions, layout, resolution=.125, margin=1.5)
    torch.testing.assert_close(actual[1], expected[1], rtol=0., atol=0.)
    torch.testing.assert_close(actual[2], expected[2], rtol=0., atol=0.)
    torch.testing.assert_close(actual[0], expected[0], rtol=0., atol=2e-6)
    assert not actual[1][0, 0, 0]  # 场景范围内无地形命中。
    assert not actual[1][1, -1].any()  # 较小场景的补齐区域不参与插值。
    assert actual[0][~actual[1]].eq(0.).all()
    if yaw == 0.:
        # 顶面角点、拼接对角线及边缘两侧，不能把边外射线吸附到箱顶。
        origin = actual[2][0]
        xy = torch.tensor([[-.5, -.5], [0., 0.], [.5, .5], [.375, 0.], [.625, 0.]])
        ij = ((xy+torch.tensor(offset)-origin)/.125).round().long()
        torch.testing.assert_close(actual[0][0, ij[:, 1], ij[:, 0]],
                                   torch.tensor([1., 1., 1., 1., 0.]), rtol=0., atol=2e-6)


def test_official_heightmap_matches_sloped_surface_and_reversed_winding():
    mesh = trimesh.Trimesh(vertices=[[-1., -1., -.3], [1., -1., .1], [0., 1., .1]],
                           faces=[[2, 1, 0]], process=False)
    positions = torch.tensor([[0., 0., .8]])
    actual = prepare_heightmap(mesh, positions, torch.tensor([0]), resolution=.125, margin=1.5)
    expected = reference_heightmap(mesh, positions, torch.tensor([0]), resolution=.125, margin=1.5)
    torch.testing.assert_close(actual[1], expected[1], rtol=0., atol=0.)
    torch.testing.assert_close(actual[0], expected[0], rtol=0., atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_official_cache_query_compiles_with_state_gradients():
    mesh = trimesh.Trimesh(vertices=[[-2., -2., -.4], [2., -2., .4], [0., 2., .4]],
                           faces=[[0, 1, 2]], process=False)
    heights, valid, origins = prepare_heightmap(
        mesh, torch.tensor([[0., 0., .8]], device='cuda'), torch.tensor([0]), margin=1.)
    geometry = HeightMap(heights, valid, origins, torch.tensor([0]), shape=(3, 3)).cuda()
    s = state((.025, .025, .8))[None].cuda().requires_grad_()
    args = torch.zeros(1, 3, device='cuda'), torch.zeros(1, dtype=torch.long, device='cuda')
    expected = geometry(s, *args)
    g = torch.autograd.grad(expected[:, 0].sum(), s)[0]
    actual = torch.compile(geometry, fullgraph=True, dynamic=False)(s, *args)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual[:, 0].sum(), s)[0], g)
    assert torch.isfinite(g).all() and g[:, :3].abs().min() > 0


@pytest.mark.parametrize('fault', ['negative_dimension', 'quaternion'])
def test_dataset_rejects_invalid_geometry_before_runtime(tmp_path, fault):
    registry=tmp_path/'registry'
    write_pair(registry, 'a')
    path=registry/'a_terrain.npy'
    terrain=np.load(path)
    terrain[0,0,7 if fault=='negative_dimension' else 3]=-1. if fault=='negative_dimension' else 2.
    np.save(path,terrain)
    with pytest.raises(ValueError, match='original boxes'):
        build_reference_scene(registry,2)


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


def test_dataset_scene_preserves_translation_layout_and_creates_no_files(tmp_path):
    registry=tmp_path/'registry'
    a,_=write_pair(registry,'a',3,1);b,_=write_pair(registry,'b',4,2)
    before=set(tmp_path.rglob('*'))
    prepared,mesh,frame_layout,clip_ids,variant_ids=build_reference_scene(registry,variants=2)
    assert frame_layout.tolist()==[0]*3+[1]*4+[2]*3+[3]*4
    assert np.flatnonzero(prepared['motion_ends']).tolist()==[2,6,9,13]
    for i,source in enumerate([a,b,a,b]):
        ids=(frame_layout==i).nonzero().flatten()
        start,end=int(ids[0]),int(ids[-1])+1
        shift=prepared['body_pos_w'][start,0]-source['body_pos_w'][0,0]
        np.testing.assert_allclose(prepared['body_pos_w'][start:end],source['body_pos_w']+shift,atol=1e-6)
        np.testing.assert_allclose(prepared['joint_pos'][start:end,:3],source['joint_pos'][:,:3]+shift,atol=1e-6)
    assert len(mesh.split(only_watertight=False))==7
    again,mesh_again,frames_again,clips_again,variants_again=build_reference_scene(registry,2)
    for key in prepared:np.testing.assert_array_equal(prepared[key],again[key])
    np.testing.assert_array_equal(mesh.vertices,mesh_again.vertices)
    assert set(tmp_path.rglob('*'))==before


def test_single_registry_list_preserves_scene_and_random_draw_order(tmp_path):
    registry = tmp_path / 'registry'
    write_pair(registry, 'a', length=3, variants=2)
    write_pair(registry, 'b', length=5, variants=2)
    np.random.seed(741)
    expected = build_reference_scene(registry, 2)
    expected_rng = np.random.get_state()
    np.random.seed(741)
    actual = build_reference_scene([registry], 2)
    actual_rng = np.random.get_state()
    for key in expected[0]:
        np.testing.assert_array_equal(actual[0][key], expected[0][key])
    np.testing.assert_array_equal(actual[1].vertices, expected[1].vertices)
    np.testing.assert_array_equal(actual[1].faces, expected[1].faces)
    for a, b in zip(actual[2:], expected[2:]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert actual_rng[0] == expected_rng[0] and actual_rng[2:] == expected_rng[2:]
    np.testing.assert_array_equal(actual_rng[1], expected_rng[1])


def test_joint_scene_keeps_duplicate_names_families_and_sequence_boundaries(tmp_path):
    flat, climb = tmp_path / 'flat', tmp_path / 'climb'
    a, _ = write_pair(flat, 'same', length=3, terrain_boxes=0)
    (flat / 'same_terrain.npy').unlink()
    b, _ = write_pair(climb, 'same', length=5, terrain_boxes=2)
    a['joint_pos'][:, -1], b['joint_pos'][:, -1] = .2, .7
    np.savez(flat / 'same_motion.npz', **a)
    np.savez(climb / 'same_motion.npz', **b)
    before = set(tmp_path.rglob('*'))
    payload, mesh, cases, clips, variants = build_reference_scene([flat, climb], 2)

    assert cases.tolist() == [0]*3+[1]*5+[2]*3+[3]*5
    assert clips.tolist() == [0]*3+[1]*5+[0]*3+[1]*5
    assert variants.tolist() == [0]*8+[1]*8
    assert payload['motion_idxs'].tolist() == [0]*3+[1]*5+[0]*3+[1]*5
    assert np.flatnonzero(payload['motion_ends']).tolist() == [2, 7, 10, 15]
    assert len(mesh.split(only_watertight=False)) == 5
    for case, source in enumerate((a, b, a, b)):
        indices = np.flatnonzero(cases.numpy() == case)
        p = payload['body_pos_w'][indices]
        shift = p[0]-source['body_pos_w'][0]
        np.testing.assert_allclose(p, source['body_pos_w']+shift, atol=1e-6)
        np.testing.assert_array_equal(payload['joint_pos'][indices, -1], source['joint_pos'][:, -1])
    starts = [int((cases == i).nonzero()[0]) for i in range(4)]
    assert np.unique(payload['body_pos_w'][starts, 0, :2], axis=0).shape[0] == 4
    assert set(tmp_path.rglob('*')) == before


def test_dataset_flat_scene_has_ground_without_fabricating_obstacles(tmp_path):
    registry=tmp_path/'registry';write_pair(registry,'standing',terrain_boxes=0)
    _,mesh,frame_layout,_,_=build_reference_scene(registry,variants=2)
    assert len(mesh.vertices)==8 and float(mesh.bounds[1,2])==0.


def test_scene_uses_all_actual_boxes_without_fixed_capacity(tmp_path):
    registry = tmp_path/'registry'
    _, terrain = write_pair(registry, 'many', terrain_boxes=20, variants=1)
    _, mesh, cases, clips, variants = build_reference_scene(registry, 1)
    assert len(mesh.split(only_watertight=False)) == 21  # 20 个实际障碍物及地板。
    assert cases.eq(0).all() and clips.eq(0).all() and variants.eq(0).all()
    # 该场景左下界为 (0,0)，原算法的平移为 (2,2,0)，公共步距为 (24.5,6.0)。
    boxes = terrain[:, 0].astype(np.float64)
    boxes[:, :3] += [2., 2., 0.]
    boxes = boxes.astype(np.float32)
    boxes[:, 3:7] = boxes[:, [4, 5, 6, 3]]
    expected = make_box_mesh(boxes, ground_bounds=[[0., 0.], [24.5, 6.0]])
    np.testing.assert_array_equal(mesh.vertices, expected.vertices)
    np.testing.assert_array_equal(mesh.faces, expected.faces)


def test_dataset_scene_refuses_missing_variants(tmp_path):
    registry=tmp_path/'registry';write_pair(registry,'a',variants=2)
    with pytest.raises(ValueError,match='enough variants'):build_reference_scene(registry,3)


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


@pytest.mark.parametrize('joint', [False, True])
def test_training_uses_temporary_inputs_and_evaluation_rebuilds_after_cleanup(tmp_path, joint):
    registry=tmp_path/'registry';write_pair(registry,'a',variants=2)
    inputs = str(registry)
    if joint:
        flat = tmp_path/'flat'
        write_pair(flat, 'a', length=5, terrain_boxes=0)
        (flat/'a_terrain.npy').unlink()
        inputs = [str(registry), str(flat)]
    run=tmp_path/'run';record=tmp_path/'inputs.json'
    script='''
import json,sys
from pathlib import Path
from wbt_training.supermimic.env.environment import make_environment_config
cfg,_,_,_=make_environment_config('all' if isinstance(json.loads(sys.argv[1]),list) else 'low-climb-76',2,42,Path(sys.argv[2]),registry=json.loads(sys.argv[1]),variants=2)
Path(sys.argv[2]).mkdir(parents=True,exist_ok=True)
cfg.save_config(str(Path(sys.argv[2])/'resolved-config.yaml'))
motion=cfg.command.setup_terms['motion_command'].params['motion_config']
paths=[motion['motion_file'] if isinstance(motion,dict) else motion.motion_file,cfg.terrain.terrain_term.obj_file_path]
assert all(Path(p).is_file() for p in paths)
Path(sys.argv[3]).write_text(json.dumps(paths))
'''
    subprocess.run([sys.executable,'-c',script,json.dumps(inputs),str(run),str(record)],check=True,capture_output=True,text=True)
    paths=json.loads(record.read_text())
    assert all(not Path(path).exists() for path in paths)
    assert {path.name for path in run.iterdir()}=={'resolved-config.yaml'}
    # No live simulator or archived scene is required to reconstruct the input.
    from holosoma.config_types.experiment import ExperimentConfig
    cfg=ExperimentConfig(**yaml.safe_load((run/'resolved-config.yaml').read_text()))
    data,mesh,frame_layout=reference_scene(cfg)
    assert len(data['motion_ends']) == (16 if joint else 6)
    assert int(frame_layout.max())+1 == (4 if joint else 2)
    assert len(frame_layout) == len(data['motion_ends'])
    assert set(data['motion_idxs']) == ({0, 1} if joint else {0})
    assert len(mesh.vertices)>0
    from wbt_training.supermimic.env.data import prepare_reference_box_terrain
    prepared = prepare_reference_box_terrain(cfg, num_variants=2)
    motion = prepared.command.setup_terms['motion_command'].params['motion_config']
    with np.load(motion['motion_file'] if isinstance(motion,dict) else motion.motion_file, allow_pickle=False) as stored:
        for key, value in data.items():
            np.testing.assert_array_equal(stored[key], value)


def test_scene_frame_ids_preserve_source_variant_holdouts_for_unequal_clips(tmp_path):
    registry = tmp_path / "registry"
    lengths = [2, 5, 3, 7, 4, 6]
    variants = 7
    for i, length in enumerate(lengths):
        write_pair(registry, str(i), length=length, variants=variants)
    payload, _, case_ids, clip_ids, variant_ids = build_reference_scene(registry, variants)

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
    cfg, case_ids, clip_ids, variant_ids = environment.make_environment_config(
        "low-climb-76", 2, 42, tmp_path / "run", registry=str(registry), variants=2,
    )
    assert len(calls) == 1
    for actual, expected in zip((case_ids, clip_ids, variant_ids), calls[0][2:]):
        assert actual is expected
    depth = cfg.observation.groups["depth_camera"].terms["depth_cam"]
    assert depth.func == "holosoma.managers.observation.terms.depth:WarpDepthImageObsTerm"
    path = depth.params["terrain_mesh_vertices"]
    assert path == depth.params["terrain_mesh_faces"]
    assert Path(path).parent == Path(cfg.terrain.terrain_term.obj_file_path).parent
    loaded = trimesh.load(cfg.terrain.terrain_term.obj_file_path, process=False)
    with np.load(path) as stored:
        np.testing.assert_array_equal(stored['vertices'], np.asarray(loaded.vertices, dtype=np.float32))
        np.testing.assert_array_equal(stored['faces'], np.asarray(loaded.faces, dtype=np.int64))
    assert depth_cam_term.params['terrain_mesh_vertices'] is None
    assert depth_cam_term.params['terrain_mesh_faces'] is None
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
    new_depth = rebuilt.observation.groups['depth_camera'].terms['depth_cam'].params
    assert new_depth['terrain_mesh_vertices'] != path
    assert Path(new_depth['terrain_mesh_vertices']).is_file()
    assert cfg.training.preprocess_hook == rebuilt.training.preprocess_hook
