"""PHP 相机管理、采集读数和 MuJoCo 确定性预处理。"""
import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import trimesh
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.managers.observation.manager import ObservationManager
from holosoma.managers.observation.terms.depth import WarpDepthImageObsTerm
from holosoma.sensors.warp.camera_config.d435i_depth_config import G1FlatRsD435iConfig
from wbt_training.config_values.depth_distillation import depth_cam_term, wbt_distill_depth_obs

from wbt_training.supermimic.env.environment import TransitionCapture
from wbt_training.supermimic.tools.command_viewer import preprocess_depth


@pytest.fixture
def php_camera(monkeypatch):
    """仅模拟机器人接口；相机与观测管理器使用 PHP 原类。"""
    def create(body_names=None, terrain=None, bodies=None, sensor_config=None, batch_size=4):
        if bodies is None:
            body_names = ['torso_link']
            p = torch.zeros(batch_size, 1, 3)
            p[..., 2] = 1.
            quat = torch.tensor([0., 0., 0., 1.]).expand(batch_size, 1, 4)
            bodies = p, quat
            sensor_config = G1FlatRsD435iConfig()
            sensor_config.dynamic_meshes = False
            sensor_config.ray_cast_bodies = {}
        if terrain is None:
            terrain = trimesh.Trimesh(vertices=[[-20., -20., 0.], [20., -20., 0.],
                                                [20., 20., 0.], [-20., 20., 0.]],
                                      faces=[[0, 1, 2], [0, 2, 3]], process=False)
        p, quat = bodies[:2]
        robot = SimpleNamespace(
            data=SimpleNamespace(body_pos_w=p, body_quat_w=quat[..., [3, 0, 1, 2]]),
            find_bodies=lambda names, **kwargs: ([body_names.index(n) for n in names], names))
        command = SimpleNamespace(time_steps=torch.zeros(len(p), dtype=torch.long))
        env = SimpleNamespace(num_envs=len(p), device=torch.device('cpu'),
            simulator=SimpleNamespace(_robot=robot),
            command_manager=SimpleNamespace(get_state=lambda _: command))
        term = replace(depth_cam_term, params={**depth_cam_term.params,
            'camera_sensor_cfg': sensor_config, 'terrain_mesh_vertices': np.asarray(terrain.vertices),
            'terrain_mesh_faces': np.asarray(terrain.faces)})
        group = replace(wbt_distill_depth_obs, terms={'depth_cam': term})
        manager = ObservationManager(ObservationManagerCfg(groups={'depth_camera': group}), env, 'cpu')
        camera = manager._term_instances['depth_camera']['depth_cam']
        # CPU 数值测试不捕获 CUDA Graph；生产仍调用 PHP 原始 capture。
        capture = camera.camera_sensor.capture
        monkeypatch.setattr(camera.camera_sensor, 'capture', lambda: capture(debug=True))
        manager.reset()
        return manager, env, camera
    return create


def test_depth_preprocessing_preserves_units_and_php_resize_order():
    d = torch.tensor([.1, .3, 1.65, 3., 100.])[:, None, None, None].expand(-1, 1, 60, 106)
    actual = preprocess_depth(d)
    expected = torch.tensor([-.5, -.5, 0., .5, .5])[:, None, None, None].expand_as(actual)
    assert actual.shape == (5, 1, 58, 87)
    torch.testing.assert_close(actual, expected, rtol=0., atol=5e-7)
    d = torch.full((1, 1, 60, 106), .3)
    d[..., 53:] = 3.
    resized = F.interpolate(d[..., 2:, 4:-4], size=(58, 87), mode='bicubic',
                            align_corners=False, antialias=True)
    expected = resized.clamp(max=3.)
    expected[expected < .15] = 3.
    torch.testing.assert_close(preprocess_depth(d), (expected-.3)/2.7-.5)


def test_php_manager_owns_augmentation_and_cached_queries(php_camera, monkeypatch):
    manager, env, camera = php_camera()
    assert type(camera) is WarpDepthImageObsTerm
    assert camera.cfg.params['latency_frame'] == (3, 4) and camera.buffer_len == 6
    actual = manager.compute()['depth_camera']['depth_cam']
    raw = camera.camera_sensor.image_tensors.clamp(*camera.clipping_range)[:, 0].clone()
    # 从相同噪声状态比较原 term 的处理结果与 manager 输出。
    reference = copy.deepcopy(camera.generator)
    rng = torch.get_rng_state()
    monkeypatch.setattr(camera, '_get_depth_images', lambda env: raw)
    direct = camera._process_depth_images(raw, env_ids=slice(None))
    camera.generator = reference
    torch.set_rng_state(rng)
    manager.reset()
    actual = manager.compute()['depth_camera']['depth_cam']
    torch.testing.assert_close(actual, direct, rtol=0., atol=0.)
    saved = camera.depth_buffer.clone()
    monkeypatch.setattr(camera, '_get_depth_images', lambda env: pytest.fail('cached query exposed a new frame'))
    cached = manager.compute(modify_history=False)['depth_camera']['depth_cam']
    torch.testing.assert_close(cached, actual, rtol=0., atol=0.)
    torch.testing.assert_close(camera.depth_buffer, saved, rtol=0., atol=0.)


def test_php_manager_resets_depth_with_fixed_command_frame(php_camera, monkeypatch):
    manager, env, camera = php_camera(batch_size=16)
    values = torch.zeros(16, 60, 106)
    monkeypatch.setattr(camera, '_get_depth_images', lambda env: values)
    monkeypatch.setattr(camera, '_process_depth_images', lambda images, **kwargs: images[:, :58, :87])
    # 指令环境参考帧固定，曝光和延迟仍由每步 compute 推进。
    for step in range(9):
        values.fill_(step)
        actual = manager.compute()['depth_camera']['depth_cam'][:, 0, 0]
        allowed = torch.tensor([max(step-4, 0), max(step-3, 0)])
        assert torch.isin(actual, allowed).all()
    assert not env.command_manager.get_state('motion_command').time_steps.any()
    values.fill_(9)
    manager.reset(torch.tensor([0, 1]))
    actual = manager.compute()['depth_camera']['depth_cam']
    assert (actual[:2] == 9).all() and (camera.depth_buffer[:2] == 9).all()
    assert (actual[2:] < 9).all()


def test_capture_reads_command_depth_without_sensor_side_effects():
    capture = object.__new__(TransitionCapture)
    capture.env = SimpleNamespace(device='cpu', dr_episode_count=torch.zeros(4, dtype=torch.long))
    capture.task = SimpleNamespace(reference_count=2, command=torch.zeros(4, 3))
    capture.motion_command = SimpleNamespace(motion_end_reset=torch.zeros(4, dtype=torch.bool))
    capture.previous_episode = torch.full((4,), -1, dtype=torch.long)
    capture.history = torch.zeros(4, 10, 93)
    d = torch.arange(4.)[:, None, None].expand(4, 58, 87).clone()
    observations = {'dual_proprio': torch.randn(4, 93), 'dual_goal': torch.randn(4, 67),
                    'depth_camera': {'depth_cam': d}}
    before = d.clone()
    inputs = capture.inputs(observations)
    assert inputs.depth.shape == (2, 1, 58, 87)
    torch.testing.assert_close(inputs.depth, d[2:, None], rtol=0., atol=0.)
    torch.testing.assert_close(d, before, rtol=0., atol=0.)
    torch.testing.assert_close(inputs.history, observations['dual_proprio'][:, None].expand(-1, 10, -1))
