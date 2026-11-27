"""无参考部署的控制时序，以及训练/部署相机的逐像素一致性。"""
from dataclasses import asdict
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
import trimesh
from holosoma.config_values.robot import g1_29dof_w_object
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config
from holosoma.utils.rotations import quat_rotate_inverse

from wbt_training.supermimic.env.data import prepare_kinematics
from wbt_training.supermimic.tests.test_depth import php_camera
from wbt_training.supermimic.env.geometry import Kinematics
from wbt_training.supermimic.policy.model import Policy
from wbt_training.supermimic.env.observations import observation_groups

os.environ.setdefault("MUJOCO_GL", "egl")
pytest.importorskip("mujoco")
from wbt_training.supermimic.tools.command_viewer import CommandSimulation, CAMERA_CONFIG, preprocess_depth


@pytest.fixture
def checkpoint(tmp_path):
    policy = Policy(encoder_hidden=(32,), decoder_hidden=(32,))
    policy_config = dict(policy.config)
    depth_config = {"camera_hz": 50, "control_hz": 50, "latency_frame": (3, 4), "buffer_len": 6}
    observation = {"observation": asdict(ObservationManagerCfg(groups=observation_groups()))}
    path = tmp_path / "command.pt"
    # Deliberately omit motion commands, data registries and teacher checkpoints.
    torch.save({"format": "php-supermimic-command-v1", "iteration": 17,
                "policy_config": policy_config, "policy": policy.state_dict(),
                "experiment_config": {"robot": asdict(g1_29dof_w_object),
                    "simulator": {"config": {"sim": {"fps": 200, "control_decimation": 4}}},
                    **observation},
                "depth_config": depth_config}, path)
    return path


def test_command_control_history_and_camera_cadence_without_reference(checkpoint):
    sim = CommandSimulation(checkpoint, scene="steps")
    try:
        initial = sim.proprioception()
        torch.testing.assert_close(sim.history, initial[:, None].expand_as(sim.history))
        assert sim.iteration == 17 and sim.control_dt == .02
        assert sim.camera_every == 1
        joints = sim.model.actuator_trnid[sim.actuators, 0]
        assert [sim.mj.mj_id2name(sim.model, sim.mj.mjtObj.mjOBJ_JOINT, int(j))
                for j in joints] == sim.robot["dof_names"]
        np.testing.assert_array_equal(sim.model.dof_armature[sim.vids], sim.robot["dof_armature_list"])
        np.testing.assert_array_equal(sim.model.dof_frictionloss[sim.vids], sim.robot["dof_joint_friction_list"])
        np.testing.assert_array_equal(sim.model.jnt_range[joints, 0], sim.robot["dof_pos_lower_limit_list"])
        np.testing.assert_array_equal(sim.model.jnt_range[joints, 1], sim.robot["dof_pos_upper_limit_list"])
        np.testing.assert_array_equal(sim.model.jnt_actfrcrange[joints, 1], sim.robot["dof_effort_limit_list"])
        captures, actions = [], []
        capture = sim.capture_depth

        def record_capture():
            captures.append(sim.steps)
            capture()

        sim.capture_depth = record_capture
        sim.command[:] = torch.tensor([[.5, -.1, .2]])
        for _ in range(12):
            actions.append(sim.action.clone())
            sim.step()
            assert torch.isfinite(sim.state()).all() and torch.isfinite(sim.action).all()
        assert captures == list(range(1, 12))
        torch.testing.assert_close(sim.history[:, -1, :29], actions[-1])
        assert sim.data.time == pytest.approx(12 * .02)
        assert sim.depth.shape == (1, 1, 58, 87)
        assert sim.depth.min() >= -.5 and sim.depth.max() <= .5
        sim.reset()
        assert sim.steps == 0 and not sim.action.any()
        torch.testing.assert_close(sim.history[:, 0], sim.history[:, -1])
    finally:
        sim.close()


def test_custom_box_dimensions_collision_and_depth(checkpoint):
    images = []
    for dimensions in ((.6, .8, .2), (2.4, 4., 1.5)):
        sim = CommandSimulation(checkpoint, scene="custom", box_size=dimensions)
        try:
            box = sim.model.geom("custom_box")
            np.testing.assert_allclose(box.size * 2, dimensions)
            np.testing.assert_allclose(box.pos - box.size, (1.4, -dimensions[1]/2, 0.))
            assert box.contype[0] and box.conaffinity[0]
            hit = np.array([-1], dtype=np.int32)
            distance = sim.mj.mj_ray(
                sim.model, sim.data, box.pos + (0., 0., dimensions[2]/2 + 1.),
                np.array([0., 0., -1.]), np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8),
                True, -1, hit,
            )
            assert distance == pytest.approx(1.) and hit[0] == box.id
            images.append(sim.depth.clone())
        finally:
            sim.close()
    assert not torch.allclose(*images)


def test_php_viewer_reads_current_torso_and_unscaled_joint_velocity(checkpoint):
    sim = CommandSimulation(checkpoint)
    try:
        names = sim.robot["dof_names"]
        sim.data.qpos[sim.qids[names.index("waist_pitch_joint")]] = .3
        sim.data.qpos[sim.qids[names.index("waist_roll_joint")]] = -.2
        sim.data.qvel[sim.vids] = np.linspace(-.7, .9, 29)
        sim.data.qvel[3:6] = (.2, .3, -.1)
        state = sim.state()
        torso = torch.as_tensor(sim.data.xquat[sim.torso_body, [1, 2, 3, 0]], dtype=torch.float32)[None]
        gravity = quat_rotate_inverse(torso, torch.tensor([[0., 0., -1.]]), w_last=True)
        expected = torch.cat((sim.action,
            quat_rotate_inverse(state[:, 3:7], state[:, 10:13], w_last=True),
            state[:, 13:42] - sim.default, state[:, 42:71], gravity), -1)
        torch.testing.assert_close(sim.proprioception(), expected, atol=1e-6, rtol=0.)
        assert not torch.allclose(gravity, torch.tensor([[0., 0., -1.]]))
        # Deployment does not draw artificial observation noise.
        torch.testing.assert_close(sim.proprioception(), sim.proprioception(), atol=0., rtol=0.)
    finally:
        sim.close()


@pytest.mark.parametrize("delay", [3, 4])
def test_php_depth_buffer_uses_control_step_latency_and_reset_fill(checkpoint, delay, monkeypatch):
    sim = CommandSimulation(checkpoint)
    try:
        assert sim.depth_buffer_len == 6 and sim.latency_frame == (3, 4)
        monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.tensor(delay))
        for t in range(9):
            sim.steps = t
            monkeypatch.setattr(sim.renderer, "render", lambda: np.full((60, 106), .5 + .1 * sim.steps, np.float32))
            sim.capture_depth()
            image = preprocess_depth(torch.full((1, 1, 60, 106), .5 + .1 * max(t - delay, 0)))
            torch.testing.assert_close(sim.depth, image, atol=1e-7, rtol=0.)
        sim.steps = 0
        sim.capture_depth()
        torch.testing.assert_close(sim.depth_buffer[:, 0], sim.depth_buffer[:, -1], atol=0., rtol=0.)
    finally:
        sim.close()


@pytest.mark.parametrize("wall", [False, True])
def test_g1_warp_and_mujoco_depth_match_after_preprocessing(checkpoint, tmp_path, wall, monkeypatch, php_camera):
    monkeypatch.setattr(CAMERA_CONFIG, "randomize_placement", False)
    ground = trimesh.creation.box(extents=(20, 20, .1))
    ground.apply_translation((0, 0, -.05))
    terrain = ground
    if wall:
        obstacle = trimesh.creation.box(extents=(.1, 8, 3))
        obstacle.apply_translation((2, 0, 1.5))
        terrain = trimesh.util.concatenate((ground, obstacle))
    path = tmp_path / "terrain.obj"
    terrain.export(path)
    _, urdf = get_urdf_text_from_robot_config(g1_29dof_w_object)
    links = [link.attrib["name"] for link in ET.fromstring(urdf).findall("link")]
    fk = Kinematics(**prepare_kinematics(urdf, g1_29dof_w_object.dof_names, links))
    sim = CommandSimulation(checkpoint, terrain=path)
    try:
        manager, _, camera = php_camera([fk.names[int(i)] for i in fk.output_link_ids],
            terrain, fk(sim.state()), sensor_config=CAMERA_CONFIG)
        manager.compute()
        expected = preprocess_depth(camera.camera_sensor.image_tensors)
        torch.testing.assert_close(sim.depth, expected, rtol=0., atol=1e-4)
        assert (sim.depth - expected).abs().mean() < 1e-5
        # Camera filtering is temporary: the browser still receives every robot mesh.
        head = sim.mj.mj_name2id(sim.model, sim.mj.mjtObj.mjOBJ_MESH, "head_link")
        assert np.all(sim.model.geom_group[sim.model.geom_dataid == head] != 4)
    finally:
        sim.close()
