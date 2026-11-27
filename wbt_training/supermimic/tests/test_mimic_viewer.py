"""参考分支部署的目标坐标、重置速度和控制帧边界。"""
from types import SimpleNamespace
from dataclasses import asdict
import xml.etree.ElementTree as ET

import numpy as np
import torch
import trimesh
from holosoma.config_values.robot import g1_29dof_w_object
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config
from holosoma.utils.rotations import quat_rotate_inverse, quaternion_to_matrix, subtract_frame_transforms

from wbt_training.supermimic.env.data import prepare_kinematics
from wbt_training.supermimic.env.geometry import Kinematics
from wbt_training.supermimic.training.imagination import ImaginedRollout
from wbt_training.supermimic.env.observations import PolicyObservations, observation_groups
from wbt_training.supermimic.tools.command_viewer import CommandSimulation
from wbt_training.supermimic.tools.viewer import Ghosts
from wbt_training.supermimic.tests.test_command_viewer import checkpoint


def paired_reference(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved["experiment_config"]["command"] = {"setup_terms": {"motion_command": {
        "params": {"motion_config": {"body_name_ref": ["torso_link"]}}}}}
    torch.save(saved, checkpoint)
    sim = CommandSimulation(checkpoint)
    try:
        sim.data.qpos[:3] = (10., -6., 1.2)
        sim.data.qpos[3:7] = (.92387953, 0., 0., .38268343)
        sim.data.qvel[:6] = (.3, -.2, .1, .2, -.1, .4)
        sim.data.qvel[sim.vids] = np.linspace(-.1, .1, 29)
        state = sim.state()
        ids = np.array([sim.mj.mj_name2id(sim.model, sim.mj.mjtObj.mjOBJ_BODY, name)
                        for name in sim.robot["body_names"]])
        p = torch.tensor(sim.data.xpos[ids], dtype=torch.float32)
        quat = torch.tensor(sim.data.xquat[ids][:, [1, 2, 3, 0]], dtype=torch.float32)
        p = p[None].repeat(5, 1, 1)
        p[:, :, 0] += .05 * torch.arange(5)[:, None]
        q = state[:, 13:42].repeat(5, 1)
        qd = state[:, 42:].repeat(5, 1)
        velocity = torch.zeros(5, len(ids), 3)
        angular = torch.zeros_like(velocity)
        velocity[:, 0] = state[0, 7:10]
        angular[:, 0] = state[0, 10:13]
        motion = SimpleNamespace(
            _body_pos_w=p, _body_quat_w=quat[None].repeat(5, 1, 1),
            _body_lin_vel_w=velocity, _body_ang_vel_w=angular,
            _body_indexes=torch.arange(len(ids)),
            get_joint_pos=lambda frames: q[frames], get_joint_vel=lambda frames: qd[frames],
        )
        mesh = trimesh.creation.box(extents=(10., 10., .1))
        mesh.apply_translation((0., 0., -.05))
        pair = SimpleNamespace(motion=motion, start=1, end=4, offset=np.array([10., -6., 0.]), mesh=mesh)
        return pair, state
    finally:
        sim.close()


def test_mimic_goal_matches_training_and_reset_preserves_com_velocity(checkpoint):
    pair, original = paired_reference(checkpoint)
    sim = CommandSimulation(checkpoint, motion_pair=pair, branch="mimic")
    try:
        expected = original.clone()
        expected[0, :3] = pair.motion._body_pos_w[pair.start, 0] - torch.tensor(pair.offset)
        torch.testing.assert_close(sim.state(), expected, rtol=0., atol=2e-6)

        _, urdf = get_urdf_text_from_robot_config(g1_29dof_w_object)
        names = [link.attrib["name"] for link in ET.fromstring(urdf).findall("link")]
        fk = Kinematics(**prepare_kinematics(urdf, sim.robot["dof_names"], names))
        rollout = ImaginedRollout.__new__(ImaginedRollout)
        rollout.task = SimpleNamespace(anchor_id=names.index("torso_link"))
        rollout.observations = sim.observations or PolicyObservations(
            ObservationManagerCfg(groups=observation_groups()))
        # Perturb the robot away from the reference so rotation/position conventions matter.
        sim.data.qpos[:2] += (.15, -.08)
        sim.data.qpos[sim.qids[12]] += .1
        state = sim.state()
        f = torch.tensor([sim.reference_frame])
        reference = {
            "joint_pos": pair.motion.get_joint_pos(f), "joint_vel": pair.motion.get_joint_vel(f),
            "ref_pos_w": pair.motion._body_pos_w[f, sim.motion_anchor] - torch.tensor(pair.offset).float(),
            "ref_quat_w": pair.motion._body_quat_w[f, sim.motion_anchor],
        }
        expected = rollout.goal(fk(state), reference)
        torch.testing.assert_close(sim.reference_goal(), expected, rtol=0., atol=2e-6)
        assert expected.shape == (1, 67)
    finally:
        sim.close()


def test_php_viewer_restores_exported_observation_scales_and_clipping(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = saved["experiment_config"]["observation"]
    cfg["clip_observations"] = .6
    proprio = cfg["groups"]["dual_proprio"]["terms"]
    proprio["dof_vel"]["scale"] = 2.
    proprio["dof_vel"]["clip"] = [-.35, .35]
    goal = cfg["groups"]["dual_goal"]["terms"]
    goal["motion_command"]["scale"] = .5
    goal["motion_ref_pos_b"]["scale"] = 3.
    goal["motion_ref_pos_b"]["clip"] = [-.2, .2]
    torch.save(saved, checkpoint)
    pair, _ = paired_reference(checkpoint)
    sim = CommandSimulation(checkpoint, motion_pair=pair, branch="mimic")
    try:
        restored = asdict(sim.observations.cfg)
        assert restored["clip_observations"] == cfg["clip_observations"]
        for name in ("dual_proprio", "dual_goal"):
            expected_cfg = asdict(ObservationManagerCfg(**cfg))["groups"][name]
            assert restored["groups"][name] == expected_cfg

        sim.data.qpos[:2] += (.4, -.3)
        sim.data.qvel[sim.vids] = np.linspace(-1., 1., 29)
        state = sim.state()
        torso = torch.tensor(sim.data.xquat[sim.torso_body, [1, 2, 3, 0]], dtype=torch.float32)[None]
        expected = torch.cat((sim.action,
            quat_rotate_inverse(state[:, 3:7], state[:, 10:13], w_last=True),
            state[:, 13:42] - sim.default, (state[:, 42:71] * 2.).clamp(-.35, .35),
            quat_rotate_inverse(torso, torch.tensor([[0., 0., -1.]]), w_last=True)), -1).clamp(-.6, .6)
        torch.testing.assert_close(sim.proprioception(), expected, atol=1e-6, rtol=0.)

        f = torch.tensor([sim.reference_frame])
        p_ref = pair.motion._body_pos_w[f, sim.motion_anchor] - torch.tensor(pair.offset, dtype=torch.float32)
        quat_ref = pair.motion._body_quat_w[f, sim.motion_anchor]
        p = torch.tensor(sim.data.xpos[sim.anchor_body], dtype=torch.float32)[None]
        quat = torch.tensor(sim.data.xquat[sim.anchor_body, [1, 2, 3, 0]], dtype=torch.float32)[None]
        relative_p, relative_quat = subtract_frame_transforms(p, quat, p_ref, quat_ref)
        expected_goal = torch.cat((pair.motion.get_joint_pos(f) * .5, pair.motion.get_joint_vel(f) * .5,
            quaternion_to_matrix(relative_quat, w_last=True)[..., :2].flatten(1),
            (relative_p * 3.).clamp(-.2, .2)), -1).clamp(-.6, .6)
        torch.testing.assert_close(sim.reference_goal(), expected_goal, atol=1e-6, rtol=0.)
    finally:
        sim.close()


def test_mimic_uses_current_reference_and_stops_before_marker(checkpoint):
    pair, _ = paired_reference(checkpoint)
    sim = CommandSimulation(checkpoint, motion_pair=pair, branch="mimic")
    try:
        goals = []

        def reference(history, goal):
            goals.append((sim.reference_frame, goal.clone()))
            return torch.zeros(1, 29)

        def forbidden(*_):
            raise AssertionError("Wrong policy input branch")

        sim.policy.reference, sim.policy.command = reference, forbidden
        results = []
        for f in range(pair.start, pair.end):
            expected = sim.reference_goal()
            results.append(sim.step())
            assert goals[-1][0] == f
            torch.testing.assert_close(goals[-1][1], expected)
        assert results == [True, True, False]
        assert sim.steps == 3 and sim.reference_frame == pair.end
        time = sim.data.time
        assert sim.step() is False and sim.data.time == time
        assert len(goals) == 3

        # Velocity control may use this scene/start pose, but never consumes a reference goal.
        sim.branch = "command"
        sim.reset()
        sim.reference_goal = forbidden
        sim.policy.command = lambda *_: torch.zeros(1, 29)
        for _ in range(6):
            assert sim.step() is True
    finally:
        sim.close()


def test_reference_overlay_tracks_frame_without_changing_simulation(checkpoint):
    pair, _ = paired_reference(checkpoint)
    sim = CommandSimulation(checkpoint, motion_pair=pair, branch="mimic")
    try:
        positions, quaternions = sim.reference_pose()
        np.testing.assert_allclose(positions, sim.data.xpos, atol=1e-7)
        np.testing.assert_allclose(quaternions, sim.data.xquat, atol=1e-7)
        sim.data.qpos[:2] += (.4, -.3)
        sim.reference_frame = pair.end
        qpos, qvel, depth = sim.data.qpos.copy(), sim.data.qvel.copy(), sim.depth.clone()
        rng = torch.get_rng_state()
        positions, quaternions = sim.reference_pose()
        np.testing.assert_allclose(positions[sim.root_body],
            pair.motion._body_pos_w[pair.end, sim.motion_root].numpy() - pair.offset)
        np.testing.assert_allclose(quaternions[sim.root_body],
            pair.motion._body_quat_w[pair.end, sim.motion_root, [3, 0, 1, 2]].numpy(), atol=1e-7)
        np.testing.assert_array_equal(sim.data.qpos, qpos)
        np.testing.assert_array_equal(sim.data.qvel, qvel)
        torch.testing.assert_close(sim.depth, depth, rtol=0., atol=0.)
        assert torch.equal(torch.get_rng_state(), rng)
        sim.reset()
        positions, _ = sim.reference_pose()
        np.testing.assert_allclose(positions, sim.data.xpos, atol=1e-7)
    finally:
        sim.close()


def test_single_reference_ghost_and_hidden_command_branch():
    ghost = Ghosts.__new__(Ghosts)
    ghost.steps = (0,)
    handle = SimpleNamespace()
    ghost.handles = [(1, handle)]
    positions = np.array([[0., 0., 0.], [1., 2., 3.]])
    quaternions = np.array([[1., 0., 0., 0.], [.5, .5, .5, .5]])
    ghost.update({0: (positions, quaternions)})
    np.testing.assert_array_equal(handle.batched_positions, positions[1:])
    np.testing.assert_array_equal(handle.batched_wxyzs, quaternions[1:])
    ghost.update({})
    np.testing.assert_array_equal(handle.batched_positions, [[0., 0., -100.]])
