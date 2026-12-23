"""PHP direction commands and the reference encoder's ten-frame target."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from holosoma.managers.command.terms.wbt import MotionLoader

from supermimic.g1.scene import prepare_php5_scene
from supermimic.models.visual.observation import tracker_goal, tracker_targets


def _clip(path, command):
    n = len(command)
    pos = np.zeros((n, 3), dtype=np.float32)
    pos[:, 0] = np.arange(n)
    quat = np.tile([1., 0., 0., 0.], (n, 1))
    q = np.arange(n)[:, None] + np.arange(29)[None] / 100
    np.savez(
        path, fps=50, joint_names=[f"joint{i}" for i in range(29)], body_names=["pelvis"],
        joint_pos=np.column_stack((pos, quat, q)), joint_vel=np.column_stack((np.zeros((n, 6)), -q)),
        body_pos_w=pos[:, None], body_quat_w=quat[:, None],
        body_lin_vel_w=np.zeros((n, 1, 3)), body_ang_vel_w=np.zeros((n, 1, 3)), vel_cmd=command,
    )


def test_direction_and_tracker_windows_follow_the_same_clip_across_variants(tmp_path):
    source = tmp_path / "motions-low-step"
    source.mkdir()
    _clip(source / "a_motion.npz", np.eye(15)[np.arange(50) % 15])
    _clip(source / "b_motion.npz", np.eye(15)[[6, 7, 8]])
    host = SimpleNamespace(registry=source.as_uri(), num_variants=2)
    scene = prepare_php5_scene(host, tmp_path)
    direction = scene.direction
    assert scene.boxes.shape == (4, 0, 10)
    assert direction.shape == (53, 15) and direction.dtype == torch.float32

    # Load in reversed joint order to catch leakage of the archive's raw joint layout.
    loader = MotionLoader(str(tmp_path / "motion.npz"), ["pelvis"], [f"joint{i}" for i in reversed(range(29))])
    ends = torch.tensor([49, 52, 102, 105]).repeat_interleave(torch.tensor([50, 3, 50, 3]))
    targets = tracker_targets(SimpleNamespace(motion=loader, _root_body_index_in_motion=0, last_frame=ends))
    assert targets.last_frame is ends
    ids = torch.tensor([2, 48, 51, 55, 104])
    assert direction[ids % len(direction)].argmax(-1).tolist() == [2, 3, 7, 2, 7]
    origin = torch.arange(15.).reshape(5, 3)
    state = torch.zeros(5, 71)
    state[:, :3] = targets.root_pos_w[ids] + origin
    state[:, 5:7] = 0.5**.5  # +90 degrees about Z.
    goal = tracker_goal(targets, state.requires_grad_(), ids, origin)
    assert goal.shape == (5, 670)
    joints = goal[:, :580].reshape(5, 10, 58)
    steps = torch.arange(10.) * 5
    torch.testing.assert_close(joints[0, :, 0], 2.28 + steps)
    torch.testing.assert_close(joints[0, :, -1], -2. - steps)
    torch.testing.assert_close(joints[1, 1:, 28], torch.full((9,), 49.))
    torch.testing.assert_close(joints[2, 1:, 28], torch.full((9,), 2.))
    torch.testing.assert_close(goal[:1], goal[3:4])
    torch.testing.assert_close(goal[2], goal[4])

    # World X becomes negative Y in the robot's frame. Rotations are row-major 3 x 2.
    pos = goal[:, 580:610].reshape(5, 10, 3)
    torch.testing.assert_close(pos[0, :, 1], -steps)
    torch.testing.assert_close(goal[0, -6:], torch.tensor([0., 1., -1., 0., 0., 0.]))
    grad, = torch.autograd.grad(pos[:, :, 1].sum(), state)
    torch.testing.assert_close(grad[:, 0], torch.full((5,), 10.))


def test_visual_scene_rejects_a_single_direction_channel(tmp_path):
    _clip(tmp_path / "a_motion.npz", np.zeros((8, 1)))
    host = SimpleNamespace(registry=tmp_path.as_uri(), num_variants=1)
    with pytest.raises(ValueError, match="15-way"):
        prepare_php5_scene(host, tmp_path)
