"""MuJoCo 控制时序、力矩和地形碰撞。"""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
import trimesh

from wbt_training.supermimic.tools.mujoco import MujocoTeacher, terrain_convex_parts


def native_runtime(start, length, failure_frame=None):
    runtime = object.__new__(MujocoTeacher)
    runtime.np = np
    runtime.start, runtime.end = start, start+length
    runtime.steps = 0
    runtime.first_failure_frame = None
    runtime.iteration, runtime.case = 16000, 0
    runtime.names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    runtime.default = runtime.action = torch.zeros(1, 1)
    runtime.qids = runtime.vids = runtime.actuator_ids = np.array([0])
    runtime.body_ids = np.array([0, 1])
    runtime.kp = runtime.kd = runtime.effort = np.ones(1)
    runtime.decimation = 4
    runtime.physics_frames, runtime.policy_frames = [], []
    runtime.data = NS(qpos=np.zeros(1), qvel=np.zeros(1), ctrl=np.zeros(1), ncon=0)
    runtime.model = NS(geom_bodyid=np.zeros(0, dtype=int))
    quaternion = torch.tensor([[[0., 0., 0., 1.]]]).expand(1, 2, 4)
    runtime.command = NS(time_steps=torch.tensor([start]), robot_ref_pos_w=torch.zeros(1, 3),
        ref_pos_w=torch.zeros(1, 3), robot_body_pos_w=torch.zeros(1, 2, 3),
        body_pos_relative_w=torch.zeros(1, 2, 3), robot_body_quat_w=quaternion,
        body_quat_relative_w=quaternion, joint_pos=torch.zeros(1, 1), root_pos_w=torch.zeros(1, 3))
    runtime.env = NS(action_manager=NS(action=runtime.action, prev_action=runtime.action.clone()),
        simulator=NS(dof_pos=torch.zeros(1, 1), robot_root_states=torch.zeros(1, 13)))
    runtime.mj = NS(mj_step=lambda *_: runtime.physics_frames.append(int(runtime.command.time_steps[0])))
    def policy(_):
        runtime.policy_frames.append(int(runtime.command.time_steps[0]))
        return torch.zeros(1, 1)
    runtime.actor = NS(act_inference=policy)
    runtime.observation = lambda: {"actor_obs": torch.zeros(1, 1)}
    runtime.refresh = lambda: None
    runtime.env.robot_config = NS(control=NS(clip_actions=False))
    runtime.env.action_scales = 1.
    runtime.command.ref_quat_w = quaternion[:, 0]
    runtime.command.robot_ref_quat_w = quaternion[:, 0]
    runtime.command.body_pos_w = runtime.command.robot_body_pos_w.clone()
    runtime.command.body_quat_w = quaternion.clone()
    runtime.tracking_failure = lambda _: torch.tensor([int(runtime.command.time_steps[0]) == failure_frame])
    return runtime


@pytest.mark.parametrize("start,length", [(0, 1), (7, 1), (0, 4), (12, 4)])
def test_native_executes_every_commanded_frame_including_last(start, length):
    runtime = native_runtime(start, length)
    while runtime.step():
        pass
    expected = list(range(start, start+length))
    assert runtime.policy_frames == expected
    assert runtime.physics_frames == [frame for frame in expected for _ in range(runtime.decimation)]
    assert int(runtime.command.time_steps[0]) == expected[-1]
    assert runtime.steps == length
    assert runtime.first_failure_frame is None
    assert runtime.step() is False
    assert runtime.steps == length


def test_cursor_at_last_reference_is_not_completion_before_last_control():
    runtime = native_runtime(9, 3)
    assert runtime.step() and runtime.step()
    assert runtime.policy_frames == [9, 10]
    assert int(runtime.command.time_steps[0]) == 11
    assert runtime.steps == 2
    assert runtime.step()
    assert runtime.policy_frames == [9, 10, 11]
    assert runtime.steps == 3
    assert not runtime.step()


def test_tracking_failure_on_last_control_is_not_successful_completion():
    runtime = native_runtime(5, 3, failure_frame=7)
    while runtime.step():
        pass
    assert runtime.policy_frames == [5, 6, 7]
    assert runtime.steps == runtime.end-runtime.start
    assert runtime.first_failure_frame == 7
    assert not runtime.step()


def test_tracking_failure_before_last_control_stops_clip():
    runtime = native_runtime(5, 3, failure_frame=6)
    while runtime.step():
        pass
    assert runtime.policy_frames == [5, 6]
    assert runtime.steps == 2
    assert runtime.first_failure_frame == 6
    assert int(runtime.command.time_steps[0]) == 6
    assert not runtime.step()


def test_native_pd_uses_physical_targets_and_clips_every_physics_step():
    runtime = native_runtime(0, 1)
    runtime.actor = NS(act_inference=lambda _:torch.tensor([[3.]]))
    runtime.default = torch.tensor([[.2]])
    runtime.kp, runtime.kd = np.array([2.]), np.array([.5])
    runtime.effort = np.array([4.])
    runtime.data.qvel[:] = .4
    torques = []
    def physics_step(*_):
        torques.append(float(runtime.data.ctrl[0]))
        runtime.data.qpos += 1.
    runtime.mj.mj_step = physics_step
    assert runtime.step()
    np.testing.assert_allclose(torques, [4., 4., 2.2, .2], atol=1e-6)
    torch.testing.assert_close(runtime.env.action_manager.prev_action, torch.zeros(1, 1))
    torch.testing.assert_close(runtime.action, torch.tensor([[3.]]))


def test_convex_decomposition_preserves_concave_terrain_instead_of_filling_it():
    terrain=trimesh.creation.box(extents=(2.,2.,2.))
    terrain.vertices[7,2]=.4
    assert not terrain.is_convex
    hull=terrain.convex_hull
    parts=terrain_convex_parts(terrain)
    assert len(parts)==12
    assert all(part.is_convex and part.is_watertight for part in parts)
    assert sum(part.volume for part in parts)==pytest.approx(terrain.volume,abs=1e-10)
    # This concavity has meaningful volume, so a single hull would change it.
    assert hull.volume-terrain.volume>.3
    for part in parts:
        assert np.all(part.bounds[0]>=terrain.bounds[0]-1e-12)
        assert np.all(part.bounds[1]<=terrain.bounds[1]+1e-12)


def test_open_terrain_cannot_be_silently_convexified():
    terrain=trimesh.creation.box()
    terrain.update_faces(np.arange(len(terrain.faces))!=0)
    with pytest.raises(ValueError,match="closed"):
        terrain_convex_parts(terrain)
