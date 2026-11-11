"""Exercise native stepping and report coverage without a simulator process."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from wbt_training.supermimic.tools.evaluate import MotionQuality, MujocoTeacher, run_native_clip


def native_runtime(tmp_path, start, length, failure_frame=None):
    runtime = object.__new__(MujocoTeacher)
    runtime.np = np
    runtime.start, runtime.end = start, start+length
    runtime.steps = 0
    runtime.first_failure_frame = None
    runtime.maximum_anchor_error = runtime.body_error_sum = 0.
    runtime.iteration, runtime.case = 16000, 0
    runtime.names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    runtime.default = runtime.action = torch.zeros(1, 1)
    runtime.forces = torch.zeros(1, 3, 2, 3)
    runtime.qids = runtime.vids = runtime.actuator_ids = np.array([0])
    runtime.body_ids = np.array([0, 1])
    runtime.kp = runtime.kd = runtime.effort = np.ones(1)
    runtime.decimation = 4
    runtime.physics_frames, runtime.policy_frames, runtime.reference_advances = [], [], []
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
    runtime.terms = NS(action_targets=lambda action, default: default+action,
        relative_targets=lambda command: runtime.reference_advances.append(int(command.time_steps[0])))
    runtime.tracking_failure = lambda _: torch.tensor([int(runtime.command.time_steps[0]) == failure_frame])
    runtime.quality = MotionQuality(1, runtime.names, ["test_joint"])
    runtime.output = tmp_path
    runtime.checkpoint = tmp_path/"teacher.pt"
    runtime.checkpoint.write_bytes(b"frozen-test-teacher")
    return runtime


@pytest.mark.parametrize("start,length", [(0, 1), (7, 1), (0, 4), (12, 4)])
def test_native_executes_every_commanded_frame_including_last(tmp_path, start, length):
    runtime = native_runtime(tmp_path, start, length)
    report = run_native_clip(runtime)
    expected = list(range(start, start+length))
    assert runtime.policy_frames == expected
    assert runtime.physics_frames == [frame for frame in expected for _ in range(runtime.decimation)]
    assert runtime.reference_advances == expected[1:]
    assert report["expected_command_steps"] == report["control_steps"] == length
    assert report["reference_frame"] == runtime.end-1
    assert report["complete_clip"] is report["completed_without_tracking_failure"] is True
    assert report["motion_quality"]["control_steps_measured"] == length
    assert runtime.step() is False
    assert runtime.steps == length


def test_cursor_at_last_reference_is_not_completion_before_last_control(tmp_path):
    runtime = native_runtime(tmp_path, 9, 3)
    report = run_native_clip(runtime, max_steps=2)
    assert runtime.policy_frames == [9, 10]
    assert report["reference_frame"] == 11  # Last frame is ready, not executed.
    assert report["expected_command_steps"] == 3
    assert report["control_steps"] == 2
    assert report["complete_clip"] is report["completed_without_tracking_failure"] is False
    assert report["engineering_only"] is True


def test_tracking_failure_on_last_control_is_not_successful_completion(tmp_path):
    runtime = native_runtime(tmp_path, 5, 3, failure_frame=7)
    report = run_native_clip(runtime)
    assert runtime.policy_frames == [5, 6, 7]
    assert report["control_steps"] == report["expected_command_steps"] == 3
    assert report["complete_clip"] is True  # All controls were actually executed.
    assert report["completed_without_tracking_failure"] is False
    assert report["tracking_terminated"] is True
    assert report["first_failure_frame"] == 7


def test_tracking_failure_before_last_control_stops_clip(tmp_path):
    runtime = native_runtime(tmp_path, 5, 3, failure_frame=6)
    report = run_native_clip(runtime)
    assert runtime.policy_frames == [5, 6]
    assert report["control_steps"] == 2
    assert report["complete_clip"] is report["completed_without_tracking_failure"] is False
    assert report["first_failure_frame"] == 6
