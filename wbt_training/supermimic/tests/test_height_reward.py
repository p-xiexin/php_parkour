"""速度任务不固定根高度；站姿与跌倒边界独立保留。"""

import pytest
import torch

from wbt_training.supermimic.env.reward import velocity_terms


@pytest.fixture
def reward_inputs():
    return dict(
        default_joint_pos=torch.zeros(29), upper_body_indices=list(range(12, 29)),
        foot_position=torch.tensor([[[0., .1, .035], [0., -.1, .035]]]),
        foot_velocity=torch.zeros(1, 2, 3),
        reward_config=dict(
            tracking_linear=2., tracking_yaw=2., tracking_linear_variance=.25,
            tracking_yaw_variance=.5, action_rate=.3, joint_limits=2., torso_rate=.05,
            upright=4., standing_pose=.5, moving_upper_pose=.1,
            standing_joint_velocity=.01, foot_slip=.2, standing_linear_threshold=.1,
            standing_yaw_threshold=.1, contact_height=.05, contact_width=.02),
    )


def test_elevated_root_has_no_fixed_height_penalty(reward_inputs):
    # 箱顶附近扫描仍可见地板；根高改变不能产生朝固定 0.78 m 的奖励梯度。
    s = torch.zeros(3, 71)
    s[:, 2], s[:, 6], s[:, 7] = torch.tensor([.4, .78, 1.55]), 1., .7
    s.requires_grad_()
    a, c = torch.zeros(3, 29), torch.tensor([[.7, 0., 0.]]).expand(3, -1)
    r, _, failed = velocity_terms(
        s, a, a, c, torch.tensor([[-2., 2.]]).expand(29, -1), .02,
        torch.zeros(3), s[:, 3:7], torch.zeros(3, 3), **reward_inputs)
    torch.testing.assert_close(r, torch.full((3,), .08))
    torch.testing.assert_close(torch.autograd.grad(r.sum(), s)[0][:, 2], torch.zeros(3))
    assert not failed.any()


def test_standing_pose_and_upright_keep_correcting_gradients(reward_inputs):
    s = torch.zeros(1, 71)
    s[:, 2], s[:, 6], s[:, 13] = .78, 1., .2
    s.requires_grad_()
    pitch = torch.tensor(.2, requires_grad=True)
    quat = torch.stack((pitch*0, (pitch/2).sin(), pitch*0, (pitch/2).cos()))[None]
    a = torch.zeros(1, 29)
    r, _, failed = velocity_terms(
        s, a, a, torch.zeros(1, 3), torch.tensor([[-2., 2.]]).expand(29, -1), .02,
        torch.zeros(1), quat, torch.zeros(1, 3), **reward_inputs)
    grad_s, grad_pitch = torch.autograd.grad(r.sum(), (s, pitch))
    assert grad_s[0, 13] < 0 and grad_pitch < 0
    assert not failed.any()


def test_minimum_height_termination_remains_support_relative(reward_inputs):
    s = torch.zeros(3, 71)
    s[:, 2], s[:, 6] = torch.tensor([.30, .20, .90]), 1.
    a = torch.zeros(3, 29)
    _, prob_done, failed = velocity_terms(
        s, a, a, torch.zeros(3, 3), torch.tensor([[-2., 2.]]).expand(29, -1), .02,
        torch.tensor([0., 0., .70]), s[:, 3:7], torch.zeros(3, 3), **reward_inputs)
    assert failed.tolist() == [False, True, True]
    torch.testing.assert_close(prob_done, torch.sigmoid(torch.tensor([-.2, .2, .2])/.05))
