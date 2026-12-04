"""Stop-label gating, Holosoma posture cost and student-only reward wiring."""

from types import SimpleNamespace

import torch

from wbt_training.config_values import experiment
from wbt_training.config_values.t2_training import stand_still


def test_stop_posture_uses_named_legs_and_holosoma_default_pose():
    labels = torch.nn.functional.one_hot(torch.tensor([0, 1, 12, 13, 0]), 15).float()
    nominal = torch.tensor([[0.7, -0.2, 0.4]])
    positions = nominal.repeat(5, 1)
    positions[:, 0] += 10.0  # Arms must not affect this reward.
    positions[:4, 1] += 0.2
    positions[:4, 2] += 0.3
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_state=lambda _: SimpleNamespace(vel_cmd=labels)),
        dof_names=["arm", "hip", "knee"],
        robot_config=SimpleNamespace(lower_dof_names=["knee", "hip"]),
        simulator=SimpleNamespace(dof_pos=positions),
        device="cpu",
        default_dof_pos_base=nominal,
        default_dof_pos=nominal.repeat(5, 1),
    )
    torch.testing.assert_close(stand_still(env), torch.tensor([0.13, 0., 0., 0., 0.]))

    # Follow the internal pose interface if default-position bias is enabled later.
    env.default_dof_pos[:, 1:] += 0.5
    torch.testing.assert_close(stand_still(env), torch.tensor([0.13, 0., 0., 0., 0.5]))


def test_reward_only_enabled_for_t2_student_ppo():
    student = experiment.t2_wbt_terrain_warp_distill_finetune.reward.terms
    teacher = experiment.t2_wbt_terrain_ref.reward.terms
    assert student["stand_still"].weight == -1.0
    assert {key: value for key, value in student.items() if key != "stand_still"} == teacher
    for preset in (
        experiment.t2_wbt_terrain_ref,
        experiment.t2_wbt_terrain_warp_distill,
        experiment.g1_wbt_terrain_warp_distill_finetune,
    ):
        assert "stand_still" not in preset.reward.terms
