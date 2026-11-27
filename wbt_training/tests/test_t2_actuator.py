"""CPU motor checks; run with pytest in the configured IsaacLab environment."""

import math
import os
from pathlib import Path

import pytest
import torch

from wbt_training.config_values import t2_config


@pytest.fixture(scope="module", autouse=True)
def isaac_runtime():
    # Load the real SDK dependencies without a scene, renderer, or physics engine.
    from isaacsim import AppFramework

    app = AppFramework("t2-actuator-tests", argv=[
        "--ext-folder", str(Path(os.environ["ISAAC_PATH"]) / "extscache"),
        "--enable", "omni.usd.libs", "--enable", "omni.client",
        "--/app/python/interceptSysStdOutput=false",
        "--/app/fastShutdown=false",
        "--/app/settings/persistent=false",
    ])
    try:
        yield
    finally:
        app.close()


def _motor(cfg, num_envs=2):
    names = cfg.joint_names_expr
    return cfg.class_type(cfg, joint_names=names, joint_ids=list(range(len(names))),
                          num_envs=num_envs, device="cpu")


@pytest.mark.parametrize("locked", [False, True])
def test_motor_groups_and_parallel_calibration(locked):
    robot = t2_config.t2_sphere_locked if locked else t2_config.t2_sphere_unlocked
    material = robot.asset.link_physics.isaacsim
    assert (material.static_friction, material.dynamic_friction, material.restitution) == (1.0, 1.0, 0.0)
    assert (material.friction_combine_mode, material.restitution_combine_mode) == ("multiply", "multiply")
    build = t2_config.build_t2_actuators if locked else t2_config.build_t2_unlocked_actuators
    groups = build()
    names = [name for cfg in groups.values() for name in cfg.joint_names_expr]
    assert sorted(names) == sorted(robot.dof_names)
    assert set(groups) == {"head", "arms", "waist", "legs", "feet"}
    # Official neutral-pose parallel-joint conversion, pitch then roll.
    expected = {
        "waist_pitch_joint": (138, 227 * 0.5, 123 * 0.5, 0.0137 * 2.884254),
        "waist_roll_joint": (144, 227 * 0.4, 123 * 0.4, 0.0137 * 3.825669),
        "left_ankle_pitch_joint": (132, 227 * 0.7, 123 * 0.7, 0.0137 * 2.620008),
        "right_ankle_roll_joint": (72, 227, 123, 0.0137 * 0.9734019),
    }
    for cfg in groups.values():
        motor = _motor(cfg)
        assert not motor.is_implicit_model
        assert (cfg.min_delay, cfg.max_delay) == (0, 8)
        for name in cfg.joint_names_expr:
            assert cfg.stiffness[name] == robot.control.stiffness[name]
            assert cfg.damping[name] == robot.control.damping[name]
            if name in expected:
                effort, vmax, knee, inertia = expected[name]
                assert cfg.effort_limit[name] == pytest.approx(effort)
                assert cfg.velocity_limit[name] == pytest.approx(vmax * math.tau / 60)
                assert cfg.knee_point_velocity[name] == pytest.approx(knee * math.tau / 60)
                assert cfg.armature[name] == pytest.approx(inertia)
                assert cfg.stiffness[name] == pytest.approx(inertia * (8 * math.tau)**2)
                assert cfg.damping[name] == pytest.approx(4 * inertia * 8 * math.tau)
                assert cfg.effort_limit_sim[name] == pytest.approx(1.2 * effort)
                assert cfg.velocity_limit_sim[name] == pytest.approx(5 * vmax * math.tau / 60)


def test_torque_speed_envelope_in_both_directions():
    cfg = t2_config.build_t2_unlocked_actuators()["waist"]
    motor = _motor(cfg)
    vmax = motor.velocity_limit
    knee = motor._parse_joint_parameter(cfg.knee_point_velocity, vmax)
    for direction in (-1, 1):
        for speed, fraction in ((0 * vmax, 1), (knee, 1), ((knee + vmax) / 2, 0.5),
                                (vmax, 0), (vmax * 1.2, 0)):
            motor._joint_vel[:] = direction * speed
            for effort_sign in (-1, 1):
                effort = effort_sign * motor.effort_limit * 10
                torch.testing.assert_close(motor._clip_effort(effort), effort_sign * motor.effort_limit * fraction)


def test_delayed_command_and_partial_reset():
    from isaaclab.utils.types import ArticulationActions

    cfg = t2_config.build_t2_unlocked_actuators()["head"]
    cfg.min_delay = cfg.max_delay = 2
    motor = _motor(cfg)
    motor.reset(None)
    zeros = torch.zeros(2, 2)

    def step(position):
        targets = ArticulationActions(joint_positions=position.clone(), joint_velocities=zeros.clone(),
                                      joint_efforts=zeros.clone())
        return motor.compute(targets, zeros, zeros).joint_efforts.clone()

    step(zeros)
    command = torch.full_like(zeros, 0.1)
    torch.testing.assert_close(step(command), zeros)
    torch.testing.assert_close(step(command), zeros)
    torch.testing.assert_close(step(command), command * motor.stiffness)
    motor.reset(torch.tensor([0]))
    # Reset env 0 must immediately use its new pose; env 1 keeps its command history.
    effort = step(zeros)
    torch.testing.assert_close(effort[0], zeros[0])
    torch.testing.assert_close(effort[1], command[1] * motor.stiffness[1])


@pytest.mark.parametrize("locked", [False, True])
def test_existing_checkpoint_builders_keep_implicit_calibration(locked):
    build = (t2_config.build_t2_implicit_actuators if locked
             else t2_config.build_t2_unlocked_implicit_actuators)
    cfg = build()["joints"]
    motor = _motor(cfg)
    assert motor.is_implicit_model
    assert len(cfg.joint_names_expr) == (25 if locked else 31)
    assert cfg.effort_limit_sim["waist_pitch_joint"] == 60
    assert cfg.armature["waist_pitch_joint"] == 0.0443514895
    assert cfg.stiffness["waist_pitch_joint"] == pytest.approx(0.0443514895 * (10 * math.tau)**2)
