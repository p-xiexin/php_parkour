# Copyright 2025 Booster Robotics Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Adapted from booster_train 83037fde, assets/robots/actuator.py.
# Uses IsaacLab's delay buffers; keeps only T2's finite torque-speed envelope.

"""Booster T2 delayed PD with the official symmetric torque-speed envelope."""

from dataclasses import MISSING

import torch
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions


class T2DelayedPDActuator(DelayedPDActuator):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        knee = self._parse_joint_parameter(cfg.knee_point_velocity, self.velocity_limit)
        self._speed_span = self.velocity_limit - knee
        self._joint_vel = torch.zeros_like(self.computed_effort)

    def compute(self, control_action: ArticulationActions, joint_pos, joint_vel):
        self._joint_vel.copy_(joint_vel)
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort):
        # Constant torque below the knee; zero at/above maximum speed,
        # including braking torque, as in Booster's simplified envelope.
        fraction = ((self.velocity_limit - self._joint_vel.abs()) / self._speed_span).clamp(0.0, 1.0)
        limit = self.effort_limit * fraction
        return torch.clamp(effort, min=-limit, max=limit)


@configclass
class T2DelayedPDActuatorCfg(DelayedPDActuatorCfg):
    class_type: type = T2DelayedPDActuator
    knee_point_velocity: dict[str, float] = MISSING
    min_delay: int = 0
    max_delay: int = 8
