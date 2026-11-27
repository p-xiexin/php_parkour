"""Generate differentiable reference and command trajectories."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch

from ..policy import COMMAND_DIM
from ..policy.model import Policy
from ..world_model.geometry import (
    ForwardKinematics,
    HeightMap,
    canonical_state,
    normalize_context,
    quat_inverse,
    quat_mul,
    quat_rotate_inverse,
    quat_to_matrix,
)
from ..world_model.model import WorldModel, integrate_state


class ImaginedTrace(NamedTuple):
    """World-model states, actions and critic inputs over one rollout."""

    states: torch.Tensor
    actions: torch.Tensor
    value_observations: torch.Tensor


@dataclass(frozen=True)
class ControlSpec:
    """Physical control constants shared by every imagined step."""

    dt: float
    physics_substeps: int
    action_scale: torch.Tensor
    action_clip: float

    def __post_init__(self) -> None:
        if self.dt <= 0 or self.physics_substeps < 1 or self.action_clip <= 0:
            raise ValueError("control timing, substeps and action clip must be positive")


def policy_proprio(state: torch.Tensor, previous_action: torch.Tensor,
                   default_joint_pos: torch.Tensor, anchor_quat: torch.Tensor,
                   *, noisy: bool) -> torch.Tensor:
    """Reproduce the sorted 93-D PHP proprio group from tensor state."""
    gravity_w = torch.zeros_like(state[..., :3]); gravity_w[..., 2] = -1.
    parts = (
        previous_action,
        quat_rotate_inverse(state[..., 3:7], state[..., 10:13]),
        state[..., 13:42] - default_joint_pos,
        state[..., 42:71],
        quat_rotate_inverse(anchor_quat, gravity_w),
    )
    if noisy:
        scales = (0., .2, .01, .5, .05)
        parts = tuple(value + (torch.rand_like(value) * 2 - 1) * scale
                      for value, scale in zip(parts, scales, strict=True))
    return torch.cat(parts, -1).clamp(-100., 100.)


def _reference_goal_parts(reference, anchor_pos, anchor_quat):
    p_ref_b = quat_rotate_inverse(anchor_quat, reference["ref_pos_w"] - anchor_pos)
    quat_ref_b = quat_mul(quat_inverse(anchor_quat), reference["ref_quat_w"])
    orientation = quat_to_matrix(quat_ref_b)[..., :2, :].flatten(-2)
    return reference["joint_pos"], reference["joint_vel"], orientation, p_ref_b


def _pack_reference_goal(q, qd, orientation, p_ref_b, *, noisy: bool):
    if noisy:
        orientation = orientation + (torch.rand_like(orientation) * 2 - 1) * .05
        p_ref_b = p_ref_b + (torch.rand_like(p_ref_b) * 2 - 1) * .25
    return torch.cat((q, qd, orientation, p_ref_b), -1).clamp(-100., 100.)


def reference_goal(reference: Mapping[str, torch.Tensor], anchor_pos: torch.Tensor,
                   anchor_quat: torch.Tensor, *, noisy: bool) -> torch.Tensor:
    """Assemble the 67-D PHP reference goal."""
    return _pack_reference_goal(*_reference_goal_parts(reference, anchor_pos, anchor_quat), noisy=noisy)


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False, "fallback_random": True})
def _imagined_reference_goals(reference, anchor_pos, anchor_quat):
    # Critic 用干净目标，Actor 用同一相对位姿加噪后的目标。
    parts = _reference_goal_parts(reference, anchor_pos, anchor_quat)
    with torch.no_grad():
        value_goal = _pack_reference_goal(*parts, noisy=False)
    actor_goal = _pack_reference_goal(*parts, noisy=True)
    return actor_goal, value_goal


class ImaginedRollout:
    """Generate trajectories; reward and termination are evaluated afterwards."""

    def __init__(self, policy: Policy, model: WorldModel, kinematics: ForwardKinematics,
                 height_map: HeightMap, statistics: Mapping[str, torch.Tensor],
                 control: ControlSpec, *, anchor_id: int, horizon: int = 32, use_bf16: bool = True) -> None:
        if horizon < 1:
            raise ValueError("horizon must be positive")
        required = {"state_mean", "state_std", "target_mean", "target_std",
                    "depth_mean", "depth_std", "depth_delta_std"}
        if missing := required - set(statistics):
            raise ValueError(f"Missing world-model statistics: {sorted(missing)}")
        self.policy, self.model = policy, model
        self.kinematics, self.height_map = kinematics, height_map
        self.statistics, self.control = statistics, control
        self.anchor_id, self.horizon = int(anchor_id), int(horizon)
        self.use_bf16 = use_bf16

    def _step(self, state: torch.Tensor, action: torch.Tensor,
              default_joint_pos: torch.Tensor, terrain: torch.Tensor,
              context: torch.Tensor, depth_latent: torch.Tensor | None,
              ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Predict and integrate one imagined control transition."""
        stats, control = self.statistics, self.control
        action = action.clamp(-control.action_clip, control.action_clip)
        targets = default_joint_pos + action * control.action_scale
        state_norm = (canonical_state(state) - stats["state_mean"]) / stats["state_std"]
        targets_norm = (targets - stats["target_mean"]) / stats["target_std"]
        depth_norm = None if depth_latent is None else (
            depth_latent - stats["depth_mean"]
        ) / stats["depth_std"]

        # 世界模型预测速度与视觉增量，物理状态始终在未归一化空间积分。
        with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            state_dot, depth_delta_norm = self.model(
                state_norm, targets_norm, terrain, normalize_context(context), depth_norm
            )
        state_next = integrate_state(
            state, state_dot.float(), dt=control.dt,
            physics_substeps=control.physics_substeps,
        )
        if depth_latent is None:
            return state_next, None
        if depth_delta_norm is None:
            raise RuntimeError("command rollout requires a depth prediction")
        return state_next, depth_latent + depth_delta_norm.float() * stats["depth_delta_std"]

    def _value_observation(self, state: torch.Tensor, terrain: torch.Tensor,
                           context: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        z_terrain = self.model.terrain_encoder(terrain).float()
        return torch.cat((canonical_state(state), context, z_terrain, goal), -1)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def _rollout_step(
        self, state: torch.Tensor, history: torch.Tensor, depth_latent: torch.Tensor | None,
        actor_goal: torch.Tensor, value_goal: torch.Tensor, *, default_joint_pos: torch.Tensor,
        context: torch.Tensor, com_offsets: torch.Tensor, env_origins: torch.Tensor, scene_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None,
               tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        # 编译边界是单步。两种 Actor 入口分别按输入特化。
        terrain = self.height_map(state, env_origins, scene_id)
        with torch.no_grad():
            obs_v = self._value_observation(state, terrain, context, value_goal)
        if depth_latent is None:
            action = self.policy.reference(history, actor_goal)
        else:
            action = self.policy.command_from_latent(history, actor_goal, depth_latent.detach())

        # 递推物理与可选深度状态，更新下一步本体历史。
        state_next, depth_next = self._step(state, action, default_joint_pos, terrain, context, depth_latent)
        p_w, quat_wb, *_ = self.kinematics(state_next, com_offsets)
        anchor = (p_w[:, self.anchor_id], quat_wb[:, self.anchor_id])
        proprio = policy_proprio(state_next, action, default_joint_pos, anchor[1], noisy=True)
        history_next = torch.cat((history[:, 1:], proprio[:, None]), 1)
        return state_next, action, history_next, depth_next, anchor, obs_v

    def reference(self, batch: Mapping[str, Any]) -> ImaginedTrace:
        """Roll out the reference-conditioned policy for H transitions."""
        references = batch.get("reference")
        if not isinstance(references, Mapping) or not references:
            raise ValueError("batch['reference'] must be a non-empty tensor mapping")
        if any(not isinstance(value, torch.Tensor) or value.ndim == 0 or value.shape[0] < self.horizon + 1
               for value in references.values()):
            raise ValueError("each reference tensor must contain at least horizon + 1 steps")
        return self._imagine(batch, references=references)

    def command(self, batch: Mapping[str, Any]) -> ImaginedTrace:
        """Roll out with an external velocity target sequence and a fixed scene per sample."""
        commands = batch["command_seq"]
        batch_size = len(batch["state"])
        if commands.ndim != 3 or commands.shape[0] <= self.horizon or commands.shape[1:] != (batch_size, COMMAND_DIM):
            raise ValueError("command_seq must have shape [T >= horizon + 1, batch, 3]")
        with torch.no_grad():
            depth_latent = self.policy.encode_depth(batch["depth"].float())
        return self._imagine(batch, commands=commands.detach(), depth_latent=depth_latent)

    def _imagine(self, batch: Mapping[str, Any], *,
                 references: Mapping[str, torch.Tensor] | None = None,
                 commands: torch.Tensor | None = None,
                 depth_latent: torch.Tensor | None = None) -> ImaginedTrace:
        state = batch["state"]
        history, default = batch["history"], batch["default_joint_pos"]
        context, com, origins = batch["context"], batch["com_offsets"], batch["env_origin"]
        scene_id = batch["scene_id"]
        # 起始历史已包含当前本体观测。Mimic 另外需要起始锚点位姿。
        if references is not None:
            p_w, quat_wb, *_ = self.kinematics(state, com)
            anchor = (p_w[:, self.anchor_id], quat_wb[:, self.anchor_id])
        states, actions, values = [state], [], []

        for t in range(self.horizon):
            if references is not None:
                ref = {name: value[t] for name, value in references.items()}
                actor_goal, value_goal = _imagined_reference_goals(ref, *anchor)
            else:
                assert commands is not None
                actor_goal = value_goal = commands[t]

            state, action, history, depth_latent, anchor, obs_v = self._rollout_step(
                state, history, depth_latent, actor_goal, value_goal, default_joint_pos=default,
                context=context, com_offsets=com, env_origins=origins, scene_id=scene_id,
            )
            states.append(state)
            actions.append(action)
            values.append(obs_v)

        # 末帧的 bootstrap 观测保留 Actor 所需的梯度。
        if references is not None:
            ref = {name: value[self.horizon] for name, value in references.items()}
            terminal_goal = reference_goal(ref, *anchor, noisy=False)
        else:
            terminal_goal = commands[self.horizon]
        terrain = self.height_map(state, origins, scene_id)
        values.append(self._value_observation(state, terrain, context, terminal_goal))
        return ImaginedTrace(torch.stack(states), torch.stack(actions), torch.stack(values))
