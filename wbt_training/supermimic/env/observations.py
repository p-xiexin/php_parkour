"""PHP 观测项与可微状态输入；噪声、缩放及排序复用 ObservationManager。"""
from dataclasses import replace

import torch
from holosoma.managers.observation.manager import ObservationManager
from holosoma.utils.rotations import quat_rotate_inverse, quaternion_to_matrix, subtract_frame_transforms
from wbt_training.config_values.depth_distillation import wbt_distill_actor_obs
from wbt_training.config_values.terrain import wbt_terrain_actor_obs


def observation_groups():
    """双分支仅选择 PHP 已有观测项，噪声和尺度仍由 PHP 配置决定。"""
    return {
        "dual_proprio": replace(wbt_distill_actor_obs, terms={
            name: term for name, term in wbt_distill_actor_obs.terms.items()
            if name != "velocity_command"}),
        "dual_goal": replace(wbt_terrain_actor_obs, terms={
            name: term for name, term in wbt_terrain_actor_obs.terms.items()
            if name in ("motion_command", "motion_ref_ori_b", "motion_ref_pos_b")}),
    }


class PolicyObservations(ObservationManager):
    """想象状态的 PHP 观测；真实环境直接读取同名 observation groups。"""

    def __init__(self, observation_config):
        groups = {name: observation_config.groups[name]
                  for name in ("dual_proprio", "dual_goal")}
        groups.update({name + "_clean": replace(group, enable_noise=False)
                       for name, group in tuple(groups.items())})
        super().__init__(replace(observation_config, groups=groups), None, "cpu")
        self._values = {}

    def _compute_term(self, group_name, term_name, term_cfg, *, modify_history=True):
        # 仅将可微张量交给原 manager；加噪、缩放、逐项裁剪和排序均复用 PHP。
        return self._values[term_name].clone()

    def proprio(self, state, previous_action, default, anchor_quat, noisy=True):
        gravity_w = torch.zeros_like(state[:, :3])
        gravity_w[:, 2] = -1.
        self._values = {
            "actions": previous_action,
            "base_ang_vel": quat_rotate_inverse(state[:, 3:7], state[:, 10:13], w_last=True),
            "dof_pos": state[:, 13:42] - default,
            "dof_vel": state[:, 42:71],
            "robot_anchor_projected_gravity": quat_rotate_inverse(anchor_quat, gravity_w, w_last=True),
        }
        obs = self.compute_group("dual_proprio" if noisy else "dual_proprio_clean", modify_history=False)
        return obs.clamp(-self.cfg.clip_observations, self.cfg.clip_observations)

    def goal(self, reference, anchor_pos, anchor_quat, noisy=True):
        p_ref_b, quat_ref_b = subtract_frame_transforms(
            anchor_pos, anchor_quat, reference["ref_pos_w"], reference["ref_quat_w"])
        self._values = {
            "motion_command": torch.cat((reference["joint_pos"], reference["joint_vel"]), -1),
            "motion_ref_ori_b": quaternion_to_matrix(quat_ref_b, w_last=True)[..., :2].flatten(-2),
            "motion_ref_pos_b": p_ref_b,
        }
        obs = self.compute_group("dual_goal" if noisy else "dual_goal_clean", modify_history=False)
        return obs.clamp(-self.cfg.clip_observations, self.cfg.clip_observations)
