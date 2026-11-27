"""Dashboard names shared by both SuperMimic trainers."""

# PHP owns all episode aggregation. Here only select groups and label units.
_SCALARS = {
    "Train/mean_reward": "Train/mean_reward",
    "Train/mean_episode_length": "Train/mean_episode_length_seconds",
    **{f"Episode/rew_{name}": f"Reward/rew_{name}" for name in (
        "motion_relative_body_position_error_exp", "motion_relative_body_orientation_error_exp",
        "motion_global_body_lin_vel", "motion_global_body_ang_vel",
        "motion_global_ref_position_error_exp", "motion_global_ref_orientation_error_exp",
        "action_rate_l2", "limits_dof_pos",
    )},
    **{f"Env/motion/error_{name}": f"Tracking/error_{name}_{unit}" for name, unit in (
        ("ref_pos", "m"), ("ref_rot", "rad"), ("ref_lin_vel", "m_per_s"), ("ref_ang_vel", "rad_per_s"),
        ("body_pos", "m"), ("body_rot", "rad"), ("body_lin_vel", "m_per_s"), ("body_ang_vel", "rad_per_s"),
        ("joint_pos", "rad"), ("joint_vel", "rad_per_s"),
    )},
    **{f"WorldModel/{name}": f"WorldModel/{name}" for name in (
        "loss",
        "root_position_rmse_m", "root_orientation_rmse_rad", "joint_position_rmse_rad",
        "root_linear_velocity_rmse_m_per_s", "root_angular_velocity_rmse_rad_per_s",
        "joint_velocity_rmse_rad_per_s",
    )},
    **{f"Loss/{branch}_{name}": f"Loss/{branch}_{name}"
       for branch in ("reference", "command") for name in ("actor_loss", "critic_loss")},
    "Loss/command_latent_alignment_loss": "Loss/command_latent_alignment_loss",
    "Loss/reference_valid_fraction": "Loss/reference_valid_fraction",
    **{f"WorldModel/{branch}_{name}": f"WorldModel/{branch}_{name}"
       for branch in ("reference", "command")
       for name in ("imagined_trajectory_reward_mean", "analytic_termination_probability")},
    **{f"WorldModel/{name}": f"WorldModel/{name}" for name in
       ("depth_latent_loss",)},
    "Perf/total_fps": "Runtime/total_fps",
    "Perf/collection_time": "Runtime/collection_time_seconds",
    "Perf/learning_time": "Runtime/learning_time_seconds",
}
_GPU_SCALARS = ("Runtime/gpu_utilization_percent", "Runtime/gpu_memory_used_gib")
