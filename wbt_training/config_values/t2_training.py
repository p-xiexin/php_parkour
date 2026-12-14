"""T2 camera, reference anatomy and training-manager configurations."""

from __future__ import annotations

from dataclasses import replace

from holosoma.config_types.command import CommandTermCfg, MotionConfig
from holosoma.config_types.observation import (
    ObservationManagerCfg,
    ObsGroupCfg,
    ObsTermCfg,
)
from holosoma.config_types.randomization import RandomizationTermCfg
from holosoma.config_types.reward import RewardManagerCfg, RewardTermCfg
from holosoma.config_types.termination import TerminationManagerCfg
from holosoma.sensors.warp.camera_config.d435i_depth_config import RsD435iConfig

from wbt_training.config_values.depth_distillation import (
    WBT_DEPTH_PARAMS,
    WBT_DISTILL_GATE_PARAMS,
    wbt_distill_actor_obs,
    wbt_distill_critic_obs,
    wbt_distill_relax_termination_term,
    wbt_distill_teacher_obs,
)
from wbt_training.config_values.t2_config import T2_ASSET_DIR
from wbt_training.config_values.terrain import (
    WBT_MOTION_PARAMS,
    wbt_bad_tracking,
    wbt_motion_command,
    wbt_terrain_curriculum,
    wbt_terrain_randomization,
    wbt_terrain_reward_terms,
    wbt_timeout,
    wbt_undesired_contacts,
)


class T2RsD435iConfig(RsD435iConfig):
    """T2 training depth camera with measured rectified intrinsics."""

    # Measured rectified depth: 544x448, K=(208.71294, 208.88338, 272, 224), D=[].
    # Render the full sensor image; the depth observation term resizes to 58x87.
    width, height = 544, 448
    crop_top = crop_bottom = crop_left = crop_right = 0
    intrinsics = (208.71294, 208.88338, 272.0, 224.0)
    horizontal_fov_deg = 105.0  # Diagnostic only; ray generation uses K above.
    asset_meshes_root = str(T2_ASSET_DIR / "depth_meshes")
    # Approximate left lens from official head STL; not factory optical calibration.
    base_link_frame = {"cam_front_depth": "head_pitch_link"}
    offset = {"cam_front_depth": {"offset_pos": (0.0868, 0.0349, 0.0824), "offset_rot": (0.0, 34.9, 0.0)}}
    ray_cast_bodies = {
        "trunk": "trunk.obj",
        "head_yaw_link": "head_yaw_link.obj",
        # Camera is inside this mesh; omit its opaque lens/cover from depth rays.
        "left_shoulder_pitch_link": "left_shoulder_pitch_link.obj",
        "left_shoulder_roll_link": "left_shoulder_roll_link.obj",
        "left_elbow_pitch_link": "left_elbow_pitch_link.obj",
        "left_elbow_yaw_link": "left_elbow_yaw_link.obj",
        "left_wrist_pitch_link": "left_wrist_pitch_link.obj",
        "left_wrist_yaw_link": "left_wrist_yaw_link.obj",
        "left_hand_ee_link": "left_hand_ee_link.obj",
        "right_shoulder_pitch_link": "right_shoulder_pitch_link.obj",
        "right_shoulder_roll_link": "right_shoulder_roll_link.obj",
        "right_elbow_pitch_link": "right_elbow_pitch_link.obj",
        "right_elbow_yaw_link": "right_elbow_yaw_link.obj",
        "right_wrist_pitch_link": "right_wrist_pitch_link.obj",
        "right_wrist_yaw_link": "right_wrist_yaw_link.obj",
        "right_hand_ee_link": "right_hand_ee_link.obj",
        "waist_pitch_link": "waist_pitch_link.obj",
        "waist_roll_link": "waist_roll_link.obj",
        "waist_yaw_link": "waist_yaw_link.obj",
        "left_hip_pitch_link": "left_hip_pitch_link.obj",
        "left_hip_roll_link": "left_hip_roll_link.obj",
        "left_hip_yaw_link": "left_hip_yaw_link.obj",
        "left_knee_pitch_link": "left_knee_pitch_link.obj",
        "left_ankle_pitch_link": "left_ankle_pitch_link.obj",
        "left_ankle_roll_link": "left_ankle_roll_link.obj",
        "right_hip_pitch_link": "right_hip_pitch_link.obj",
        "right_hip_roll_link": "right_hip_roll_link.obj",
        "right_hip_yaw_link": "right_hip_yaw_link.obj",
        "right_knee_pitch_link": "right_knee_pitch_link.obj",
        "right_ankle_pitch_link": "right_ankle_pitch_link.obj",
        "right_ankle_roll_link": "right_ankle_roll_link.obj",
    }
    add_offpath_obstacle = False
    offpath_obstacle_meshes_root = None
    offpath_obstacle_bodies = {}


_TRACKED_BODIES = [
    "waist_yaw_link",
    "left_hip_roll_link",
    "left_knee_pitch_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_pitch_link",
    "right_ankle_roll_link",
    "trunk",
    "left_shoulder_roll_link",
    "left_elbow_yaw_link",
    "left_wrist_roll_link",
    "right_shoulder_roll_link",
    "right_elbow_yaw_link",
    "right_wrist_roll_link",
]
_ENDPOINTS = [
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_wrist_roll_link", "right_wrist_roll_link",
]

t2_motion_config = MotionConfig(
    **WBT_MOTION_PARAMS,
    motion_file="",  # Filled from the training registry by apply_terrain_preprocess.
    body_name_ref=["trunk"],
    body_names_to_track=_TRACKED_BODIES,
)
t2_terrain_command = replace(
    wbt_motion_command,
    setup_terms={
        "motion_command": CommandTermCfg(
            func="holosoma.managers.command.terms.wbt:MotionCommand",
            params={"motion_config": t2_motion_config},
        ),
    },
)
t2_terrain_randomization = replace(
    wbt_terrain_randomization,
    setup_terms={
        **wbt_terrain_randomization.setup_terms,
        "randomize_mass_startup": RandomizationTermCfg(
            func="holosoma.managers.randomization.terms.locomotion:randomize_mass_startup",
            params={
                "link_mass_range": [0.95, 1.15],
                "enable_base_mass": False,
                "recompute_inertia": True,
            },
        ),
    },
)
t2_student_randomization = replace(
    t2_terrain_randomization,
    setup_terms={
        **t2_terrain_randomization.setup_terms,
        "push_randomizer_state": replace(
            t2_terrain_randomization.setup_terms["push_randomizer_state"],
            params={
                **t2_terrain_randomization.setup_terms["push_randomizer_state"].params,
                # Additive velocity impulse: x/y/z (m/s), roll/pitch/yaw (rad/s).
                "max_push_vel": [0.5, 0.5, 0.2, 0.52, 0.52, 0.1],
            },
        ),
    },
)

t2_terrain_reward = RewardManagerCfg(
    terms={
        **wbt_terrain_reward_terms,
        "undesired_contacts": replace(
            wbt_undesired_contacts,
            params={
                **wbt_undesired_contacts.params,
                "undesired_contacts_body_names": r"^(?!.*foot_sphere_)(?!.*ankle_roll_link$)(?!.*wrist_)(?!.*hand_ee_link$).+$",
            },
        ),
    },
)


def stand_still(env):
    """Squared leg posture error for STOP (one-hot index 0) commands only.

    Delegate posture cost to Holosoma, using its effective default joint pose.
    The reward manager applies the negative weight and timestep scaling.
    """
    from holosoma.managers.reward.terms.locomotion import pose

    command = env.command_manager.get_state("motion_command")
    stopped = command.vel_cmd[:, 0] > 0.5
    leg_names = set(env.robot_config.lower_dof_names)
    pose_weights = [float(name in leg_names) for name in env.dof_names]
    return pose(env, pose_weights=pose_weights) * stopped


t2_student_reward = replace(
    t2_terrain_reward,
    terms={
        **t2_terrain_reward.terms,
        "stand_still": RewardTermCfg(
            func="wbt_training.config_values.t2_training:stand_still",
            weight=-1.0,
        ),
    },
)

t2_terrain_termination = TerminationManagerCfg(
    terms={
        "timeout": wbt_timeout,
        "bad_tracking": replace(
            wbt_bad_tracking,
            params={
                **wbt_bad_tracking.params,
                "body_names_to_track": _TRACKED_BODIES,
                "bad_motion_body_pos_body_names": _ENDPOINTS,
            },
        ),
    },
)

t2_distill_command = replace(
    wbt_motion_command,
    setup_terms={
        "motion_command": CommandTermCfg(
            func="wbt_training.config_values.motion_command:PhpMotionCommand",
            params={
                "motion_config": replace(t2_motion_config, use_adaptive_timesteps_sampler=False),
                **WBT_DISTILL_GATE_PARAMS,
            },
        ),
    },
)
t2_distill_observation = ObservationManagerCfg(
    groups={
        "actor_obs": wbt_distill_actor_obs,
        "critic_obs": wbt_distill_critic_obs,
        "teacher_obs": replace(
            wbt_distill_teacher_obs,
            terms={
                **wbt_distill_teacher_obs.terms,
                "which_motion": replace(
                    wbt_distill_teacher_obs.terms["which_motion"],
                    params={
                        **wbt_distill_teacher_obs.terms["which_motion"].params,
                        "bad_motion_body_pos_body_names": tuple(_ENDPOINTS),
                    },
                ),
            },
        ),
        "depth_camera": ObsGroupCfg(
            concatenate=False, enable_noise=False, history_length=1,
            terms={
                "depth_cam": ObsTermCfg(
                    func="holosoma.managers.observation.terms.depth:WarpDepthImageObsTerm",
                    scale=1.0, noise=0.0,
                    params={
                        **WBT_DEPTH_PARAMS,
                        "camera_sensor_cfg": "wbt_training.config_values.t2_training.T2RsD435iConfig",
                        "depth_scale_range": (0.88, 1.12),
                    },
                ),
            },
        ),
    },
)


t2_distill_curriculum = replace(
    wbt_terrain_curriculum,
    step_terms={
        **wbt_terrain_curriculum.step_terms,
        "relax_termination": wbt_distill_relax_termination_term,
    },
)
