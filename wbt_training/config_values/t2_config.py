"""T2 sphere-hand robot configurations with optional fixed wrists.

Joint and body orderings match the versioned MJCF used by the motion data.
Motor calibration follows BoosterRobotics/booster_train at 83037fde.
Geometry and reference-data ordering stay on PHP's sphere-hand model.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path

from holosoma.config_types.scene import (
    IsaacSimPhysicsConfig,
    PhysicsConfig,
    PhysXPhysicsConfig,
)
from holosoma.config_values.robot import g1_29dof

T2_MODEL_PATH = Path(__file__).resolve().parents[2] / (
    "motion_matching/motion_matching/assets/robots/booster_t2/mjcf/"
    "t2_31dof_sphere_locked.xml"
)
T2_IK_ONLY_BODIES = {"left_hand_contact_link", "right_hand_contact_link"}
T2_LOCK_WRISTS = bool(int(os.environ.get("T2_LOCK_WRISTS", "0")))
T2_ASSET_DIR = Path(
    os.environ.get("PHP_T2_ASSET_DIR", str(Path(__file__).resolve().parents[2] / ".local/t2_assets"))
)

# Both wrist modes retain the same body ordering.
T2_48BODY_NAMES = [
    "trunk",
    "head_yaw_link",
    "head_pitch_link",
    "trunk_center_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_elbow_pitch_link",
    "left_elbow_yaw_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "left_wrist_roll_link",
    "left_hand_ee_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_elbow_pitch_link",
    "right_elbow_yaw_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
    "right_wrist_roll_link",
    "right_hand_ee_link",
    "waist_pitch_link",
    "waist_roll_link",
    "waist_yaw_link",
    "waist_link",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_pitch_link",
    "left_foot_heel_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "left_foot_sphere_3_link",
    "left_foot_sphere_4_link",
    "left_foot_sphere_5_link",
    "left_foot_sphere_1_link",
    "left_foot_sphere_2_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_pitch_link",
    "right_foot_heel_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "right_foot_sphere_3_link",
    "right_foot_sphere_4_link",
    "right_foot_sphere_5_link",
    "right_foot_sphere_1_link",
    "right_foot_sphere_2_link",
]

T2_WRIST_JOINT_NAMES = [
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "right_wrist_roll_joint",
]

T2_31DOF_JOINT_NAMES = [
    "aa_head_yaw_joint",
    "head_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_elbow_pitch_joint",
    "left_elbow_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_elbow_pitch_joint",
    "right_elbow_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]
T2_25DOF_JOINT_NAMES = [name for name in T2_31DOF_JOINT_NAMES if name not in T2_WRIST_JOINT_NAMES]

T2_JOINT_LIMITS = {
    "aa_head_yaw_joint": (-1.099557429, 1.099557429),
    "head_pitch_joint": (-0.314159265, 0.401425728),
    "left_shoulder_pitch_joint": (-3.019419606, 1.710422667),
    "left_shoulder_roll_joint": (-1.518436449, 1.518436449),
    "left_elbow_pitch_joint": (-2.059488517, 2.059488517),
    "left_elbow_yaw_joint": (-2.103121749, 0.0),
    "left_wrist_pitch_joint": (-2.059488517, 2.059488517),
    "left_wrist_yaw_joint": (-0.748746249, 0.678933079),
    "left_wrist_roll_joint": (-1.361356817, 0.925024504),
    "right_shoulder_pitch_joint": (-3.019419606, 1.710422667),
    "right_shoulder_roll_joint": (-1.518436449, 1.518436449),
    "right_elbow_pitch_joint": (-2.059488517, 2.059488517),
    "right_elbow_yaw_joint": (0.0, 2.103121749),
    "right_wrist_pitch_joint": (-2.059488517, 2.059488517),
    "right_wrist_yaw_joint": (-0.678933079, 0.748746249),
    "right_wrist_roll_joint": (-0.925024504, 1.361356817),
    "waist_pitch_joint": (-0.750491578, 0.558505361),
    "waist_roll_joint": (-0.357792497, 0.357792497),
    "waist_yaw_joint": (-2.408554368, 2.408554368),
    "left_hip_pitch_joint": (-2.932153143, 2.234021443),
    "left_hip_roll_joint": (-0.575958653, 1.535889742),
    "left_hip_yaw_joint": (-2.757620218, 2.757620218),
    "left_knee_pitch_joint": (0.0, 2.583087293),
    "left_ankle_pitch_joint": (-0.6457718232379019, 0.33161255787892263),
    "left_ankle_roll_joint": (-0.314159265, 0.314159265),
    "right_hip_pitch_joint": (-2.932153143, 2.234021443),
    "right_hip_roll_joint": (-1.535889742, 0.575958653),
    "right_hip_yaw_joint": (-2.757620218, 2.757620218),
    "right_knee_pitch_joint": (0.0, 2.583087293),
    "right_ankle_pitch_joint": (-0.6457718232379019, 0.33161255787892263),
    "right_ankle_roll_joint": (-0.314159265, 0.314159265),
}

# Joint-side equivalent actuator inertia (kg*m^2), not link/body inertia.
# Official source (motor values + parallel-joint ratios):
# https://github.com/BoosterRobotics/booster_train/blob/83037fde138c49cd8d6459a4b592538e6e979ffb/source/booster_train/booster_train/assets/robots/actuator.py
# Joint assignments: booster_t2.py in the same directory.
# B4522-35: head/wrists (0.007209); B6030-24: shoulder pitch (0.017);
# B6025-24: shoulder roll/elbows (0.0137); B7629-22: waist yaw/hips/knees (0.0281).
# Waist/ankle pitch and roll use B6025-24 with the official parallel wrapper.
# Its armature_ratio is already an inertia multiplier (pitch index 0, roll 1):
# multiply once, do not square it or apply another gear-ratio conversion.
T2_ARMATURE = {
    "aa_head_yaw_joint": 0.007209,
    "head_pitch_joint": 0.007209,
    "left_shoulder_pitch_joint": 0.017,
    "left_shoulder_roll_joint": 0.0137,
    "left_elbow_pitch_joint": 0.0137,
    "left_elbow_yaw_joint": 0.0137,
    "left_wrist_pitch_joint": 0.007209,
    "left_wrist_yaw_joint": 0.007209,
    "left_wrist_roll_joint": 0.007209,
    "right_shoulder_pitch_joint": 0.017,
    "right_shoulder_roll_joint": 0.0137,
    "right_elbow_pitch_joint": 0.0137,
    "right_elbow_yaw_joint": 0.0137,
    "right_wrist_pitch_joint": 0.007209,
    "right_wrist_yaw_joint": 0.007209,
    "right_wrist_roll_joint": 0.007209,
    # BoosterT2WaistParaWrapperCfg.armature_ratio (pitch, roll).
    "waist_pitch_joint": 0.0137 * 2.884254,
    "waist_roll_joint": 0.0137 * 3.825669,
    "waist_yaw_joint": 0.0281,
    "left_hip_pitch_joint": 0.0281,
    "left_hip_roll_joint": 0.0281,
    "left_hip_yaw_joint": 0.0281,
    "left_knee_pitch_joint": 0.0281,
    # BoosterT2AnkleParaWrapperCfg.armature_ratio (pitch, roll), both ankles.
    "left_ankle_pitch_joint": 0.0137 * 2.620008,
    "left_ankle_roll_joint": 0.0137 * 0.9734019,
    "right_hip_pitch_joint": 0.0281,
    "right_hip_roll_joint": 0.0281,
    "right_hip_yaw_joint": 0.0281,
    "right_knee_pitch_joint": 0.0281,
    "right_ankle_pitch_joint": 0.0137 * 2.620008,
    "right_ankle_roll_joint": 0.0137 * 0.9734019,
}

T2_EFFORT_LIMITS = {
    "aa_head_yaw_joint": 22.0,
    "head_pitch_joint": 22.0,
    "left_shoulder_pitch_joint": 74.0,
    "left_shoulder_roll_joint": 60.0,
    "left_elbow_pitch_joint": 60.0,
    "left_elbow_yaw_joint": 60.0,
    "left_wrist_pitch_joint": 22.0,
    "left_wrist_yaw_joint": 22.0,
    "left_wrist_roll_joint": 22.0,
    "right_shoulder_pitch_joint": 74.0,
    "right_shoulder_roll_joint": 60.0,
    "right_elbow_pitch_joint": 60.0,
    "right_elbow_yaw_joint": 60.0,
    "right_wrist_pitch_joint": 22.0,
    "right_wrist_yaw_joint": 22.0,
    "right_wrist_roll_joint": 22.0,
    "waist_pitch_joint": 60.0 * 2.3,
    "waist_roll_joint": 60.0 * 2.4,
    "waist_yaw_joint": 135.0,
    "left_hip_pitch_joint": 135.0,
    "left_hip_roll_joint": 135.0,
    "left_hip_yaw_joint": 135.0,
    "left_knee_pitch_joint": 135.0,
    "left_ankle_pitch_joint": 60.0 * 2.2,
    "left_ankle_roll_joint": 60.0 * 1.2,
    "right_hip_pitch_joint": 135.0,
    "right_hip_roll_joint": 135.0,
    "right_hip_yaw_joint": 135.0,
    "right_knee_pitch_joint": 135.0,
    "right_ankle_pitch_joint": 60.0 * 2.2,
    "right_ankle_roll_joint": 60.0 * 1.2,
}

# (maximum speed, torque-curve knee) in RPM, after parallel-joint conversion.
_MOTOR_SPEEDS = {
    "aa_head_yaw_joint": (177.0, 122.0),
    "head_pitch_joint": (177.0, 122.0),
    "left_shoulder_pitch_joint": (224.0, 110.0),
    "left_shoulder_roll_joint": (227.0, 123.0),
    "left_elbow_pitch_joint": (227.0, 123.0),
    "left_elbow_yaw_joint": (227.0, 123.0),
    "left_wrist_pitch_joint": (177.0, 122.0),
    "left_wrist_yaw_joint": (177.0, 122.0),
    "left_wrist_roll_joint": (177.0, 122.0),
    "right_shoulder_pitch_joint": (224.0, 110.0),
    "right_shoulder_roll_joint": (227.0, 123.0),
    "right_elbow_pitch_joint": (227.0, 123.0),
    "right_elbow_yaw_joint": (227.0, 123.0),
    "right_wrist_pitch_joint": (177.0, 122.0),
    "right_wrist_yaw_joint": (177.0, 122.0),
    "right_wrist_roll_joint": (177.0, 122.0),
    "waist_pitch_joint": (227.0 * 0.5, 123.0 * 0.5),
    "waist_roll_joint": (227.0 * 0.4, 123.0 * 0.4),
    "waist_yaw_joint": (200.0, 59.0),
    "left_hip_pitch_joint": (200.0, 59.0),
    "left_hip_roll_joint": (200.0, 59.0),
    "left_hip_yaw_joint": (200.0, 59.0),
    "left_knee_pitch_joint": (200.0, 59.0),
    "left_ankle_pitch_joint": (227.0 * 0.7, 123.0 * 0.7),
    "left_ankle_roll_joint": (227.0, 123.0),
    "right_hip_pitch_joint": (200.0, 59.0),
    "right_hip_roll_joint": (200.0, 59.0),
    "right_hip_yaw_joint": (200.0, 59.0),
    "right_knee_pitch_joint": (200.0, 59.0),
    "right_ankle_pitch_joint": (227.0 * 0.7, 123.0 * 0.7),
    "right_ankle_roll_joint": (227.0, 123.0),
}
T2_VELOCITY_LIMITS = {name: speed * math.tau / 60 for name, (speed, _) in _MOTOR_SPEEDS.items()}
T2_KNEE_VELOCITIES = {name: knee * math.tau / 60 for name, (_, knee) in _MOTOR_SPEEDS.items()}

# Official T2 motor classes and both parallel wrappers override the generic
# BoosterJointCfg default of 10 Hz with 8 Hz; damping_ratio remains 2.0.
# omega_n is in rad/s: Kp = J_eq * omega_n^2, Kd = 2 * zeta * J_eq * omega_n.
# Use the already transformed T2_ARMATURE for simulation PD, as the official
# ParallelJointWrapperCfg does before computing gains. This design zeta is not
# the full robot's effective damping ratio (link inertia/contact also matter).
_NATURAL_FREQ = 8.0 * math.tau
_DAMPING_RATIO = 2.0
_STIFFNESS = {name: armature * _NATURAL_FREQ**2 for name, armature in T2_ARMATURE.items()}
_DAMPING = {
    name: 2.0 * _DAMPING_RATIO * armature * _NATURAL_FREQ
    for name, armature in T2_ARMATURE.items()
}


def _build_t2_actuators(joint_names):
    from wbt_training.simulators.t2_actuator import T2DelayedPDActuatorCfg

    groups = {
        "head": T2_31DOF_JOINT_NAMES[:2],
        "arms": T2_31DOF_JOINT_NAMES[2:16],
        "waist": T2_31DOF_JOINT_NAMES[16:19],
        "legs": [name for name in _LOWER_BODY if "ankle" not in name],
        "feet": [name for name in _LOWER_BODY if "ankle" in name],
    }
    actuators = {}
    for group, names in groups.items():
        names = [name for name in names if name in joint_names]
        actuators[group] = T2DelayedPDActuatorCfg(
            joint_names_expr=names,
            stiffness={name: _STIFFNESS[name] for name in names},
            damping={name: _DAMPING[name] for name in names},
            effort_limit={name: T2_EFFORT_LIMITS[name] for name in names},
            velocity_limit={name: T2_VELOCITY_LIMITS[name] for name in names},
            knee_point_velocity={name: T2_KNEE_VELOCITIES[name] for name in names},
            effort_limit_sim={name: 1.2 * T2_EFFORT_LIMITS[name] for name in names},
            velocity_limit_sim={name: 5.0 * T2_VELOCITY_LIMITS[name] for name in names},
            armature={name: T2_ARMATURE[name] for name in names},
            friction=0.0,
        )
    return actuators


def build_t2_actuators():
    return _build_t2_actuators(T2_25DOF_JOINT_NAMES)


def build_t2_unlocked_actuators():
    return _build_t2_actuators(T2_31DOF_JOINT_NAMES)


def _build_legacy_implicit_actuators(joint_names):
    """Reproduce saved implicit-PD checkpoints from their versioned MJCF."""
    import xml.etree.ElementTree as ET

    from isaaclab.actuators import ImplicitActuatorCfg

    joints = {joint.get("name"): joint for joint in ET.parse(T2_MODEL_PATH).findall(".//joint")}
    armature = {name: float(joints[name].get("armature")) for name in joint_names}
    return {
        "joints": ImplicitActuatorCfg(
            joint_names_expr=joint_names,
            stiffness={name: inertia * (10 * math.tau)**2 for name, inertia in armature.items()},
            damping={name: 4 * inertia * 10 * math.tau for name, inertia in armature.items()},
            effort_limit_sim={
                name: max(abs(float(v)) for v in joints[name].get("actuatorfrcrange").split())
                for name in joint_names
            },
            velocity_limit_sim=20.0,
            armature=armature,
        )
    }


def build_t2_implicit_actuators():
    """Keep the 25-joint drive path used by existing locked-wrist checkpoints."""
    return _build_legacy_implicit_actuators(T2_25DOF_JOINT_NAMES)


def build_t2_unlocked_implicit_actuators():
    return _build_legacy_implicit_actuators(T2_31DOF_JOINT_NAMES)


_LEFT_ARM = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_elbow_pitch_joint",
    "left_elbow_yaw_joint",
]

_RIGHT_ARM = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_elbow_pitch_joint",
    "right_elbow_yaw_joint",
]

_LOWER_BODY = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

_UPPER_BODY = [name for name in T2_25DOF_JOINT_NAMES if name not in _LOWER_BODY]
_DEFAULT_JOINT_ANGLES = {
    **dict.fromkeys(T2_25DOF_JOINT_NAMES, 0.0),
    "left_hip_pitch_joint": -0.2,
    "left_knee_pitch_joint": 0.4,
    "left_ankle_pitch_joint": -0.2,
    "right_hip_pitch_joint": -0.2,
    "right_knee_pitch_joint": 0.4,
    "right_ankle_pitch_joint": -0.2,
}

t2_sphere_locked = replace(
    g1_29dof,
    num_bodies=len(T2_48BODY_NAMES),
    dof_obs_size=len(T2_25DOF_JOINT_NAMES),
    actions_dim=len(T2_25DOF_JOINT_NAMES),
    dof_names=T2_25DOF_JOINT_NAMES,
    body_names=T2_48BODY_NAMES,
    torso_name="trunk",
    knee_name="knee_pitch_link",
    key_bodies=["left_foot_sphere_5_link", "right_foot_sphere_5_link"],
    foot_body_name="ankle_roll_link",
    foot_height_name="foot_sphere_5_link",
    upper_dof_names=_UPPER_BODY,
    lower_dof_names=_LOWER_BODY,
    upper_left_arm_dof_names=_LEFT_ARM,
    upper_right_arm_dof_names=_RIGHT_ARM,
    arm_dof_names=_LEFT_ARM + _RIGHT_ARM,
    left_arm_dof_names=_LEFT_ARM,
    right_arm_dof_names=_RIGHT_ARM,
    left_ankle_dof_names=["left_ankle_pitch_joint", "left_ankle_roll_joint"],
    right_ankle_dof_names=["right_ankle_pitch_joint", "right_ankle_roll_joint"],
    knee_dof_names=["left_knee_pitch_joint", "right_knee_pitch_joint"],
    hips_dof_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
    ],
    waist_dof_names=["waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint"],
    dof_pos_lower_limit_list=[T2_JOINT_LIMITS[name][0] for name in T2_25DOF_JOINT_NAMES],
    dof_pos_upper_limit_list=[T2_JOINT_LIMITS[name][1] for name in T2_25DOF_JOINT_NAMES],
    dof_vel_limit_list=[T2_VELOCITY_LIMITS[name] for name in T2_25DOF_JOINT_NAMES],
    dof_effort_limit_list=[T2_EFFORT_LIMITS[name] for name in T2_25DOF_JOINT_NAMES],
    dof_armature_list=[T2_ARMATURE[name] for name in T2_25DOF_JOINT_NAMES],
    dof_joint_friction_list=[0.0] * len(T2_25DOF_JOINT_NAMES),
    randomize_link_body_names=T2_48BODY_NAMES,
    terminate_after_contacts_on=["trunk"],
    penalize_contacts_on=["trunk", "hip", "knee"],
    symmetry_joint_names=None,
    flip_sign_joint_names=None,
    init_state=replace(g1_29dof.init_state, pos=[0.0, 0.0, 1.0], default_joint_angles=_DEFAULT_JOINT_ANGLES),
    control=replace(
        g1_29dof.control,
        stiffness={name: _STIFFNESS[name] for name in T2_25DOF_JOINT_NAMES},
        damping={name: _DAMPING[name] for name in T2_25DOF_JOINT_NAMES},
        action_scale=1.0,
        action_scales_by_effort_limit_over_p_gain=False,
        control_mode="implicit_position_target",
        # Holosoma's position-target hook also accepts explicit IsaacLab actuators.
        implicit_actuator_builder="wbt_training.config_values.t2_config:build_t2_actuators",
    ),
    asset=replace(
        g1_29dof.asset,
        asset_root=str(T2_ASSET_DIR),
        urdf_file="t2_sphere_locked.urdf",
        xml_file="t2_sphere_locked.xml",
        usd_file=None,
        robot_type="t2_sphere_locked",
        collapse_fixed_joints=False,
        replace_cylinder_with_capsule=False,
        enable_self_collisions=True,
        link_physics=PhysicsConfig(
            physx=PhysXPhysicsConfig(linear_damping=0.0, angular_damping=0.0),
            isaacsim=IsaacSimPhysicsConfig(
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
            ),
        ),
    ),
    bridge=replace(g1_29dof.bridge, sdk_type="booster"),
)

t2_sphere_unlocked = replace(
    t2_sphere_locked,
    dof_obs_size=31,
    actions_dim=31,
    dof_names=T2_31DOF_JOINT_NAMES,
    upper_dof_names=[name for name in T2_31DOF_JOINT_NAMES if name not in _LOWER_BODY],
    upper_left_arm_dof_names=_LEFT_ARM + T2_WRIST_JOINT_NAMES[:3],
    upper_right_arm_dof_names=_RIGHT_ARM + T2_WRIST_JOINT_NAMES[3:],
    arm_dof_names=_LEFT_ARM + T2_WRIST_JOINT_NAMES[:3] + _RIGHT_ARM + T2_WRIST_JOINT_NAMES[3:],
    left_arm_dof_names=_LEFT_ARM + T2_WRIST_JOINT_NAMES[:3],
    right_arm_dof_names=_RIGHT_ARM + T2_WRIST_JOINT_NAMES[3:],
    dof_pos_lower_limit_list=[T2_JOINT_LIMITS[name][0] for name in T2_31DOF_JOINT_NAMES],
    dof_pos_upper_limit_list=[T2_JOINT_LIMITS[name][1] for name in T2_31DOF_JOINT_NAMES],
    dof_vel_limit_list=[T2_VELOCITY_LIMITS[name] for name in T2_31DOF_JOINT_NAMES],
    dof_effort_limit_list=[T2_EFFORT_LIMITS[name] for name in T2_31DOF_JOINT_NAMES],
    dof_armature_list=[T2_ARMATURE[name] for name in T2_31DOF_JOINT_NAMES],
    dof_joint_friction_list=[0.0] * 31,
    init_state=replace(
        t2_sphere_locked.init_state,
        default_joint_angles={**_DEFAULT_JOINT_ANGLES, **dict.fromkeys(T2_WRIST_JOINT_NAMES, 0.0)},
    ),
    control=replace(
        t2_sphere_locked.control,
        stiffness=_STIFFNESS,
        damping=_DAMPING,
        implicit_actuator_builder="wbt_training.config_values.t2_config:build_t2_unlocked_actuators",
    ),
    asset=replace(
        t2_sphere_locked.asset,
        urdf_file="t2_sphere_unlocked.urdf",
        xml_file="t2_sphere_unlocked.xml",
        robot_type="t2_sphere_unlocked",
    ),
)

# Resolve only new-run defaults; saved configurations retain their own variant.
t2_robot = t2_sphere_locked if T2_LOCK_WRISTS else t2_sphere_unlocked
