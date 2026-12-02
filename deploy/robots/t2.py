"""Build the T2 deployment contract from the checkpoint and selected PD profile."""

from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import onnx

from booster_assets import BOOSTER_ASSETS_DIR
from booster_deploy.robots.t2 import T2_31DOF_CFG
from holosoma_inference.config.config_types.robot import RobotConfig
from holosoma_inference.config.config_values.inference import g1_wbt_distillation_d435i

from deploy.inference.config import require_robot_pd


T2_MJCF_PATH = Path(T2_31DOF_CFG.mjcf_path.replace('{BOOSTER_ASSETS_DIR}', str(BOOSTER_ASSETS_DIR)))


@cache
def hardware_position_limits():
    """Booster's joint angle bounds in SDK serial joint order, in radians."""
    root = ET.parse(T2_MJCF_PATH).getroot()
    compiler = root.find('compiler')
    if compiler is None or compiler.get('angle') != 'radian':
        raise ValueError('Expected radian joint limits in the Booster T2 model')
    ranges = {joint.get('name'): joint.get('range') for joint in root.findall('./worldbody//joint')}
    names = T2_31DOF_CFG.joint_names
    if any(not ranges.get(name) for name in names):
        raise ValueError('Booster T2 model is missing a serial joint angle range')
    limits = np.array([ranges[name].split() for name in names], dtype=float)
    if limits.shape != (len(names), 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError('Invalid joint angle ranges in the Booster T2 model')
    limits.setflags(write=False)
    return limits.T


@dataclass(frozen=True)
class T2Contract:
    bundle: Path
    names: tuple[str, ...]
    hardware_indices: tuple[int, ...]
    defaults: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    control_dt: float
    hardware_pd: tuple[tuple[float, ...], tuple[float, ...]] | None = None

    @classmethod
    def load(cls, bundle, *, pd=None):
        if pd is not None:
            require_robot_pd(pd)
        bundle = Path(bundle).resolve()
        model = onnx.load(bundle / "student.onnx", load_external_data=False)
        meta = {item.key: item.value for item in model.metadata_props}
        names = tuple(name.strip() for name in meta["joint_names"].split(","))
        hardware = T2_31DOF_CFG.joint_names
        locked = {name for name in hardware if 'wrist' not in name}
        if len(names) != len(set(names)) or set(names) not in (locked, set(hardware)):
            raise ValueError('Expected all T2 joints or the 25-joint fixed-wrist subset')
        indices = tuple(hardware.index(name) for name in names)
        defaults = tuple(float(value) for value in meta['default_joint_pos'].split(','))
        if len(defaults) != len(names) or not np.isfinite(defaults).all():
            raise ValueError(f'Invalid checkpoint default_joint_pos: expected {len(names)} finite values')

        kp, hardware_kp = cls._resolve_gains('kp', meta, names, indices, pd, 'joint_stiffness')
        kd, hardware_kd = cls._resolve_gains('kd', meta, names, indices, pd, 'joint_damping')
        return cls(bundle, names, indices, defaults, kp, kd, float(meta['control_dt']),
                   (hardware_kp, hardware_kd))

    @staticmethod
    def _resolve_gains(key, metadata, names, indices, pd, booster_key):
        if pd is not None:
            hardware_values = tuple(float(pd[name][key]) for name in T2_31DOF_CFG.joint_names)
            return tuple(hardware_values[i] for i in indices), hardware_values

        raw = metadata.get(key, metadata.get(booster_key, '')).split(',')
        if len(raw) != len(names):
            raise ValueError(f'Invalid or missing checkpoint {key}: expected {len(names)} values')
        values = []
        hardware_values = list(getattr(T2_31DOF_CFG, booster_key))
        for name, i, value in zip(names, indices, raw, strict=True):
            try:
                gain = float(value)
            except ValueError as error:
                raise ValueError(f'Invalid checkpoint {key} for {name}: expected a number') from error
            if not np.isfinite(gain) or gain <= 0:
                raise ValueError(f'Invalid checkpoint {key} for {name}: expected a positive finite value')
            values.append(gain)
            hardware_values[i] = gain
        return tuple(values), tuple(hardware_values)

    def hardware_targets(self, policy_targets):
        targets = np.array(T2_31DOF_CFG.default_joint_pos, dtype=np.float64)
        targets[list(self.hardware_indices)] = np.asarray(policy_targets).reshape(len(self.names))
        return targets

    def inference_config(self):
        # The SDK adapter owns the 31-motor wire format and fills in fixed wrists.
        count = len(self.names)
        identity = tuple(range(count))
        standing = list(self.defaults)
        for i, name in enumerate(self.names):
            if 'shoulder' in name or 'elbow' in name:
                standing[i] = T2_31DOF_CFG.default_joint_pos[T2_31DOF_CFG.joint_names.index(name)]
        robot = RobotConfig(
            robot_type="t2_php", robot="t2", sdk_type="php_t2",
            num_joints=count, num_motors=count, num_upper_body_joints=0,
            default_dof_angles=self.defaults, default_motor_angles=self.defaults,
            motor2joint=identity, joint2motor=identity,
            dof_names=self.names, dof_names_upper_body=(), dof_names_lower_body=(),
            motor_kp=self.kp, motor_kd=self.kd, torso_link_name="trunk",
            stiff_startup_pos=tuple(standing),
            stiff_startup_kp=self.kp, stiff_startup_kd=self.kd,
        )
        base = g1_wbt_distillation_d435i
        dims = dict(base.observation.obs_dims)
        dims.update(actions=count, dof_pos=count, dof_vel=count)
        return replace(
            base, robot=robot,
            observation=replace(base.observation, obs_dims=dims),
            task=replace(base.task, model_path=[
                str(self.bundle / "depth_backbone.onnx"),
                str(self.bundle / "student.onnx"),
            ], interface="lo", domain_id=73, rl_rate=round(1 / self.control_dt)),
        )
