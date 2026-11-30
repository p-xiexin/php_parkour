"""Build the T2 deployment contract from the exported student checkpoint."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import onnx

from booster_deploy.robots.t2 import T2_31DOF_CFG
from holosoma_inference.config.config_types.robot import RobotConfig
from holosoma_inference.config.config_values.inference import g1_wbt_distillation_d435i


@dataclass(frozen=True)
class T2Contract:
    bundle: Path
    names: tuple[str, ...]
    hardware_indices: tuple[int, ...]
    defaults: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    control_dt: float

    @classmethod
    def load(cls, bundle):
        bundle = Path(bundle).resolve()
        model = onnx.load(bundle / "student.onnx", load_external_data=False)
        meta = {item.key: item.value for item in model.metadata_props}
        names = tuple(meta["joint_names"].split(","))
        hardware = T2_31DOF_CFG.joint_names
        indices = tuple(hardware.index(name) for name in names)
        def vector(key):
            values = tuple(float(value) for value in meta[key].split(","))
            if len(values) != len(names) or not np.isfinite(values).all():
                raise ValueError(f"Invalid checkpoint {key}: expected {len(names)} finite values")
            if key in ("kp", "kd") and any(value <= 0 for value in values):
                raise ValueError(f"Invalid checkpoint {key}: gains must be positive")
            return values
        return cls(bundle, names, indices, vector("default_joint_pos"),
                   vector("kp"), vector("kd"), float(meta["control_dt"]))

    def hardware_targets(self, policy_targets):
        targets = np.array(T2_31DOF_CFG.default_joint_pos, dtype=np.float64)
        targets[list(self.hardware_indices)] = np.asarray(policy_targets).reshape(25)
        return targets

    def inference_config(self):
        # Holosoma operates on 25 controlled joints. The SDK adapter owns the
        # 31-motor wire format and supplies the six fixed wrist targets.
        standing = list(self.defaults)
        for i, name in enumerate(self.names):
            if 'shoulder' in name or 'elbow' in name:
                standing[i] = T2_31DOF_CFG.default_joint_pos[T2_31DOF_CFG.joint_names.index(name)]
        robot = RobotConfig(
            robot_type="t2_php", robot="t2", sdk_type="php_t2",
            num_joints=25, num_motors=25, num_upper_body_joints=0,
            default_dof_angles=self.defaults, default_motor_angles=self.defaults,
            motor2joint=tuple(range(25)), joint2motor=tuple(range(25)),
            dof_names=self.names, dof_names_upper_body=(), dof_names_lower_body=(),
            motor_kp=self.kp, motor_kd=self.kd, torso_link_name="trunk",
            stiff_startup_pos=tuple(standing),
            stiff_startup_kp=self.kp, stiff_startup_kd=self.kd,
        )
        base = g1_wbt_distillation_d435i
        dims = dict(base.observation.obs_dims)
        dims.update(actions=25, dof_pos=25, dof_vel=25)
        return replace(
            base, robot=robot,
            observation=replace(base.observation, obs_dims=dims),
            task=replace(base.task, model_path=[
                str(self.bundle / "depth_backbone.onnx"),
                str(self.bundle / "student.onnx"),
            ], interface="lo", domain_id=73, rl_rate=round(1 / self.control_dt)),
        )
