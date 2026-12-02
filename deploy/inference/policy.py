"""T2 adaptation of the Holosoma depth-distillation policy."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
import time

import numpy as np
import onnxruntime
from holosoma_inference.policies.depth_distillation import DepthDistillationPolicy


@dataclass
class JointCommand:
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    kp: np.ndarray | None = None
    kd: np.ndarray | None = None


class Policy(DepthDistillationPolicy):
    def __init__(self, config, depth, inputs, interface):
        self.interface = interface
        self.inference_count = 0
        self.inference_ms = None
        self._injected_sensors = {"depth": depth}
        self._injected_velocity_input = inputs
        self._injected_command_provider = inputs
        super().__init__(config)
        self._handle_init_state()

    def _create_onnx_session(self, model_path):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        return onnxruntime.InferenceSession(model_path, sess_options=options,
                                            providers=["CPUExecutionProvider"])

    def _load_student_model(self, model_path):
        # The contract has resolved the configured and checkpoint gains already.
        self.onnx_policy_session = self._create_onnx_session(model_path)
        self.onnx_input_names = [i.name for i in self.onnx_policy_session.get_inputs()]
        self.onnx_output_names = [o.name for o in self.onnx_policy_session.get_outputs()]
        self.onnx_kp = self.onnx_kd = None

        metadata = self.onnx_policy_session.get_modelmeta().custom_metadata_map
        self._model_joint_names = [name.strip() for name in metadata['joint_names'].split(',')]
        self._head_action_indices = [
            self._model_joint_names.index(name) for name in ('aa_head_yaw_joint', 'head_pitch_joint')
        ]
        if 'action_scale' in metadata:
            scale = self._decode_metadata_value(metadata['action_scale'])
            if isinstance(scale, (int, float)):
                self.policy_action_scale = float(scale)
            else:
                scale = np.asarray(self._as_float_list(scale), dtype=np.float32)
                if scale.shape != (self.num_dofs,):
                    raise ValueError(f'Expected action_scale for {self.num_dofs} joints, got {scale.shape}')
                self.policy_action_scale = scale

        def policy_act(feed):
            return self.onnx_policy_session.run(self.onnx_output_names, feed)

        self.policy = policy_act

    def _init_waist_joint_indices(self):
        # T2's IMU frame is already the trunk; no G1 pelvis-to-torso transform.
        self._waist_joint_info = []

    def _apply_velocity(self, command):
        if self.use_policy_action:
            super()._apply_velocity(command)

    def _init_communication_components(self):
        pass  # The session initializes DDS before constructing the policy.

    @property
    def ramp_done(self):
        return self._stiff_blend_count > self.STIFF_BLEND_TICKS

    @contextmanager
    def measure_inference(self):
        begin = time.monotonic()
        with self.latency_tracker.measure('inference'):
            yield
        self.inference_ms = (time.monotonic() - begin) * 1000
        self.inference_count += 1

    def infer_action(self, observation):
        """在模型关节顺序下固定头部动作，供历史缓存和目标角解码共用。"""
        if self.config.task.print_observations:
            self._print_observations({'actor_obs': observation['obs']})
        action = self.policy(observation)[0]
        expected = (1, self.num_dofs)
        if action.shape != expected:
            raise ValueError(f'Expected {expected} policy output, got {action.shape}')
        if not np.isfinite(action).all():
            raise ValueError('Non-finite policy output')
        action = np.clip(action, -100, 100)
        action[:, self._head_action_indices] = 0.
        return action

    def remember_action(self, action):
        # The next observation expects the action in model joint order.
        self.last_policy_action = action.copy()

    def _scale_action(self, action):
        if self._model2real_index is not None:
            action = action[:, self._model2real_index]
        self.scaled_policy_action = action * self.policy_action_scale
        if self.config.task.debug.force_zero_action:
            self.scaled_policy_action = np.zeros_like(self.scaled_policy_action)
        if not np.isfinite(self.scaled_policy_action).all():
            raise ValueError('Non-finite policy output')
        return self.scaled_policy_action

    def rl_inference(self, state):
        # Warm up the policy with live inputs before takeover.
        with self.measure_inference():
            observation = self.prepare_obs_for_rl(state)
            action = self.infer_action(observation)
        self.remember_action(action)
        return self._scale_action(action)

    def decode_action(self, action):
        with self.latency_tracker.measure('postprocessing'):
            target = self._scale_action(action) + self.default_dof_angles
            self.cmd_q[:] = target[0] + self.joint_offsets
        return JointCommand(self.cmd_q, self.cmd_dq, self.cmd_tau)

    def standing_command(self, state):
        with self.latency_tracker.measure('preprocessing'):
            command = self._get_manual_command(state)
            if command is None:
                command = {'q': state[:, 7 : 7 + self.num_dofs]}
        with self.latency_tracker.measure('postprocessing'):
            self.cmd_q[:] = command['q'][0] + self.joint_offsets
        return JointCommand(self.cmd_q, self.cmd_dq, self.cmd_tau, command.get('kp'), command.get('kd'))

    def damping_command(self):
        if not self._damping_mode_active:
            self._handle_stop_policy()
        zero = np.zeros(self.num_dofs)
        return JointCommand(zero, zero, zero, zero, self._stiff_hold_kd)

    def reset_history(self, current_state=None):
        self._initialize_history_state()
        self.depth_frame_buffer.clear()
        if current_state is None:
            self.last_policy_action.fill(0)
            return

        # Seed the action observation with the raw action for the measured pose.
        joint_delta = current_state[:, 7 : 7 + self.num_dofs] - self.default_dof_angles
        scale = np.asarray(self.policy_action_scale)
        previous_action = np.divide(joint_delta, scale, out=np.zeros_like(joint_delta), where=scale != 0)
        if self._real2model_index is not None:
            previous_action = previous_action[:, self._real2model_index]
        self.last_policy_action[:] = np.clip(previous_action, -100, 100)


def policy_config(contract):
    config = contract.inference_config()
    return replace(config, task=replace(config.task, velocity_input='injected', state_input='injected'))
