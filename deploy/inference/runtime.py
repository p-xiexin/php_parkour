"""Interactive ownership state machine around unmodified Holosoma inference."""

from collections import deque
from dataclasses import replace
import time

import numpy as np
import onnxruntime
from holosoma_inference.inputs.api.commands import StateCommand
from holosoma_inference.policies.depth_distillation import DepthDistillationPolicy
from deploy.bridges.depth import DepthSubscriber
from deploy.bridges.t2_sdk import T2Interface
from deploy.robots.t2 import T2Contract


class GatedInterface(T2Interface):
    enabled = False

    def send_low_command(self, *args, **kwargs):
        if not self.enabled:
            raise RuntimeError('Motor publication attempted before confirmed takeover')
        return super().send_low_command(*args, **kwargs)


class InteractivePolicy(DepthDistillationPolicy):
    def __init__(self, config, depth, inputs, interface):
        self.interface = interface
        self.inference_count = 0
        self.inference_ms = None
        self._operator_enabled = False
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

    def _init_waist_joint_indices(self):
        # T2's IMU frame is already the trunk; no G1 pelvis-to-torso transform.
        self._waist_joint_info = []

    def _handle_start_policy(self):
        self._operator_enabled = True
        super()._handle_start_policy()

    def _handle_stop_policy(self):
        self._operator_enabled = False
        super()._handle_stop_policy()

    def _apply_velocity(self, command):
        if self._operator_enabled:
            super()._apply_velocity(command)

    def _init_communication_components(self):
        pass  # The read-only receiver was initialized before policy construction.

    def _handle_init_state(self):
        self._operator_enabled = False
        DepthDistillationPolicy._handle_init_state(self)

    def rl_inference(self, state):
        begin = time.monotonic()
        result = super().rl_inference(state)
        self.inference_ms = (time.monotonic() - begin) * 1000
        self.inference_count += 1
        if not np.isfinite(result).all():
            raise ValueError('Non-finite policy output')
        return result

    def reset_history(self):
        self._initialize_history_state()
        self.depth_frame_buffer.clear()
        self.last_policy_action[:] = 0


class PolicyRuntime:
    def __init__(self, bundle, depth_endpoint, inputs, ownership, *, domain=73, interface='127.0.0.1'):
        self.contract = T2Contract.load(bundle)
        config = self.contract.inference_config()
        self.config = replace(config, task=replace(config.task, velocity_input='injected', state_input='injected'))
        self.depth = DepthSubscriber(depth_endpoint)
        self.interface = GatedInterface(self.config.robot, domain, interface)
        self.inputs, self.ownership = inputs, ownership
        self.policy = None
        self.state = '只读准备'
        self.error = ''
        self.missing = ['机器人', '深度', '遥控器', '推理']
        self.acquired = False
        self.takeover_attempted = False
        self.velocity = (0., 0., 0.)
        self.samples = deque(maxlen=180)
        self.status = {}

    def _ready(self):
        now = time.monotonic()
        return [name for name, ready in (
            ('机器人', self.interface.receive_count and now-self.interface.receive_stamp < .5),
            ('深度', self.depth.frame is not None and now-self.depth.stamp < .5),
            ('遥控器', self.inputs.ready)) if not ready]

    def _damping(self):
        # Does not read stale state or depth. Zero Kp and torque on all joints.
        p = self.policy
        if not p._damping_mode_active:
            p._handle_stop_policy()
        self.interface.send_low_command(np.zeros(p.num_dofs), np.zeros(p.num_dofs), np.zeros(p.num_dofs),
                                        kp_override=np.zeros(p.num_dofs), kd_override=p._stiff_hold_kd)
        self.velocity = (0., 0., 0.)

    def step(self):
        self.depth.poll()
        velocity = self.inputs.poll_velocity()
        commands = self.inputs.poll_commands()
        takeover = 'takeover' in commands
        if takeover and self.acquired:
            self._damping()
            self.ownership.release()
            self.interface.enabled = False
            self.acquired = self.takeover_attempted = False
            self.state = '待接管'
            self.error = ''
            self.inputs.zero()
            self.refresh_status()
            return
        self.missing = self._ready()
        if self.missing:
            if self.acquired:
                raise TimeoutError('数据未就绪：' + ' / '.join(self.missing))
            self.state = '只读准备'
            self.refresh_status()
            return
        if self.policy is None:
            self.policy = InteractivePolicy(self.config, self.depth, self.inputs, self.interface)
        p = self.policy
        if self.state == '只读准备':
            p.reset_history()
            p.rl_inference(self.interface.get_low_state())  # Dry run: no publication.
            p.reset_history()
            self.state = '待接管'
            takeover = False  # A key pressed during preparation cannot take ownership.
        if self.state == '待接管' and takeover:
            self.state = '接管中'
            self.refresh_status()
            self.takeover_attempted = True
            self.ownership.acquire()
            self.acquired = self.interface.enabled = True
            self.state = '阻尼'
            commands = []  # No buffered button press may arm motion on takeover.
        if not self.acquired:
            self.refresh_status()
            return
        if StateCommand.STOP in commands:
            self.state = '阻尼'
            self.error = ''
        elif StateCommand.INIT in commands and self.state != '异常':
            p._handle_init_state()
            self.state = '站姿过渡'
        elif StateCommand.START in commands and self.state == '站姿保持':
            p.reset_history()
            p._handle_start_policy()
            self.state = 'Policy 运行'
        if self.state in ('阻尼', '异常'):
            self._damping()
        elif self.state == 'Policy 运行':
            p._apply_velocity(velocity)
            p.policy_action()
            self.velocity = (*velocity.lin_vel, velocity.ang_vel)
        elif self.state in ('站姿过渡', '站姿保持'):
            self.velocity = (0., 0., 0.)
            p.policy_action()
            if p._stiff_blend_count > p.STIFF_BLEND_TICKS:
                self.state = '站姿保持'
        self.refresh_status()

    def fault(self, error):
        self.error = str(error)
        self.state = '异常'
        self.velocity = (0., 0., 0.)
        if self.acquired:
            self._damping()
        self.refresh_status()

    def refresh_status(self):
        now = time.monotonic()
        counts = (self.interface.receive_count, self.depth.receive_count, self.inputs.receive_count,
                  self.policy.inference_count if self.policy else 0)
        self.samples.append((now, counts))
        while len(self.samples)>2 and self.samples[1][0] < now-1:
            self.samples.popleft()
        t, old = self.samples[0]
        rates = [(a-b)/(now-t) if now>t else 0. for a,b in zip(counts, old)]
        self.status = dict(state=self.state, missing=self.missing + ([] if self.policy else ['推理']),
                           error=self.error, rates=rates, velocity=self.velocity,
                           input_hint=self.inputs.hint, buttons=getattr(self.inputs, "button_status", ""),
                           inference_ms=self.policy.inference_ms if self.policy else None,
                           ownership=self.ownership.label,
                           command=self.policy._command_name(self.policy.active_velocity_command_idx) if self.policy else '—')

    def stop(self):
        self.state = '退出中'
        self.velocity = (0., 0., 0.)
        self.refresh_status()
        try:
            if self.acquired:
                end = time.monotonic() + .5
                while time.monotonic() < end:
                    self._damping()
                    time.sleep(self.contract.control_dt)
        finally:
            try:
                if self.takeover_attempted:
                    self.ownership.release()
            finally:
                self.interface.enabled = False
                self.depth.close()
