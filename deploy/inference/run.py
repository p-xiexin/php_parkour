"""T2 推理入口与逐拍控制循环。"""

import signal
import time

from loguru import logger

from deploy.inference.config import launch_config
from deploy.inference.console import open_dashboard
from deploy.inference.fsm import FSM, Mode, ZERO_VELOCITY
from deploy.inference.policy import Policy
from deploy.inference.runtime import ControlAccess, Session, open_session
from deploy.robots.t2 import T2Contract


def main():
    """加载部署配置和策略，按模型控制周期运行交互推理。"""
    cfg = launch_config()
    with open_dashboard(cfg.log_file) as ui:
        contract = T2Contract.load(cfg.bundle, pd=cfg.pd)
        with open_session(cfg, contract) as io:
            policy = Policy(io.config, io.depth, io.inputs, io.interface)
            run_task(policy, io, ui)


def run_task(policy: Policy, io: Session, ui):
    """启动时预热一次，然后按周期执行控制，退出时释放控制权。"""
    try:
        prepare(policy, io, ui)
        fsm = FSM()
        while True:
            start = time.monotonic()
            tick(fsm, policy, io)
            ui.update(fsm, policy, io)
            time.sleep(max(0., io.control_dt - (time.monotonic() - start)))
    except KeyboardInterrupt:
        logger.info('Operator requested exit')
    finally:
        previous_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            io.shutdown(policy)
        finally:
            signal.signal(signal.SIGINT, previous_handler)


def prepare(policy: Policy, io: Session, ui):
    """等待首批有效输入，用实测状态预热模型，丢弃准备期间的手柄指令。"""
    for missing in iter(io.poll_startup_inputs, []):
        ui.update(None, policy, io, missing=missing)
        time.sleep(io.control_dt)

    ui.update(None, policy, io)
    policy.reset_history()
    policy.rl_inference(io.interface.get_low_state())
    policy.reset_history()
    io.inputs.poll()
    io.inputs.discard_pending()


def tick(fsm: FSM, policy: Policy, io: Session):
    """读手柄、执行模式切换、读取反馈、计算并发送本拍指令。"""
    sticks, requests = io.inputs.poll()
    velocity = (*sticks.lin_vel, sticks.ang_vel) if io.inputs.ready else ZERO_VELOCITY
    target = fsm.select_mode(requests, io)
    if target is not None:
        transition(fsm, target, policy, io)
    elif fsm.mode is Mode.WALK and io.pending_mode is None:
        fsm.velocity = velocity
        io.send_walk_velocity(velocity)

    if not io.custom_confirmed:
        return
    mode = fsm.mode
    if mode is Mode.CUSTOM_DAMPING:
        command = policy.damping_command()
    else:
        if mode is Mode.POLICY:
            policy._apply_velocity(sticks)
        policy._check_depth_liveness()
        with policy.latency_tracker.measure('read_state'):
            feedback = io.interface.get_low_state()

        if mode is Mode.POLICY and policy.use_policy_action:
            with policy.measure_inference():
                observation = policy.prepare_obs_for_rl(feedback)
                action = policy.infer_action(observation)
            policy.remember_action(action)
            command = policy.decode_action(action)
        else:
            command = policy.standing_command(feedback)

    with policy.latency_tracker.measure('action_pub'):
        io.send_joint_command(command)
    fsm.velocity = velocity if mode is Mode.POLICY else ZERO_VELOCITY
    # 站姿末帧发送成功后，下一拍才允许切入 Policy。
    if mode is Mode.STAND_RAMP and policy.ramp_done:
        fsm.mode = Mode.STAND_HOLD


def transition(fsm: FSM, target: Mode, policy: Policy, io: Session):
    """执行入态动作后更新模式。"""
    if target is Mode.WAIT and io.access is not ControlAccess.LOCKED:
        if io.custom_confirmed:
            io.send_joint_command(policy.damping_command())
        io.release()
    elif fsm.mode is Mode.WAIT and target is Mode.CUSTOM_DAMPING:
        io.acquire()
    elif target is Mode.STAND_RAMP:
        policy._handle_init_state()
    elif target is Mode.POLICY:
        # 实测角用于初始化动作历史，首帧观测在本拍控制阶段另采。
        policy.reset_history(io.interface.get_low_state())
        policy._handle_start_policy()
    fsm.mode = target


if __name__ == '__main__':
    main()
