"""Run the trained PHP depth student in MuJoCo with mjviser browser controls."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import queue
import signal
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LOGURU_LEVEL", "WARNING")


class BrowserInput:
    def __init__(self):
        self.commands = queue.Queue()

    def start(self):
        pass

    def zero(self):
        pass

    def poll_velocity(self):
        return None

    def poll_commands(self):
        commands = []
        while True:
            try:
                commands.append(self.commands.get_nowait())
            except queue.Empty:
                return commands


def main():
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--terrain", choices=("step", "plane"), default="step")
    parser.add_argument("--smoke-seconds", type=float, default=0,
                        help="Run real policy briefly on the gantry, validate, then exit")
    args = parser.parse_args()
    model_dir = (args.model_dir or Path((ROOT / "logs/embodied-full/onnx-bundle.txt").read_text().strip())).resolve()
    for filename in ("depth_backbone.onnx", "student.onnx"):
        if not (model_dir / filename).is_file():
            raise FileNotFoundError(model_dir / filename)

    import mujoco
    import numpy as np
    import viser
    from mjviser import ViserMujocoScene
    from holosoma.config_types.run_sim import RunSimConfig
    from holosoma.utils.config_registry import parse_config
    from holosoma.utils.sim_utils import DirectSimulation, setup_simulation_environment
    from holosoma.simulator.shared.virtual_gantry import GantryCommand, GantryCommandData
    from holosoma_inference.config.config_values.inference import g1_wbt_distillation_d435i
    from holosoma_inference.inputs.api.commands import StateCommand
    from holosoma_inference.policies.depth_distillation import DepthDistillationPolicy

    os.chdir(ROOT / "thirdparty/holosoma")
    config = parse_config(RunSimConfig, args=[
        "robot:g1-29dof", "sensor.d435i_front_depth:g1-d435i-front-depth",
        "plugin.depth:depth-shm-d435i",
        "terrain:terrain-load-step" if args.terrain == "step" else "terrain:terrain-locomotion-plane",
        "--robot.asset.xml-file", "g1/g1_29dof_halfspherehand.xml",
        "--simulator.config.sim.fps", "500", "--training.headless", "True",
    ])
    env, device, app = setup_simulation_environment(config, device="cpu")
    controls, sim_commands = BrowserInput(), queue.Queue()
    state = {"policy_ready": False, "policy_inferences": 0, "error": None}
    stop = threading.Event()
    policy_ref = []

    class WebPolicy(DepthDistillationPolicy):
        def __init__(self, cfg):
            self._injected_velocity_input = controls
            self._injected_command_provider = controls
            super().__init__(config=cfg)

        def rl_inference(self, robot_state_data):
            action = super().rl_inference(robot_state_data)
            if not np.isfinite(action).all():
                raise RuntimeError("Student produced non-finite actions")
            state["policy_inferences"] += 1
            state["action_max_abs"] = float(np.max(np.abs(action)))
            return action

    inference = replace(g1_wbt_distillation_d435i, task=replace(
        g1_wbt_distillation_d435i.task,
        interface="lo", velocity_input="injected", state_input="injected",
        model_path=[str(model_dir / "depth_backbone.onnx"), str(model_dir / "student.onnx")],
    ))

    def policy_worker():
        try:
            policy = WebPolicy(inference)
            policy_ref.append(policy)
            state["policy_ready"] = True
            controls.commands.put(StateCommand.INIT)
            print("POLICY_READY: final trained student and depth backbone loaded", flush=True)
            # Keep all policy state changes on the policy thread.
            deadline = time.perf_counter()
            while not stop.is_set():
                for command in controls.poll_commands():
                    policy._dispatch_command(command)
                policy.policy_action()
                deadline += 1.0 / policy.rl_rate
                time.sleep(max(0.0, deadline - time.perf_counter()))
        except Exception:
            state["error"] = traceback.format_exc()
            stop.set()
            print(state["error"], flush=True)

    server = viser.ViserServer(host=args.host, port=args.port, label="PHP student · MuJoCo")
    metrics_path = ROOT / "logs/mujoco-mjviser/status.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with DirectSimulation(config, env, device, app) as runner:
        sim = runner.simulator
        scene = ViserMujocoScene(server, sim.root_model, num_envs=1)
        scene.create_visualization_gui(camera_distance=3.0)
        initial_qpos = sim.root_data.qpos.copy()
        initial_gantry_length = sim.virtual_gantry.length
        foot_ids = {
            side: next(i for i in range(sim.root_model.nbody)
                       if (mujoco.mj_id2name(sim.root_model, mujoco.mjtObj.mjOBJ_BODY, i) or "").endswith(side + "_ankle_roll_link"))
            for side in ("left", "right")
        }
        foot_bodies = set(foot_ids.values())
        for body_id in range(sim.root_model.nbody):
            parent = int(sim.root_model.body_parentid[body_id])
            while parent:
                if parent in foot_ids.values():
                    foot_bodies.add(body_id)
                    break
                parent = int(sim.root_model.body_parentid[parent])
        with server.gui.add_folder("学生策略控制"):
            status = server.gui.add_markdown("正在加载最终学生模型…")
            for label, command in (
                ("初始化站姿", StateCommand.INIT), ("启动策略", StateCommand.START),
                ("停止 / 阻尼", StateCommand.STOP), ("原地站立", StateCommand.STAND),
                ("前进", StateCommand.MOVE_FORWARD), ("后退", StateCommand.MOVE_BACKWARD),
                ("左前 45°", StateCommand.MOVE_LEFT_45), ("右前 45°", StateCommand.MOVE_RIGHT_45),
                ("左转 90°", StateCommand.MOVE_LEFT_90), ("右转 90°", StateCommand.MOVE_RIGHT_90),
                ("切换速度模式", StateCommand.STAND_TOGGLE),
            ):
                button = server.gui.add_button(label)
                button.on_click(lambda event, cmd=command: controls.commands.put(cmd))
        with server.gui.add_folder("仿真与吊架"):
            for label, command in (("降低吊架", "lower"), ("升高吊架", "raise"),
                                   ("释放吊架", "release"), ("启用吊架", "enable"),
                                   ("重置仿真", "reset")):
                button = server.gui.add_button(label)
                button.on_click(lambda event, cmd=command: sim_commands.put(cmd))

        started, last_report = time.perf_counter(), 0.0
        smoke_started = None

        def render(sync_frame_time=True):
            nonlocal last_report, smoke_started
            while not sim_commands.empty():
                command = sim_commands.get_nowait()
                if command == "reset":
                    controls.commands.put(StateCommand.INIT)
                    sim.root_data.qpos[:] = initial_qpos
                    sim.root_data.qvel[:] = 0
                    sim.root_data.ctrl[:] = 0
                    sim.root_data.xfrc_applied[:] = 0
                    mujoco.mj_forward(sim.root_model, sim.root_data)
                    sim.virtual_gantry.length = initial_gantry_length
                    sim.virtual_gantry.set_enable(True)
                elif command == "release":
                    sim.virtual_gantry.set_enable(False)
                elif command == "enable":
                    sim.virtual_gantry.set_position_to_robot()
                    sim.virtual_gantry.set_enable(True)
                else:
                    sim.virtual_gantry.handle_command(GantryCommandData(
                        GantryCommand.LENGTH_ADJUST, {"amount": 0.1 if command == "lower" else -0.1}))
            scene.update_from_mjdata(sim.root_data)
            now = time.perf_counter()
            if args.smoke_seconds and state["policy_ready"] and smoke_started is None:
                smoke_started = now
                controls.commands.put(StateCommand.START)
            if now - last_report >= 1.0:
                policy = policy_ref[0] if policy_ref else None
                command_idx = getattr(policy, "active_velocity_command_idx", 0)
                state.update(sim_time=float(sim.root_data.time), wall_time=now-started,
                             qpos_finite=bool(np.isfinite(sim.root_data.qpos).all()),
                             root_position=sim.root_data.qpos[:3].tolist(),
                             root_velocity=sim.root_data.qvel[:3].tolist(),
                             root_quaternion=sim.root_data.qpos[3:7].tolist(),
                             command_index=int(command_idx),
                             command_name=policy._command_name(command_idx) if policy else "loading",
                             speed_mode=int(getattr(policy, "speed_mode", 0)),
                             gantry_enabled=bool(sim.virtual_gantry.enabled), model_dir=str(model_dir),
                             policy_active=bool(policy_ref and policy_ref[0].use_policy_action))
                speed = float(np.linalg.norm(sim.root_data.qvel[:2]))
                forces = []
                for contact_id in range(sim.root_data.ncon):
                    contact = sim.root_data.contact[contact_id]
                    if any(int(sim.root_model.geom_bodyid[g]) in foot_bodies for g in (contact.geom1, contact.geom2)):
                        force = np.zeros(6)
                        mujoco.mj_contactForce(sim.root_model, sim.root_data, contact_id, force)
                        forces.append(float(force[0]))
                state.update(foot_positions={k: sim.root_data.xpos[v].tolist() for k, v in foot_ids.items()},
                             foot_contact_count=len(forces), foot_normal_force=sum(forces),
                             applied_external_force_max=float(np.max(np.abs(sim.root_data.xfrc_applied))),
                             gravity=sim.root_model.opt.gravity.tolist())
                temporary_path = metrics_path.with_suffix(".tmp")
                temporary_path.write_text(json.dumps(state, indent=2) + "\n")
                temporary_path.replace(metrics_path)
                status.content = (f"**策略：{'运行中' if state['policy_active'] else '未运行 / 站姿待机'}**\n\n"
                                  f"**吊架：{'开启（可能悬空）' if state['gantry_enabled'] else '关闭（自由运动）'}**\n\n"
                                  f"底座高度 {state['root_position'][2]:.2f}m · 实际速度 {speed:.2f}m/s\n\n"
                                  f"指令 {state['command_name']} · 速度模式 {state['speed_mode']}\n\n"
                                  f"足底接触 {state['foot_contact_count']} · 支撑力 {state['foot_normal_force']:.0f}N\n\n"
                                  f"仿真时间 {state['sim_time']:.1f}s · 推理次数 {state['policy_inferences']}\n\n"
                                  "先初始化站姿，降低吊架至双脚接地，再启动策略并释放吊架。")
                last_report = now
            if state["error"]:
                raise RuntimeError(state["error"])
            if smoke_started and now - smoke_started >= args.smoke_seconds:
                assert state["policy_inferences"] >= 10, state
                assert state["qpos_finite"], state
                raise KeyboardInterrupt

        sim.render = render
        thread = threading.Thread(target=policy_worker, daemon=True)
        thread.start()
        print(f"MJVISER_READY http://{args.host}:{args.port}", flush=True)
        try:
            runner.run()
        finally:
            stop.set()
            thread.join(timeout=3)
            server.stop()
    # MuJoCo's classic backend caches EGL renderers but does not close them.
    # Release them on their creating (simulation) thread before EGL teardown.
    for renderer in getattr(sim.backend, "_mj_renderers", {}).values():
        renderer.close()
    getattr(sim.backend, "_mj_renderers", {}).clear()
    if state["error"]:
        raise RuntimeError(state["error"])
    if args.smoke_seconds:
        assert state["policy_inferences"] >= 10, state
        print("SMOKE_PASSED", json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
