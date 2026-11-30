"""Run Booster MuJoCo with external SDK commands, without a local policy."""

import argparse
import json
from pathlib import Path
import time
import struct
import zmq

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from booster_deploy.controllers.controller_cfg import ControllerCfg, MujocoControllerCfg, PolicyCfg
from booster_deploy.controllers.mujoco_controller import MujocoController
from booster_deploy.robots.t2 import T2_31DOF_CFG
from booster_sdk_transport import SimBridge

from deploy.sim.control import SIM_ENDPOINT
from deploy.robots.t2 import T2Contract
from deploy.robots.scene import make_scene, sole_height, TEST_COURSE


class Harness:
    def __init__(self, model, data):
        self.body = int(model.jnt_bodyid[0])
        self.mass = float(model.body_subtreemass[self.body])
        self.gravity = self.mass * abs(model.opt.gravity[2])
        self.initial_height = float(data.xpos[self.body, 2])
        self.reset()

    def reset(self):
        self.height = self.initial_height + .15
        self.force_n = 0.

    def command(self, action, data):
        if action not in ('raise', 'lower'):
            raise ValueError('未知吊架命令')
        self.height = float(np.clip(self.height + (.05 if action=='raise' else -.05),
                                   self.initial_height-.3, self.initial_height+1.))

    def apply(self, data):
        data.xfrc_applied[self.body] = 0
        # A suspension only pulls upward. Lowering it allows the robot to settle.
        force = self.mass*(144*(self.height-data.xpos[self.body,2])-24*data.qvel[2])+self.gravity
        self.force_n = float(np.clip(force, 0., 4*self.gravity))
        data.xfrc_applied[self.body, 2] = self.force_n

    def snapshot(self):
        return dict(height=self.height, force_n=self.force_n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--terrain", type=Path, default=TEST_COURSE)
    parser.add_argument("--camera-endpoint", default="ipc:///tmp/php-t2-camera.sock")
    parser.add_argument("--world-endpoint", default="ipc:///tmp/php-t2-world.sock")
    parser.add_argument("--seconds", type=float, default=0, help="0 = run until Ctrl+C; otherwise wall-clock seconds")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    contract = T2Contract.load(args.bundle)
    cfg = ControllerCfg(
        robot=T2_31DOF_CFG,
        policy_dt=contract.control_dt,
        policy=PolicyCfg(constructor=lambda *_: None, checkpoint_path=""),
        mujoco=MujocoControllerCfg(
            init_pos=[0., 0., .979], decimation=4,
            model_factory=lambda: make_scene(args.terrain),
        ),
    )
    controller = MujocoController(cfg)
    model, data = controller.mj_model, controller.mj_data
    data.qpos[7:] = contract.hardware_targets(contract.defaults)
    mujoco.mj_forward(model, data)
    data.qpos[2] += .002 - sole_height(model, data)
    mujoco.mj_forward(model, data)
    initial_sole_height = sole_height(model, data)
    initial_qpos = data.qpos.copy()
    harness = Harness(model, data)
    controls = zmq.Context.instance().socket(zmq.REP)
    controls.bind(SIM_ENDPOINT)
    armed = False
    command_baseline = 0
    reset_count = 0
    physics_dt = model.opt.timestep
    joint_q = np.array([model.joint(n).qposadr[0] for n in T2_31DOF_CFG.joint_names])
    joint_v = np.array([model.joint(n).dofadr[0] for n in T2_31DOF_CFG.joint_names])
    actuator = np.array([model.actuator(n).id for n in T2_31DOF_CFG.joint_names])
    torque_limit = np.array(T2_31DOF_CFG.effort_limit)
    bridge = SimBridge()
    camera = zmq.Context.instance().socket(zmq.PUB)
    camera.bind(args.camera_endpoint)
    world = zmq.Context.instance().socket(zmq.PUB)
    world.bind(args.world_endpoint)
    renderer = mujoco.Renderer(model, height=60, width=106)
    renderer.enable_depth_rendering()
    render_option = mujoco.MjvOption()
    render_option.geomgroup[3] = 0  # Do not render collision proxies into the camera.
    view = mujoco.viewer.launch_passive(model, data) if args.viewer else None
    trace = []
    command_trace = []
    sample_times = []
    first_command_time = None
    begin = time.monotonic()
    tick = 0
    print("SIM_READY: loopback DDS domain 73", flush=True)
    try:
        while args.seconds == 0 or time.monotonic() - begin < args.seconds:
            if controls.poll(0):
                message = controls.recv_json()
                try:
                    action = message.get('action')
                    if action == 'reset':
                        mujoco.mj_resetData(model, data)
                        data.qpos[:] = initial_qpos
                        mujoco.mj_forward(model, data)
                        harness.reset()
                        armed = False
                        command_baseline = bridge.command()[0]
                        reset_count += 1
                    elif action == 'lock':
                        armed = False
                        command_baseline = bridge.command()[0]
                    elif action == 'resume':
                        command_baseline = bridge.command()[0]
                        armed = True
                    else:
                        harness.command(action, data)
                    controls.send_json({'ok':True})
                except (ValueError, RuntimeError, TimeoutError) as error:
                    controls.send_json({'ok':False, 'error':str(error)})
            received, command = bridge.command()
            if armed and received > command_baseline:
                if first_command_time is None:
                    first_command_time = time.monotonic()
                command = np.asarray(command)
                q, dq, tau, kp, kd = command.T
                # Apply the SDK command, including feed-forward torque and velocity.
                # Read joint state on every physics substep, as the motor PD loop does.
                for _ in range(4):
                    effort = kp * (q - data.qpos[joint_q]) + kd * (dq - data.qvel[joint_v]) + tau
                    data.ctrl[actuator] = np.clip(effort, -torque_limit, torque_limit)
                    harness.apply(data)
                    mujoco.mj_step(model, data)
                trace.append(data.qpos.copy())
                command_trace.append(command.copy())
                sample_times.append(time.monotonic())
            else:
                data.ctrl[:] = 0
                for _ in range(4):
                    harness.apply(data)
                    mujoco.mj_step(model, data)
            quat = data.qpos[3:7]
            joints = np.column_stack((data.qpos[joint_q], data.qvel[joint_v], data.qfrc_actuator[joint_v]))
            bridge.publish(joints.tolist(), Rotation.from_quat(quat, scalar_first=True).as_euler("xyz"),
                           data.sensor("angular-velocity").data.tolist(),
                           data.sensor("php_accelerometer").data.tolist())
            renderer.update_scene(data, camera="php_depth", scene_option=render_option)
            camera.send(struct.pack("<d", time.monotonic()) + np.asarray(renderer.render(), dtype=np.float32).tobytes())
            if view is not None:
                view.sync()
            if tick % 2 == 0:
                world.send_json(dict(stamp=time.monotonic(), simulation_time=float(data.time),
                                     position=data.qpos[:3].tolist(), contacts=int(data.ncon),
                                     harness=harness.snapshot(), reset_count=reset_count, armed=armed,
                                     penetration_mm=max([0.] + [-float(c.dist)*1000 for c in data.contact]),
                                     sole_height_mm=sole_height(model, data)*1000))
            tick += 1
            time.sleep(max(0., begin + tick * contract.control_dt - time.monotonic()))
    except KeyboardInterrupt:
        pass
    poses = np.asarray(trace).reshape(-1, model.nq)
    commands = np.asarray(command_trace).reshape(-1, 31, 5)
    active = commands[:, list(contract.hardware_indices), 3].max(axis=1) > 0
    np.savez_compressed(args.output / "simulation.npz", qpos=poses, command=commands,
                        monotonic_s=sample_times, policy_gains_active=active)
    report = {
        "sdk_commands": bridge.command()[0], "physics_dt": physics_dt,
        "simulation_frames": len(trace), "simulation_seconds": float(data.time),
        "initial_sole_height_m": initial_sole_height,
        "min_trunk_height_m": float(poses[:, 2].min()) if len(poses) else None,
        "active_min_trunk_height_m": float(poses[active, 2].min()) if active.any() else None,
        "active_final_position_m": poses[active][-1, :3].tolist() if active.any() else None,
        "active_frames": int(active.sum()),
        "final_position_m": data.qpos[:3].tolist(),
        "bundle": str(contract.bundle),
    }
    (args.output / "simulation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    renderer.close()
    camera.close(linger=0)
    if view is not None:
        view.close()
    world.close(linger=0)
    controls.close(linger=0)


if __name__ == "__main__":
    main()
