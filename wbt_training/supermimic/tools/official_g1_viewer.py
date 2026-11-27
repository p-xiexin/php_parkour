"""PHP G1 教师与深度学生：自定义箱体与 MuJoCo 越障试验。"""
from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import queue
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import onnxruntime as ort
import torch
from holosoma.config_values.plugin import depth_shm_d435i
from holosoma.config_values.wbt.g1.sensor import d435i_front_depth_camera
from holosoma.simulator.plugins.depth_shm_plugin import DepthShmPlugin
from holosoma_inference.config.config_values.observation import wbt_distillation_g1
from holosoma_inference.config.config_values.robot import g1_29dof_wbt_distillation

from .mujoco import MujocoTeacher, observation_specs, resolve
from .preview_motion import PreviewMotion, TASK_LABELS


ROOT = Path(__file__).resolve().parents[3]


def scene_xml(box_size, distance):
    source = ROOT / "thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_halfspherehand.xml"
    root = ET.parse(source).getroot()
    root.find("compiler").set("meshdir", str(source.parent / "meshes"))
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "quality", offsamples="0")
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="50 50 .1",
                  group="2", rgba=".68 .7 .72 1", friction="1 .005 .0001")
    length, width, height = box_size
    ET.SubElement(world, "geom", name="obstacle", type="box", group="2",
                  pos=f"{distance + length / 2} 0 {height / 2}",
                  size=f"{length / 2} {width / 2} {height / 2}",
                  rgba=".45 .52 .59 1", friction="1 .005 .0001")
    camera = d435i_front_depth_camera
    ET.SubElement(root.find(f".//body[@name='{camera.mount.target}']"), "camera",
                  name="depth", pos=" ".join(map(str, camera.mount.position)),
                  quat=" ".join(map(str, camera.mount.orientation)), fovy=str(camera.vertical_fov))
    return ET.tostring(root, encoding="unicode")


class OfficialSimulation:
    def __init__(self, model_dir, box_size=(1.2, 3., .2), distance=1.4):
        import mujoco

        self.mj = mujoco
        self.box_size, self.distance = tuple(box_size), distance
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.student = ort.InferenceSession(str(model_dir / "student.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.backbone = ort.InferenceSession(str(model_dir / "depth_backbone.onnx"), options,
                                             providers=["CPUExecutionProvider"])
        metadata = self.student.get_modelmeta().custom_metadata_map
        self.names = metadata["joint_names"].split(",")
        cfg = g1_29dof_wbt_distillation
        order = [cfg.dof_names.index(name) for name in self.names]
        self.default = np.array(cfg.default_dof_angles)[order]
        self.kp, self.kd = np.array(cfg.motor_kp)[order], np.array(cfg.motor_kd)[order]
        self.start_pose = np.array(cfg.stiff_startup_pos)[order]
        self.scale = np.fromstring(metadata["action_scale"], sep=",")
        self.model = mujoco.MjModel.from_xml_string(scene_xml(box_size, distance))
        # PHP uses metric clipping distances; MuJoCo stores them relative to scene extent.
        camera = d435i_front_depth_camera
        self.model.vis.map.znear = camera.near / self.model.stat.extent
        self.model.vis.map.zfar = camera.far / self.model.stat.extent
        self.data = mujoco.MjData(self.model)
        self.joints = np.array([self.model.joint(name).id for name in self.names])
        self.qids = self.model.jnt_qposadr[self.joints]
        self.vids = self.model.jnt_dofadr[self.joints]
        self.aids = np.array([self.model.actuator(name).id for name in self.names])
        self.torso = self.model.body("torso_link").id
        self.feet = [self.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.floor = self.model.geom("floor").id
        self.renderer = mujoco.Renderer(self.model, height=60, width=106)
        self.renderer.enable_depth_rendering()
        self.render_options = mujoco.MjvOption()
        self.render_options.geomgroup[:] = (1, 1, 1, 0, 0, 0)
        self.render_options.sitegroup[:] = 0
        # Reuse PHP's deployment crop, resize and normalization without shared memory.
        self.processor = SimpleNamespace(cfg=depth_shm_d435i)
        self.processor._crop = partial(DepthShmPlugin._crop, self.processor)
        self.reset()

    def capture_depth(self):
        self.renderer.update_scene(self.data, camera="depth", scene_option=self.render_options)
        raw = self.renderer.render()
        self.depth = DepthShmPlugin._resize_clip_normalize(self.processor, raw)
        self.latent = self.backbone.run(["depth_latent"], {"depth_image": self.depth[None]})[0]

    def observation(self, command):
        # PHP deployment wire order: action, base angular velocity, q, dq, torso gravity.
        terms = {
            "actions": self.action,
            "base_ang_vel": self.data.qvel[3:6],
            "dof_pos": self.data.qpos[self.qids] - self.default,
            "dof_vel": self.data.qvel[self.vids],
            "projected_gravity": -self.data.xmat[self.torso].reshape(3, 3)[2],
        }
        cfg = wbt_distillation_g1
        proprio = np.concatenate([terms[name] * cfg.obs_scales[name] for name in cfg.obs_dict["actor_obs"]])
        one_hot = np.eye(15, dtype=np.float32)[command]
        return np.concatenate((proprio, one_hot, self.latent[0])).astype(np.float32)[None]

    def step(self, command=1):
        if self.steps % 5 == 0:  # Official deployment: 10 Hz camera, 50 Hz control.
            self.capture_depth()
        self.action = np.clip(self.student.run(["actions"], {
            "obs": self.observation(command), "time_step": np.zeros((1, 1), np.float32),
        })[0][0], -100, 100)
        target = self.default + self.scale * self.action
        for _ in range(10):
            self.data.ctrl[self.aids] = self.kp * (target - self.data.qpos[self.qids]) - self.kd * self.data.qvel[self.vids]
            self.mj.mj_step(self.model, self.data)
        self.mj.mj_forward(self.model, self.data)
        self.steps += 1

    def reset(self):
        self.mj.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = (0, 0, .8)
        self.data.qpos[3:7] = (1, 0, 0, 0)
        self.data.qpos[self.qids] = self.start_pose
        self.mj.mj_forward(self.model, self.data)
        # Place the soles at ground level; no gantry or external forces during control.
        foot_geoms = [g for g in range(self.model.ngeom)
                      if self.model.geom_bodyid[g] in self.feet and self.model.geom_contype[g]]
        lowest = min(self.data.geom_xpos[g, 2] - self.model.geom_size[g, 0]
                     - abs(self.data.geom_xmat[g, 8]) * self.model.geom_size[g, 1]
                     for g in foot_geoms)  # Foot collision shapes are capsules.
        self.data.qpos[2] += .002 - lowest
        self.mj.mj_forward(self.model, self.data)
        self.action = np.zeros(29, np.float32)
        self.steps = 0
        self.capture_depth()
        # Fixed standing warm-up is part of each trial's identical initial condition.
        for _ in range(100):
            self.step(0)
        self.steps = 0
        self.crossed = False
        self.stable_steps = 0
        self.fall_steps = 0
        self.result = "待开始"

    def trial_step(self, command, timeout):
        previous = self.data.qpos[:3].copy()
        self.step(command)
        self.result = trial_result(self, previous, timeout)
        return self.result

    def close(self):
        self.renderer.close()


class CustomTeacher(MujocoTeacher):
    """沿用 PPO 的观测、PD、参考时序和终止；实际地形使用页面箱体。"""
    def __init__(self, checkpoint, task, box_size, distance):
        import mujoco
        from holosoma.managers.command.terms.wbt import MotionCommand, FAKE_BODY_NAME_ALIASES
        from holosoma.utils.eval_utils import CheckpointConfig
        from holosoma.agents.modules.module_utils import setup_ppo_actor_module
        from wbt_training.utils.checkpoint import load_saved_experiment_config
        from ..env.data import scanner_ray_starts

        self.np, self.mj = np, mujoco
        self.checkpoint = checkpoint
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.cfg, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
        cfg = self.cfg
        self.iteration = int(saved["iteration"])
        self.physics_dt = 1. / cfg.simulator.config.sim.fps
        self.decimation = cfg.simulator.config.sim.control_decimation_steps
        self.control_dt = self.physics_dt * self.decimation
        self.names, self.joint_names = list(cfg.robot.body_names), list(cfg.robot.dof_names)
        aliases = [FAKE_BODY_NAME_ALIASES.get(name, name) for name in self.names]
        pair = PreviewMotion(task, self.names, self.joint_names)
        self.start, self.end, self.offset = pair.start, pair.end, pair.offset
        self.box_size, self.distance = tuple(box_size), distance
        self.model = mujoco.MjModel.from_xml_string(scene_xml(box_size, distance))
        self.model.opt.timestep = self.physics_dt
        camera = d435i_front_depth_camera
        self.model.vis.map.znear = camera.near / self.model.stat.extent
        self.model.vis.map.zfar = camera.far / self.model.stat.extent
        self.data = mujoco.MjData(self.model)
        self.body_ids = np.array([self.model.body(name).id for name in aliases])
        self.joint_ids = np.array([self.model.joint(name).id for name in self.joint_names])
        self.actuator_ids = np.array([self.model.actuator(name).id for name in self.joint_names])
        self.qids, self.vids = self.model.jnt_qposadr[self.joint_ids], self.model.jnt_dofadr[self.joint_ids]
        self.torso = self.model.body("torso_link").id
        self.feet = [self.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.floor = self.model.geom("floor").id
        control = cfg.robot.control
        self.kp, self.kd = [np.array([next(value for key, value in gains.items() if key in name)
                           for name in self.joint_names]) for gains in (control.stiffness, control.damping)]
        self.effort = np.asarray(cfg.robot.dof_effort_limit_list)
        self.model.actuator_ctrlrange[self.actuator_ids] = np.stack((-self.effort, self.effort), -1)
        self.model.actuator_forcerange[self.actuator_ids] = np.stack((-self.effort, self.effort), -1)
        self.default = torch.tensor([[cfg.robot.init_state.default_joint_angles[n] for n in self.joint_names]])
        self.action = torch.zeros_like(self.default)
        self.ray_starts = scanner_ray_starts()
        self.sensor = SimpleNamespace(data=SimpleNamespace(pos_w=torch.zeros(1, 3),
                                      ray_hits_w=torch.zeros(1, len(self.ray_starts), 3)))
        sim = SimpleNamespace(body_names=self.names, hard_dof_pos_limits=torch.tensor(
            [cfg.robot.dof_pos_lower_limit_list, cfg.robot.dof_pos_upper_limit_list]).T,
            scene=SimpleNamespace(env_origins=-torch.tensor(self.offset)[None],
                                  sensors={"height_scanner": self.sensor}))
        command = MotionCommand.__new__(MotionCommand)
        motion_cfg = cfg.command.setup_terms["motion_command"].params["motion_config"]
        command.motion_cfg = SimpleNamespace(**motion_cfg) if isinstance(motion_cfg, dict) else motion_cfg
        command.motion = pair.motion
        command.ref_body_index = self.names.index(command.motion_cfg.body_name_ref[0])
        command.tracked_body_indexes = torch.tensor([self.names.index(n) for n in command.motion_cfg.body_names_to_track])
        command._root_body_index_in_motion = int(pair.motion._body_indexes[0])
        command._tracked_body_indexes_in_motion = pair.motion._body_indexes[command.tracked_body_indexes]
        command._ref_body_index_in_motion = int(pair.motion._body_indexes[command.ref_body_index])
        command.time_steps = torch.tensor([self.start])
        self.env = SimpleNamespace(num_envs=1, device="cpu", simulator=sim, robot_config=cfg.robot,
            default_dof_pos=self.default, action_scales=control.action_scale,
            action_manager=SimpleNamespace(action=self.action, prev_action=self.action.clone()),
            observation_manager=SimpleNamespace(cfg=cfg.observation),
            command_manager=SimpleNamespace(get_state=lambda _: command), dt=self.control_dt)
        self.command, command._env = command, self.env
        self.renderer = mujoco.Renderer(self.model, height=60, width=106)
        self.renderer.enable_depth_rendering()
        self.processor = SimpleNamespace(cfg=depth_shm_d435i)
        self.processor._crop = partial(DepthShmPlugin._crop, self.processor)
        self.reset()
        self.observation_specs = observation_specs(self.env)
        failure_cfg = cfg.termination.terms["bad_tracking"]
        self.tracking_failure = resolve(failure_cfg.func)(failure_cfg, self.env)
        dims = {key: value.shape[-1] for key, value in self.observation().items()}
        self.actor = setup_ppo_actor_module(dims, cfg.algo.config.module_dict.actor, len(self.qids),
                                          cfg.algo.config.init_noise_std, "cpu", {"actor_obs": 1})
        self.actor.load_state_dict(saved["actor_model_state_dict"])
        self.actor.eval()

    def capture_depth(self):
        self.renderer.update_scene(self.data, camera="depth")
        self.depth = DepthShmPlugin._resize_clip_normalize(self.processor, self.renderer.render())

    def reset(self):
        super().reset()
        self.crossed, self.stable_steps, self.fall_steps = False, 0, 0
        self.result = "待开始"
        self.capture_depth()

    def trial_step(self, command, timeout):
        previous = self.data.qpos[:3].copy()
        super().step()
        if self.steps % 5 == 0:
            self.capture_depth()
        self.result = trial_result(self, previous, timeout)
        if self.result == "试验中":
            if self.first_failure_frame is not None:
                self.result = "跟踪失败"
            elif self.steps >= self.end - self.start:
                self.result = "参考结束"
        return self.result

    def close(self):
        self.renderer.close()


def trial_result(sim, previous, timeout):
    x, _, z = sim.data.qpos[:3]
    length, width, height = sim.box_size
    center = sim.distance + .5 * length
    if previous[0] < center <= x:
        crossing = previous + (sim.data.qpos[:3] - previous) * ((center - previous[0]) / (x - previous[0]))
        sim.crossed |= abs(crossing[1]) < width / 2 and crossing[2] > height + .3
    upright = sim.data.xmat[sim.torso].reshape(3, 3)[2, 2] > .65
    sim.fall_steps = sim.fall_steps + 1 if z < .3 or not np.isfinite(sim.data.qpos).all() else 0
    grounded = set()
    for contact in sim.data.contact:
        if sim.floor in (contact.geom1, contact.geom2):
            other = contact.geom2 if contact.geom1 == sim.floor else contact.geom1
            grounded.add(int(sim.model.geom_bodyid[other]))
    landed = (all(sim.data.xpos[foot, 0] > sim.distance + length + .1 for foot in sim.feet)
              and bool(grounded.intersection(sim.feet)) and upright and z > .5)
    sim.stable_steps = sim.stable_steps + 1 if landed else 0
    if sim.fall_steps >= 10:
        return "跌倒"
    if sim.stable_steps >= 20:
        return "成功" if sim.crossed else "绕行"
    if sim.steps * .02 >= timeout:
        return "超时"
    return "试验中"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/official-student-assets-v1")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    import viser
    from mjviser import ViserMujocoScene

    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    students = {"官方深度学生": args.model_dir,
                "本地 PPO 蒸馏学生": Path((ROOT / "logs/embodied-full/onnx-bundle.txt").read_text().strip())}
    checkpoints = (ROOT / "logs/embodied-full/teacher-checkpoints.txt").read_text().strip().split(",")
    teachers = {f"PPO 教师 · {label}": (Path(path), task)
                for (task, label), path in zip(TASK_LABELS.items(), checkpoints, strict=True)}
    selected = "官方深度学生"

    def load_model(selection, box_size, distance):
        if selection in teachers:
            checkpoint, task = teachers[selection]
            return CustomTeacher(checkpoint, task, box_size, distance)
        return OfficialSimulation(students[selection], box_size, distance)

    sim = load_model(selected, (1.2, 3., .2), 1.4)
    server = viser.ViserServer(host=args.host, port=args.port, label="PHP G1 · PPO 教师 / 学生")
    scene = ViserMujocoScene(server, sim.model, num_envs=1)
    scene.camera_tracking_enabled = False
    events = queue.Queue()
    model_selector = server.gui.add_dropdown("控制模型", options=tuple(students) + tuple(teachers), initial_value=selected)
    model_selector.on_update(lambda event: events.put(("model", event.target.value))
                             if event.client_id is not None else None)
    model_note = server.gui.add_markdown("学生：深度图与方向指令控制。")
    with server.gui.add_folder("障碍物（米）"):
        sizes = [server.gui.add_number(label, initial_value=value, min=.01, step=.01)
                 for label, value in zip(("长度 X", "宽度 Y", "高度 Z"), sim.box_size)]
        distance = server.gui.add_number("起点到近面", initial_value=sim.distance, min=.5, step=.1)
        apply = server.gui.add_button("应用尺寸并重置")
        apply.on_click(lambda _: events.put(("apply", tuple(c.value for c in sizes), distance.value)))
    speed = server.gui.add_dropdown("前进指令", options=("低速", "高速"), initial_value="低速")
    trials = server.gui.add_number("连续试验次数", initial_value=1, min=1, max=100, step=1)
    timeout = server.gui.add_number("单次时限（秒）", initial_value=30., min=5., step=5.)
    start = server.gui.add_button("开始试验")
    pause = server.gui.add_button("暂停 / 继续")
    reset = server.gui.add_button("重置（中止本次）")
    start.on_click(lambda _: events.put(("start", int(trials.value), 1 if speed.value == "低速" else 6, timeout.value)))
    pause.on_click(lambda _: events.put(("pause",)))
    reset.on_click(lambda _: events.put(("reset",)))
    status = server.gui.add_markdown("")
    server.gui.add_markdown("成功：从箱体上方通过，双脚越过远端后保持落地稳定。绕行不计成功。\n\n固定起点、确定性策略；重复试验不代表随机场景泛化率。")
    depth = server.gui.add_image(np.zeros((464, 696), dtype=np.uint8), label="策略深度图", format="png")

    @server.on_client_connect
    def camera(client):
        client.camera.look_at = (sim.distance + sim.box_size[0] / 2, 0, .6)
        client.camera.position = (sim.distance + 3, -5, 3)

    records, remaining, running, command, limit = [], 0, False, 1, 30.
    key, update = None, 0
    print(f"OFFICIAL_G1_READY http://{args.host}:{args.port} model={args.model_dir}", flush=True)
    try:
        while True:
            deadline = time.monotonic() + .02
            while not events.empty():
                event = events.get_nowait()
                if event[0] in ("apply", "model"):
                    box_size, box_distance = (event[1], event[2]) if event[0] == "apply" else (sim.box_size, sim.distance)
                    if not all(np.isfinite(v) and v > 0 for v in (*box_size, box_distance)):
                        continue
                    selection = event[1] if event[0] == "model" else selected
                    running, remaining, records, key = False, 0, [], None
                    replacement = load_model(selection, box_size, box_distance)
                    sim.close()
                    sim, selected = replacement, selection
                    server.scene.reset()
                    scene = ViserMujocoScene(server, sim.model, num_envs=1)
                    scene.camera_tracking_enabled = False
                    for client in server.get_clients().values():
                        camera(client)
                    teacher_mode = selected in teachers
                    speed.disabled = teacher_mode
                    model_note.content = ("教师：跟踪固定参考动作；箱体改变后是在测试参考跟踪的适应性。" if teacher_mode
                                          else "学生：深度图与方向指令控制。")
                    depth.label = "相机深度（教师不使用）" if teacher_mode else "策略深度图"
                elif event[0] == "start":
                    new_key = (selected, sim.box_size, sim.distance, event[2], event[3])
                    if key != new_key:
                        records = []
                    key = new_key
                    remaining, command, limit = event[1:]
                    sim.reset()
                    running = True
                elif event[0] == "pause" and remaining:
                    running = not running
                elif event[0] == "reset":
                    running, remaining = False, 0
                    sim.reset()
            if running:
                result = sim.trial_step(command, limit)
                if result != "试验中":
                    record = dict(model=selected, box_size=sim.box_size, distance=sim.distance,
                                  command=None if selected in teachers else command,
                                  timeout_s=limit, result=result, duration_s=sim.steps * .02,
                                  root_position=sim.data.qpos[:3].tolist(), timestamp=time.time())
                    records.append(record)
                    with (args.output / "trials.jsonl").open("a") as file:
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    print(json.dumps(record, ensure_ascii=False), flush=True)
                    remaining -= 1
                    if remaining:
                        sim.reset()
                    else:
                        running = False
            if update % 5 == 0:
                passed = sum(r["result"] == "成功" for r in records)
                rate = f"{100 * passed / len(records):.1f}%" if records else "—"
                counts = " · ".join(f"{label} {sum(r['result'] == label for r in records)}"
                                    for label in (("成功", "跌倒", "绕行", "超时", "跟踪失败", "参考结束")
                                                  if selected in teachers else ("成功", "跌倒", "绕行", "超时")))
                status.content = (f"**{sim.result}** · {sim.steps * .02:.1f} 秒\n\n"
                                  f"当前设置：**{passed}/{len(records)} · {rate}**\n\n{counts}")
                depth.image = ((sim.depth + .5) * 255).clip(0, 255).astype(np.uint8).repeat(8, 0).repeat(8, 1)
                (args.output / "status.json").write_text(json.dumps(dict(
                    model=selected, result=sim.result, running=running, box_size=sim.box_size,
                    successes=passed, completed=len(records), root_position=sim.data.qpos[:3].tolist())))
            scene.update_from_mjdata(sim.data)
            update += 1
            time.sleep(max(0, deadline - time.monotonic()))
    finally:
        sim.close()
        server.stop()


if __name__ == "__main__":
    main()
