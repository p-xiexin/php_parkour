"""参考跟踪与深度速度指令的 MuJoCo 可视化。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path
import queue
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import torch
import trimesh
from holosoma.config_values.wbt.g1.sensor import d435i_front_depth_camera
from holosoma.sensors.warp.camera_config.d435i_depth_config import G1FlatRsD435iConfig
from wbt_training.config_values.depth_distillation import depth_cam_term

from wbt_training.config_values import experiment as presets
from wbt_training.supermimic.tools.mujoco import terrain_convex_parts
from wbt_training.supermimic.tools.preview_motion import PreviewMotion, TASK_LABELS
from wbt_training.supermimic.tools.viewer import Ghosts
from wbt_training.utils.registry import entries

from ..imagination.rollout import policy_proprio, reference_goal
from ..policy import HISTORY_LENGTH, PROPRIO_DIM
from ..policy.model import Policy
from .checkpoint import load_checkpoint


CAMERA_CONFIG = G1FlatRsD435iConfig()
IMAGE_SHAPE = tuple(depth_cam_term.params["resize"])
DEPTH_RANGE = (CAMERA_CONFIG.min_range, CAMERA_CONFIG.max_range)


@dataclass(frozen=True)
class ViewerPolicy:
    iteration: int
    policy: torch.nn.Module
    history_length: int
    experiment: dict
    depth_config: dict
    motion_dirs: dict[str, Path] | None = None
    observations: object | None = None


def load_viewer_policy(checkpoint: Path) -> ViewerPolicy:
    """Restore the refactor actor and the robot/control settings referenced by its checkpoint."""
    saved = load_checkpoint(checkpoint)
    if saved.get("format") != "supermimic-refactor-v1":
        raise ValueError(f"Unsupported SuperMimic viewer checkpoint: {checkpoint}")
    host = saved["config"]["holosoma"]
    preset = getattr(presets, host["preset"])
    experiment = preset.to_serializable_dict()
    sim = preset.simulator.config.sim
    experiment["simulator"]["config"]["sim"]["control_decimation"] = sim.control_decimation_steps
    control_hz = sim.fps / sim.control_decimation_steps

    # The trainer reads the native depth observation once per control step.
    depth_config = {
        "camera_hz": control_hz,
        "control_hz": control_hz,
        "latency_frame": depth_cam_term.params["latency_frame"],
        "buffer_len": depth_cam_term.params["buffer_len"],
    }
    motion_dirs = {}
    for registry in entries(host["registry"], "REGISTRY"):
        if registry.startswith("file://"):
            path = Path(registry.removeprefix("file://")).expanduser()
            task = path.name.removeprefix("motions-")
            if task in TASK_LABELS and path.is_dir():
                motion_dirs[task] = path

    policy = Policy().eval()
    policy.load_state_dict(saved["policy"])
    return ViewerPolicy(int(saved["counters"]["next_iteration"]), policy, HISTORY_LENGTH,
                        experiment, depth_config, motion_dirs)


def preprocess_depth(depth):
    """MuJoCo 仅复用 PHP 的确定性处理，不启动共享内存插件。"""
    from holosoma.simulator.plugins.depth_shm_plugin import DepthShmPlugin

    cfg = SimpleNamespace(**{name: getattr(CAMERA_CONFIG, name, 0) for name in
        ("crop_top", "crop_bottom", "crop_left", "crop_right")},
        near_clip=DEPTH_RANGE[0], far_clip=DEPTH_RANGE[1], empty_threshold=.15,
        resized_height=IMAGE_SHAPE[0], resized_width=IMAGE_SHAPE[1])
    context = SimpleNamespace(cfg=cfg)
    context._crop = partial(DepthShmPlugin._crop, context)
    images = [DepthShmPlugin._resize_clip_normalize(context, image)
              for image in depth.detach().cpu().numpy()[:, 0]]
    return torch.from_numpy(np.stack(images)[:, None]).to(depth.device)


def scene_xml(physics_dt, scene="flat", terrain=None, *, box_size=(1.2, 3., .2)):
    """原 G1 描述加相机和独立地形，关节顺序由名称映射。"""
    repo = Path(__file__).resolve().parents[2]
    xml = repo / "thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_halfspherehand.xml"
    root = ET.parse(xml).getroot()
    root.find("compiler").set("meshdir", str(xml.parent / "meshes"))
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", str(physics_dt))
    option.set("integrator", "implicitfast")
    world, asset = root.find("worldbody"), root.find("asset")
    if terrain is None:
        ET.SubElement(world, "geom", name="floor", type="plane", size="100 100 .1",
                      group="2", rgba=".65 .67 .7 1", friction="1 .005 .0001")
        if scene == "custom":
            length, width, height = box_size
            # 输入为完整长宽高；近面固定在前方 1.4 米，底面始终贴地。
            ET.SubElement(world, "geom", name="custom_box", type="box",
                          pos=f"{1.4 + length/2} 0 {height/2}",
                          size=f"{length/2} {width/2} {height/2}",
                          group="2", rgba=".5 .55 .6 1", friction="1 .005 .0001")
        elif scene in ("steps", "climb"):
            heights = (.2, .4, .2) if scene == "steps" else (.72,)
            for i, height in enumerate(heights):
                ET.SubElement(world, "geom", name=f"obstacle_{i}", type="box",
                              pos=f"{2.0 + 1.2*i} 0 {height/2}", size=f".6 1.5 {height/2}",
                              group="2", rgba=".5 .55 .6 1", friction="1 .005 .0001")
    else:
        mesh = terrain if isinstance(terrain, trimesh.Trimesh) else trimesh.load(terrain, force="mesh")
        pieces = mesh.split(only_watertight=False)
        floor = max(range(len(pieces)), key=lambda i: float(np.prod(pieces[i].extents[:2])))
        for i, piece in enumerate(pieces):
            for j, part in enumerate(terrain_convex_parts(piece)):
                name = f"terrain_{i}_{j}"
                ET.SubElement(asset, "mesh", name=name, vertex=" ".join(map(str, part.vertices.ravel())),
                              face=" ".join(map(str, part.faces.ravel())))
                ET.SubElement(world, "geom", name="floor" if i == floor and j == 0 else name,
                              type="mesh", mesh=name, group="2", rgba=".5 .55 .6 1",
                              contype="1", conaffinity="1", friction="1 .005 .0001")
    camera = d435i_front_depth_camera
    torso = root.find(f".//body[@name='{camera.mount.target}']")
    ET.SubElement(torso, "camera", name="command_depth",
                  pos=" ".join(map(str, camera.mount.position)),
                  quat=" ".join(map(str, camera.mount.orientation)), fovy=str(camera.vertical_fov))
    # The near plane clips geometry, unlike the sensor's depth saturation.
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    clipping = visual.find("map")
    if clipping is None:
        clipping = ET.SubElement(visual, "map")
    clipping.set("znear", ".001")
    clipping.set("zfar", "100")
    quality = visual.find("quality")
    if quality is None:
        quality = ET.SubElement(visual, "quality")
    quality.set("offsamples", "0")
    return ET.tostring(root, encoding="unicode")


class CommandSimulation:
    """50 Hz 控制与相机；两种编码器共用同一控制网络。"""

    def __init__(self, checkpoint, scene="flat", terrain=None, *, motion_pair=None,
                 branch="command", box_size=(1.2, 3., .2)):
        import mujoco

        saved = checkpoint if isinstance(checkpoint, ViewerPolicy) else load_viewer_policy(checkpoint)
        self.iteration, self.policy = saved.iteration, saved.policy
        config = saved.experiment
        self.observations = saved.observations
        self.robot = config["robot"]
        self.motion_pair, self.branch = motion_pair, branch
        self.reference_frame = motion_pair.start if motion_pair is not None else 0
        self.reference_end = motion_pair.end if motion_pair is not None else 0
        if motion_pair is not None:
            terrain = motion_pair.mesh
        clock = config["simulator"]["config"]["sim"]
        self.physics_dt = 1. / clock["fps"]
        self.decimation = int(clock["control_decimation"])
        self.control_dt = self.physics_dt * self.decimation
        depth_config = saved.depth_config
        self.camera_every = round(1. / (self.control_dt * depth_config["camera_hz"]))
        self.latency_frame = tuple(depth_config["latency_frame"])
        self.depth_buffer_len = depth_config["buffer_len"]
        if (not np.isclose(self.control_dt * depth_config["control_hz"], 1.) or
                not np.isclose(self.camera_every * self.control_dt * depth_config["camera_hz"], 1.)):
            raise ValueError("Checkpoint camera/control timing is not an integer control cadence")
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(
            scene_xml(self.physics_dt, scene, terrain, box_size=box_size))
        self.data = mujoco.MjData(self.model)
        self.reference_data = mujoco.MjData(self.model) if motion_pair is not None else None
        names = self.robot["dof_names"]
        joints = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names])
        self.actuators = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names])
        self.qids = self.model.jnt_qposadr[joints]
        self.vids = self.model.jnt_dofadr[joints]
        self.model.dof_armature[self.vids] = self.robot["dof_armature_list"]
        self.model.dof_frictionloss[self.vids] = self.robot["dof_joint_friction_list"]
        self.model.jnt_range[joints] = np.stack((self.robot["dof_pos_lower_limit_list"],
                                               self.robot["dof_pos_upper_limit_list"]), -1)
        self.root_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.robot["body_names"][0])
        self.torso_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.robot["torso_name"])
        anchor = self.robot["torso_name"]
        if motion_pair is not None or self.observations is None:
            anchor = config["command"]["setup_terms"]["motion_command"]["params"]["motion_config"]["body_name_ref"][0]
        self.anchor_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, anchor)
        if motion_pair is not None:
            self.motion_anchor = int(motion_pair.motion._body_indexes[self.robot["body_names"].index(anchor)])
            self.motion_root = int(motion_pair.motion._body_indexes[0])
        control = self.robot["control"]
        self.kp = np.array([next(v for k, v in control["stiffness"].items() if k in n) for n in names])
        self.kd = np.array([next(v for k, v in control["damping"].items() if k in n) for n in names])
        self.effort = np.array(self.robot["dof_effort_limit_list"])
        limits = np.stack((-self.effort, self.effort), -1)
        self.model.actuator_ctrlrange[self.actuators] = limits
        self.model.actuator_forcerange[self.actuators] = limits
        self.model.jnt_actfrcrange[joints] = limits
        self.default = torch.tensor([[self.robot["init_state"]["default_joint_angles"][n] for n in names]])
        self.action_scale = control["action_scale"]
        if control["action_scales_by_effort_limit_over_p_gain"]:
            self.action_scale = self.effort / self.kp * self.action_scale
        self.command = torch.zeros(1, 3)
        self.action = torch.zeros(1, len(names))
        self.history = torch.zeros(1, saved.history_length, PROPRIO_DIM)
        self.depth_buffer = torch.zeros(1, self.depth_buffer_len, 1, 58, 87)
        self.renderer = mujoco.Renderer(self.model, height=60, width=106)
        self.renderer.enable_depth_rendering()
        self.render_option = mujoco.MjvOption()
        # Render visual meshes and terrain, not duplicate collision primitives.
        self.render_option.geomgroup[:] = (1, 1, 1, 0, 0, 0)
        self.render_option.sitegroup[:] = 0
        self.render_option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
        visible_bodies = set(CAMERA_CONFIG.ray_cast_bodies) | {"left_sphere_hand_link", "right_sphere_hand_link"}
        self.depth_geom_groups = self.model.geom_group.copy()
        for i, body in enumerate(self.model.geom_bodyid):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(body))
            if body and name not in visible_bodies:
                self.depth_geom_groups[i] = 4
        self.reset()

    def reference_pose(self):
        # 独立运动学状态：蓝色参考不参与物理仿真或深度成像。
        pair, f = self.motion_pair, self.reference_frame
        motion, data = pair.motion, self.reference_data
        data.qpos[:3] = motion._body_pos_w[f, self.motion_root].numpy() - pair.offset
        data.qpos[3:7] = motion._body_quat_w[f, self.motion_root, [3, 0, 1, 2]].numpy()
        data.qpos[self.qids] = motion.get_joint_pos(torch.tensor([f]))[0].numpy()
        self.mj.mj_kinematics(self.model, data)
        return data.xpos.copy(), data.xquat.copy()

    def state(self):
        self.mj.mj_forward(self.model, self.data)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros_like(jacp)
        self.mj.mj_jacBodyCom(self.model, self.data, jacp, jacr, self.root_body)
        root = self.root_body
        s = np.concatenate((self.data.xpos[root], self.data.xquat[root][[1, 2, 3, 0]],
                            jacp @ self.data.qvel, jacr @ self.data.qvel,
                            self.data.qpos[self.qids], self.data.qvel[self.vids]))
        return torch.from_numpy(s.astype(np.float32))[None]

    def capture_depth(self):
        groups = self.model.geom_group.copy()
        try:
            # PHP raycasting omits torso/head; retain them in the browser scene.
            self.model.geom_group[:] = self.depth_geom_groups
            self.renderer.update_scene(self.data, camera="command_depth", scene_option=self.render_option)
            # PHP casts at integer pixel coordinates; OpenGL samples pixel centres.
            for camera in self.renderer.scene.camera:
                pixel = (camera.frustum_top - camera.frustum_bottom) / 60
                camera.frustum_center -= .5 * pixel
                camera.frustum_top += .5 * pixel
                camera.frustum_bottom += .5 * pixel
        finally:
            self.model.geom_group[:] = groups
        depth = torch.from_numpy(self.renderer.render().copy())[None, None]
        image = preprocess_depth(depth)
        # PHP latency counts control frames; reset repeats the first valid frame.
        self.depth_buffer[:, :-1] = self.depth_buffer[:, 1:].clone()
        self.depth_buffer[:, -1] = image
        if self.steps == 0:
            self.depth_buffer[:] = image[:, None]
        latency = int(torch.randint(self.latency_frame[0], self.latency_frame[1] + 1, ()))
        self.depth = self.depth_buffer[:, -1 - latency].clone()

    def proprioception(self):
        state = self.state()
        body = self.anchor_body if self.observations is None else self.torso_body
        anchor_quat = torch.as_tensor(self.data.xquat[body, [1, 2, 3, 0]], dtype=torch.float32)[None]
        proprio = policy_proprio if self.observations is None else self.observations.proprio
        return proprio(state, self.action, self.default, anchor_quat, noisy=False)

    def reset(self):
        self.mj.mj_resetData(self.model, self.data)
        pair = self.motion_pair
        if pair is None:
            initial = self.robot["init_state"]
            self.data.qpos[:3] = initial["pos"]
            self.data.qpos[3:7] = np.asarray(initial["rot"])[[3, 0, 1, 2]]
            self.data.qpos[self.qids] = self.default[0].numpy()
        else:
            motion, f, root = pair.motion, pair.start, self.motion_root
            self.reference_frame = f
            self.data.qpos[:3] = motion._body_pos_w[f, root].numpy() - pair.offset
            self.data.qpos[3:7] = motion._body_quat_w[f, root, [3, 0, 1, 2]].numpy()
            frames = torch.tensor([f])
            self.data.qpos[self.qids] = motion.get_joint_pos(frames)[0].numpy()
            self.data.qvel[self.vids] = motion.get_joint_vel(frames)[0].numpy()
            self.mj.mj_forward(self.model, self.data)
            R_wb = self.data.xmat[self.root_body].reshape(3, 3)
            omega_w = motion._body_ang_vel_w[f, root].numpy()
            com_w = R_wb @ self.model.body_ipos[self.root_body]
            # 数据集记录根COM速度；MuJoCo自由关节使用根原点速度及局部角速度。
            self.data.qvel[:3] = motion._body_lin_vel_w[f, root].numpy() - np.cross(omega_w, com_w)
            self.data.qvel[3:6] = R_wb.T @ omega_w
        self.action.zero_()
        self.steps = 0
        self.history[:] = self.proprioception()[:, None]
        self.capture_depth()

    def reference_goal(self):
        """与 ImaginedRollout.goal 相同的67维目标，参考与机器人处于同一场地坐标。"""
        pair, f = self.motion_pair, self.reference_frame
        motion = pair.motion
        p_w = torch.as_tensor(self.data.xpos[self.anchor_body], dtype=torch.float32)[None]
        quat_wb = torch.as_tensor(self.data.xquat[self.anchor_body, [1, 2, 3, 0]], dtype=torch.float32)[None]
        p_ref = motion._body_pos_w[f, self.motion_anchor][None] - torch.as_tensor(pair.offset, dtype=torch.float32)
        quat_ref = motion._body_quat_w[f, self.motion_anchor][None]
        frames = torch.tensor([f])
        ref = {"joint_pos": motion.get_joint_pos(frames), "joint_vel": motion.get_joint_vel(frames),
               "ref_pos_w": p_ref, "ref_quat_w": quat_ref}
        goal = reference_goal if self.observations is None else self.observations.goal
        return goal(ref, p_w, quat_wb, noisy=False)

    @torch.no_grad()
    def step(self):
        if self.branch == "mimic" and self.reference_frame >= self.reference_end:
            return False
        # At t=0 reset already captured the image and seeded the history.
        if self.steps:
            p = self.proprioception()
            self.history = torch.cat((self.history[:, 1:], p[:, None]), 1)
            if self.steps % self.camera_every == 0:
                self.capture_depth()
        if self.branch == "mimic":
            self.action = self.policy.reference(self.history, self.reference_goal())
        else:
            self.action = self.policy.command(self.history, self.command, self.depth)
        control = self.robot["control"]
        a = self.action[0].numpy()
        if control["clip_actions"]:
            a = a.clip(-control["action_clip_value"], control["action_clip_value"])
        q_target = self.default[0].numpy() + self.action_scale * a
        for _ in range(self.decimation):
            tau = self.kp * (q_target - self.data.qpos[self.qids]) - self.kd * self.data.qvel[self.vids]
            self.data.ctrl[self.actuators] = np.clip(tau, -self.effort, self.effort)
            self.mj.mj_step(self.model, self.data)
        self.mj.mj_forward(self.model, self.data)
        self.steps += 1
        if self.motion_pair is not None:
            self.reference_frame = min(self.motion_pair.start + self.steps, self.reference_end)
        return self.branch != "mimic" or self.reference_frame < self.reference_end

    def close(self):
        self.renderer.close()


def main(*, checkpoint_loader=load_viewer_policy):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--box-size", nargs=3, type=float, default=(1.2, 3., .2),
                        metavar=("LENGTH", "WIDTH", "HEIGHT"))
    parser.add_argument("--task", choices=tuple(TASK_LABELS))
    parser.add_argument("--branch", choices=("command", "mimic"), default="command")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    torch.set_num_threads(2)
    saved = checkpoint_loader(args.checkpoint)
    robot = saved.experiment["robot"]

    def load_motion(key):
        return PreviewMotion(key, robot["body_names"], robot["dof_names"],
                             source_dir=(saved.motion_dirs or {}).get(key))

    task = args.task or ("low-step" if args.branch == "mimic" else None)
    pairs = {task: load_motion(task)} if task is not None else {}
    box_size = list(args.box_size)
    sim = CommandSimulation(saved, "custom", box_size=box_size,
                            motion_pair=pairs.get(task), branch=args.branch)
    import viser
    from mjviser import ViserMujocoScene

    server = viser.ViserServer(host=args.host, port=args.port, label=f"SuperMimic 双分支 · {sim.iteration}轮")
    scene = ViserMujocoScene(server, sim.model, num_envs=1)
    scene.camera_tracking_enabled = False
    reference = Ghosts(server, sim.model, path='/reference_motion', color=(55, 140, 255), steps=(0,))
    events = queue.Queue()
    branches = {"速度指令": "command", "Mimic（参考动作）": "mimic"}
    tasks = {"自定义场景": None, **{label: key for key, label in TASK_LABELS.items()}}
    branch_selector = server.gui.add_dropdown("控制分支", options=tuple(branches),
        initial_value=next(label for label, value in branches.items() if value == sim.branch))
    task_selector = server.gui.add_dropdown("动作 / 场地", options=tuple(tasks),
        initial_value=next(label for label, value in tasks.items() if value == task))
    # 程序同步下拉框时不重复排队；只处理浏览器发起的选择。
    branch_selector.on_update(lambda event: events.put(("branch", event.target.value))
                              if event.client_id is not None else None)
    task_selector.on_update(lambda event: events.put(("task", event.target.value))
                            if event.client_id is not None else None)
    box_controls = [server.gui.add_number(label, initial_value=value, min=.01, step=.01,
                                         visible=task is None)
                    for label, value in zip(("箱长 X (m)", "箱宽 Y (m)", "箱高 Z (m)"), box_size)]
    for i, control in enumerate(box_controls):
        control.on_update(lambda event, index=i: events.put(("box", index, event.target.value))
                          if event.client_id is not None else None)
    vx = server.gui.add_slider("前进速度 (m/s)", min=-1.5, max=2., step=.1, initial_value=0.)
    vy = server.gui.add_slider("侧向速度 (m/s)", min=-1.3, max=1.3, step=.1, initial_value=0.)
    wz = server.gui.add_slider("转向速度 (rad/s)", min=-3.35, max=3.35, step=.1, initial_value=0.)
    for i, slider in enumerate((vx, vy, wz)):
        slider.on_update(lambda event, index=i: events.put(("command", index, event.target.value)))
    start = server.gui.add_button("启动 / 暂停策略")
    reset = server.gui.add_button("重置机器人")
    start.on_click(lambda _: events.put(("toggle",)))
    reset.on_click(lambda _: events.put(("reset",)))
    depth_frame = sim.depth
    # 只放大展示图；Viser 按侧栏宽度缩放，策略仍使用原始深度。
    depth_image = server.gui.add_image(
        ((depth_frame[0, 0].numpy() + .5) * 255).clip(0, 255).astype(np.uint8)
        .repeat(8, axis=0).repeat(8, axis=1),
        label="深度图（策略输入，58×87）", format="png",
    )

    @server.on_client_connect
    def camera(client):
        p = sim.data.xpos[sim.root_body].copy()
        client.camera.look_at = p
        client.camera.position = p + np.array([3., -4., 2.])

    running = False
    deadline = time.monotonic()
    print(f"COMMAND_VIEWER_READY http://{args.host}:{args.port} iteration={sim.iteration}"
          f" branch={sim.branch} task={task}", flush=True)
    try:
        while True:
            while not events.empty():
                event = events.get_nowait()
                if event[0] == "command":
                    sim.command[0, event[1]] = event[2]
                elif event[0] == "toggle":
                    if sim.branch == "mimic" and sim.reference_frame >= sim.reference_end:
                        sim.reset()
                    running = not running
                elif event[0] == "reset":
                    running = False
                    sim.reset()
                elif event[0] == "branch":
                    if branches[event[1]] == sim.branch:
                        continue
                    sim.branch = branches[event[1]]
                    running = False
                    if sim.branch == "mimic" and task is None:
                        events.put(("task", TASK_LABELS["low-step"]))
                    else:
                        sim.reset()
                elif event[0] in ("task", "box"):
                    if event[0] == "task":
                        if tasks[event[1]] == task:
                            continue
                        task = tasks[event[1]]
                    else:
                        if task is not None or box_size[event[1]] == event[2]:
                            continue
                        # 输入小数时可能先收到 0；尺寸有效后再更新场地。
                        if not np.isfinite(event[2]) or event[2] < .01:
                            continue
                        box_size[event[1]] = event[2]
                    running = False
                    if task is None and sim.branch == "mimic":
                        sim.branch = "command"
                        branch_selector.value = "速度指令"
                    if task is not None and task not in pairs:
                        pairs[task] = load_motion(task)
                    branch = sim.branch
                    sim.close()
                    sim = CommandSimulation(saved, "custom", box_size=box_size,
                                            motion_pair=pairs.get(task), branch=branch)
                    sim.command[0] = torch.tensor([vx.value, vy.value, wz.value])
                    server.scene.reset()
                    scene = ViserMujocoScene(server, sim.model, num_envs=1)
                    scene.camera_tracking_enabled = False
                    reference = Ghosts(server, sim.model, path='/reference_motion',
                                       color=(55, 140, 255), steps=(0,))
                    if event[0] == "task":
                        task_selector.value = event[1]
                    for client in server.get_clients().values():
                        camera(client)
                    print(f"VIEWER_TASK task={task} branch={sim.branch}", flush=True)
            if running:
                running = sim.step()
            for slider in (vx, vy, wz):
                slider.disabled = sim.branch == "mimic"
            for control in box_controls:
                control.visible = task is None
            depth_image.label = ("深度图（策略输入，58×87）" if sim.branch == "command"
                                 else "相机深度（Mimic 分支不使用）")
            # 复用相机已有曝光图；暂停时保留，重置时同步刷新。
            if sim.depth is not depth_frame:
                depth_frame = sim.depth
                depth_image.image = (
                    ((depth_frame[0, 0].numpy() + .5) * 255).clip(0, 255).astype(np.uint8)
                    .repeat(8, axis=0).repeat(8, axis=1)
                )
            scene.update_from_mjdata(sim.data)
            reference.update({0: sim.reference_pose()} if sim.branch == "mimic" else {})
            deadline += sim.control_dt
            time.sleep(max(0., deadline - time.monotonic()))
            if time.monotonic() - deadline > .2:
                deadline = time.monotonic()
    finally:
        server.stop()
        sim.close()


if __name__ == "__main__":
    main()
