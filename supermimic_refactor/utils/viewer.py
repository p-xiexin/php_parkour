"""MuJoCo preview for the all-data Mimic teacher."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import queue
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

from wbt_training.config_values import experiment as presets
from wbt_training.supermimic.tools.mujoco import terrain_convex_parts
from wbt_training.supermimic.tools.preview_motion import PreviewMotion, TASK_LABELS
from wbt_training.supermimic.tools.viewer import Ghosts
from wbt_training.utils.registry import entries

from ..imagination.rollout import policy_proprio, reference_goal
from ..policy import HISTORY_LENGTH, PROPRIO_DIM, Policy
from .checkpoint import load_checkpoint


@dataclass(frozen=True)
class ViewerPolicy:
    iteration: int
    policy: Policy
    experiment: dict
    motion_dirs: dict[str, Path]


def load_viewer_policy(checkpoint: Path) -> ViewerPolicy:
    saved = load_checkpoint(checkpoint)
    if saved.get("format") != "supermimic-teacher-v1":
        raise ValueError(f"Expected a SuperMimic teacher.pt checkpoint: {checkpoint}")
    host = saved["config"]["holosoma"]
    preset = getattr(presets, host["preset"])
    experiment = preset.to_serializable_dict()
    sim = preset.simulator.config.sim
    experiment["simulator"]["config"]["sim"]["control_decimation"] = sim.control_decimation_steps

    motion_dirs = {}
    for registry in entries(host["registry"], "REGISTRY"):
        if registry.startswith("file://"):
            path = Path(registry.removeprefix("file://")).expanduser()
            task = path.name.removeprefix("motions-")
            if task in TASK_LABELS and path.is_dir():
                motion_dirs[task] = path
    policy = Policy().eval()
    policy.load_state_dict(saved["policy"])
    return ViewerPolicy(int(saved["iteration"]), policy, experiment, motion_dirs)


def scene_xml(physics_dt: float, motion: PreviewMotion) -> str:
    """Build the G1 scene with the selected reference motion's paired terrain."""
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
    pieces = motion.mesh.split(only_watertight=False)
    floor = max(range(len(pieces)), key=lambda i: float(np.prod(pieces[i].extents[:2])))
    for i, piece in enumerate(pieces):
        for j, part in enumerate(terrain_convex_parts(piece)):
            name = f"terrain_{i}_{j}"
            ET.SubElement(asset, "mesh", name=name, vertex=" ".join(map(str, part.vertices.ravel())),
                          face=" ".join(map(str, part.faces.ravel())))
            ET.SubElement(world, "geom", name="floor" if i == floor and j == 0 else name,
                          type="mesh", mesh=name, group="2", rgba=".5 .55 .6 1",
                          contype="1", conaffinity="1", friction="1 .005 .0001")
    return ET.tostring(root, encoding="unicode")


class MimicSimulation:
    """Step the teacher on a paired motion and keep a separate reference pose."""

    def __init__(self, saved: ViewerPolicy, pair: PreviewMotion) -> None:
        import mujoco

        self.policy = saved.policy
        config = saved.experiment
        self.robot, self.pair = config["robot"], pair
        self.reference_end = pair.end
        clock = config["simulator"]["config"]["sim"]
        self.physics_substeps = int(clock["control_decimation"])
        self.control_dt = self.physics_substeps / clock["fps"]
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(scene_xml(1. / clock["fps"], pair))
        self.data, self.reference_data = mujoco.MjData(self.model), mujoco.MjData(self.model)
        names = self.robot["dof_names"]
        joints = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names])
        self.actuators = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names])
        self.qids, self.vids = self.model.jnt_qposadr[joints], self.model.jnt_dofadr[joints]
        self.model.dof_armature[self.vids] = self.robot["dof_armature_list"]
        self.model.dof_frictionloss[self.vids] = self.robot["dof_joint_friction_list"]
        self.model.jnt_range[joints] = np.stack((self.robot["dof_pos_lower_limit_list"],
                                               self.robot["dof_pos_upper_limit_list"]), -1)
        self.root_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.robot["body_names"][0])
        anchor = config["command"]["setup_terms"]["motion_command"]["params"]["motion_config"]["body_name_ref"][0]
        self.anchor_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, anchor)
        self.motion_anchor = int(pair.motion._body_indexes[self.robot["body_names"].index(anchor)])
        self.motion_root = int(pair.motion._body_indexes[0])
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
        self.action = torch.zeros(1, len(names))
        self.history = torch.zeros(1, HISTORY_LENGTH, PROPRIO_DIM)
        self.reset()

    def reference_pose(self) -> tuple[np.ndarray, np.ndarray]:
        # 独立运动学状态用于显示参考影像。
        pair, f, data = self.pair, self.reference_frame, self.reference_data
        motion = pair.motion
        data.qpos[:3] = motion._body_pos_w[f, self.motion_root].numpy() - pair.offset
        data.qpos[3:7] = motion._body_quat_w[f, self.motion_root, [3, 0, 1, 2]].numpy()
        data.qpos[self.qids] = motion.get_joint_pos(torch.tensor([f]))[0].numpy()
        self.mj.mj_kinematics(self.model, data)
        return data.xpos.copy(), data.xquat.copy()

    def proprioception(self) -> torch.Tensor:
        self.mj.mj_forward(self.model, self.data)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros_like(jacp)
        root = self.root_body
        self.mj.mj_jacBodyCom(self.model, self.data, jacp, jacr, root)
        state = np.concatenate((self.data.xpos[root], self.data.xquat[root][[1, 2, 3, 0]],
                                jacp @ self.data.qvel, jacr @ self.data.qvel,
                                self.data.qpos[self.qids], self.data.qvel[self.vids]))
        state = torch.from_numpy(state.astype(np.float32))[None]
        anchor_quat = torch.as_tensor(self.data.xquat[self.anchor_body, [1, 2, 3, 0]], dtype=torch.float32)[None]
        return policy_proprio(state, self.action, self.default, anchor_quat, noisy=False)

    def reset(self) -> None:
        self.mj.mj_resetData(self.model, self.data)
        pair, root = self.pair, self.motion_root
        motion, f = pair.motion, pair.start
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
        # 将数据集的根 COM 速度转换为 MuJoCo 自由关节速度。
        self.data.qvel[:3] = motion._body_lin_vel_w[f, root].numpy() - np.cross(omega_w, com_w)
        self.data.qvel[3:6] = R_wb.T @ omega_w
        self.action.zero_()
        self.history[:] = self.proprioception()[:, None]

    def reference_goal(self) -> torch.Tensor:
        pair, f = self.pair, self.reference_frame
        motion = pair.motion
        p_w = torch.as_tensor(self.data.xpos[self.anchor_body], dtype=torch.float32)[None]
        quat_wb = torch.as_tensor(self.data.xquat[self.anchor_body, [1, 2, 3, 0]], dtype=torch.float32)[None]
        p_ref = motion._body_pos_w[f, self.motion_anchor][None] - torch.as_tensor(pair.offset, dtype=torch.float32)
        frames = torch.tensor([f])
        ref = {"joint_pos": motion.get_joint_pos(frames), "joint_vel": motion.get_joint_vel(frames),
               "ref_pos_w": p_ref, "ref_quat_w": motion._body_quat_w[f, self.motion_anchor][None]}
        return reference_goal(ref, p_w, quat_wb, noisy=False)

    @torch.no_grad()
    def step(self) -> bool:
        if self.reference_frame >= self.reference_end:
            return False
        proprio = self.proprioception()
        self.history = torch.cat((self.history[:, 1:], proprio[:, None]), 1)
        self.action = self.policy(self.history, self.reference_goal())
        control = self.robot["control"]
        a = self.action[0].numpy()
        if control["clip_actions"]:
            a = a.clip(-control["action_clip_value"], control["action_clip_value"])
        q_target = self.default[0].numpy() + self.action_scale * a
        for _ in range(self.physics_substeps):
            tau = self.kp * (q_target - self.data.qpos[self.qids]) - self.kd * self.data.qvel[self.vids]
            self.data.ctrl[self.actuators] = np.clip(tau, -self.effort, self.effort)
            self.mj.mj_step(self.model, self.data)
        self.mj.mj_forward(self.model, self.data)
        self.reference_frame += 1
        return self.reference_frame < self.reference_end


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", choices=tuple(TASK_LABELS), default="low-step")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    torch.set_num_threads(2)
    saved = load_viewer_policy(args.checkpoint)
    robot = saved.experiment["robot"]

    def load_motion(task):
        return PreviewMotion(task, robot["body_names"], robot["dof_names"], source_dir=saved.motion_dirs.get(task))

    task = args.task
    pairs = {task: load_motion(task)}
    sim = MimicSimulation(saved, pairs[task])
    import viser
    from mjviser import ViserMujocoScene

    server = viser.ViserServer(host=args.host, port=args.port, label=f"SuperMimic 教师 · {saved.iteration}轮")

    def show_scene():
        scene = ViserMujocoScene(server, sim.model, num_envs=1)
        scene.camera_tracking_enabled = False
        reference = Ghosts(server, sim.model, path="/reference_motion", color=(55, 140, 255), steps=(0,))
        return scene, reference

    scene, reference = show_scene()
    events = queue.Queue()
    choices = {label: key for key, label in TASK_LABELS.items()}
    selector = server.gui.add_dropdown("动作 / 场地", options=tuple(choices), initial_value=TASK_LABELS[task])
    selector.on_update(lambda event: events.put(("task", choices[event.target.value]))
                       if event.client_id is not None else None)
    start = server.gui.add_button("启动 / 暂停策略")
    reset = server.gui.add_button("重置机器人")
    start.on_click(lambda _: events.put(("toggle", None)))
    reset.on_click(lambda _: events.put(("reset", None)))

    @server.on_client_connect
    def camera(client):
        p = sim.data.xpos[sim.root_body].copy()
        client.camera.look_at = p
        client.camera.position = p + np.array([3., -4., 2.])

    running = False
    deadline = time.monotonic()
    print(f"MIMIC_VIEWER_READY http://{args.host}:{args.port} iteration={saved.iteration} task={task}", flush=True)
    try:
        while True:
            while not events.empty():
                action, selection = events.get_nowait()
                if action == "toggle":
                    if sim.reference_frame >= sim.reference_end:
                        sim.reset()
                    running = not running
                elif action == "reset":
                    running = False
                    sim.reset()
                elif selection != task:
                    task = selection
                    if task not in pairs:
                        pairs[task] = load_motion(task)
                    sim = MimicSimulation(saved, pairs[task])
                    running = False
                    server.scene.reset()
                    scene, reference = show_scene()
                    for client in server.get_clients().values():
                        camera(client)
            if running:
                running = sim.step()
            scene.update_from_mjdata(sim.data)
            reference.update({0: sim.reference_pose()})
            deadline += sim.control_dt
            time.sleep(max(0., deadline - time.monotonic()))
            if time.monotonic() - deadline > .2:
                deadline = time.monotonic()
    finally:
        server.stop()


if __name__ == "__main__":
    main()
