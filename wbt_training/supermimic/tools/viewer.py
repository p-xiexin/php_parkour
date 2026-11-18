"""MuJoCo teacher visualization with predicted and reference poses."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import queue
import time
import xml.etree.ElementTree as ET
from types import SimpleNamespace as View

import numpy as np
import torch
from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config

from .mujoco import MujocoTeacher
from ..environment import action_targets
from ..geometry import HeightMap
from ..data import prepare_heightmap
from ..checkpoint import load_world_model

GHOST_STEPS = tuple(range(4, 33, 4))
POLICY_NAMES = ('SuperMimic', 'PPO')


class PolicySwitcher:
    """Swap weights on the shared live/forecast actor, with a clean start."""
    def __init__(self, real, ppo_state_dict):
        self.real = real
        self.weights = {
            'SuperMimic': {k:v.detach().clone() for k,v in real.actor.state_dict().items()},
            'PPO': {k:v.detach().clone() for k,v in ppo_state_dict.items()},
        }
        self.name = 'SuperMimic'

    def select(self, name):
        if name not in self.weights:
            raise ValueError(f'Unknown teacher: {name}')
        if name == self.name:
            return False
        self.real.actor.load_state_dict(self.weights[name], strict=True)
        self.real.reset()
        self.name = name
        return True


def prediction_copy(real):
    """Share immutable meshes/motion/actor, isolate all writable preview state."""
    p = copy.copy(real)
    p.data = real.mj.MjData(real.model)
    p.action = real.action.clone()
    p.env = copy.copy(real.env)
    p.env.simulator = copy.copy(real.env.simulator)
    p.sensor = View(data=View(pos_w=real.sensor.data.pos_w.clone(),
                              ray_hits_w=real.sensor.data.ray_hits_w.clone()))
    p.env.simulator.scene = View(env_origins=real.env.simulator.scene.env_origins,
                                sensors={'height_scanner': p.sensor})
    p.env.action_manager = View(action=p.action, prev_action=p.action.clone())
    p.command = copy.copy(real.command)
    p.command.time_steps = real.command.time_steps.clone()
    p.command._env = p.env
    p.env.command_manager = View(get_state=lambda _: p.command)
    return p


def set_prediction_state(preview, state, frame, previous_action):
    """Invert refresh's COM-velocity mapping; no future physical integration."""
    s = state[0].numpy()
    quat_wb = s[3:7]
    preview.command.time_steps.fill_(frame)
    preview.action = previous_action.clone()
    preview.env.action_manager.action = preview.action
    preview.env.action_manager.prev_action = preview.action
    preview.data.qpos[:3] = s[:3]
    preview.data.qpos[3:7] = quat_wb[[3, 0, 1, 2]]
    preview.data.qpos[preview.qids] = s[13:42]
    preview.mj.mj_kinematics(preview.model, preview.data)
    R_wb = preview.data.xmat[preview.body_ids[0]].reshape(3, 3)
    com_w = R_wb @ preview.model.body_ipos[preview.body_ids[0]]
    preview.data.qvel[:3] = s[7:10] - np.cross(s[10:13], com_w)
    preview.data.qvel[3:6] = R_wb.T @ s[10:13]
    preview.data.qvel[preview.vids] = s[42:71]
    preview.refresh()


class WorldPrediction:
    def __init__(self, real, checkpoint):
        # Hold one inode while the main trainer atomically replaces last.pt.
        with checkpoint.open('rb') as stream:
            saved = torch.load(stream, map_location='cpu', weights_only=False)
        self.model = load_world_model(saved).eval().requires_grad_(False)
        self.iteration = int(saved['counters']['iteration'])
        config = saved['training_config']['data']
        heights, valid, origins = prepare_heightmap(
            real.terrain_mesh,
            real.command.motion._body_pos_w[:, real.command._root_body_index_in_motion], real.frame_layout,
            resolution=config['heightmap_resolution'], margin=config['heightmap_margin'],
        )
        self.geometry = HeightMap(heights, valid, origins, real.frame_layout,
            resolution=config['heightmap_resolution'], shape=self.model.heightmap_shape)
        if abs(self.model.dt - real.control_dt) > 1e-8:
            raise ValueError('World-model and MuJoCo control clocks differ')
        self.preview = prediction_copy(real)
        self.context = torch.zeros(1, 33)
        contact = ((real.model.geom_bodyid > 0) &
                   ((real.model.geom_contype != 0) | (real.model.geom_conaffinity != 0)))
        friction = real.model.geom_friction[contact, 0]
        if not len(friction) or not np.allclose(friction, friction[0]):
            raise ValueError('WM context33 needs one robot friction coefficient')
        self.context[0, 0] = float(friction[0])
        self.context[0, 1:30] = real.default[0] - torch.tensor(
            [real.cfg.robot.init_state.default_joint_angles[n] for n in real.cfg.robot.dof_names])
        # 名义质心取训练机器人 URDF；MuJoCo 刚体的质心差值计入物理上下文。
        _, urdf = get_urdf_text_from_robot_config(real.cfg.robot)
        origin = ET.fromstring(urdf).find(f"link[@name='{real.cfg.robot.torso_name}']/inertial/origin")
        nominal_com = torch.tensor([float(v) for v in origin.attrib['xyz'].split()])
        bid = real.mj.mj_name2id(real.model, real.mj.mjtObj.mjOBJ_BODY, real.cfg.robot.torso_name)
        self.context[0, 30:33] = torch.tensor(real.model.body_ipos[bid], dtype=torch.float32) - nominal_com
        self.origin = real.env.simulator.scene.env_origins.clone()

    @torch.inference_mode()
    def forecast(self, real):
        sim = real.env.simulator
        s_hat = torch.cat((sim.robot_root_states, sim.dof_pos, sim.dof_vel), -1).clone()
        a_prev = real.action.clone()
        f = int(real.command.time_steps[0])
        H_wm = min(32, real.end - f)
        poses = {}
        for t in range(1, H_wm + 1):
            set_prediction_state(self.preview, s_hat, f + t - 1, a_prev)
            a = real.actor.act_inference(self.preview.observation())
            u = action_targets(self.preview.env, a, self.preview.default)
            z_terrain = self.geometry(s_hat, self.origin, torch.tensor([f + t - 1]))
            s_hat = self.model(s_hat, u, z_terrain, self.context)
            if not bool(torch.isfinite(s_hat).all()):
                raise RuntimeError(f'Nonfinite WM state at future step {t}')
            a_prev = a
            if t in GHOST_STEPS:
                # Kinematics only: ghosts must display the model's state,
                # not a MuJoCo-integrated future or a reference motion pose.
                self.preview.data.qpos[:3] = s_hat[0, :3].numpy()
                self.preview.data.qpos[3:7] = s_hat[0, [6, 3, 4, 5]].numpy()
                self.preview.data.qpos[self.preview.qids] = s_hat[0, 13:42].numpy()
                real.mj.mj_kinematics(real.model, self.preview.data)
                poses[t] = (self.preview.data.xpos.copy(), self.preview.data.xquat.copy())
        return poses


class ReferenceMotion:
    """Original motion targets for each future control, in the scene frame."""
    def __init__(self, real):
        self.data = real.mj.MjData(real.model)

    def poses(self, real):
        motion = real.command.motion
        root = real.command._root_body_index_in_motion
        f = int(real.command.time_steps[0])
        poses = {}
        for t in GHOST_STEPS:
            # PHP compares the post-control state with the target used for
            # that control, before incrementing the command cursor. This is
            # also the reference used by the matching orange WM prediction.
            f_ref = f + t - 1
            if f_ref >= real.end:
                continue
            quat_ref_wb = motion._body_quat_w[f_ref, root].numpy()
            self.data.qpos[:3] = motion._body_pos_w[f_ref, root].numpy() - real.offset
            self.data.qpos[3:7] = quat_ref_wb[[3, 0, 1, 2]]
            self.data.qpos[real.qids] = motion.get_joint_pos(torch.tensor([f_ref]))[0].numpy()
            real.mj.mj_kinematics(real.model, self.data)
            poses[t] = (self.data.xpos.copy(), self.data.xquat.copy())
        return poses


class Ghosts:
    def __init__(self, server, model, *, path='/world_prediction', color=(255, 145, 45)):
        from mjviser.conversions import merge_geoms
        self.handles = []
        for body in range(1, model.nbody):
            gids = np.where((model.geom_bodyid == body) & (model.geom_group == 1) &
                            (model.geom_rgba[:, 3] > 0))[0].tolist()
            if not gids:
                continue
            mesh = merge_geoms(model, gids)
            handle = server.scene.add_batched_meshes_simple(
                f'{path}/body-{body}', np.asarray(mesh.vertices), np.asarray(mesh.faces),
                batched_wxyzs=np.tile([1., 0., 0., 0.], (8, 1)),
                batched_positions=np.zeros((8, 3)), batched_colors=color,
                batched_opacities=np.linspace(.12, .38, 8), lod='off', cast_shadow=False)
            self.handles.append((body, handle))

    def update(self, poses):
        for body, handle in self.handles:
            handle.batched_positions = np.asarray([poses[k][0][body] if k in poses else
                                                    [0., 0., -100.] for k in GHOST_STEPS])
            handle.batched_wxyzs = np.asarray([poses[k][1][body] if k in poses else
                                               [1., 0., 0., 0.] for k in GHOST_STEPS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--ppo-checkpoint', type=Path, required=True)
    parser.add_argument('--policy', choices=POLICY_NAMES, default='SuperMimic')
    parser.add_argument('--case', type=int, default=0)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    torch.set_num_threads(2)
    real = MujocoTeacher(args.run/'teacher.pt', args.case)
    ppo = torch.load(args.ppo_checkpoint, map_location='cpu', weights_only=False)
    if ppo.get('actor_obs_normalizer_state_dict') is not None:
        raise ValueError('This PPO teacher requires an observation normalizer')
    policy = PolicySwitcher(real,ppo['actor_model_state_dict'])
    policy.select(args.policy)
    prediction = WorldPrediction(real, args.run/'last.pt')
    reference = ReferenceMotion(real)
    poses = prediction.forecast(real)
    reference_poses = reference.poses(real)
    import viser
    from mjviser import ViserMujocoScene
    server = viser.ViserServer(host=args.host, port=args.port, label='PHP 教师 · 橙色：世界模型 / 蓝色：参考动作')
    model = real.model
    collision = (model.geom_group != 2) & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
    model.geom_group[collision] = 3
    scene = ViserMujocoScene(server, model, num_envs=1)
    scene.camera_tracking_enabled = False
    model.stat.center[:] = real.data.xpos[real.body_ids[0]]
    scene.create_visualization_gui(camera_distance=3.)
    ghosts = Ghosts(server, model)
    ghosts.update(poses)
    reference_ghosts = Ghosts(server, model, path='/reference_motion', color=(55, 140, 255))
    reference_ghosts.update(reference_poses)
    commands = queue.Queue()
    selector = server.gui.add_dropdown('控制教师', options=POLICY_NAMES, initial_value=policy.name)
    selector.on_update(lambda event: commands.put(('policy',event.target.value)))
    start = server.gui.add_button('启动 / 暂停策略')
    reset = server.gui.add_button('重置到参考起点')
    start.on_click(lambda _: commands.put('toggle'))
    reset.on_click(lambda _: commands.put('reset'))
    running = False
    last_forecast_step = 0
    deadline = time.monotonic()
    print(f'Viewer ready: http://{args.host}:{args.port} · {policy.name} · world iteration {prediction.iteration}', flush=True)
    try:
        while True:
            while not commands.empty():
                cmd = commands.get_nowait()
                if cmd == 'toggle':
                    running = not running
                elif cmd == 'reset':
                    real.reset(); running = False; last_forecast_step = -10
                elif isinstance(cmd,tuple) and cmd[0] == 'policy':
                    if policy.select(cmd[1]):
                        running = False
                        last_forecast_step = -10
            if running and not real.step():
                running = False
            if real.steps - last_forecast_step >= 10 or (not running and real.steps != last_forecast_step):
                poses = prediction.forecast(real)
                ghosts.update(poses)
                reference_poses = reference.poses(real)
                reference_ghosts.update(reference_poses)
                last_forecast_step = real.steps
            scene.update_from_mjdata(real.data)
            deadline += real.control_dt
            time.sleep(max(0., deadline-time.monotonic()))
            if time.monotonic()-deadline > .2:
                deadline = time.monotonic()
    finally:
        server.stop()


if __name__ == '__main__':
    main()
