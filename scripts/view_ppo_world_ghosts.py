"""PHP MuJoCo viewer: teachers, orange WM ghosts and blue reference ghosts.

The real robot uses MujocoTeacher.step unchanged. Forecasting uses a separate
MjData for observations/kinematics, never mj_step; future states come from WM.
Run with the existing .venv-mjviser/bin/python, without changing training.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import queue
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from wbt_training.supermimic.tools.evaluate import MujocoTeacher
from wbt_training.supermimic.environment import PhpTaskTerms, View
from wbt_training.supermimic.geometry import BoxTerrain
from wbt_training.supermimic.world_model import WorldModel
from wbt_training.supermimic.checkpoint import validate_world_payload

GHOST_STEPS = tuple(range(4, 33, 4))
POLICY_NAMES = ('SuperMimic', 'PPO')
DEFAULT_RUN = REPO / 'wbt_training/supermimic/work/teachers-v5-reference-world-32000/low-climb-76'
DEFAULT_PPO = REPO / 'logs/embodied-full/artifacts/teacher-low-climb-76/WBT-Holosoma/20261027_053926-embodied-teacher-low-climb-76-locomotion/model_19999.pt'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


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
    p.terms = PhpTaskTerms(p.env, None, None)
    return p


def set_prediction_state(preview, state, frame, previous_action):
    """Invert refresh's COM-velocity mapping; no future physical integration."""
    s = state[0].numpy()
    q = s[3:7]
    preview.command.time_steps.fill_(frame)
    preview.action = previous_action.clone()
    preview.env.action_manager.action = preview.action
    preview.env.action_manager.prev_action = preview.action
    preview.data.qpos[:3] = s[:3]
    preview.data.qpos[3:7] = q[[3, 0, 1, 2]]
    preview.data.qpos[preview.qids] = s[13:42]
    preview.mj.mj_kinematics(preview.model, preview.data)
    rotation = preview.data.xmat[preview.body_ids[0]].reshape(3, 3)
    offset = rotation @ preview.model.body_ipos[preview.body_ids[0]]
    preview.data.qvel[:3] = s[7:10] - np.cross(s[10:13], offset)
    preview.data.qvel[3:6] = rotation.T @ s[10:13]
    preview.data.qvel[preview.vids] = s[42:71]
    preview.refresh()


class WorldPrediction:
    def __init__(self, real, checkpoint, run):
        # Hold one inode while the main trainer atomically replaces last.pt.
        with checkpoint.open('rb') as stream:
            saved = torch.load(stream, map_location='cpu', weights_only=False)
        validate_world_payload(saved)
        self.model = WorldModel(**saved['model_config']).eval().requires_grad_(False)
        validate_world_payload(saved, model=self.model)
        self.model.load_state_dict(saved['world_model'])
        self.iteration = int(saved['counters']['iteration'])
        self.geometry = BoxTerrain.from_metadata(torch.load(run/'world-terrain.pt', weights_only=True))
        if self.geometry.feature_dim != saved['model_config']['terrain_dim']:
            raise ValueError('World-model geometry does not match its saved input width')
        if abs(self.model.spec.dt - real.control_dt) > 1e-8:
            raise ValueError('World-model and MuJoCo control clocks differ')
        self.preview = prediction_copy(real)
        self.context = torch.zeros(1, 33)
        contact = ((real.model.geom_bodyid > 0) &
                   ((real.model.geom_contype != 0) | (real.model.geom_conaffinity != 0)))
        friction = real.model.geom_friction[contact, 0]
        if not len(friction) or not np.allclose(friction, friction[0]):
            raise ValueError('WM context33 needs one robot friction coefficient')
        self.context[0, 0] = float(friction[0])
        self.context[0, 1:30] = real.default[0] - self.model.nominal_dof_pos
        body_order = saved['world_interface']['physical_body_order']
        torso = body_order.index(real.cfg.robot.torso_name)
        nominal_com = (saved['environment']['physical_context']['com'][0, torso, :3] -
                       saved['environment']['snapshot']['context'][0, 30:33])
        bid = real.mj.mj_name2id(real.model, real.mj.mjtObj.mjOBJ_BODY, real.cfg.robot.torso_name)
        self.context[0, 30:33] = torch.tensor(real.model.body_ipos[bid], dtype=torch.float32) - nominal_com
        self.origin = real.env.simulator.scene.env_origins.clone()
        self.model_fingerprint = hashlib.sha256(b''.join(
            v.detach().contiguous().numpy().tobytes() for v in self.model.state_dict().values())).hexdigest()

    @torch.inference_mode()
    def forecast(self, real):
        sim = real.env.simulator
        state = torch.cat((sim.robot_root_states, sim.dof_pos, sim.dof_vel), -1).clone()
        previous = real.action.clone()
        frame = int(real.command.time_steps[0])
        horizon = min(32, real.end - frame)
        poses, states = {}, []
        for step in range(1, horizon + 1):
            set_prediction_state(self.preview, state, frame + step - 1, previous)
            action = real.actor.act_inference(self.preview.observation())
            target = self.preview.terms.action_targets(action, self.preview.default)
            terrain = self.geometry(state, self.origin, torch.tensor([frame + step - 1]))
            state = self.model(state, target, terrain, self.context)
            if not bool(torch.isfinite(state).all()):
                raise RuntimeError(f'Nonfinite WM state at future step {step}')
            previous = action
            states.append(state[0].clone())
            if step in GHOST_STEPS:
                # Kinematics only: ghosts must display the model's state,
                # not a MuJoCo-integrated future or a reference motion pose.
                self.preview.data.qpos[:3] = state[0, :3].numpy()
                self.preview.data.qpos[3:7] = state[0, [6, 3, 4, 5]].numpy()
                self.preview.data.qpos[self.preview.qids] = state[0, 13:42].numpy()
                real.mj.mj_kinematics(real.model, self.preview.data)
                poses[step] = (self.preview.data.xpos.copy(), self.preview.data.xquat.copy())
        return poses, states


class ReferenceMotion:
    """Original motion targets for each future control, in the scene frame."""
    def __init__(self, real):
        self.data = real.mj.MjData(real.model)

    def poses(self, real):
        motion = real.command.motion
        root = real.command._root_body_index_in_motion
        frame = int(real.command.time_steps[0])
        poses = {}
        for step in GHOST_STEPS:
            # PHP compares the post-control state with the target used for
            # that control, before incrementing the command cursor. This is
            # also the reference used by the matching orange WM prediction.
            target_frame = frame + step - 1
            if target_frame >= real.end:
                continue
            q = motion._body_quat_w[target_frame, root].numpy()
            self.data.qpos[:3] = motion._body_pos_w[target_frame, root].numpy() - real.offset
            self.data.qpos[3:7] = q[[3, 0, 1, 2]]
            self.data.qpos[real.qids] = motion.get_joint_pos(torch.tensor([target_frame]))[0].numpy()
            real.mj.mj_kinematics(real.model, self.data)
            poses[step] = (self.data.xpos.copy(), self.data.xquat.copy())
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
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--ppo-checkpoint', type=Path, default=DEFAULT_PPO)
    parser.add_argument('--policy', choices=POLICY_NAMES, default='SuperMimic')
    parser.add_argument('--case', type=int, default=0)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    real = MujocoTeacher(args.run/'teacher.pt', args.case, args.output, allow_intermediate=True)
    ppo = torch.load(args.ppo_checkpoint, map_location='cpu', weights_only=False)
    if ppo.get('actor_obs_normalizer_state_dict') is not None:
        raise ValueError('This PPO teacher requires an observation normalizer')
    policy = PolicySwitcher(real,ppo['actor_model_state_dict'])
    policy.select(args.policy)
    prediction = WorldPrediction(real, args.run/'last.pt', args.run)
    reference = ReferenceMotion(real)
    real.mapping_report.update(policy=policy.name, ppo_checkpoint=str(args.ppo_checkpoint.resolve()),
        ppo_sha256=sha256(args.ppo_checkpoint), world_iteration=prediction.iteration,
        supermimic_checkpoint=str((args.run/'teacher.pt').resolve()),
        supermimic_sha256=sha256(args.run/'teacher.pt'),
        world_model_sha256=prediction.model_fingerprint, horizon=32, ghost_steps=GHOST_STEPS,
        forecast='Selected teacher closed loop in learned world; separate preview MjData, no mj_step',
        reference_ghosts={'color':'blue', 'steps':GHOST_STEPS,
            'frame_alignment':'WM step k against original PHP control target at current frame + k - 1',
            'coordinates':'original motion world pose minus scene offset; no robot-relative realignment'},
        context33=prediction.context[0].tolist(), note='World trained in Isaac; live selected teacher runs in MuJoCo')
    (args.output/'mujoco-interface.json').write_text(json.dumps(real.mapping_report, indent=2)+'\n')
    before = real.data.qpos.copy(), real.data.qvel.copy(), real.command.time_steps.clone(), real.action.clone()
    poses, states = prediction.forecast(real)
    reference_poses = reference.poses(real)
    assert np.array_equal(before[0], real.data.qpos) and np.array_equal(before[1], real.data.qvel)
    assert torch.equal(before[2], real.command.time_steps) and torch.equal(before[3], real.action)
    if len(poses) != 8 or len(reference_poses) != 8:
        raise RuntimeError('Initial reference segment is too short for eight future ghosts')
    torch.save({'states':torch.stack(states),'initial_state':torch.cat((real.env.simulator.robot_root_states,
        real.env.simulator.dof_pos,real.env.simulator.dof_vel),-1),'ghost_steps':GHOST_STEPS,
        'world_iteration':prediction.iteration,'policy':policy.name}, args.output/'initial-prediction.pt')
    if args.check_only:
        forecast_started = time.perf_counter()
        prediction.forecast(real)
        forecast_seconds = time.perf_counter()-forecast_started
        for _ in range(32):
            if not real.step():
                raise RuntimeError(f'{policy.name} teacher stopped during the initial 32-step viewer check')
        before = real.data.qpos.copy(), real.data.qvel.copy(), real.command.time_steps.clone()
        later_poses, _ = prediction.forecast(real)
        later_reference = reference.poses(real)
        assert np.array_equal(before[0], real.data.qpos) and np.array_equal(before[1], real.data.qvel)
        assert torch.equal(before[2], real.command.time_steps)
        print('WORLD_VIEWER_CHECK_PASSED', json.dumps({'ghosts':len(poses),'future_states':len(states),
            'real_state_unchanged':True,'policy':policy.name,'teacher_control_steps':real.steps,'later_ghosts':len(later_poses),
            'reference_ghosts':len(reference_poses),'later_reference_ghosts':len(later_reference),
            'world_iteration':prediction.iteration,'forecast_seconds':forecast_seconds}), flush=True)
        return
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
    last_status = 0.
    deadline = time.monotonic()
    print('TEACHER_WORLD_VIEWER_READY', json.dumps(real.mapping_report), flush=True)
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
                        last_status = 0.
                        real.mapping_report['policy'] = policy.name
                        (args.output/'mujoco-interface.json').write_text(json.dumps(real.mapping_report,indent=2)+'\n')
                        print('TEACHER_SELECTED', policy.name, flush=True)
            if running and not real.step():
                running = False
            if real.steps - last_forecast_step >= 10 or (not running and real.steps != last_forecast_step):
                try:
                    poses, _ = prediction.forecast(real)
                except Exception as error:
                    poses = {}
                    print('WORLD_PREDICTION_ERROR', f'{type(error).__name__}: {error}', flush=True)
                ghosts.update(poses)
                reference_poses = reference.poses(real)
                reference_ghosts.update(reference_poses)
                last_forecast_step = real.steps
            scene.update_from_mjdata(real.data)
            now = time.monotonic()
            if now-last_status > .5:
                report = {'running':running,'policy':policy.name,'control_steps':real.steps,'reference_frame':int(real.command.time_steps[0]),
                    'world_iteration':prediction.iteration,'forecast_origin_control_step':last_forecast_step,
                    'ghosts':len(poses),'reference_ghosts':len(reference_poses)}
                (args.output/'status.json').write_text(json.dumps(report, indent=2)+'\n')
                last_status = now
            deadline += real.control_dt
            time.sleep(max(0., deadline-time.monotonic()))
            if time.monotonic()-deadline > .2:
                deadline = time.monotonic()
    finally:
        server.stop()


if __name__ == '__main__':
    main()
