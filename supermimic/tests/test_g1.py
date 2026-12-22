"""G1 task interfaces with CPU tensors and the Holosoma G1 robot description."""

import xml.etree.ElementTree as ET
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from holosoma.config_values.wbt.g1.command import motion_config
from holosoma.config_values.wbt.g1.reward import g1_29dof_wbt_reward
from holosoma.config_values.wbt.g1.termination import g1_29dof_wbt_termination
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tensordict import TensorDict
from wbt_training.config_values import experiment as presets
from wbt_training.config_values.terrain import wbt_terrain_actor_obs

from supermimic.g1.env import build_experiment
from supermimic.g1.model import G1Model, _RunningNorm
from supermimic.g1.observation import Context, Frame, Reference
from supermimic.g1.reward import bind_reward, stand_still
from supermimic.geom.rotations import axis_angle_to_quat
from supermimic.optimizer import build_optimizers
from thirdparty.supermimic import CapturedUpdate, PolicyBatch, SuperMimic, WorldModelBatch, frozen


PACKAGE = Path(__file__).resolve().parents[1]


def test_running_norm_resumes_with_unequal_batches_and_a_constant_channel():
    samples = torch.tensor([[2., 3.], [-2., 3.], [6., 3.], [2., 3.], [7., 3.]])
    norm = _RunningNorm(2)
    norm.update(samples[:4].reshape(2, 2, 2))
    restored = _RunningNorm(2)
    restored.load_state_dict(norm.state_dict())
    restored.update(samples[4:])

    restored.eval()
    restored.update(samples)
    assert restored.count == len(samples)
    x = torch.tensor([[1., 4.]], requires_grad=True)
    scale = samples.std(0, unbiased=False) + 1e-2
    y = restored(x)
    torch.testing.assert_close(y, (x - samples.mean(0)) / scale)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], scale.reciprocal()[None])


def _environment():
    assets = PACKAGE.parent / "thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1"
    urdf = assets / "main_mesh_arm_collision_halfspherehand.urdf"
    joints = [j.get("name") for j in ET.parse(urdf).findall("joint") if j.get("type") != "fixed"]
    asset = SimpleNamespace(asset_root=str(assets), urdf_file=urdf.name)
    control = SimpleNamespace(clip_actions=True, action_clip_value=.2)
    sim_cfg = SimpleNamespace(sim=SimpleNamespace(control_decimation_steps=4))
    standing = SimpleNamespace(weight=-1., params=dict(leg_count=12, body_ids=(0, 3, 6),
                                                      linear_speed=.01, angular_speed=.05))
    terms = {**g1_29dof_wbt_reward.terms, "stand_still": standing}
    limits = torch.tensor([[-2., 2.]]).expand(29, 2)
    return SimpleNamespace(
        device="cpu", dt=.02, action_scales=torch.full((29,), .25), dof_names=joints,
        robot_config=SimpleNamespace(asset=asset, control=control),
        simulator=SimpleNamespace(simulator_config=sim_cfg, hard_dof_pos_limits=limits),
        command_manager=SimpleNamespace(get_state=lambda name: SimpleNamespace(motion_cfg=motion_config)),
        termination_manager=SimpleNamespace(cfg=g1_29dof_wbt_termination),
        observation_manager=SimpleNamespace(cfg=SimpleNamespace(groups={"actor_obs": wbt_terrain_actor_obs})),
        reward_manager=SimpleNamespace(cfg=SimpleNamespace(terms=terms)),
    )


def test_experiment_binds_wbt_resets_and_applies_task_overrides(tmp_path, monkeypatch):
    cfg = OmegaConf.load(PACKAGE / "configs/g1.yaml")
    cfg.run_name, cfg.output = "test", str(tmp_path)
    cfg.holosoma.push_interval_s = [3., 6.]
    cfg.holosoma.reward_sigmas.motion_global_body_lin_vel = .7
    preset = getattr(presets, cfg.holosoma.preset)
    original = preset.command.setup_terms["motion_command"].params["motion_config"]
    monkeypatch.setattr("supermimic.g1.env.prepare_scene", lambda *_: (None, None, []))
    experiment, *_ = build_experiment(cfg, tmp_path)
    motion = experiment.command.setup_terms["motion_command"].params["motion_config"]
    assert motion.use_adaptive_timesteps_sampler
    assert motion.adaptive_alpha == original.adaptive_alpha
    assert experiment.command.reset_terms["prioritize_failure"].func == "supermimic.g1.env:prioritize_failure"
    push = experiment.randomization.setup_terms["push_randomizer_state"].params
    assert push["push_interval_s"] == list(cfg.holosoma.push_interval_s)

    env = _environment()
    env.reward_manager.cfg = experiment.reward
    gamma = cfg.train.policy.gamma
    reward, v_max = bind_reward(env, gamma)
    p, action = torch.zeros(1, 14, 3), torch.zeros(1, 29)
    quat = axis_angle_to_quat(p)
    ref = Reference(action, action, p, quat, p, p)
    context = Context(None, None, None, None, reference=ref, aligned_reference=(p, quat))
    frame = Frame((), None, torch.zeros(1, 71), action, (p, quat, p, p), context)
    perfect, _ = reward(frame, action, frame)
    torch.testing.assert_close(perfect, torch.full_like(perfect, v_max * (1 - gamma)))

    # One sigma of velocity error on every link scales just this reward by exp(-1).
    term = experiment.reward.terms["motion_global_body_lin_vel"]
    velocity = p.clone()
    velocity[..., 0] = cfg.holosoma.reward_sigmas.motion_global_body_lin_vel
    value, _ = reward(frame, action, frame._replace(bodies=(p, quat, velocity, p)))
    torch.testing.assert_close(value, perfect + env.dt * term.weight * torch.expm1(torch.tensor(-1.)))

    cfg.holosoma.push_interval_s = [.5, 1.]
    with pytest.raises(ValueError, match="push_interval_s"):
        build_experiment(cfg, tmp_path)


def test_standing_reward_matches_real_and_imagined_tracking_and_only_moves_legs():
    env = _environment()
    n = 6
    p = torch.zeros(n, 14, 3)
    quat = axis_angle_to_quat(p)
    q = torch.full((n, 29), .3)
    q_next = q.clone()
    q_next[:, 3] += .2
    q_next[:, 20] += .6
    q_next.requires_grad_()
    ref = Reference(q, torch.zeros_like(q), p, quat, p.clone(), p.clone())
    # Moving pelvis, either ankle, rotating foot or flexing knee must disable the constraint.
    ref.body_lin_vel_w[1, 0, 0] = .1
    ref.body_lin_vel_w[2, 3, 1] = .1
    ref.body_lin_vel_w[3, 6, 2] = .1
    ref.body_ang_vel_w[4, 6, 0] = .1
    ref.joint_vel[5, 3] = .1
    term = env.reward_manager.cfg.terms["stand_still"]
    reward, _ = bind_reward(env, .99)
    env.command_manager.get_state = lambda _: ref
    env.simulator.dof_pos = q_next
    cost = stand_still(env, **term.params)
    torch.testing.assert_close(cost, torch.tensor([.04, 0., 0., 0., 0., 0.]))

    ctx = Context(None, None, None, None, reference=ref, aligned_reference=(p, quat))
    state = torch.cat((torch.zeros(n, 13), q_next, torch.zeros_like(q)), -1)
    frame = Frame((), None, state, q, (p, quat, ref.body_lin_vel_w, ref.body_ang_vel_w), ctx)
    value, _ = reward(frame, q, frame)
    tracking = sum(t.weight for k, t in env.reward_manager.cfg.terms.items() if k.startswith("motion_"))
    expected = env.dt * (tracking + term.weight * cost)
    torch.testing.assert_close(value, expected)
    grad = torch.zeros_like(q)
    grad[0, 3] = 2 * .2 * term.weight * env.dt
    torch.testing.assert_close(torch.autograd.grad(value.sum(), q_next)[0], grad)


def test_rotation_reward_counts_each_tracked_body_once():
    env = _environment()
    reward, _ = bind_reward(env, .99)
    names = motion_config.body_names_to_track
    p = torch.zeros(2, len(names), 3)
    target = axis_angle_to_quat(p)
    angle = torch.tensor([.2, -.4], requires_grad=True)
    actual = target.clone()
    actual[:, names.index("left_wrist_yaw_link")] = axis_angle_to_quat(angle[:, None] * torch.tensor([1., 0., 0.]))

    action = torch.zeros(2, 29)
    ref = Reference(action, action, p, target, p, p)
    context = Context(None, None, None, None, reference=ref, aligned_reference=(p, target))
    frame = Frame((), None, torch.zeros(2, 71), action, (p, target, p, p), context)
    value, _ = reward(frame, action, frame._replace(bodies=(p, actual, p, p)))

    perfect, _ = reward(frame, action, frame)
    term = env.reward_manager.cfg.terms["motion_relative_body_orientation_error_exp"]
    error = angle.square() / len(names)
    expected = perfect + env.dt * term.weight * torch.expm1(-error / term.params["sigma"]**2)
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(torch.autograd.grad(value.sum(), angle), torch.autograd.grad(expected.sum(), angle))


def test_actor_noise_follows_php_term_names_without_changing_critic_or_bootstrap():
    env = _environment()
    group = wbt_terrain_actor_obs
    # Change declaration order and enable noise for only one of the two 3D velocities.
    terms = {k: replace(v, noise=.3 if k == "base_lin_vel" else 0.) for k, v in reversed(group.terms.items())}
    env.observation_manager.cfg.groups["actor_obs"] = replace(group, terms=terms, enable_noise=True)
    height = torch.zeros(2, 17, 17)
    terrain = SimpleNamespace(scan=lambda *_: (height, torch.ones_like(height, dtype=torch.bool)))
    model = G1Model(OmegaConf.load(PACKAGE / "configs/g1.yaml").model, env, terrain)
    state = torch.zeros(2, 71)
    state[:, 6] = 1.
    state[:, 7:10] = 1.
    q, p = torch.zeros(2, 29), torch.zeros(2, 14, 3)
    ref = Reference(q, q, p, axis_angle_to_quat(p), p, p)
    context = Context(state[:, :3], torch.zeros(2, dtype=torch.long), None, model.tree.com_b, q, ref,
                      delay_action=torch.zeros(2, 1, dtype=torch.bool))
    with torch.random.fork_rng(devices=[]):
        rng = torch.get_rng_state()
        frame = model.observe(state, q, context)
        assert torch.equal(rng, torch.get_rng_state())
        clean = frame.obs_v.clone()
        torch.testing.assert_close(clean[:, 29:32], state[:, 10:13])
        torch.testing.assert_close(clean[:, 32:35], state[:, 7:10])
        expected = clean[:, :449].clone()
        with torch.random.fork_rng(devices=[]):
            expected[:, 32:35] += (2 * torch.rand(2, 3) - 1) * .3
        torch.testing.assert_close(model.act(frame)[0], model.actor(expected))
        torch.testing.assert_close(frame.obs_v, clean)


def test_imagined_delay_preserves_raw_actions_and_routes_pd_gradients_one_step_back():
    env = _environment()
    env.observation_manager.cfg.groups["actor_obs"] = replace(wbt_terrain_actor_obs, enable_noise=False)
    model = G1Model(OmegaConf.load(PACKAGE / "configs/g1.yaml").model, env, heightmap=None)
    with torch.no_grad():
        model.actor.network[-1].weight.zero_()
        model.actor.network[-1].bias.fill_(.1)

    delay = torch.tensor([[True], [False]])
    previous = torch.full((2, 29), -.6)
    nominal = torch.full_like(previous, .3)
    context = Context(None, None, None, None, default_joint_pos=nominal, delay_action=delay)
    frame = Frame((torch.zeros(2, 449),), None, None, previous, None, context)
    action, targets, memory = model.act(frame)
    torch.testing.assert_close(targets, nominal + .25 * torch.tensor([[-.2], [.1]]))
    torch.testing.assert_close(memory, torch.full_like(previous, .1))

    next_action, next_targets, _ = model.act(frame._replace(previous_action=memory))
    prev_grad, curr_grad = torch.autograd.grad(next_targets.sum(), (action, next_action))
    torch.testing.assert_close(prev_grad, .25 * delay.expand_as(action))
    torch.testing.assert_close(curr_grad, .25 * (~delay).expand_as(action))

    model.actor.eval()
    torch.testing.assert_close(model.act(frame)[1], nominal + .25 * action)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graph replay")
def test_actor_adam_and_muon_follow_lr_after_capture():
    cfg = OmegaConf.load(PACKAGE / "configs/g1.yaml")
    model = G1Model(cfg.model, _environment(), heightmap=None).cuda()
    optimizers, lr = build_optimizers(model, cfg.train)
    adam, muon = optimizers["actor"]
    eager = deepcopy(model.actor)
    reference, eager_lr = build_optimizers(
        SimpleNamespace(actor=eager, wm=model.wm, critic=model.critic, bf16=model.bf16), cfg.train,
    )
    grads = TensorDict({k: torch.randn_like(p) for k, p in model.actor.named_parameters()}, [], device="cuda")

    def step(batch):
        for name, p in model.actor.named_parameters():
            p.grad = batch[name]
        adam.step()
        muon.step()
        return {}

    captured = CapturedUpdate(step)
    # Three warmups, capture at the initial rate, then replay the same graph at lower rates.
    for rate in [.0002] * 4 + [.000125, .00005, .00005]:
        lr.fill_(rate)
        captured(grads)
        for name, p in eager.named_parameters():
            p.grad = grads[name]
        eager_lr.fill_(rate)
        for opt in reference["actor"]:
            opt.step()
        torch.testing.assert_close(model.actor.state_dict(), eager.state_dict(), atol=1e-7, rtol=1e-6)


def test_imagination_and_replay_use_the_same_control_and_dynamics():
    torch.manual_seed(27)
    cfg = OmegaConf.load(PACKAGE / "configs/g1.yaml")
    env = _environment()

    def ramp(pose, scene_id, offsets):
        x = pose[..., 0, None, None] + offsets[..., 0]
        return .1 * x - pose[..., 2, None, None], torch.ones_like(x, dtype=torch.bool)

    model = G1Model(cfg.model, env, SimpleNamespace(scan=ramp))
    model.actor.eval()
    with torch.no_grad():
        model.actor.network[-1].bias[0] = 1.
    reward, v_max = bind_reward(env, cfg.train.policy.gamma)
    algo = SuperMimic(model, reward, {}, horizon=2, wm_loss=instantiate(cfg.wm_loss), v_max=v_max)

    state = torch.zeros(2, 71)
    state[:, 2], state[:, 6] = .8, 1.
    q = torch.zeros(2, 29)
    p = torch.zeros(2, 14, 3)
    p[..., 2] = .8
    ref = Reference(q, q, p, state[:, None, 3:7].expand(-1, 14, -1), torch.zeros_like(p), torch.zeros_like(p))
    physics = Context(torch.zeros(2, 3), torch.zeros(2, dtype=torch.long), torch.zeros(2, 33), model.tree.com_b)
    context = physics._replace(reference=ref, default_joint_pos=q)
    start = context._replace(aligned_reference=(ref.body_pos_w, ref.body_quat_w))

    # World X changes the ramp height but must not backpropagate through either scan.
    probe = state.clone().requires_grad_()
    observed = model.observe(probe, q, context)
    scan_grad = torch.autograd.grad(observed.obs_v[:, 93:382].sum(), probe)[0]
    assert not scan_grad.any()
    predicted, _ = model.transition(probe, q, physics)
    dynamics_grad = torch.autograd.grad(predicted[:, 7:].sum(), probe)[0]
    assert not dynamics_grad[:, 0].any()

    # The last observation bootstraps the value without drawing an extra action.
    rng = torch.get_rng_state()
    with frozen(model.wm, model.critic):
        trace = algo.imagine(PolicyBatch(state, q, (start, context, context)))
        assert torch.equal(rng, torch.get_rng_state())
        assert trace.rewards.shape == trace.dones.shape == (2, 2)
        (trace.rewards.sum() + model.evaluate(trace.terminal_obs).sum()).backward()
    grad = model.actor.network[-1].weight.grad
    assert grad.isfinite().all() and grad.abs().sum() > 0
    assert all(p.grad is None for m in (model.wm, model.critic) for p in m.parameters())

    # The next observation retains the raw action, while replay consumes clipped PD targets.
    actions = torch.stack((trace.obs_v[1, :, :29], trace.terminal_obs[:, :29])).detach()
    assert (actions[..., 0] > .2).all()
    controls = env.action_scales * actions.clamp(-.2, .2)
    batch = WorldModelBatch(state, controls, None, (physics,) * 2)
    predicted = algo.predict(batch)
    last = model.observe(predicted[-1], actions[-1], context)
    torch.testing.assert_close(last.obs_v, trace.terminal_obs)
    terrain_grad = torch.autograd.grad(predicted[-1].square().mean(), model.wm.terrain_encoder[0].weight)[0]
    assert terrain_grad.isfinite().all() and terrain_grad.abs().sum() > 0
    assert model.state_normalizer.count == model.target_normalizer.count == 0

    std = model.target_normalizer.get_buffer("_std")
    model.update_stats(state, controls[0])
    assert model.state_normalizer.count == model.target_normalizer.count == 2
    assert model.target_normalizer.get_buffer("_std") is std
    torch.testing.assert_close(std[0], controls[0].std(0, unbiased=False))
    with pytest.raises(ValueError, match="PD targets"):
        model.transition(state, controls[0, :, :1], physics)


def test_world_model_loss_supervises_pose_and_joints_only():
    loss = instantiate(OmegaConf.load(PACKAGE / "configs/g1.yaml").wm_loss)
    targets = torch.zeros(2, 3, 71)
    targets[..., 6] = 1.
    prediction = targets.clone()
    prediction[..., 0] = .01
    prediction[..., 6] = -1.
    prediction[..., 7:13] = 4.
    batch = WorldModelBatch(targets[0], torch.zeros(2, 3, 29), targets)
    total, terms = loss(prediction.requires_grad_(), batch)
    torch.testing.assert_close(total, torch.tensor(1 / 70))
    torch.testing.assert_close(terms["WorldModel/root_linear_velocity_rmse_m_per_s"], torch.tensor(4.))
    total.backward()
    assert not prediction.grad[..., 7:13].any()
    assert all(not value.requires_grad for value in terms.values())
