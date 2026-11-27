"""双分支共享控制器的坐标、参数边界和梯度。"""
import copy
from dataclasses import replace
from types import SimpleNamespace

import torch
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.managers.observation.manager import ObservationManager

from wbt_training.supermimic.env.geometry import vector_quat
from wbt_training.supermimic.policy.model import Policy
from wbt_training.supermimic.env.observations import PolicyObservations, observation_groups


def _observation_case():
    torch.manual_seed(23)
    state = torch.randn(4, 71)
    state[:, 3:7] = vector_quat(torch.randn(4, 3) * .3)
    previous_action, default = torch.randn(4, 29), torch.randn(4, 29)
    anchor_pos = torch.randn(4, 3)
    anchor_quat = vector_quat(torch.randn(4, 3) * .6)
    reference = {
        "joint_pos": torch.randn(4, 29), "joint_vel": torch.randn(4, 29),
        "ref_pos_w": torch.randn(4, 3), "ref_quat_w": vector_quat(torch.randn(4, 3) * .4),
    }
    return state, previous_action, default, anchor_pos, anchor_quat, reference


def _php_observation_manager(config, state, previous_action, default, anchor_pos, anchor_quat, reference):
    # 用真实 PHP term 与 MotionCommand 属性计算对照，不复刻 term 的公式。
    env = SimpleNamespace(
        num_envs=len(state), device=state.device, base_quat=state[:, 3:7], default_dof_pos=default,
        action_manager=SimpleNamespace(action=previous_action),
        simulator=SimpleNamespace(
            robot_root_states=state[:, :13], dof_pos=state[:, 13:42], dof_vel=state[:, 42:71],
            _rigid_body_pos=anchor_pos[:, None], _rigid_body_rot=anchor_quat[:, None],
            scene=SimpleNamespace(env_origins=torch.zeros_like(anchor_pos))),
    )
    command = object.__new__(MotionCommand)
    command._env, command.ref_body_index, command._ref_body_index_in_motion = env, 0, 0
    command.time_steps = torch.arange(len(state))
    command.motion = SimpleNamespace(
        get_joint_pos=lambda frame: reference["joint_pos"][frame],
        get_joint_vel=lambda frame: reference["joint_vel"][frame],
        _body_pos_w=reference["ref_pos_w"][:, None], _body_quat_w=reference["ref_quat_w"][:, None],
    )
    env.command_manager = SimpleNamespace(get_state=lambda _: command)
    return ObservationManager(config, env, state.device)


def test_dual_observations_match_php_noise_scale_and_clipping():
    values = _observation_case()
    state, action, default, anchor_pos, anchor_quat, reference = values
    groups = observation_groups()
    # 非默认尺度和逐项/全局裁剪都必须从 PHP 配置生效。
    terms = dict(groups["dual_proprio"].terms)
    terms["dof_vel"] = replace(terms["dof_vel"], scale=3., clip=(-1.2, 1.2))
    groups["dual_proprio"] = replace(groups["dual_proprio"], terms=terms)
    cfg = ObservationManagerCfg(groups=groups, clip_observations=1.)
    php = _php_observation_manager(cfg, *values)
    observations = PolicyObservations(cfg)

    torch.manual_seed(31)
    expected_proprio = php.compute_group("dual_proprio").clamp(-1., 1.)
    expected_goal = php.compute_group("dual_goal").clamp(-1., 1.)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(31)
    actual_proprio = observations.proprio(state, action, default, anchor_quat)
    actual_goal = observations.goal(reference, anchor_pos, anchor_quat)
    torch.testing.assert_close(actual_proprio, expected_proprio, rtol=0., atol=0.)
    torch.testing.assert_close(actual_goal, expected_goal, rtol=0., atol=0.)
    assert torch.equal(torch.get_rng_state(), expected_rng)


def test_dual_observations_use_php_order_unscaled_velocity_and_torso_gravity():
    state, action, default, anchor_pos, anchor_quat, reference = _observation_case()
    observations = PolicyObservations(ObservationManagerCfg(groups=observation_groups()))
    rng = torch.get_rng_state()
    obs = observations.proprio(state, action, default, anchor_quat, noisy=False)
    goal = observations.goal(reference, anchor_pos, anchor_quat, noisy=False)
    assert torch.equal(torch.get_rng_state(), rng)
    assert obs.shape == (4, 93) and goal.shape == (4, 67)
    torch.testing.assert_close(obs[:, :29], action)
    torch.testing.assert_close(obs[:, 32:61], state[:, 13:42] - default)
    torch.testing.assert_close(obs[:, 61:90], state[:, 42:71])
    torch.testing.assert_close(goal[:, :29], reference["joint_pos"])
    torch.testing.assert_close(goal[:, 29:58], reference["joint_vel"])
    changed = observations.proprio(state, action, default, state[:, 3:7], noisy=False)
    torch.testing.assert_close(changed[:, :90], obs[:, :90], rtol=0., atol=0.)
    assert not torch.allclose(changed[:, 90:], obs[:, 90:])


def test_dual_observations_fullgraph_values_and_gradients_match_php():
    values = _observation_case()
    state, action, default, anchor_pos, anchor_quat, reference = values
    inputs = (state, action, default, anchor_pos, anchor_quat, *reference.values())
    for value in inputs:
        value.requires_grad_(True)
    cfg = ObservationManagerCfg(groups=observation_groups())
    php = _php_observation_manager(cfg, *values)
    observations = PolicyObservations(cfg)

    def compute(state, action, default, anchor_pos, anchor_quat, joint_pos, joint_vel, ref_pos, ref_quat):
        ref = dict(joint_pos=joint_pos, joint_vel=joint_vel, ref_pos_w=ref_pos, ref_quat_w=ref_quat)
        return torch.cat((observations.proprio(state, action, default, anchor_quat),
                          observations.goal(ref, anchor_pos, anchor_quat)), -1)

    torch.manual_seed(47)
    expected = torch.cat((php.compute_group("dual_proprio"), php.compute_group("dual_goal")), -1)
    expected_grad = torch.autograd.grad(expected.square().sum(), inputs)
    torch.manual_seed(47)
    actual = compute(*inputs)
    actual_grad = torch.autograd.grad(actual.square().sum(), inputs)
    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
    for actual_value, expected_value in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual_value, expected_value)

    compiled = torch.compile(compute, fullgraph=True, backend="aot_eager")
    torch.manual_seed(47)
    compiled_obs = compiled(*inputs)
    compiled_grad = torch.autograd.grad(compiled_obs.square().sum(), inputs)
    torch.testing.assert_close(compiled_obs, actual, rtol=0., atol=0.)
    for actual_value, expected_value in zip(compiled_grad, actual_grad):
        torch.testing.assert_close(actual_value, expected_value)


def test_each_branch_updates_only_its_parameter_group_and_decoder_passes_gradient():
    torch.manual_seed(7)
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    history, goal = torch.randn(3, 2, 93), torch.randn(3, 67)
    cmd, depth = torch.randn(3, 3), torch.rand(3, 1, 58, 87) - .5
    ref_params, cmd_params = list([p for module in actor.training_modules(0) for p in module.parameters()]), list([p for module in actor.training_modules(1) for p in module.parameters()])
    assert set(map(id, ref_params)).isdisjoint(set(map(id, cmd_params)))
    assert set(map(id, ref_params + cmd_params)) == set(map(id, actor.parameters()))

    before = copy.deepcopy(actor.state_dict())
    for p in actor.decoder.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.SGD(cmd_params, lr=.2)
    loss = (actor.command(history, cmd, depth) - 1.).square().mean()
    loss.backward()
    assert all(p.grad is None for p in actor.decoder.parameters())
    assert sum(float(p.grad.abs().sum()) for p in actor.depth_encoder.parameters()) > 0.
    assert sum(float(p.grad.abs().sum()) for p in actor.command_encoder.parameters()) > 0.
    optimizer.step()
    for name, value in actor.state_dict().items():
        if name.startswith(("decoder.", "reference_encoder.")):
            torch.testing.assert_close(value, before[name], atol=0., rtol=0.)
    assert any(not torch.equal(v, before[k]) for k, v in actor.state_dict().items()
               if k.startswith("depth_encoder."))

    actor.zero_grad(set_to_none=True)
    for p in actor.decoder.parameters():
        p.requires_grad_(True)
    before = copy.deepcopy(actor.state_dict())
    optimizer = torch.optim.SGD(ref_params, lr=.2)
    (actor.reference(history, goal) - 1.).square().mean().backward()
    assert all(p.grad is None for p in cmd_params)
    optimizer.step()
    assert any(not torch.equal(v, before[k]) for k, v in actor.state_dict().items()
               if k.startswith("decoder."))
    for name, value in actor.state_dict().items():
        if name.startswith(("depth_encoder.", "command_encoder.")):
            torch.testing.assert_close(value, before[name], atol=0., rtol=0.)


def test_reference_latent_alignment_reaches_depth_cnn_without_control_decoder():
    torch.manual_seed(71)
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    with torch.no_grad():
        actor.decoder[-1].weight.mul_(20.)
    history, goal = torch.randn(4, 2, 93), torch.randn(4, 67)
    command, depth = torch.randn(4, 3), torch.rand(4, 1, 58, 87) - .5
    with torch.no_grad():
        target = actor.reference_latent(goal)
    before = copy.deepcopy(actor.state_dict())
    actor.decoder.requires_grad_(False)
    optimizer = torch.optim.SGD([p for module in actor.training_modules(1) for p in module.parameters()], lr=.2)

    latent = actor.command_latent(history, command, actor.encode_depth(depth))
    loss = (latent-target).square().mean()
    loss.backward()
    assert not target.requires_grad
    assert all(p.grad is None for p in actor.reference_encoder.parameters())
    assert all(p.grad is None for p in actor.decoder.parameters())
    for module in (actor.depth_encoder, actor.command_encoder):
        assert all(torch.isfinite(p.grad).all() for p in module.parameters())
        assert sum(p.grad.abs().sum() for p in module.parameters()) > 0
    optimizer.step()

    for name, value in actor.state_dict().items():
        if name.startswith(('decoder.', 'reference_encoder.')):
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    assert any(not torch.equal(value, before[name]) for name, value in actor.state_dict().items()
               if name.startswith('depth_encoder.'))


def test_policy_fullgraph_values_gradients_and_checkpoint_roundtrip():
    torch.manual_seed(9)
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    h = torch.randn(2, 2, 93, requires_grad=True)
    c = torch.randn(2, 3, requires_grad=True)
    d = torch.rand(2, 1, 58, 87, requires_grad=True)
    a = actor.command(h, c, d)
    g = torch.autograd.grad(a.square().sum(), (h, c, d), retain_graph=True)
    compiled = torch.compile(actor.command, fullgraph=True, backend="aot_eager")
    a_compiled = compiled(h, c, d)
    g_compiled = torch.autograd.grad(a_compiled.square().sum(), (h, c, d))
    torch.testing.assert_close(a_compiled, a)
    for actual, expected in zip(g_compiled, g):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actor.command_from_latent(h, c, actor.encode_depth(d)), a)
    restored = Policy(**actor.config)
    restored.load_state_dict(actor.state_dict(), strict=True)
    torch.testing.assert_close(restored.command(h, c, d), a, rtol=0., atol=0.)
    assert actor.reference_latent(torch.randn(2, 67)).abs().max() <= 1.
    assert actor.command_latent(h, c, actor.encode_depth(d)).abs().max() <= 1.
