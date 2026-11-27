"""World-model state contracts, empirical normalization, losses and gradients."""
from wbt_training.supermimic.env.reward import termination_probability
from types import SimpleNamespace

from wbt_training.supermimic.tests.helpers import world_step

import pytest
import torch

from wbt_training.supermimic.env.geometry import quat_mul, quat_rotate, rotation_vector, vector_quat
from wbt_training.supermimic.world_model.wm_loss import WorldModelLoss
from wbt_training.supermimic.world_model.model import WorldModel, from_reference_state, normalize_context, to_reference_state


def network(terrain_dim=32):
    torch.manual_seed(217)
    return WorldModel(terrain_dim, hidden=(32, 24))


def samples(leading=(4,)):
    torch.manual_seed(29)
    state = torch.randn(*leading, 71)*.1
    state[..., 2] += .8
    state[..., 3:7] = vector_quat(torch.randn(*leading, 3)*.2)
    target_q = torch.randn(*leading, 29)*.2
    terrain = torch.randn(*leading, 2, 15, 23)*.3
    terrain[..., 1, :, :] = 1
    context = torch.randn(*leading, 33)*.003
    context[..., 0] += .75
    next_state = from_reference_state(network().integrate(
        to_reference_state(state), torch.randn(*leading, 35)*.01))
    return state, target_q, terrain, context, next_state


def test_context33_retains_php_encoder_bias_sign():
    context = torch.zeros(2, 33)
    context[:, 0], context[:, 1:30], context[:, 30:] = .75, .01, -.05
    expected = torch.cat((torch.zeros(2, 1), -torch.ones(2, 32)), -1)
    torch.testing.assert_close(normalize_context(context), expected)


@pytest.mark.parametrize('leading', [(4,), (2, 3), ()])
def test_gencoord_network_and_php_boundary(leading):
    model = network()
    state, target_q, terrain, context, _ = samples(leading)
    assert model.dynamics[0].in_features == 68+29+33+32
    assert model.heightmap_shape == (15, 23)
    assert model.terrain_encoder[5].in_features == 16*4*6
    assert model.dynamics[-1].out_features == 35
    assert sum(isinstance(m, torch.nn.LayerNorm) for m in model.dynamics.modules()) == 2
    assert sum(isinstance(m, torch.nn.GELU) for m in model.dynamics.modules()) == 2
    assert not hasattr(model, 'term_head') and not hasattr(model, 'termination_logits')
    assert not any(name.startswith(('term_', 'out_scale', 'in_scale', 'nominal_', 'action_scales'))
                   for name in model.state_dict())
    assert world_step(model, state, target_q, terrain, context).shape == state.shape
    torch.testing.assert_close(from_reference_state(to_reference_state(state)), state, atol=2e-7, rtol=1e-6)
    torch.testing.assert_close(model.err_scale,
        torch.tensor([.01]*3 + [.02]*9 + [.1]*29 + [3.14]*29))


@pytest.mark.parametrize('training', [False, True])
def test_statistics_update_only_explicit_real_data_and_survive_checkpoint(training):
    model = network().train(training)
    state, target_q, terrain, context, _ = samples((2, 3))
    pointers = [m._std.data_ptr() for m in (model.state_normalizer, model.action_normalizer)]
    model.update_normalization(state[:1], target_q[:1])
    model.update_normalization(state[1:], target_q[1:])
    for norm, values, pointer in zip((model.state_normalizer, model.action_normalizer),
            (model.canonical(to_reference_state(state)).reshape(-1, 68), target_q.reshape(-1, 29)), pointers):
        torch.testing.assert_close(norm._mean, values.mean(0, keepdim=True))
        torch.testing.assert_close(norm._var, values.var(0, unbiased=False, keepdim=True), atol=2e-7, rtol=2e-5)
        torch.testing.assert_close(norm._std, values.std(0, unbiased=False, keepdim=True), atol=2e-7, rtol=2e-5)
        assert norm.count == 6 and norm._std.data_ptr() == pointer
        assert norm.training == training
    saved = {name: value.clone() for name, value in model.state_dict().items()}
    predicted = world_step(model, state, target_q, terrain, context)
    predicted.square().mean().backward()
    world_step(model, state*1.1, target_q*4, terrain, context)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, saved[name], atol=0, rtol=0)
    restored = network()
    restored.load_state_dict(saved)
    torch.testing.assert_close(restored(state, target_q, terrain, context), predicted, atol=0, rtol=0)


def test_zero_increment_integrates_constant_world_velocity_without_pose_residual():
    model = WorldModel(hidden=(16, 8), dt=.03)
    torch.nn.init.zeros_(model.dynamics[-1].weight)
    torch.nn.init.zeros_(model.dynamics[-1].bias)
    state, target_q, terrain, context, _ = samples()
    predicted = world_step(model, state, target_q, terrain, context)
    torch.testing.assert_close(predicted[:, :3], state[:, :3]+.03*state[:, 7:10])
    torch.testing.assert_close(predicted[:, 13:42], state[:, 13:42]+.03*state[:, 42:])
    torch.testing.assert_close(predicted[:, 7:13], state[:, 7:13], atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize('decimation', [1, 4, 8])
def test_substep_pose_coefficient_and_velocity_increment_units(decimation):
    model = WorldModel(hidden=(8,), dt=.02, decimation=decimation)
    state = torch.zeros(2, 71)
    state[:, 6] = 1
    increment = torch.linspace(-.2, .3, 35).expand(2, -1)
    predicted = from_reference_state(model.integrate(to_reference_state(state), increment))
    c = (decimation+1)/(2*decimation)
    torch.testing.assert_close(predicted[:, :3], .02*c*increment[:, :3])
    torch.testing.assert_close(predicted[:, 7:10], increment[:, :3])
    torch.testing.assert_close(predicted[:, 10:13], increment[:, 3:6], atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(predicted[:, 13:42], .02*c*increment[:, 6:])
    torch.testing.assert_close(predicted[:, 42:], increment[:, 6:])


def test_global_yaw_preserves_body_dynamics():
    model = network()
    state, target_q, terrain, context, _ = samples()
    yaw = vector_quat(torch.tensor([[0., 0., 1.2]]).expand(4, -1))
    def rotate(s):
        return torch.cat((quat_rotate(yaw, s[..., :3]), quat_mul(yaw, s[..., 3:7]),
            quat_rotate(yaw, s[..., 7:10]), quat_rotate(yaw, s[..., 10:13]), s[..., 13:]), -1)
    torch.testing.assert_close(world_step(model, rotate(state), target_q, terrain, context),
        rotate(world_step(model, state, target_q, terrain, context)), atol=1e-6, rtol=1e-5)


def test_fullgraph_prediction_and_gradients_match_with_frozen_statistics():
    model = network()
    state, target_q, terrain, context, next_state = samples((2,))
    model.update_normalization(state, target_q)
    inputs = tuple(value.requires_grad_(True) for value in (state, target_q, terrain, context))
    def loss(s, u, z, xi):
        return model.state_error(world_step(model, s, u, z, xi), next_state).square().mean()
    differentiated = inputs + tuple([p for name, p in model.named_parameters() if not name.startswith('depth_')])
    expected = loss(*inputs)
    expected_grad = torch.autograd.grad(expected, differentiated)
    compiled = torch.compile(loss, fullgraph=True, backend='aot_eager')
    actual = compiled(*inputs)
    actual_grad = torch.autograd.grad(actual, differentiated)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    for a, b in zip(actual_grad, expected_grad):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)
    assert model.state_normalizer.count == model.action_normalizer.count == 2


def test_heightmap_cnn_inductor_forward_and_backward_match_eager():
    model = network()
    terrain = samples((2,))[2].requires_grad_()
    def loss(h):
        return model.terrain_encoder(h).square().mean()
    differentiated = (terrain, *model.terrain_encoder.parameters())
    expected = loss(terrain)
    expected_grad = torch.autograd.grad(expected, differentiated)
    compiled = torch.compile(loss, fullgraph=True)
    actual = compiled(terrain)
    actual_grad = torch.autograd.grad(actual, differentiated)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
    for a, b in zip(actual_grad, expected_grad):
        assert torch.isfinite(a).all() and a.abs().sum() > 0
        torch.testing.assert_close(a, b, atol=2e-7, rtol=1e-4)


def test_masked_rollout_only_requires_physical_fields_and_keeps_terminal_targets():
    model = network()
    states, targets, _, context, next_states = samples((2, 3))
    next_states.requires_grad_(True)
    targets.requires_grad_(True)
    context.requires_grad_(True)
    origins = torch.zeros(2, 3, 3, requires_grad=True)
    frames = torch.tensor([[3, 4, 5], [10, 11, 12]])
    mask = torch.tensor([[1., 1., 0.], [1., 0., 0.]])
    def terrain(s, origin, frame):
        h = s[:, 0]*.01 + origin[:, 0] + frame*.001
        return h[:, None, None, None].expand(-1, 2, 15, 23)
    criterion = WorldModelLoss(model, SimpleNamespace(world_geometry=terrain).world_geometry, depth_encoder=None)
    raw = dict(state=states, next_state=next_states, target_q=targets, context=context,
        env_origin=origins, frame=frames, mask=mask)
    batch = criterion.prepare_batch(raw)
    assert set(batch) == {'initial_state', 'target_states', 'applied_targets', 'context',
                         'origins', 'frames', 'mask'}
    differentiated = (next_states, targets, context, origins, *[p for name, p in model.named_parameters() if not name.startswith('depth_')])
    expected = criterion.loss_terms(batch)
    expected_grad = torch.autograd.grad(expected, differentiated)
    metrics = {key: value.clone() for key, value in criterion.fit_metrics.items()}
    assert not any('termination' in key for key in metrics)
    torch.testing.assert_close(expected, metrics['world_state_loss'])
    assert torch.all(expected_grad[0][mask.bool()].norm(dim=-1) > 0)
    for gradient in expected_grad[:4]:
        assert torch.count_nonzero(gradient[~mask.bool()]) == 0
    compiled = torch.compile(criterion.loss_terms, fullgraph=True, backend='aot_eager')
    actual = compiled(batch)
    actual_grad = torch.autograd.grad(actual, differentiated)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)
    changed = {key: value.detach().clone() for key, value in batch.items()}
    for key in ('target_states', 'applied_targets', 'context', 'origins'):
        changed[key][~mask.bool()] = float('nan')
    changed['frames'][~mask.bool()] = 999
    torch.testing.assert_close(criterion.loss_terms(changed), expected, atol=0, rtol=0)
    # The terminal transition remains a regression target; only its tail is padding.
    changed['target_states'][0, 1, 13] += .1
    assert not torch.isclose(criterion.loss_terms(changed), expected)


def test_masked_targets_do_not_affect_loss_or_gradients():
    model = network()
    states, targets, terrain, context, next_states = samples((2, 1))
    criterion = WorldModelLoss(model, SimpleNamespace(world_geometry=lambda s, o, f: terrain[:, 0]).world_geometry, depth_encoder=None)
    raw = dict(state=states, next_state=next_states, target_q=targets, context=context,
        env_origin=torch.zeros(2, 1, 3), frame=torch.zeros(2, 1, dtype=torch.long),
        mask=torch.tensor([[0.], [1.]]))
    batch = criterion.prepare_batch(raw)
    loss = criterion.loss_terms(batch)
    prediction = world_step(model, states[:, 0], targets[:, 0], terrain[:, 0], context[:, 0])
    torch.testing.assert_close(loss, model.state_error(prediction[1:], next_states[1:, 0]).square().mean())
    batch['target_states'][0] = float('nan')
    torch.testing.assert_close(criterion.loss_terms(batch), loss, rtol=0, atol=0)
    batch['mask'].zero_()
    zero = criterion.loss_terms(batch)
    assert zero == 0
    assert all(torch.count_nonzero(g) == 0 for g in torch.autograd.grad(zero, tuple([p for name, p in model.named_parameters() if not name.startswith('depth_')])))


def test_validation_only_reports_unmasked_targets():
    model = network()
    states, targets, terrain, context, next_states = samples((2, 1))
    next_states[0] = float('nan')
    raw = dict(state=states, next_state=next_states, target_q=targets, context=context,
        env_origin=torch.zeros(2, 1, 3), frame=torch.zeros(2, 1, dtype=torch.long),
        mask=torch.tensor([[0.], [1.]]))
    task = SimpleNamespace(world_geometry=lambda s, o, f: terrain[:, 0])
    def sample_sequences(*args, **kwargs):
        assert 'valid_starts' not in kwargs
        return raw
    replay = SimpleNamespace(sample_sequences=sample_sequences)
    report = WorldModelLoss(model, task.world_geometry, depth_encoder=None).validate(raw)
    assert set(report) == {'normalized_error', 'zero_delta_error', 'improvement',
                          'root_rmse_m', 'root_rotation_error_rad', 'state_samples'}
    assert report['state_samples'] == 1
    assert all(torch.isfinite(torch.tensor(v)) for v in report.values())


def test_frozen_model_still_propagates_action_gradient():
    model = network().requires_grad_(False)
    state, target_q, terrain, context, _ = samples()
    target_q.requires_grad_(True)
    world_step(model, state, target_q, terrain, context)[:, :3].sum().backward()
    assert torch.isfinite(target_q.grad).all() and target_q.grad.abs().sum() > 0
    assert all(p.grad is None for p in [p for name, p in model.named_parameters() if not name.startswith('depth_')])


def test_rotation_identity_has_finite_derivative():
    v = torch.zeros(2, 3, requires_grad=True)
    rotation_vector(vector_quat(v)).sum().backward()
    torch.testing.assert_close(v.grad, torch.ones_like(v))


def test_heightmap_and_termination_preserve_world_model_state_action_gradients():
    model = WorldModel(hidden=(16,))
    state = torch.zeros(2, 71)
    state[:, 2] = .8
    state[:, 6] = 1.
    state.requires_grad_()
    # A sloping local surface supplies pose-dependent heights to the real CNN.
    x = torch.linspace(-.55, .55, 23)
    h = (.3*(state[:, :1] + x)-state[:, 2:3])[:, None, :].expand(-1, 15, -1)
    terrain = torch.stack((h, torch.ones_like(h)), 1)
    context = torch.zeros(2, 33)
    context[:, 0] = .75
    action = torch.zeros(2, 29, requires_grad=True)
    prediction = world_step(model, state, action, terrain, context)
    errors = torch.stack((prediction[:, 2].abs(), prediction[:, 0].abs(), prediction[:, 13].abs()), -1)
    task = SimpleNamespace(termination_thresholds=(.5, .8, .5))
    probabilities = termination_probability(task, errors)
    loss = prediction[:, 2].sum() + probabilities.sum()
    ds, da, dh, *d_encoder = torch.autograd.grad(
        loss, (state, action, terrain, *model.terrain_encoder.parameters()))
    for gradient in (ds, da, dh, *d_encoder):
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0


def test_frozen_cnn_keeps_heightmap_input_gradient():
    model = network().requires_grad_(False)
    state, target_q, terrain, context, _ = samples()
    terrain.requires_grad_()
    world_step(model, state, target_q, terrain, context)[:, :3].sum().backward()
    assert torch.isfinite(terrain.grad).all() and terrain.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.terrain_encoder.parameters())
