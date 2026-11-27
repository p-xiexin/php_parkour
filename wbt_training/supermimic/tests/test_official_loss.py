"""Official generalized-coordinate loss: channels, scaling, masks and gradients."""
from types import SimpleNamespace

from wbt_training.supermimic.tests.helpers import world_step

import pytest
import torch

from wbt_training.supermimic.env.geometry import vector_quat
from wbt_training.supermimic.tests.test_reference_world_model import _matrix
from wbt_training.supermimic.tests.test_world_model import network, samples
from wbt_training.supermimic.world_model.wm_loss import WorldModelLoss
from wbt_training.supermimic.world_model.model import WorldModel


def official_loss(predicted, target):
    # HybridRobotics/supermimic@abc124c1bd5976341034668af3d12c087f2f1f55:
    # representations.py:_root_loss_blocks / GenCoordRepresentation.loss_blocks;
    # learners/wm_learner.py:WorldModelLearner._compute_losses.
    def blocks(state):
        quat_wxyz = torch.cat((state[..., 6:7], state[..., 3:6]), -1)
        return {
            'root_pos': state[..., :3],
            'root_ori': _matrix(quat_wxyz).flatten(-2, -1) * .5**.5,
            'joint_pos': state[..., 13:42],
            'joint_vel': state[..., 42:],
        }
    nominal = {'root_pos': .01, 'root_ori': .02, 'joint_pos': .1, 'joint_vel': 3.14}
    pred_blocks, gt_blocks = blocks(predicted), blocks(target)
    sq_errs = {name: (pred_blocks[name] - gt_blocks[name]) ** 2 for name in pred_blocks}
    group_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
    widths = torch.stack([group_mse.new_full((), sq.shape[-1]) for sq in sq_errs.values()])
    weights = torch.stack([group_mse.new_full((), 1 / nominal[name]**2) for name in sq_errs])
    return (group_mse * weights * widths).sum() / widths.sum()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_official_70_channel_formula_and_state_gradients(dtype):
    generator = torch.Generator().manual_seed(409)
    model = WorldModel(hidden=(8,)).to(dtype=dtype)
    predicted = torch.randn(2, 3, 71, generator=generator, dtype=dtype).requires_grad_(True)
    target = torch.randn(2, 3, 71, generator=generator, dtype=dtype).requires_grad_(True)
    error = model.state_error(predicted, target)
    assert error.shape == (2, 3, 70)
    actual, expected = error.square().mean(), official_loss(predicted, target)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-7)
    actual_grad = torch.autograd.grad(actual, (predicted, target))
    expected_grad = torch.autograd.grad(expected, (predicted, target))
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=5e-6)
        assert torch.count_nonzero(a[..., 7:13]) == 0
    changed = predicted.detach().clone()
    changed[..., 7:13] = float('nan')
    torch.testing.assert_close(model.state_error(changed, target).square().mean(), actual, rtol=0, atol=0)


@pytest.mark.parametrize('index, nominal', [(0, .01), (13, .1), (42, 3.14)])
def test_one_nominal_error_contributes_one_seventieth(index, nominal):
    model = WorldModel(hidden=(8,))
    target = torch.zeros(2, 71)
    target[:, 6] = 1
    predicted = target.clone()
    predicted[:, index] = nominal
    torch.testing.assert_close(model.state_error(predicted, target).square().mean(), torch.tensor(1 / 70))


def test_rotation_matrix_loss_matches_chordal_angle_and_quaternion_sign():
    model = WorldModel(hidden=(8,)).double()
    angle = torch.tensor([0., 1e-7, .2, torch.pi-1e-5, torch.pi], dtype=torch.float64, requires_grad=True)
    target = torch.zeros(5, 71, dtype=torch.float64)
    target[:, 6] = 1
    xyz = torch.stack((angle, torch.zeros_like(angle), torch.zeros_like(angle)), -1)
    predicted = torch.cat((target[:, :3], vector_quat(xyz), target[:, 7:]), -1)
    actual = model.state_error(predicted, target).square().sum(-1)
    expected = 2 * (1-angle.cos()) / .02**2
    torch.testing.assert_close(actual, expected, atol=5e-10, rtol=1e-7)
    gradient, = torch.autograd.grad(actual.sum(), (angle,))
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient, 2*angle.sin()/.02**2, atol=1e-8, rtol=1e-7)
    sign_flipped = predicted.detach().clone()
    sign_flipped[:, 3:7] *= -1
    torch.testing.assert_close(model.state_error(sign_flipped, target).square().sum(-1), actual, atol=0, rtol=0)


def test_masked_sequence_matches_official_loss_gradients_and_fullgraph():
    model = network()
    states, targets, terrain, context, next_states = samples((3, 3))
    next_states.requires_grad_(True)
    targets.requires_grad_(True)
    mask = torch.tensor([[True, True, True], [True, True, False], [True, False, False]])
    mask[0, 1:] = False
    task = SimpleNamespace(world_geometry=lambda s, o, f: terrain[:, 0])
    criterion = WorldModelLoss(model, task.world_geometry, depth_encoder=None)
    raw = dict(state=states, next_state=next_states, target_q=targets, context=context,
        env_origin=torch.zeros(3, 3, 3), frame=torch.zeros(3, 3, dtype=torch.long),
        mask=mask.float())
    batch = criterion.prepare_batch(raw)
    valid = mask
    s_hat = states[:, 0]
    predictions = []
    for t in range(3):
        s_hat = world_step(model, s_hat, targets[:, t], terrain[:, 0], context[:, t])
        predictions.append(s_hat)
    expected = official_loss(torch.stack(predictions, 1)[valid], next_states[valid])
    differentiated = (next_states, targets, *[p for name, p in model.named_parameters() if not name.startswith('depth_')])
    expected_grad = torch.autograd.grad(expected, differentiated)
    actual = criterion.loss_terms(batch)
    actual_grad = torch.autograd.grad(actual, differentiated)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=5e-4)
    assert torch.count_nonzero(actual_grad[0][~valid]) == 0
    assert torch.count_nonzero(actual_grad[1][~mask]) == 0
    assert 'world_root_linear_velocity_normalized_loss' not in criterion.fit_metrics
    assert 'world_root_angular_velocity_normalized_loss' not in criterion.fit_metrics
    assert torch.isfinite(criterion.fit_metrics['world_root_linear_velocity_rmse'])
    assert torch.isfinite(criterion.fit_metrics['world_root_angular_velocity_rmse'])

    compiled = torch.compile(criterion.loss_terms, fullgraph=True, backend='aot_eager')
    compiled_loss = compiled(batch)
    compiled_grad = torch.autograd.grad(compiled_loss, differentiated)
    torch.testing.assert_close(compiled_loss, actual, atol=2e-6, rtol=2e-5)
    for a, b in zip(compiled_grad, actual_grad):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=2e-6, rtol=5e-4)


def test_state_loss_fullgraph_inductor_matches_eager():
    model = WorldModel(hidden=(8,))
    predicted, _, _, _, target = samples((2,))
    predicted.requires_grad_(True)
    target.requires_grad_(True)
    def loss(p, q):
        return model.state_error(p, q).square().mean()
    expected = loss(predicted, target)
    expected_grad = torch.autograd.grad(expected, (predicted, target))
    compiled = torch.compile(loss, fullgraph=True)
    actual = compiled(predicted, target)
    actual_grad = torch.autograd.grad(actual, (predicted, target))
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
    for a, b in zip(actual_grad, expected_grad):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)
