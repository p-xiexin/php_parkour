"""视觉预测的监督、梯度边界与物理模型不变性。"""
import copy
from types import SimpleNamespace

import pytest
import torch

from wbt_training.supermimic.policy.model import Policy
from wbt_training.supermimic.world_model.wm_loss import WorldModelLoss
from wbt_training.supermimic.world_model.model import WorldModel


def visual_case():
    torch.manual_seed(112)
    model = WorldModel(hidden=(16,), depth_dim=8, depth_hidden=(24,))
    policy = Policy(history_length=2, depth_dim=8, encoder_hidden=(12,), decoder_hidden=(16,))
    # 非零残差同时覆盖视觉输入与早期层的梯度。
    torch.nn.init.normal_(model.depth_dynamics[-1].weight, std=.02)
    B, T = 2, 3
    s = torch.randn(B, T, 71)*.03
    s[..., 2], s[..., 3:6], s[..., 6] = .8, 0., 1.
    xi = torch.zeros(B, T, 33)
    xi[..., 0] = .75
    images = torch.rand(B, T, 1, 58, 87)-.5
    batch = dict(state=s, next_state=s+.01, target_q=torch.randn(B, T, 29)*.1,
        context=xi, env_origin=torch.zeros(B, T, 3), frame=torch.arange(T).expand(B, -1),
        mask=torch.tensor([[1., 1., 0.], [1., 0., 0.]]),
        depth=images, next_depth=images.flip(1))
    terrain = torch.randn(B, 2, 15, 23)*.1
    task = SimpleNamespace(world_geometry=lambda state, origins, frames: terrain)
    criterion = WorldModelLoss(model, task.world_geometry, policy.depth_encoder)
    return model, policy, criterion, batch, terrain


def test_visual_statistics_are_masked_and_updated_in_place():
    model = WorldModel(hidden=(8,), depth_dim=2, depth_hidden=(8,))
    z = torch.tensor([[[1., 2.], [3., 6.], [100., 100.]]])
    dz = torch.tensor([[[2., 3.], [4., 5.], [100., 100.]]])
    mask = torch.tensor([[True, True, False]])
    pointers = tuple(t.data_ptr() for t in (model.depth_mean, model.depth_std, model.depth_delta_std))
    model.update_depth_statistics(z, dz, mask, rate=1.)
    torch.testing.assert_close(model.depth_mean, torch.tensor([2., 4.]))
    torch.testing.assert_close(model.depth_std, torch.tensor([1., 2.]))
    torch.testing.assert_close(model.depth_delta_std, torch.tensor([10., 17.]).sqrt())
    before = copy.deepcopy(model.state_dict())
    model.update_depth_statistics(z, dz, torch.zeros_like(mask))
    for name in ('depth_mean', 'depth_std', 'depth_delta_std'):
        torch.testing.assert_close(model.state_dict()[name], before[name], atol=0, rtol=0)
    assert pointers == tuple(t.data_ptr() for t in (model.depth_mean, model.depth_std, model.depth_delta_std))


def test_visual_loss_updates_predictor_but_never_policy_or_physical_dynamics():
    model, policy, criterion, batch, _ = visual_case()
    batch['depth'].requires_grad_()
    batch['next_depth'].requires_grad_()
    prepared = criterion.prepare_depth_batch(batch)
    assert not prepared['initial_depth'].requires_grad
    assert not prepared['target_depth'].requires_grad
    loss = criterion.depth_loss_terms(prepared)
    loss.backward()
    nonzero = lambda module: any(p.grad is not None and bool(p.grad.count_nonzero()) for p in module.parameters())
    assert nonzero(model.depth_dynamics)
    assert nonzero(model.terrain_encoder)
    assert not nonzero(model.dynamics)
    assert all(p.grad is None for p in policy.parameters())
    assert batch['depth'].grad is batch['next_depth'].grad is None
    assert set(criterion.depth_metrics) == {'world_depth_loss'}


def test_visual_prediction_is_autoregressive_and_uses_current_physical_trajectory():
    model, policy, criterion, batch, terrain = visual_case()
    prepared = criterion.prepare_depth_batch(batch)
    actual = criterion.depth_loss_terms(prepared)
    live = prepared['mask']
    z_tgt, z = prepared['target_depth'], prepared['initial_depth']
    s = prepared['initial_state']
    mu = z_tgt[live].mean(0)
    var = (z_tgt[live]-mu).square().mean().clamp_min(1e-6)
    errors = []
    for t in range(3):
        u = torch.where(live[:, t, None], prepared['applied_targets'][:, t], 0.)
        xi = torch.where(live[:, t, None], prepared['context'][:, t], 0.)
        s_wm, _, z_input = model.encode_inputs(s, u, terrain, xi)
        z_next = model.predict_depth(z_input, z)
        errors.append(torch.where(live[:, t], (z_next-z_tgt[:, t]).square().mean(-1)/var, 0.))
        with torch.no_grad():
            s_next = model(s_wm, z_input)
        s = torch.where(live[:, t, None], s_next, s)
        z = torch.where(live[:, t, None], z_next, z.detach())
    expected_z = torch.stack(errors).sum()/live.sum()
    torch.testing.assert_close(actual, expected_z)
    torch.testing.assert_close(criterion.depth_metrics['world_depth_loss'], expected_z)


def test_post_boundary_nan_images_and_controls_do_not_affect_visual_loss_or_gradients():
    model, policy, criterion, batch, _ = visual_case()
    # 物理终止目标仍有效；视觉前缀由 mask 单独屏蔽终止及其后的图像。
    prepared = criterion.prepare_depth_batch(batch)
    expected = criterion.depth_loss_terms(prepared)
    for field in ('next_depth', 'target_q', 'context', 'env_origin'):
        batch[field] = batch[field].clone()
        batch[field][~batch['mask'].bool()] = float('nan')
    # 只比较损失，不让第二次 EMA 更新改变输入归一化。
    criterion.depth_stat_rate = 0.
    actual = criterion.depth_loss_terms(criterion.prepare_depth_batch(batch))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.backward()
    assert all(torch.isfinite(p.grad).all() for p in (*model.parameters(), *policy.parameters()) if p.grad is not None)


@pytest.mark.parametrize('backend', ['aot_eager', 'inductor'])
def test_visual_loss_fullgraph_numerical_and_gradient_parity(backend):
    model, policy, criterion, batch, _ = visual_case()
    prepared = criterion.prepare_depth_batch(batch)
    params = tuple(model.parameters())+tuple(policy.parameters())
    expected = criterion.depth_loss_terms(prepared)
    expected_grad = torch.autograd.grad(expected, params, allow_unused=True)
    compiled = torch.compile(criterion.depth_loss_terms, fullgraph=True, backend=backend)
    actual = compiled(prepared)
    actual_grad = torch.autograd.grad(actual, params, allow_unused=True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    for actual_value, expected_value in zip(actual_grad, expected_grad):
        if expected_value is None:
            assert actual_value is None
        else:
            assert torch.isfinite(actual_value).all()
            torch.testing.assert_close(actual_value, expected_value, atol=3e-5, rtol=3e-4)


def test_cuda_visual_loss_bfloat16_updates_twice():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required for bfloat16 visual updates')
    model, policy, criterion, batch, terrain = visual_case()
    criterion.cuda()
    terrain = terrain.cuda()
    criterion.geometry = lambda *args: terrain
    batch = {name: value.cuda() for name, value in batch.items()}
    model.use_bf16 = True
    params = tuple(model.parameters())
    optimizer = torch.optim.Adam(params, lr=2e-4)
    policy_before = {name: value.clone() for name, value in policy.state_dict().items()}
    model_before = {name: value.clone() for name, value in model.depth_dynamics.state_dict().items()}
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion.depth_loss(batch)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
        assert all(p.grad is None for p in model.dynamics.parameters())
        assert all(p.grad is None for p in policy.parameters())
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
    assert any(not torch.equal(value, model_before[name]) for name, value in model.depth_dynamics.state_dict().items())
    for name, value in policy.state_dict().items():
        torch.testing.assert_close(value, policy_before[name], atol=0, rtol=0)
