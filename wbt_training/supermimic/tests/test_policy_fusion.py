"""视觉幅值异常下的指令通路、梯度边界与策略保存恢复。"""
import copy

import pytest
import torch


from wbt_training.supermimic.utils.optimizer import Muon, mlp_optimizers
from wbt_training.supermimic.policy.model import Policy


def policy_inputs():
    torch.manual_seed(615)
    policy = Policy(history_length=2, depth_dim=8, latent_dim=8,
                    encoder_hidden=(24, 16), decoder_hidden=(24,))
    h = torch.randn(3, 2, 93)
    c = torch.tensor([[.5, 0., 0.], [-.5, 0., .2], [0., .2, -.5]])
    d = torch.rand(3, 1, 58, 87)-.5
    return policy, h, c, d


def test_large_cnn_activations_are_bounded_without_losing_finite_input_gradients():
    policy, _, _, d = policy_inputs()
    d.requires_grad_()
    raw = []

    def amplify(module, inputs, output):
        raw.append(output*1e8)
        return raw[-1]

    hook = policy.depth_encoder[0].register_forward_hook(amplify)
    try:
        z = policy.encode_depth(d)
        weights = torch.linspace(-1., 1., policy.depth_dim)
        (z*weights).sum().backward()
    finally:
        hook.remove()

    assert raw[0].detach().abs().max() > 1e6
    assert torch.isfinite(z).all() and z.abs().max() <= 1.
    assert torch.isfinite(d.grad).all() and d.grad.abs().sum() > 0.
    grads = [p.grad for p in policy.depth_encoder.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0.


def test_predicted_visual_outliers_do_not_suppress_command_input_or_sensitivity():
    policy, h, c, _ = policy_inputs()
    c.requires_grad_()
    z = torch.tensor([-1., 1., -1., 1., 1., -1., 1., -1.]).expand(len(h), -1)
    head_inputs = []
    hook = policy.command_encoder[-2].register_forward_pre_hook(
        lambda module, inputs: head_inputs.append(inputs[0]))
    try:
        a = policy.command_from_latent(h, c, z)
        a_large = policy.command_from_latent(h, c, z*1e6)
    finally:
        hook.remove()

    # 相同视觉方向的越界幅值不会改变动作或指令的局部响应。
    torch.testing.assert_close(a_large, a, rtol=0., atol=0.)
    g = torch.autograd.grad(a.square().sum(), c, retain_graph=True)[0]
    g_large = torch.autograd.grad(a_large.square().sum(), c)[0]
    torch.testing.assert_close(g_large, g, rtol=0., atol=0.)
    assert torch.isfinite(g_large).all() and (g_large.abs().sum(0) > 0.).all()
    for value in head_inputs:
        assert value[:, :-3].abs().max() <= 1.
        torch.testing.assert_close(value[:, -3:], c, rtol=0., atol=0.)
    a_reverse = policy.command_from_latent(h, -c.detach(), z*1e6)
    assert (a_reverse-a_large.detach()).square().mean() > 1e-12


def test_late_fusion_head_and_cnn_update_through_frozen_shared_controller():
    policy, h, c, d = policy_inputs()
    goal = torch.randn(len(h), policy.reference_dim)
    with torch.no_grad():
        policy.decoder[-1].weight.mul_(20.)
        target = policy.reference(h, goal)
    before = copy.deepcopy(policy.state_dict())
    policy.decoder.requires_grad_(False)
    policy.reference_encoder.requires_grad_(False)
    params = tuple([p for module in policy.training_modules(1) for p in module.parameters()])
    optimizer = torch.optim.SGD(params, lr=.2)
    loss = (policy.command(h, c, d)-target).square().mean()
    loss.backward()

    assert all(p.grad is None for p in policy.decoder.parameters())
    assert all(p.grad is None for p in policy.reference_encoder.parameters())
    for module in (policy.depth_encoder, policy.command_encoder[:-2],
                   policy.command_encoder[-2]):
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0.
    assert policy.command_encoder[-2].weight.grad[:, -3:].abs().sum() > 0.
    optimizer.step()

    for name, value in policy.state_dict().items():
        if name.startswith(("reference_encoder.", "decoder.")):
            torch.testing.assert_close(value, before[name], rtol=0., atol=0.)
    for prefix in ("depth_encoder.", "command_encoder."):
        assert any(not torch.equal(value, before[name])
                   for name, value in policy.state_dict().items() if name.startswith(prefix))
    head_weight = f"command_encoder.{len(policy.command_encoder)-2}.weight"
    assert not torch.equal(policy.state_dict()[head_weight], before[head_weight])
    ref_ids = {id(p) for p in [p for module in policy.training_modules(0) for p in module.parameters()]}
    cmd_ids = {id(p) for p in params}
    assert ref_ids.isdisjoint(cmd_ids)
    assert ref_ids | cmd_ids == {id(p) for p in policy.parameters()}


def test_fusion_preserves_middle_matrix_muon_and_output_head_adam():
    policy, _, _, _ = policy_inputs()
    optimizers = mlp_optimizers(policy.parameter_groups(1), lr=0.0002)
    adam, muon = optimizers
    assert isinstance(adam, torch.optim.Adam) and isinstance(muon, Muon)
    adam_ids = {id(p) for group in adam.param_groups for p in group["params"]}
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    linears = [layer for layer in policy.command_encoder if isinstance(layer, torch.nn.Linear)]
    assert muon_ids == {id(linears[1].weight)}
    assert id(linears[0].weight) in adam_ids and id(linears[-1].weight) in adam_ids
    assert adam_ids.isdisjoint(muon_ids)
    assert adam_ids | muon_ids == {id(p) for p in [p for module in policy.training_modules(1) for p in module.parameters()]}


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_late_fusion_fullgraph_matches_actions_and_input_gradients(backend):
    policy, h, c, d = policy_inputs()
    h.requires_grad_()
    c.requires_grad_()
    d.requires_grad_()
    eager = policy.command(h, c, d)
    eager_grads = torch.autograd.grad(eager.square().sum(), (h, c, d))
    # PyTorch 2.7 CPU 融合的就地缓冲复用触发 KeyError；不改变生产 CUDA 编译选项。
    options = {"inplace_buffers": False} if backend == "inductor" else None
    compiled = torch.compile(policy.command, fullgraph=True, backend=backend, options=options)
    actual = compiled(h, c, d)
    actual_grads = torch.autograd.grad(actual.square().sum(), (h, c, d))
    torch.testing.assert_close(actual, eager)
    for result, expected in zip(actual_grads, eager_grads):
        torch.testing.assert_close(result, expected)
    torch.testing.assert_close(policy.command_from_latent(h, c, policy.encode_depth(d)), actual)
