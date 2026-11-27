"""参数分组与 PyTorch 2.10 Muon 更新的数值对照。"""
from wbt_training.supermimic.tests.helpers import world_step

import copy
import math

import pytest
import torch
from torch import Tensor, nn

from wbt_training.supermimic.tests.helpers import reference_parameter_groups
from wbt_training.supermimic.utils.optimizer import Muon, mlp_optimizers
from wbt_training.supermimic.world_model.model import WorldModel
from wbt_training.supermimic.policy.model import Policy, ValueNetwork


# Frozen PyTorch v2.10.0 torch/optim/_muon.py mathematical functions; license in NOTICE.
def _to_scalar(value):
    return value.item() if isinstance(value, Tensor) else value


def _zeropower_via_newtonschulz(
    grad: Tensor, ns_coefficients: tuple[float, float, float], ns_steps: int, eps: float
) -> Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.

    Implementation reference: https://github.com/KellerJordan/Muon/blob/master/muon.py
    with suggestions by @jxbz, @leloykun, and @YouJiacheng.
    """
    if ns_steps >= 100:
        raise ValueError(
            "Number of steps must be less than 100 for computational efficiency"
        )
    if len(grad.shape) != 2:
        raise ValueError("Input tensor gradient must be a 2D matrix")
    if len(ns_coefficients) != 3:
        raise ValueError("Coefficients must be a tuple of exactly 3 values")
    a, b, c = ns_coefficients
    ortho_grad = grad.bfloat16()
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    # Ensure spectral norm is at most 1
    ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
    # Perform the NS iterations
    for _ in range(ns_steps):
        gram_matrix = ortho_grad @ ortho_grad.T
        gram_update = torch.addmm(
            gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c
        )
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)

    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    return ortho_grad


def _adjust_lr(lr: float, adjust_lr_fn: str | None, param_shape: torch.Size) -> float:
    """Default learning rate adjustment used by Muon."""
    A, B = param_shape[:2]

    if adjust_lr_fn is None or adjust_lr_fn == "original":
        # pyrefly: ignore [no-matching-overload]
        adjusted_ratio = math.sqrt(max(1, A / B))
    elif adjust_lr_fn == "match_rms_adamw":
        adjusted_ratio = 0.2 * math.sqrt(max(A, B))
    else:
        adjusted_ratio = 1.0
    return lr * adjusted_ratio


def _single_tensor_muon(
    params: list[Tensor],
    grads: list[Tensor],
    muon_momentum_bufs: list[Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
    has_complex: bool,
) -> None:
    lr = _to_scalar(lr)
    if has_complex:
        raise ValueError("Complex parameters are not supported")

    for i, param in enumerate(params):
        grad = grads[i]
        if grad.ndim != 2:
            raise ValueError("Param gradient must be a 2D matrix")

        buf = muon_momentum_bufs[i]
        buf.lerp_(grad, 1 - momentum)
        update = grad.lerp(buf, momentum) if nesterov else buf

        update = _zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)

        adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)

        param.mul_(1 - lr * weight_decay)
        param.add_(update, alpha=-adjusted_lr)


@pytest.mark.parametrize("shape", [(4, 7), (7, 4), (6, 6)])
@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("adjust_lr_fn", [None, "match_rms_adamw"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_muon_matches_pytorch_210_each_parameter_and_momentum_update(
    shape, nesterov, adjust_lr_fn, dtype
):
    generator = torch.Generator().manual_seed(73)
    initial = torch.randn(shape, generator=generator).to(dtype)
    actual = nn.Parameter(initial.clone())
    expected = initial.clone()
    momentum = torch.zeros_like(expected)
    optimizer = Muon([actual], lr=2e-4, nesterov=nesterov, adjust_lr_fn=adjust_lr_fn)
    for step in range(6):
        gradient = torch.randn(shape, generator=generator).to(dtype)
        if step == 0:
            gradient.zero_()
        elif step == 3:
            gradient.mul_(1e-9)
        actual.grad = gradient.clone()
        optimizer.step()
        _single_tensor_muon(
            [expected], [gradient], [momentum], lr=2e-4,
            weight_decay=0.1, momentum=0.95, nesterov=nesterov,
            ns_coefficients=(3.4445, -4.7750, 2.0315), ns_steps=5,
            eps=1e-7, adjust_lr_fn=adjust_lr_fn, has_complex=False,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            optimizer.state[actual]["momentum_buffer"], momentum, rtol=0, atol=0
        )
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.grad, gradient, rtol=0, atol=0)


def test_each_mlp_middle_matrix_only_uses_muon_and_every_parameter_is_covered_once():
    module = nn.Module()
    module.actor = nn.Sequential(
        nn.Linear(4, 8), nn.LayerNorm(8), nn.GELU(),
        nn.Linear(8, 6), nn.LayerNorm(6), nn.GELU(),
        nn.Linear(6, 5), nn.LayerNorm(5), nn.GELU(), nn.Linear(5, 2),
    )
    module.encoder = nn.Sequential(nn.Conv2d(1, 2, 3), nn.Flatten(), nn.Linear(8, 3))
    module.standalone = nn.Linear(2, 2)
    other = nn.Sequential(nn.Linear(3, 7), nn.GELU(), nn.Linear(7, 9), nn.Linear(9, 1))
    rng = torch.get_rng_state().clone()
    adam, muon = mlp_optimizers(reference_parameter_groups([module, other]), lr=0.0002, betas=(0.9, 0.95))
    assert torch.equal(torch.get_rng_state(), rng)
    expected = [module.actor[3].weight, module.actor[6].weight, other[2].weight]
    assert [id(p) for p in muon.param_groups[0]["params"]] == [id(p) for p in expected]
    parameters = [p for optimizer in (adam, muon) for p in optimizer.param_groups[0]["params"]]
    assert len(parameters) == len({id(p) for p in parameters})
    assert {id(p) for p in parameters} == {
        id(p) for network in (module, other) for p in network.parameters()
    }
    assert adam.defaults["betas"] == (0.9, 0.95)
    assert adam.defaults["eps"] == 1e-8
    assert adam.defaults["weight_decay"] == 0
    assert adam.defaults["fused"] is True
    assert adam.defaults["capturable"] is False
    assert torch.is_tensor(adam.param_groups[0]["lr"])
    assert muon.defaults == dict(
        lr=2e-4, weight_decay=0.1, momentum=0.95, nesterov=True,
        ns_coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7,
        ns_steps=5, adjust_lr_fn="match_rms_adamw",
    )


def test_shallow_mlp_uses_adam_with_official_world_and_critic_betas():
    module = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.GELU(), nn.Linear(8, 2))
    optimizers = mlp_optimizers(reference_parameter_groups([module]), lr=0.0002)
    assert len(optimizers) == 1
    assert isinstance(optimizers[0], torch.optim.Adam)
    assert optimizers[0].defaults["betas"] == (0.9, 0.999)
    assert len(optimizers[0].param_groups[0]["params"]) == len(list(module.parameters()))


def test_world_model_cnn_uses_adam_and_is_covered_once():
    model = WorldModel(hidden=(24, 24, 16))
    adam, muon = mlp_optimizers(model.parameter_groups(), lr=0.0002)
    adam_ids = {id(p) for p in adam.param_groups[0]['params']}
    cnn_ids = {id(p) for p in model.terrain_encoder.parameters()}
    assert cnn_ids <= adam_ids
    assert [id(p) for p in muon.param_groups[0]['params']] == [
        id(model.dynamics[3].weight), id(model.dynamics[6].weight), id(model.depth_dynamics[3].weight)]
    all_ids = [id(p) for opt in (adam, muon) for p in opt.param_groups[0]['params']]
    assert len(all_ids) == len(set(all_ids)) == len(list(model.parameters()))
    state = torch.zeros(2, 71)
    state[:, 2], state[:, 6] = .8, 1
    heightmap = torch.randn(2, 2, 15, 23)
    context = torch.zeros(2, 33)
    context[:, 0] = .75
    world_step(model, state, torch.zeros(2, 29), heightmap, context).square().mean().backward()
    previous = [p.detach().clone() for p in model.terrain_encoder.parameters()]
    for optimizer in (adam, muon):
        optimizer.step()
    assert all(not torch.equal(old, new) for old, new in zip(previous, model.terrain_encoder.parameters()))


def test_missing_gradient_does_not_decay_or_create_momentum():
    parameter = nn.Parameter(torch.ones(4, 5))
    optimizer = Muon([parameter])
    optimizer.step()
    assert not optimizer.state
    torch.testing.assert_close(parameter, torch.ones_like(parameter), rtol=0, atol=0)


def test_optimizer_list_state_restore_preserves_next_full_mlp_update():
    module = nn.Sequential(
        nn.Linear(4, 7), nn.LayerNorm(7), nn.GELU(), nn.Linear(7, 6),
        nn.GELU(), nn.Linear(6, 2),
    )
    optimizers = mlp_optimizers(reference_parameter_groups([module]), lr=0.0002, betas=(0.9, 0.95))
    generator = torch.Generator().manual_seed(45)
    x = torch.randn(8, 4, generator=generator)
    for _ in range(3):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        module(x).square().mean().backward()
        for optimizer in optimizers:
            optimizer.step()

    restored = copy.deepcopy(module)
    resumed = mlp_optimizers(reference_parameter_groups([restored]), lr=0.001)
    for new, old in zip(resumed, optimizers):
        new.load_state_dict(copy.deepcopy(old.state_dict()))
    for network, group in ((module, optimizers), (restored, resumed)):
        for optimizer in group:
            optimizer.zero_grad(set_to_none=True)
        network(x).square().mean().backward()
        for optimizer in group:
            optimizer.step()
    for expected, actual in zip(module.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for expected, actual in zip(optimizers, resumed):
        for expected_state, actual_state in zip(expected.state.values(), actual.state.values()):
            for key in expected_state:
                torch.testing.assert_close(actual_state[key], expected_state[key], rtol=0, atol=0)


def test_compiled_muon_update_matches_eager_and_keeps_momentum_storage():
    parameter = nn.Parameter(torch.arange(20, dtype=torch.float32).view(4, 5) / 20)
    reference = nn.Parameter(parameter.detach().clone())
    compiled_optimizer = Muon([parameter], lr=2e-4, adjust_lr_fn="match_rms_adamw")
    eager_optimizer = Muon([reference], lr=2e-4, adjust_lr_fn="match_rms_adamw")
    # Allocate the optimizer state before graph capture, as in the official warmup.
    for current, optimizer in ((parameter, compiled_optimizer), (reference, eager_optimizer)):
        current.grad = torch.ones_like(current)
        optimizer.step()
    pointer = compiled_optimizer.state[parameter]["momentum_buffer"].data_ptr()
    compiled_step = torch.compile(compiled_optimizer.step, backend="aot_eager", fullgraph=True)
    for value in (0.5, -0.2, 0.0):
        parameter.grad.fill_(value)
        reference.grad.fill_(value)
        compiled_step()
        eager_optimizer.step()
        torch.testing.assert_close(parameter, reference, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(
            compiled_optimizer.state[parameter]["momentum_buffer"],
            eager_optimizer.state[reference]["momentum_buffer"], rtol=1e-6, atol=1e-7,
        )
    assert compiled_optimizer.state[parameter]["momentum_buffer"].data_ptr() == pointer


def test_network_owned_groups_preserve_membership_and_parameter_order():
    actor = Policy(encoder_hidden=(24, 16), decoder_hidden=(24, 16, 8))
    critic = ValueNetwork(32, hidden=(24, 16))
    model = WorldModel(hidden=(24, 24, 16), depth_hidden=(16, 16))
    pairs = [(actor.parameter_groups(branch), reference_parameter_groups(actor.training_modules(branch)))
             for branch in range(2)]
    pairs += [(network.parameter_groups(), reference_parameter_groups([network]))
              for network in (critic, model)]
    for actual, expected in pairs:
        assert [[id(p) for p in group] for group in actual] == [[id(p) for p in group] for group in expected]
