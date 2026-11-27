"""Compare with official SuperMimic generalized-coordinate dynamics."""
from types import SimpleNamespace

from wbt_training.supermimic.tests.helpers import world_step

import pytest
import torch
import torch.nn.functional as F

from wbt_training.supermimic.env.geometry import vector_quat
from wbt_training.supermimic.world_model.model import WorldModel, to_reference_state


# Official abc124c1bd5976341034668af3d12c087f2f1f55:
# src/supermimic/representations.py, GenCoordRepresentation.apply_prediction.
# Its method is copied below; independent matrix primitives avoid sharing the
# production quaternion implementation in the numerical/gradient comparison.
def _matrix(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1], 3, 3)


def quat_apply(q, v):
    return (_matrix(q) @ v.unsqueeze(-1)).squeeze(-1)


def quat_apply_inverse(q, v):
    return (_matrix(q).transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)


def quat_integrate(q, omega_w, dt):
    # Left-multiply the world-frame angular increment as a quaternion matrix.
    theta = omega_w.norm(dim=-1, keepdim=True)*dt
    xyz = omega_w*(dt*.5)*torch.sinc(theta/(2*torch.pi))
    w = torch.cos(theta*.5)
    x, y, z = xyz.unbind(-1)
    w = w.squeeze(-1)
    left = torch.stack((w, -x, -y, -z, x, w, -z, y,
                        y, z, w, -x, z, -y, x, w), -1).reshape(*q.shape[:-1], 4, 4)
    return F.normalize((left @ q.unsqueeze(-1)).squeeze(-1), dim=-1)


def decompose_rep_state(state):
    return state[..., :1], state[..., 1:4], state[..., 4:7], state[..., 7:10], state[..., 10:39], state[..., 39:]


def _canonical(state):
    q = torch.cat((state[..., 6:7], state[..., 3:6]), -1)
    gravity = torch.zeros_like(state[..., 7:10])
    gravity[..., 2] = -1
    return torch.cat((state[..., 2:3], quat_apply_inverse(q, gravity),
        quat_apply_inverse(q, state[..., 7:10]), quat_apply_inverse(q, state[..., 10:13]), state[..., 13:]), -1)


def _official_step(self, aux_state: torch.Tensor, curr_rep_state: torch.Tensor, prediction: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Semi-implicit joint-space integration of accel-level predictions.

    The network output is ``[Δv_b, Δw_b, Δvj]`` in the CURRENT root
    frame; ``qj`` integrates the joint velocities, the root pose
    integrates the twist, and ``z``/``g_b`` are derived from the
    integrated pose, so every prediction maps to a kinematically
    consistent state. Pose updates weight the delta by ``substep_coeff``
    to match how the sim composes its substeps; velocity states advance
    by the full delta.
    """
    N = self.num_joints
    c = self.substep_coeff
    _, _, v_b, w_b, qj, vj = decompose_rep_state(curr_rep_state)
    dv_b = prediction[..., 0:3]
    dw_b = prediction[..., 3:6]
    dvj = prediction[..., 6:6 + N]
    next_v_cur = v_b + dv_b
    next_w_cur = w_b + dw_b
    next_vj = vj + dvj
    next_qj = qj + (vj + c * dvj) * dt
    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    v_global = quat_apply(root_quat, next_v_cur)
    w_global = quat_apply(root_quat, next_w_cur)
    v_pose = quat_apply(root_quat, v_b + c * dv_b)
    w_pose = quat_apply(root_quat, w_b + c * dw_b)
    next_root_pos = root_pos + v_pose * dt
    next_root_quat = quat_integrate(root_quat, w_pose, dt)
    next_v_b = quat_apply_inverse(next_root_quat, v_global)
    next_w_b = quat_apply_inverse(next_root_quat, w_global)
    world_down = torch.zeros_like(v_global)
    world_down[..., 2] = -1.0
    next_g_b = quat_apply_inverse(next_root_quat, world_down)
    next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
    next_rep = torch.cat([next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj], dim=-1)
    return (next_aux, next_rep)


def _physical_output(aux, rep):
    return torch.cat((aux[..., :3], _matrix(aux[..., 3:7]).flatten(-2),
        quat_apply(aux[..., 3:7], rep[..., 4:7]), quat_apply(aux[..., 3:7], rep[..., 7:10]), rep[..., 10:]), -1)


def _php_physical(state):
    q = torch.cat((state[..., 6:7], state[..., 3:6]), -1)
    return torch.cat((state[..., :3], _matrix(q).flatten(-2), state[..., 7:]), -1)


@pytest.mark.parametrize('terrain_dim', [8, 32])
@pytest.mark.parametrize('decimation', [1, 4])
def test_official_gencoord_network_integration_and_input_gradients(terrain_dim, decimation):
    torch.manual_seed(623)
    model = WorldModel(terrain_dim, hidden=(32, 24), decimation=decimation)
    state = torch.randn(6, 71)*.3
    state[:, 2] += .9
    state[:, 3:7] = vector_quat(torch.randn(6, 3)*.5)
    state[0, 3:7] *= -1
    target_q = torch.randn(6, 29)*.3
    context = torch.randn(6, 33)*.002
    context[:, 0] += .75
    terrain = torch.randn(6, 2, 15, 23)*.3
    terrain[:, 1] = 1
    model.update_normalization(state[:3], target_q[:3])
    model.update_normalization(state[3:], target_q[3:])
    for value in (state, target_q, terrain, context):
        value.requires_grad_(True)
    rep = _canonical(state)
    torch.testing.assert_close(model.canonical(to_reference_state(state)), rep, atol=3e-7, rtol=3e-6)
    rep_norm = (rep-model.state_normalizer._mean)/(model.state_normalizer._std+.01)
    target_norm = (target_q-model.action_normalizer._mean)/(model.action_normalizer._std+.01)
    context_norm = torch.cat(((context[:, :1]-.75)/.45, -context[:, 1:30]/.01, context[:, 30:]/.05), -1)
    latent = model.terrain_encoder(terrain)
    inputs = torch.cat((rep_norm, target_norm, context_norm, latent), -1)
    torch.testing.assert_close(model.encode_inputs(state, target_q, terrain, context)[2],
        inputs, atol=1e-5, rtol=3e-5)
    # Both paths share the CNN latent, MLP weights and empirical statistics;
    # the official dynamics integration remains an independent numerical oracle.
    increment = model.dynamics(inputs)
    aux = torch.cat((state[:, :3], state[:, 6:7], state[:, 3:6]), -1)
    config = SimpleNamespace(num_joints=29, substep_coeff=(decimation+1)/(2*decimation))
    expected = _physical_output(*_official_step(config, aux, rep, increment, model.dt))
    actual = _php_physical(world_step(model, state, target_q, terrain, context))
    torch.testing.assert_close(actual, expected, atol=8e-7, rtol=6e-6)
    weights = torch.randn_like(actual)
    differentiated = (state, target_q, terrain, context, *[p for name, p in model.named_parameters() if not name.startswith('depth_')])
    expected_grad = torch.autograd.grad((expected*weights).sum(), differentiated)
    actual_grad = torch.autograd.grad((actual*weights).sum(), differentiated)
    for actual_value, expected_value in zip(actual_grad, expected_grad):
        assert torch.isfinite(actual_value).all()
        torch.testing.assert_close(actual_value, expected_value, atol=2e-5, rtol=5e-4)


def test_body_state_has_finite_gradient_at_vertical_pitch_and_zero_increment():
    model = WorldModel(hidden=(8,))
    state = torch.zeros(3, 71)
    state[:, 3:7] = vector_quat(torch.tensor([[0., torch.pi/2, 0.],
        [0., -torch.pi/2, 0.], [0., 0., 0.]]))
    state.requires_grad_(True)
    delta = torch.zeros(3, 35, requires_grad=True)
    rep = model.canonical(to_reference_state(state))
    actual = model.integrate(to_reference_state(state), delta)
    for gradient in torch.autograd.grad(rep.sum()+actual.sum(), (state, delta)):
        assert torch.isfinite(gradient).all()
