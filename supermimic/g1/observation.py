"""G1 tracking and terrain observations from the current physical state."""

from typing import NamedTuple

import torch
from torch import Tensor

from .. import NUM_JOINTS
from ..geom import HeightMap
from ..geom.rotations import quat_apply, quat_inverse, quat_mul, quat_to_matrix


class Reference(NamedTuple):
    """One motion frame. All body tensors follow the same tracked order as FK."""

    joint_pos: Tensor
    joint_vel: Tensor
    body_pos_w: Tensor
    body_quat_w: Tensor
    body_lin_vel_w: Tensor
    body_ang_vel_w: Tensor


class Context(NamedTuple):
    """Inputs known before one control. Physical replay needs only the first four fields."""

    env_origin: Tensor
    scene_id: Tensor
    physics_norm: Tensor
    com_b: Tensor  # Local COMs for the entire kinematic tree, including the pelvis.
    default_joint_pos: Tensor | None = None
    reference: Reference | None = None
    aligned_reference: tuple[Tensor, Tensor] | None = None  # Cached PHP pose at the imagination start.


class Frame(NamedTuple):
    """Shared observations and physical quantities at a single imagination step."""

    obs_pi: Tensor
    obs_v: Tensor
    state: Tensor
    previous_action: Tensor
    bodies: tuple[Tensor, Tensor, Tensor, Tensor]
    context: Context


def canonical_state(state: Tensor) -> Tensor:
    """Remove global XY and heading from the dynamics input."""
    quat_b_w = quat_inverse(state[..., 3:7])
    gravity_w = torch.zeros_like(state[..., :3])
    gravity_w[..., 2] = -1.
    gravity_b = quat_apply(quat_b_w, gravity_w)
    v_b = quat_apply(quat_b_w, state[..., 7:10])
    omega_b = quat_apply(quat_b_w, state[..., 10:13])
    return torch.cat((state[..., 2:3], gravity_b, v_b, omega_b, state[..., 13:]), -1)


def scan_grids() -> tuple[Tensor, Tensor]:
    """Local XY offsets for the dynamics CNN and the PHP Actor, with X varying fastest."""

    def grid(rows, cols, spacing):
        x = (torch.arange(cols) - (cols - 1) / 2) * spacing
        y = (torch.arange(rows) - (rows - 1) / 2) * spacing
        return torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)

    return grid(15, 23, .05), grid(17, 17, .10)


def _mesh_pose(state: Tensor, env_origin: Tensor) -> Tensor:
    # WBT shifts each environment relative to the shared terrain mesh.
    return torch.cat((state[..., :3] - env_origin, state[..., 3:7]), -1)


def terrain_patch(state: Tensor, env_origin: Tensor, scene_id: Tensor, heightmap: HeightMap, offsets: Tensor) -> Tensor:
    """Dynamics input [..., 2, 15, 23] with ground-minus-pelvis height and validity."""
    h, valid = heightmap.scan(_mesh_pose(state, env_origin), scene_id, offsets)
    return torch.stack((h, valid.to(h.dtype)), -3)


def height_scan(state: Tensor, env_origin: Tensor, scene_id: Tensor, heightmap: HeightMap, offsets: Tensor) -> Tensor:
    """Actor input [..., 289] in PHP order. Missing samples use the clipped observation floor."""
    h, valid = heightmap.scan(_mesh_pose(state, env_origin), scene_id, offsets)
    return torch.where(valid, -h - .5, -100.).flatten(-2)


def policy_observations(state: Tensor, previous_action: Tensor, context: Context, bodies: tuple[Tensor, ...],
                        h_scan: Tensor, anchor_id: int) -> tuple[Tensor, Tensor]:
    """Build clean PHP observations. Actor clipping follows noise injection in act()."""
    ref = context.reference
    p_w, quat_w_b = bodies[:2]
    p_anchor_w = p_w[..., anchor_id, :]
    quat_anchor_w = quat_inverse(quat_w_b[..., anchor_id, :])

    # The motion target is relative to the current torso. PHP flattens the first two columns row-wise.
    p_ref_anchor = quat_apply(quat_anchor_w, ref.body_pos_w[..., anchor_id, :] - p_anchor_w)
    quat_anchor_ref = quat_mul(quat_anchor_w, ref.body_quat_w[..., anchor_id, :])
    R_anchor_ref = quat_to_matrix(quat_anchor_ref)[..., :, :2].flatten(-2)

    quat_b_w = quat_inverse(state[..., 3:7])
    omega_b = quat_apply(quat_b_w, state[..., 10:13])
    v_b = quat_apply(quat_b_w, state[..., 7:10])
    q, qd = state[..., 13:].chunk(2, -1)
    obs_pi = torch.cat((previous_action, omega_b, v_b, q - context.default_joint_pos, qd, h_scan,
                        ref.joint_pos, ref.joint_vel, R_anchor_ref, p_ref_anchor), -1)

    # Privileged features are all 14 relative rotations followed by all 14 positions.
    quat_anchor_b = quat_mul(quat_anchor_w.unsqueeze(-2), quat_w_b)
    R_anchor_b = quat_to_matrix(quat_anchor_b)[..., :, :2].flatten(-3)
    p_anchor = quat_apply(quat_anchor_w.unsqueeze(-2), p_w - p_anchor_w.unsqueeze(-2))
    obs_v = torch.cat((obs_pi, R_anchor_b, p_anchor.flatten(-2)), -1)
    return obs_pi, obs_v.clamp(-100., 100.)


def add_actor_noise(obs_pi: Tensor) -> Tensor:
    """Draw noise only for the six noisy PHP terms, in observation order."""
    widths = (NUM_JOINTS, 3, 3, NUM_JOINTS, NUM_JOINTS, 17 * 17 + 2 * NUM_JOINTS, 6, 3)
    scales = (0., .2, .5, .01, .5, 0., .05, .25)
    terms = zip(obs_pi.split(widths, -1), scales, strict=True)
    return torch.cat(tuple(x + (2 * torch.rand_like(x) - 1) * scale if scale else x for x, scale in terms), -1)
