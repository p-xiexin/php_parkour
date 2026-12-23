"""Body-frame G1 dynamics inputs shared by both policies."""

import torch
from torch import Tensor

from ..geom.rotations import quat_apply, quat_inverse


def canonical_state(state: Tensor) -> Tensor:
    """Remove global XY and heading from the dynamics input."""
    quat_b_w = quat_inverse(state[..., 3:7])
    gravity_w = torch.zeros_like(state[..., :3])
    gravity_w[..., 2] = -1.
    gravity_b = quat_apply(quat_b_w, gravity_w)
    v_b = quat_apply(quat_b_w, state[..., 7:10])
    omega_b = quat_apply(quat_b_w, state[..., 10:13])
    return torch.cat((state[..., 2:3], gravity_b, v_b, omega_b, state[..., 13:]), -1)
