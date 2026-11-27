"""Policy dimensions and public network API."""

from .. import NUM_JOINTS

HISTORY_LENGTH = 10
PROPRIO_DIM = 3 * NUM_JOINTS + 6
REFERENCE_DIM = 2 * NUM_JOINTS + 9
COMMAND_DIM = 3
ACTION_DIM = NUM_JOINTS
POLICY_LATENT_DIM = 32
DEPTH_LATENT_DIM = 32
DEPTH_SHAPE = (1, 58, 87)

from .model import Policy, ValueNetwork
from .loss import critic_loss, imagined_actor_loss, lambda_value_targets, latent_alignment_loss

__all__ = [
    "HISTORY_LENGTH", "PROPRIO_DIM", "REFERENCE_DIM", "COMMAND_DIM", "ACTION_DIM",
    "POLICY_LATENT_DIM", "DEPTH_LATENT_DIM", "DEPTH_SHAPE", "Policy", "ValueNetwork",
    "imagined_actor_loss", "lambda_value_targets", "latent_alignment_loss", "critic_loss",
]
