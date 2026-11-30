"""Policy dimensions and public network API."""

from .. import NUM_JOINTS

HISTORY_LENGTH = 10
PROPRIO_DIM = 3 * NUM_JOINTS + 6
REFERENCE_DIM = 2 * NUM_JOINTS + 9
ACTION_DIM = NUM_JOINTS
POLICY_LATENT_DIM = 32

from .model import Policy, ValueNetwork
from .loss import critic_loss, imagined_actor_loss, lambda_value_targets

__all__ = [
    "HISTORY_LENGTH", "PROPRIO_DIM", "REFERENCE_DIM", "ACTION_DIM", "POLICY_LATENT_DIM", "Policy", "ValueNetwork",
    "imagined_actor_loss", "lambda_value_targets", "critic_loss",
]
