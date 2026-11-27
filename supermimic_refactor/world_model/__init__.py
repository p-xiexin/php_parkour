"""Shared robot dimensions and public world-model API."""

from .. import NUM_JOINTS

# G1/PHP state contract shared by the network and loss.
ROOT_STATE_DIM = 13
PHP_STATE_DIM = ROOT_STATE_DIM + 2 * NUM_JOINTS
CANONICAL_STATE_DIM = 10 + 2 * NUM_JOINTS
PHYSICAL_CONTEXT_DIM = 4 + NUM_JOINTS
STATE_DOT_DIM = 6 + NUM_JOINTS

from .loss import WorldModelLoss
from .model import WorldModel, integrate_state

__all__ = [
    "NUM_JOINTS", "ROOT_STATE_DIM", "PHP_STATE_DIM", "CANONICAL_STATE_DIM",
    "PHYSICAL_CONTEXT_DIM", "STATE_DOT_DIM", "WorldModel", "WorldModelLoss",
    "integrate_state",
]
