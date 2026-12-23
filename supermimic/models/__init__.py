"""G1 state and physics dimensions shared by the dynamics networks."""

from .. import NUM_JOINTS

CANONICAL_STATE_DIM = 10 + 2 * NUM_JOINTS
CONTEXT_DIM = 4 + NUM_JOINTS
