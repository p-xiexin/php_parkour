"""SuperVisualMimic networks for G1 tracking and visual control."""

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ... import NUM_JOINTS
from .. import CANONICAL_STATE_DIM, CONTEXT_DIM
from ..norm import RunningNorm


PROBE_DIM = 48 * 4
GOAL_DIM = 10 * 67
ACTOR_HIDDEN = (2048, 1024, 512, 256)


def _mlp(input_dim: int, hidden: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU()))
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, output_dim))


class VisualWorldModel(nn.Module):
    """Normalized state and PD targets + physics and probes → 322 → 2048 × 3 → 35 velocity increments."""

    def __init__(self) -> None:
        super().__init__()
        width = CANONICAL_STATE_DIM + NUM_JOINTS + CONTEXT_DIM + PROBE_DIM
        self.dynamics = _mlp(width, (2048, 2048, 2048), 6 + NUM_JOINTS)

    def forward(self, state_norm: Tensor, targets_norm: Tensor, physics_norm: Tensor, terrain: Tensor) -> Tensor:
        return self.dynamics(torch.cat((state_norm, targets_norm, physics_norm, terrain), -1))


class VisualCritic(nn.Module):
    """Clean state + tracking window + physics and probes → 963 → 256 → 128 → 1."""

    def __init__(self) -> None:
        super().__init__()
        width = CANONICAL_STATE_DIM + GOAL_DIM + CONTEXT_DIM + PROBE_DIM
        self.network = _mlp(width, (256, 128), 1)

    def forward(self, obs_v: Tensor) -> Tensor:
        return self.network(obs_v)


class VisualActor(nn.Module):
    """Motion window (10 × 67) → tracker ────────────────────────────────┐
    Depth (58 × 87) → CNN (128) + direction (15) + history → vision head ┘
        → tanh latent (32) + proprioceptive history (10 × 93) → shared decoder → actions (29)
    """

    def __init__(self) -> None:
        super().__init__()
        self.proprio_normalizer = RunningNorm(93)
        self.goal_normalizer = RunningNorm(GOAL_DIM)
        self.tracker = _mlp(GOAL_DIM, ACTOR_HIDDEN, 32)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(), nn.Linear(64 * 8 * 11, 128), nn.ELU(),
        )
        self.vision_head = _mlp(128 + 15 + 10 * 93, ACTOR_HIDDEN, 32)
        self.decoder = _mlp(32 + 10 * 93, ACTOR_HIDDEN, NUM_JOINTS)

    def update_stats(self, proprio: Tensor, tracker_goal: Tensor) -> None:
        """Use the newest real proprioception of every row and only the goals driving the tracker."""
        self.proprio_normalizer.update(proprio)
        self.goal_normalizer.update(tracker_goal)

    def _encode(self, features: Tensor, history_norm: Tensor) -> Tensor:
        return self.vision_head(torch.cat((features, history_norm), -1)).tanh()

    def vision(self, history: Tensor, depth: Tensor, direction: Tensor) -> Tensor:
        """Run the deployable policy with oldest-to-newest history and a current one-hot command."""
        history_norm = self.proprio_normalizer(history).flatten(1)
        features = torch.cat((self.cnn(depth[:, None]), direction), -1)
        z = self._encode(features, history_norm)
        return self.decoder(torch.cat((z, history_norm), -1))

    def _joint(self, history: Tensor, goal: Tensor, depth: Tensor, direction: Tensor) -> tuple[Tensor, Tensor]:
        split = len(history) - len(depth)
        history_norm = self.proprio_normalizer(history).flatten(1)
        goal_norm = self.goal_normalizer(goal)
        # SuperVisualMimic, Sec. 3.3, Eq. (4). Both encoders drive the same decoder.
        z_motion = self.tracker(goal_norm[:split]).tanh()
        features = torch.cat((self.cnn(depth[:, None]), direction), -1)
        z_vision = self._encode(features, history_norm[split:])
        z = torch.cat((z_motion, z_vision), 0)
        action = self.decoder(torch.cat((z, history_norm), -1))

        # SuperVisualMimic, Sec. 3.3, Eq. (7). Alignment trains only the visual encoder.
        bc = action.new_zeros(())
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                target = self.tracker(goal_norm[split:]).tanh()
            prediction = self._encode(features, history_norm[split:].detach())
            bc = (prediction - target).square().mean(-1).sum() / len(history)
        return action, bc

    def forward(self, history: Tensor, goal: Tensor, depth: Tensor, direction: Tensor) -> tuple[Tensor, Tensor]:
        """Track the first B−M rows, use M images for the rest. Return actions and BC averaged over B."""
        # Retain sensor inputs instead of every convolution and MLP activation across the rollout.
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._joint, history, goal, depth.detach(), direction.detach(),
                              use_reentrant=False, preserve_rng_state=False)
        return self._joint(history, goal, depth, direction)
