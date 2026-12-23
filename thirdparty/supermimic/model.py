"""Project-defined observations, actions and dynamics for SuperMimic."""

from abc import ABC, abstractmethod
from typing import Any, NamedTuple

from torch import Tensor, nn


class WorldModelBatch(NamedTuple):
    """Recorded controls [K,B,...] and supervision, starting before control zero.

    context[t] contains only inputs known at that step. Use None without context.
    """

    initial_state: Any
    controls: Tensor
    targets: Any
    context: Any = None


class PolicyBatch(NamedTuple):
    """An initial state, optional policy memory and H+1 contexts including bootstrap."""

    initial_state: Any
    initial_memory: Any = None
    context: Any = None


class ActorStep(NamedTuple):
    """Feedback reads action, dynamics reads control, and the next observation reads memory.

    Supply a tensor at every step for auxiliary supervision, or None throughout.
    """

    action: Tensor
    control: Any
    memory: Any = None
    auxiliary: Tensor | None = None


class MimicModel(nn.Module, ABC):
    """Compose independent networks. The project owns the state, memory and frame types."""

    def __init__(self, actor: nn.Module, critic: nn.Module, wm: nn.Module):
        super().__init__()
        self.actor = actor
        self.critic = critic
        self.wm = wm

    @abstractmethod
    def observe(self, state, memory, context):
        """Build one frame with a stackable obs_v and any features needed by act and feedback."""

    def act(self, frame) -> ActorStep:
        """Use the raw action as the control for a memoryless policy."""
        action = self.actor(frame.obs_pi)
        return ActorStep(action, action)

    @abstractmethod
    def transition(self, state, control, context):
        """Return the next recurrent state and a stackable prediction for supervision."""

    def evaluate(self, obs_v):
        """Return one value per observation, preserving leading batch axes."""
        return self.critic(obs_v)
