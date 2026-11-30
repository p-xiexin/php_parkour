"""Differentiable trajectory generation and feedback over the learned world model."""

from .reward import ReferenceReward, ReferenceTermination, reference_feedback
from .rollout import ControlSpec, ImaginedRollout, ImaginedTrace, policy_proprio, reference_goal

__all__ = [
    "ControlSpec", "ImaginedRollout", "ImaginedTrace", "policy_proprio", "reference_goal",
    "ReferenceReward", "ReferenceTermination", "reference_feedback",
]
