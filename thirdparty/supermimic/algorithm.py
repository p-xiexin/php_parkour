"""SuperMimic updates on caller-sampled windows and imagination starts.

Local changes support split optimizers, loss components and per-step actor supervision.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from .losses import dynamics_loss, policy_loss
from .model import MimicModel, PolicyBatch, WorldModelBatch
from .utils import frozen, gae_returns


class Imagination(NamedTuple):
    """Time-major feedback and detached critic inputs. Only terminal_obs needs a value gradient."""

    rewards: Tensor
    dones: Tensor
    obs_v: Tensor
    terminal_obs: Tensor
    auxiliary: Tensor | None = None


def _context_at(context, t):
    return None if context is None else context[t]


def _optimize(optimizers, objective, max_grad_norm, clip_value=None):
    if isinstance(optimizers, Optimizer):
        optimizers = (optimizers,)
    loss, terms = objective if isinstance(objective, tuple) else (objective, {})
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # Clip once across all parameter groups, even when Adam and Muon step separately.
    params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    norm = nn.utils.clip_grad_norm_(params, max_grad_norm)
    # Actor value clipping follows global norm clipping (SuperMimic, Table A.5).
    if clip_value is not None:
        nn.utils.clip_grad_value_(params, clip_value)
    for optimizer in optimizers:
        optimizer.step()
    return loss.detach(), norm, {key: value.detach() for key, value in terms.items()}


class SuperMimic:
    """Update three independent networks with caller-owned optimizers.

    feedback(frame, action, next_frame) returns reward and termination probability
    per sample. Each of world_model, actor and critic takes one optimizer or
    a sequence over disjoint parameters. actor_loss(J, auxiliary) receives the
    time-major auxiliary tensor or None. Losses return a scalar or (total, terms).
    """

    def __init__(
        self,
        model: MimicModel,
        feedback: Callable,
        optimizers: Mapping[str, Optimizer | Sequence[Optimizer]],
        *,
        horizon: int,
        gamma: float = 0.99,
        lam: float = 0.95,
        v_max: float | None = None,
        wm_loss: Callable = dynamics_loss,
        actor_loss: Callable = policy_loss,
        critic_loss: Callable = nn.functional.mse_loss,
        critic_epochs: int = 1,
        critic_mini_batches: int = 1,
        reshuffle_critic: bool = True,
        max_grad_norm: float = 1.0,
        actor_clip_value: float | None = 0.1,
        compile: bool = False,
    ):
        self.model = model
        self.feedback = feedback
        self.optimizers = optimizers
        self.horizon = horizon
        self.gamma = gamma
        self.lam = lam
        self.v_max = v_max
        self.wm_loss = wm_loss
        self.actor_loss = actor_loss
        self.critic_loss = critic_loss
        self.critic_epochs = critic_epochs
        self.critic_mini_batches = critic_mini_batches
        self.reshuffle_critic = reshuffle_critic
        self.max_grad_norm = max_grad_norm
        self.actor_clip_value = actor_clip_value
        if compile:
            self.predict = torch.compile(self.predict)
            # Compile a single closed-loop step independently of the policy horizon.
            self._step = torch.compile(self._step)

    def predict(self, batch: WorldModelBatch):
        """Roll out applied controls and stack supervision outputs in time order."""
        state = batch.initial_state
        predictions = []
        # Autoregressive dynamics with recorded controls (SuperMimic, Sec. 3.2, Eq. (1)).
        for t, control in enumerate(batch.controls):
            state, pred = self.model.transition(
                state, control, _context_at(batch.context, t)
            )
            predictions.append(pred)
        return torch.stack(predictions)

    def update_world_model(self, batch: WorldModelBatch) -> dict[str, Tensor]:
        """Fit one batch of continuous real transitions without invoking the policy."""
        objective = self.wm_loss(self.predict(batch), batch)
        loss, norm, terms = _optimize(self.optimizers["world_model"], objective, self.max_grad_norm)
        return {"Loss/Dynamics": loss, "Grad/WorldModel": norm, **terms}

    def _step(self, state, frame, context, next_context):
        output = self.model.act(frame)
        state, _ = self.model.transition(state, output.control, context)
        next_frame = self.model.observe(state, output.memory, next_context)
        reward, done = self.feedback(frame, output.action, next_frame)
        return state, next_frame, reward, done, output.auxiliary

    def imagine(self, batch: PolicyBatch) -> Imagination:
        """Observe each state once, reusing the next frame as the next policy input."""
        state = batch.initial_state
        context = _context_at(batch.context, 0)
        frame = self.model.observe(state, batch.initial_memory, context)
        rewards, dones, observations, auxiliary = [], [], [], []
        for t in range(self.horizon):
            observations.append(frame.obs_v.detach())
            next_context = _context_at(batch.context, t + 1)
            state, frame, reward, done, aux = self._step(state, frame, context, next_context)
            rewards.append(reward)
            dones.append(done)
            auxiliary.append(aux)
            context = next_context
        return Imagination(
            torch.stack(rewards),
            torch.stack(dones),
            torch.stack(observations),
            frame.obs_v,
            None if all(item is None for item in auxiliary) else torch.stack(auxiliary),
        )

    def returns(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return differentiable J [B] and detached critic targets [H,B].

        Rewards and soft termination probabilities are [H,B], values are [H+1,B].
        Each may have a trailing singleton. Only the last value contributes to J.
        """
        H, B = rewards.shape[:2]
        # A transpose with the same element count would silently mix trajectories.
        if dones.shape[:2] != (H, B) or values.shape[:2] != (H + 1, B):
            raise ValueError("Expected [H, B] rewards and dones, [H+1, B] values")
        rewards = rewards.reshape(H, B).float()
        dones = dones.reshape(H, B).float()
        values = values.reshape(H + 1, B).float()

        # Discount only after this reward (SuperMimic, Sec. 3.3, Eq. (2); SuperVisualMimic, Sec. 3.3, Eq. (6)).
        J = values[-1]
        if self.v_max is not None:
            J = J.clamp(max=self.v_max)
        # Unbind once so backward assembles each sequence gradient only once.
        step_rewards = rewards.unbind(0)
        discounts = (self.gamma * (1 - dones)).unbind(0)
        for t in reversed(range(H)):
            J = step_rewards[t] + discounts[t] * J

        # Use raw values throughout GAE (SuperMimic, Sec. 3.3, Eq. (3)).
        with torch.no_grad():
            targets = gae_returns(
                values[:-1], values[-1], rewards, dones, self.gamma, self.lam
            )
            if self.v_max is not None:
                targets.clamp_(max=self.v_max)
        return J, targets

    def _update_actor(self, batch):
        # Keep weights frozen through backward, including activation recomputation.
        with frozen(self.model.wm, self.model.critic):
            trajectory = self.imagine(batch)
            with torch.no_grad():
                values = self.model.evaluate(trajectory.obs_v)
            terminal_value = self.model.evaluate(trajectory.terminal_obs)
            J, targets = self.returns(
                trajectory.rewards, trajectory.dones, torch.cat((values, terminal_value.unsqueeze(0)))
            )
            loss, norm, terms = _optimize(
                self.optimizers["actor"],
                self.actor_loss(J, trajectory.auxiliary),
                self.max_grad_norm,
                self.actor_clip_value,
            )
        metrics = {
            "Loss/Actor": loss,
            "Grad/Actor": norm,
            "Imagine/return": J.detach().mean(),
            **terms,
        }
        return metrics, trajectory.obs_v, targets

    def _update_critic(self, obs_v, targets):
        # Refit the same detached lambda returns over all epochs (SuperMimic, Sec. 3.3, Eq. (3)).
        inputs = obs_v.flatten(0, 1)
        targets = targets.flatten()
        count = len(targets)
        num_batches = min(self.critic_mini_batches, count)
        losses, norms = defaultdict(list), []
        for epoch in range(self.critic_epochs):
            if epoch == 0 or self.reshuffle_critic:
                order = torch.randperm(count, device=targets.device)
            for ids in order.tensor_split(num_batches):
                target = targets[ids]
                prediction = self.model.evaluate(inputs[ids]).reshape_as(target)
                loss, norm, terms = _optimize(
                    self.optimizers["critic"], self.critic_loss(prediction, target), self.max_grad_norm
                )
                # tensor_split can produce uneven mini-batches.
                for name, value in {"Loss/Critic": loss, **terms}.items():
                    losses[name].append(value * len(ids))
                norms.append(norm)
        metrics = {name: torch.stack(values).sum() / (count * self.critic_epochs)
                   for name, values in losses.items()}
        metrics["Grad/Critic"] = torch.stack(norms).mean()
        return metrics

    def update_policy(self, batch: PolicyBatch) -> dict[str, Tensor]:
        """Improve the actor once and fit the critic to the same imagined transitions."""
        metrics, obs_v, targets = self._update_actor(batch)
        return metrics | self._update_critic(obs_v, targets)
