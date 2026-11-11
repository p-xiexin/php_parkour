"""Analytic imagined policy/value updates with frozen dynamics."""
from __future__ import annotations

from contextlib import contextmanager
import torch
from dataclasses import dataclass
from torch import nn
from .acceleration import require_finite
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .environment import SuperMimicTaskProtocol


@contextmanager
def frozen_parameters(*modules):
    """Freeze weights while retaining derivatives wrt states and actions."""
    states = [(p, p.requires_grad) for module in modules for p in module.parameters()]
    try:
        for parameter, _ in states:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, required in states:
            parameter.requires_grad_(required)


def imagined_objective(rewards, soft_dones, terminal_value, gamma):
    """Reference discounted reward + surviving H-step value, [H,batch]."""
    # A static product recurrence has the same polynomial derivatives at zero
    # survival, without cumprod backward's data-dependent nonzero()/CPU sync.
    # Compile this whole recurrence, rather than dispatching it from Python.
    alive = torch.ones_like(terminal_value)
    total = torch.zeros_like(terminal_value)
    for step in range(len(rewards)):
        total = total+gamma**step*alive*rewards[step]
        alive = alive*(1-soft_dones[step])
    return total+gamma**len(rewards)*alive*terminal_value


@torch.no_grad()
def lambda_value_targets(rewards, soft_dones, values, gamma, lam):
    """Detached imagined-trajectory lambda targets, exactly H+1 values.

    Input dones must distinguish failure from horizon/timeout/clip truncation:
    failing transitions suppress bootstrap; valid truncated horizons keep it.
    Callers must never substitute the real env's OR-ed reset flag here.
    """
    if values.shape[0] != rewards.shape[0]+1 or rewards.shape != soft_dones.shape:
        raise ValueError("Expected H rewards/dones and H+1 values")
    target = values[-1]
    targets = []
    for index in range(len(rewards)-1, -1, -1):
        target = rewards[index]+gamma*(1-soft_dones[index])*((1-lam)*values[index+1]+lam*target)
        targets.append(target)
    return torch.stack(targets[::-1])


@dataclass(frozen=True)
class LearnerOptions:
    horizon: int
    gamma: float
    lam: float
    actor_lr: float
    critic_lr: float
    exploration_std: float
    critic_epochs: int
    critic_minibatches: int
    value_ema: float
    normalize_values: bool


class ValueScale(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.register_buffer("mean", torch.tensor(0., device=device))
        self.register_buffer("std", torch.tensor(1., device=device))
        self.register_buffer("initialized", torch.tensor(False, device=device))

    @torch.no_grad()
    def update(self, targets, rate):
        mean, std = targets.mean(), targets.std().clamp_min(1e-2)
        if not self.initialized:
            self.mean.copy_(mean)
            self.std.copy_(std)
            self.initialized.fill_(True)
        else:
            self.mean.lerp_(mean, rate)
            self.std.copy_(((1-rate)*self.std.square()+rate*std.square()).sqrt().clamp_min(1e-2))


class ImaginedLearner:
    def __init__(self, actor, critic, model, task: SuperMimicTaskProtocol, options: LearnerOptions):
        self.actor, self.critic, self.model, self.task = actor, critic, model, task
        self.options = options
        self.values = ValueScale(next(actor.parameters()).device)
        # Keep the Gaussian parameter shape for checkpoint compatibility, but
        # do not pretend a deterministic imagined objective learns its std.
        with torch.no_grad():
            self.actor.std.fill_(options.exploration_std)
        self.actor.std.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=options.actor_lr, betas=(.9, .95))
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=options.critic_lr)
        self._imagine = self.imagine_step
        self._critic_value = self.critic_value
        self._critic_loss = self.critic_loss
        self._terminal_observation = self.terminal_observation
        self._objective = imagined_objective
        self._value_targets = lambda_value_targets

    def enable_acceleration(self, compile_paths=True):
        if compile_paths:
            options = {"triton.cudagraphs": False}
            self._imagine = torch.compile(self.imagine_step, fullgraph=True, dynamic=False, options=options)
            self._critic_value = torch.compile(self.critic_value, fullgraph=True, dynamic=False, options=options)
            self._critic_loss = torch.compile(self.critic_loss, fullgraph=True, dynamic=False, options=options)
            self._terminal_observation = torch.compile(self.terminal_observation,
                fullgraph=True, dynamic=False, options=options)
            self._objective = torch.compile(imagined_objective, fullgraph=True, dynamic=False, options=options)
            self._value_targets = torch.compile(lambda_value_targets, fullgraph=True, dynamic=False, options=options)

    def critic_value(self, obs):
        return self.critic.evaluate({"critic_obs": obs}).squeeze(-1)

    def critic_loss(self, obs, targets):
        return (self.critic_value(obs)-targets).square().mean()

    def terminal_observation(self, state, previous, default, reference, com, bodies):
        observation = self.task.observe(state, previous, default, reference, com, bodies, noisy=False)
        return observation.critic

    def terminal_critic_inputs(self, state, previous, default, reference, com, bodies):
        """Bound ray-query temporary memory without changing the rollout batch.

        These noise-free features are independent across environments. Keep
        every sample and its autograd graph; only query them in smaller groups.
        """
        width = 256
        if len(state) <= width:
            return self._terminal_observation(state,previous,default,reference,com,bodies)
        results = []
        for start in range(0,len(state),width):
            section = slice(start,start+width)
            results.append(self._terminal_observation(state[section],previous[section],
                default[section],{name:value[section] for name,value in reference.items()},com[section],
                tuple(value[section] for value in bodies)))
        return torch.cat(results,0)

    def imagine_step(self, state, previous, default, context, com, reference, relative, bodies):
        task = self.task
        obs = task.observe(state, previous, default, reference, com, bodies)
        if relative is None:
            relative = (obs.relative_position, obs.relative_orientation)
        action = self.actor.act_inference({"actor_obs": obs.actor_noisy})
        state = self.model(state, task.action_targets(action, default),
            task.world_terrain(state,reference["env_origin"],reference["frame"]), context)
        bodies = task.body_state(state, com)
        reward, _ = task.transition_terms(state, action, previous, default,
            reference, com, relative, bodies)
        errors = task.tracking_errors(state,reference,com,bodies=bodies,relative=relative)
        done = torch.sigmoid(self.model.termination_logits(errors))
        # Only the final critic observation participates in the actor objective.
        # Detaching intermediate critic features here lets AOTAutograd discard
        # their otherwise unused backward geometry; value fitting is detached.
        return state, action, bodies, obs.critic.detach(), reward, done

    def _value(self, obs):
        return self._critic_value(obs)*self.values.std+self.values.mean

    def tensor_rollout(self, batch):
        task = self.task
        state, previous = batch["state"], batch["previous_action"]
        default, context, com = (batch[k] for k in ("default_dof_pos", "context", "com_offsets"))
        sequence = task.reference_sequence(batch["frame"], batch["origins"], self.options.horizon)
        bodies = task.body_state(state, com)
        relative = (batch["relative_target_pos"], batch["relative_target_quat"])
        critic_inputs, rewards, dones = [], [], []
        for step in range(self.options.horizon):
            reference = {name: value[step] for name, value in sequence.items()}
            state, previous, bodies, obs, reward, done = self._imagine(
                state, previous, default, context, com, reference, relative, bodies)
            relative = None
            critic_inputs.append(obs)
            rewards.append(reward)
            dones.append(done)
        reference = {name: value[-1] for name, value in sequence.items()}
        critic_inputs.append(self.terminal_critic_inputs(state,previous,default,reference,com,bodies))
        return critic_inputs, rewards, dones

    def update(self, batch):
        o = self.options
        self.model.zero_grad(set_to_none=True)
        self.critic.zero_grad(set_to_none=True)
        with frozen_parameters(self.model, self.critic):
            critic_inputs, rewards, dones = self.tensor_rollout(batch)
            rewards, dones = torch.stack(rewards), torch.stack(dones)
            loss = -self._objective(rewards, dones, self._value(critic_inputs[-1]), o.gamma).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(self.actor.parameters(), 1.)
            nn.utils.clip_grad_value_(self.actor.parameters(), .1)
            require_finite(torch.isfinite(loss) & torch.isfinite(norm), "Non-finite imagined actor gradient")
            self.actor_optimizer.step()
        inputs = torch.stack(critic_inputs).detach()
        with torch.no_grad():
            values = self._value(inputs.flatten(0, 1)).view(inputs.shape[:2])
            targets = self._value_targets(rewards, dones, values, o.gamma, o.lam)
            if o.normalize_values:
                self.values.update(targets, o.value_ema)
                targets = ((targets-self.values.mean)/self.values.std).clamp(-20, 20)
            targets = targets.flatten()
        inputs = inputs[:-1].flatten(0, 1)
        for _ in range(o.critic_epochs):
            for indices in torch.randperm(len(inputs), device=inputs.device).chunk(o.critic_minibatches):
                value_loss = self._critic_loss(inputs[indices], targets[indices])
                self.critic_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.)
                require_finite(torch.isfinite(critic_norm) & torch.isfinite(value_loss),
                    "Non-finite imagined critic gradient")
                self.critic_optimizer.step()
        return {"actor_loss": float(loss.detach()), "critic_loss": float(value_loss.detach()),
                "actor_grad_norm": float(norm), "imagined_reward": float(rewards.detach().mean()),
                "imagined_failure_probability": float(dones.detach().mean())}

