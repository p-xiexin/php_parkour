"""Integration sketch. Replace my_project imports with your project's functions."""

from hydra.utils import instantiate

from my_project.losses import actor_loss, critic_loss, wm_loss
from my_project.task import feedback, integrate, make_frame, to_control
from thirdparty.supermimic import ActorStep, MimicModel, PolicyBatch, WorldModelBatch


class ProjectModel(MimicModel):
    def observe(self, state, memory, context):
        # Include obs_pi, memory, obs_v and any features needed by feedback.
        # The inherited evaluate(obs_v) calls self.critic(obs_v).
        return make_frame(state, memory, context)

    def act(self, frame) -> ActorStep:
        action, memory = self.actor(frame.obs_pi, frame.memory)
        return ActorStep(action, to_control(action), memory)

    def transition(self, state, control, context):
        # Supervise the prediction and propagate the integrated state.
        prediction = self.wm(state, control, context)
        return integrate(state, prediction), prediction


def build_algorithm(cfg, actor, critic, wm, optimizers):
    """Bind optimizers keyed by world_model, actor and critic once before training."""
    model = ProjectModel(actor=actor, critic=critic, wm=wm)
    return instantiate(
        cfg.supermimic,
        model=model,
        optimizers=optimizers,
        feedback=feedback,  # (frame, action, next_frame) -> reward, done
        wm_loss=wm_loss,  # (prediction, batch) -> scalar
        actor_loss=actor_loss,  # (J, auxiliary) -> scalar or (total, terms)
        critic_loss=critic_loss,  # (value, target) -> scalar
    )


def train_step(algo, sampler):
    """Keep the sampling strategy and update schedule in the project runner."""
    # Continuous replay windows with applied controls and targets [K,B,...].
    windows: WorldModelBatch = sampler.sample_windows()
    wm_metrics = algo.update_world_model(windows)

    # Independent starts with initial memory and H+1 known contexts if needed.
    starts: PolicyBatch = sampler.sample_starts(horizon=algo.horizon)
    policy_metrics = algo.update_policy(starts)
    return wm_metrics | policy_metrics
