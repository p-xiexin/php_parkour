"""Visual G1 model, probe features and dual-encoder supervision."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config
from torch import nn
from wbt_training.config_values.experiment import g1_wbt_terrain_ref_pelvis as preset

from supermimic.g1.body import TERRAIN_PROBES
from supermimic.geom import build_tree
from supermimic.models.visual.loss import visual_policy_loss
from supermimic.models.visual.model import G1VisualModel
from supermimic.models.visual.networks import VisualActor, VisualCritic, VisualWorldModel
from supermimic.models.visual.observation import Context, SensorHistory, VisualInputs
from supermimic.optimizer import build_optimizers
from thirdparty.supermimic import MimicModel, PolicyBatch, SuperMimic
from thirdparty.supermimic.losses import policy_loss


def test_48_probes_keep_the_official_body_order_and_asymmetry():
    points = [(name, sphere) for name, rows in TERRAIN_PROBES for sphere in rows]
    assert len(points) == 48
    assert points[10] == ("left_ankle_roll_link", (.05, -.027, -.025, .01))
    assert points[25] == ("right_ankle_roll_link", (.05, -.026, -.025, .01))
    assert points[40][1] == points[47][1] == (.051, -.003, 0., .04)


def test_visual_model_shares_differentiable_probes_and_uses_nominal_targets(visual_cfg, monkeypatch):
    _, urdf = get_urdf_text_from_robot_config(preset.robot)
    command = SimpleNamespace(
        motion_cfg=preset.command.setup_terms["motion_command"].params["motion_config"],
        tree=build_tree(urdf, preset.robot.dof_names, "cpu"),
    )
    env = SimpleNamespace(
        device="cpu", dt=.02, action_scales=torch.full((29,), .25), default_dof_pos_base=torch.full((1, 29), .02),
        simulator=SimpleNamespace(simulator_config=preset.simulator.config),
        command_manager=SimpleNamespace(get_state=lambda _: command),
    )
    scene = SimpleNamespace(boxes=torch.empty(1, 0, 10), direction=torch.eye(15))
    goal = torch.randn(2, 670)
    monkeypatch.setattr("supermimic.models.visual.observation.tracker_targets", lambda *_: None)
    monkeypatch.setattr("supermimic.models.visual.model.tracker_goal", lambda *_: goal)
    model = G1VisualModel(visual_cfg.model, env, scene)
    assert model.boxes is model.vision.camera.boxes
    model.vision.camera = lambda *_: torch.zeros(1, 58, 87)
    model.vision.noise.zero_()

    state = torch.zeros(2, 71)
    state[:, 2], state[:, 6], state[:, 12] = .85, 1., 1.
    state.requires_grad_()
    previous = torch.full((2, 29), .1)
    history = SensorHistory(torch.zeros(2, 9, 93), torch.zeros(1, 4, 71), torch.zeros(1, 7))
    physics = torch.randn(2, 33)
    context = Context(torch.zeros(2, 3), torch.zeros(2, dtype=torch.long), physics, torch.arange(2))
    observe = torch.compile(model.observe, backend="eager", fullgraph=True)
    frame = observe(state, (previous, history), context)
    assert frame.bodies[0].shape == (2, 14, 3) and frame.obs_v.shape == (2, 963)
    # With zero joint velocity, every link origin follows the pelvis rotation.
    r = frame.bodies[0] - state[:, None, :3]
    torch.testing.assert_close(frame.bodies[2], torch.linalg.cross(state[:, None, 10:13], r))
    torch.testing.assert_close(frame.obs_v[:, 68:738], goal)
    torch.testing.assert_close(frame.obs_v[:, 738:771], physics)
    torch.testing.assert_close(frame.obs_v[:, 771:], frame.terrain)
    assert frame.terrain[:, 0].eq(1.).all() and not frame.terrain[:, 48:51].any()
    step = model.act(frame)
    assert step.auxiliary.requires_grad and step.memory[0] is step.action
    torch.testing.assert_close(step.memory[1].proprio[:, -1, -29:], previous)
    torch.testing.assert_close(step.memory[1].proprio[:, -1, 6:35], torch.full((2, 29), -.02))
    torch.testing.assert_close(step.control.targets, .02 + .25 * step.action)
    assert step.control.terrain is frame.terrain

    # Replay recomputes the query at the same pose. The bootstrap and recurrent
    # dynamics must both differentiate through that exact set of features.
    pred, _ = model.transition(state, step.control, context)
    replay_pred, _ = model.transition(state, step.control.targets.detach(), context)
    torch.testing.assert_close(pred, replay_pred)
    for y in (model.critic(frame.obs_v), pred):
        grad, = torch.autograd.grad(y.sum(), frame.terrain, retain_graph=True)
        assert torch.isfinite(grad).all() and grad.norm() > 0
    grad, = torch.autograd.grad(frame.terrain[:, :48].sum(), state)
    assert grad[:, 2].min() > 0 and grad[:, 13:42].norm() > 0

    # A 90-degree roll puts the pelvis probe at root height and world up along body +Y.
    pose = state.detach().clone()
    pose[:, 2] = torch.tensor([.195, .02])
    pose[:, 3:7] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
    _, terrain = model._geometry(pose.requires_grad_(), context)
    torch.testing.assert_close(terrain[:, 0], torch.tensor([.5, -.2]))
    torch.testing.assert_close(terrain[:, 48:51], torch.tensor([[0., .5, 0.], [0., 1., 0.]]))
    grad, = torch.autograd.grad(terrain[:, 0].sum(), pose)
    torch.testing.assert_close(grad[:, 2], torch.full((2,), 4.))


def test_muon_only_owns_hidden_weights_of_the_selected_mlps():
    actor, critic, wm = VisualActor(), VisualCritic(), VisualWorldModel()
    model = SimpleNamespace(actor=actor, critic=critic, wm=wm)
    # An unrelated projection must stay on Adam even if it contains hidden layers.
    for module in (actor, critic, wm):
        module.projection = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2))
    optimizers, _ = build_optimizers(model, 2e-4, (actor.tracker, actor.vision_head, actor.decoder))
    for name, module, mlps in (
        ("actor", actor, (actor.tracker, actor.vision_head, actor.decoder)),
        ("critic", critic, (critic.network,)),
        ("world_model", wm, (wm.dynamics,)),
    ):
        adam, muon = optimizers[name]
        hidden = {layer.weight for mlp in mlps for layer in mlp[1:-1] if isinstance(layer, nn.Linear)}
        assert set(muon.param_groups[0]["params"]) == hidden
        assert set(adam.param_groups[0]["params"]) == set(module.parameters()) - hidden


def test_vision_deploys_without_motion_and_matches_the_joint_policy():
    actor = VisualActor()
    history, goal = torch.randn(5, 10, 93), torch.randn(5, 670)
    depth, direction = torch.rand(3, 58, 87), torch.eye(15)[:3]
    actor.update_stats(history[:, -1], goal[:2])
    torch.testing.assert_close(actor.proprio_normalizer._mean[0], history[:, -1].mean(0))
    torch.testing.assert_close(actor.goal_normalizer._mean[0], goal[:2].mean(0))

    actor.eval()
    with torch.no_grad():
        action, bc = actor(history, goal, depth, direction)
        assert action.shape == (5, 29) and bc == 0
        torch.testing.assert_close(action[2:], actor.vision(history[2:], depth, direction))
        goal[2:] = torch.nan  # The visual command is independent of the tracker's privileged targets.
        changed, _ = actor(history, goal, depth.flip(0), direction)
        torch.testing.assert_close(changed[:2], action[:2])
        torch.testing.assert_close(changed[2:], actor.vision(history[2:], depth.flip(0), direction))


def test_latent_bc_uses_the_same_states_but_updates_only_the_visual_encoder():
    actor = VisualActor()
    history = torch.randn(5, 10, 93, requires_grad=True)
    goal = torch.randn(5, 670, requires_grad=True)
    depth = torch.rand(3, 58, 87, requires_grad=True)
    direction = torch.eye(15)[:3].requires_grad_()
    action, bc = actor(history, goal, depth, direction)
    with torch.no_grad():
        target = actor.tracker(actor.goal_normalizer(goal[2:])).tanh()
        features = actor.cnn(depth[:, None])
        history_norm = actor.proprio_normalizer(history[2:]).flatten(1)
        z = actor.vision_head(torch.cat((features, direction, history_norm), -1)).tanh()
        torch.testing.assert_close(bc, (z - target).square().mean() * 3 / 5)

    bc.backward(retain_graph=True)
    assert history.grad is goal.grad is depth.grad is direction.grad is None
    assert all(p.grad is None for net in (actor.tracker, actor.decoder) for p in net.parameters())
    assert actor.cnn[0].weight.grad.norm() > 0 and actor.vision_head[0].weight.grad.norm() > 0

    actor.zero_grad(set_to_none=True)
    action.square().sum().backward()
    assert depth.grad is direction.grad is None
    assert history.grad[:2].norm() > 0 and history.grad[2:].norm() > 0
    assert goal.grad[:2].norm() > 0 and not goal.grad[2:].any()
    for net in (actor.tracker, actor.decoder, actor.cnn, actor.vision_head):
        assert net[0].weight.grad.norm() > 0


def test_sensor_history_delays_only_depth_and_repeats_one_observation_on_restart(monkeypatch):
    # A probe returns the pelvis X at the camera time, one image per visual row.
    vision = VisualInputs.__new__(VisualInputs)
    vision.share, vision.min_lag, vision.max_lag = .5, 3, 3
    vision.goals, vision.direction, vision.noise = None, torch.eye(15), torch.full((93,), .01)
    vision.camera = lambda state, *_: state[:, :1]
    monkeypatch.setattr("supermimic.models.visual.observation.tracker_goal", lambda *args: torch.zeros(4, 670))
    actor = Mock(return_value=(torch.zeros(4, 29), torch.zeros(())))
    context = SimpleNamespace(env_origin=torch.zeros(4, 3), scene_id=torch.zeros(4, dtype=torch.long))
    state = torch.zeros(4, 71)
    state[:, 6] = 1.
    memory = None
    for frame in range(6):
        state = state.clone()
        state[:, 0] = frame
        context.reference_frame = torch.full((4,), frame)
        if frame == 5:
            before = memory.camera_noise.clone()
            memory = memory._replace(restart=torch.tensor([False, False, False, True]))
        sensor = vision.proprioception(state, torch.zeros(4, 29), torch.zeros(4, 29))
        _, memory, _ = vision.act(actor, state, sensor, context, memory, collect=True)
        history, _, image, command = actor.call_args.args
        torch.testing.assert_close(command, torch.eye(15)[frame].expand(2, -1))
        assert image[0, 0] == max(0, frame - 3)
    assert image[1, 0] == 5
    torch.testing.assert_close(history[-1], history[-1, :1].expand(10, -1))
    torch.testing.assert_close(before[0], memory.camera_noise[0])
    assert not torch.equal(before[1], memory.camera_noise[1])
    assert actor.update_stats.call_count == 6
    assert actor.update_stats.call_args.args[1].shape == (2, 670)


def test_warm_start_noises_clean_replay_once_per_real_frame():
    vision = VisualInputs.__new__(VisualInputs)
    vision.share, vision.min_lag, vision.max_lag, vision.noise = .5, 3, 4, torch.ones(93) * .01
    vision.camera = Mock(return_value=torch.zeros(1, 58, 87))
    clean = torch.arange(9.).view(1, 9, 1).expand(2, 9, 93).clone()
    clean[1] = 9.  # All nine slots are padded copies of the current frame.
    starts = {"past_states": clean[..., :71], "past_proprio": clean,
              "padding": torch.arange(9)[None] < torch.tensor([[3], [9]])}
    history = vision.warm_start(starts)
    torch.testing.assert_close(history.proprio[0, :3], history.proprio[0, 3].expand(3, -1))
    assert (history.proprio[0, 3:] - clean[0, 3:]).abs().max() <= .011
    assert not torch.equal(history.proprio[0, 3:], clean[0, 3:])
    torch.testing.assert_close(history.states, clean[1:, -4:, :71])

    actor = Mock(training=True, return_value=(torch.zeros(2, 29), torch.zeros(())))
    context = Context(torch.zeros(2, 3), torch.zeros(2, dtype=torch.long), None, torch.zeros(2, dtype=torch.long))
    sensor = torch.full((2, 93), 9.)
    _, following, _ = vision.act(actor, sensor[:, :71], sensor, context, history,
                                 goal=torch.zeros(2, 670), direction=torch.eye(15)[:1])
    inputs = actor.call_args.args[0]
    torch.testing.assert_close(inputs[0, :-1], history.proprio[0])
    torch.testing.assert_close(inputs[1], inputs[1, -1:].expand(10, -1))
    assert not torch.equal(inputs[1, -1], sensor[1])
    assert following.restart is None and following.camera_noise is history.camera_noise


def test_visual_evaluation_uses_direction_override_and_only_depth_noise():
    vision = VisualInputs.__new__(VisualInputs)
    vision.share, vision.min_lag, vision.max_lag = 0., 3, 4
    vision.camera = Mock(return_value=torch.ones(2, 58, 87))
    actor = Mock(training=False)
    state, previous = torch.zeros(2, 71), torch.zeros(2, 29)
    state[:, 6] = 1.
    context = Context(state[:, :3], torch.zeros(2, dtype=torch.long), None, torch.arange(2))
    sensor = vision.proprioception(state, previous, torch.full_like(previous, .02))
    command = torch.eye(15)[:2]
    action, history, bc = vision.act(actor, state, sensor, context, None, direction=command)
    assert action is actor.vision.return_value and bc is None
    assert actor.vision.call_args.args[-1] is command and not actor.called
    assert vision.camera.call_args.args[-1] is history.camera_noise
    torch.testing.assert_close(history.proprio[..., 6:35], torch.full((2, 9, 29), -.02))


def test_bc_is_summed_separately_from_discounted_tracking_returns():
    returns = torch.tensor([1., 3., 5., 7.], requires_grad=True)
    errors = torch.tensor([1., 2., 3.], requires_grad=True)
    total, terms = visual_policy_loss(returns, errors, weight=.1, tracker_share=.5)
    assert terms["Imagine/tracker_return"] == 2
    assert terms["Imagine/vision_return"] == 6
    assert terms["Loss/LatentBC"] == 6
    torch.testing.assert_close(total, torch.tensor(-3.4))
    total.backward()
    torch.testing.assert_close(returns.grad, torch.full_like(returns, -.25))
    torch.testing.assert_close(errors.grad, torch.full_like(errors, .1))


@pytest.mark.parametrize("supervised", [False, True])
def test_actor_loss_receives_time_major_supervision_without_changing_critic_targets(supervised):
    class FrameCounter(MimicModel):
        def observe(self, state, memory, context):
            return SimpleNamespace(obs_pi=state, obs_v=state)

        def act(self, frame):
            step = super().act(frame)
            return step._replace(auxiliary=step.action.mean()) if supervised else step

        def transition(self, state, control, context):
            return state + 1, control

    def actor_loss(J, auxiliary):
        torch.testing.assert_close(J, torch.full((2,), 2.75))
        if supervised:
            torch.testing.assert_close(auxiliary, torch.tensor([1., 2.]))
            return visual_policy_loss(J, auxiliary, weight=.1, tracker_share=.5)
        assert auxiliary is None
        return policy_loss(J, auxiliary)

    # J = 1 + 0.5 * 2 + 0.25 * 3. Auxiliary terms 1 and 2 carry no discount.
    actor = nn.Linear(1, 1, bias=False)
    nn.init.ones_(actor.weight)
    model = FrameCounter(actor, nn.Identity(), nn.Identity())
    optimizer = torch.optim.SGD(actor.parameters(), lr=0.)
    algo = SuperMimic(model, lambda _, action, __: (action[:, 0], torch.zeros(2)), {"actor": optimizer},
                      horizon=2, gamma=.5, lam=1., actor_loss=actor_loss, max_grad_norm=10., actor_clip_value=None)
    _, _, targets = algo._update_actor(PolicyBatch(torch.ones(2, 1)))
    torch.testing.assert_close(targets, torch.tensor([[2.75, 2.75], [3.5, 3.5]]))
    assert not targets.requires_grad
    assert actor.weight.grad.item() == pytest.approx(-1.7 if supervised else -2.)
