from __future__ import annotations

import json
import random
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from holosoma.agents.modules.logging_utils import LoggingHelper
from hydra import compose, initialize_config_dir
from rsl_rl.modules import EmpiricalNormalization
from torch import nn
from wbt_training.supermimic.world_model.model import WorldModel as LegacyWorldModel
from wbt_training.utils.registry import RegistryResolver

from supermimic_refactor import train
from supermimic_refactor import trainer as training
from supermimic_refactor.imagination.learner import PolicyLearner
from supermimic_refactor.imagination.rollout import ImaginedTrace, _imagined_reference_goals, reference_goal
from supermimic_refactor.optimizer import Muon
from supermimic_refactor.policy.loss import lambda_value_targets
from supermimic_refactor.replay import Replay, Transition
from supermimic_refactor.utils.logging import MetricLogger
from supermimic_refactor.world_model import CANONICAL_STATE_DIM, NUM_JOINTS, PHP_STATE_DIM
from supermimic_refactor.world_model.geometry import canonical_state
from supermimic_refactor.world_model.loss import WorldModelLoss, world_model_rmse


def test_teacher_uses_native_wbt_with_all_five_registries(monkeypatch, tmp_path):
    scene_ids = torch.tensor([0, 1])
    directories = [tmp_path / name for name in (
        "motions-locomotion", "motions-low-step", "motions-high-step", "motions-low-climb-76", "motions-high-climb-76",
    )]

    def resolve(_, registry_name):
        assert [Path(path).name for path in registry_name.split(",")] == [path.name for path in directories]
        return [SimpleNamespace(directory=p) for p in directories]

    def build_scene(paths, _):
        assert paths == directories
        return None, None, scene_ids

    monkeypatch.setattr(RegistryResolver, "resolve", resolve)
    monkeypatch.setattr(train, "build_reference_scene", build_scene)
    monkeypatch.setattr(train, "prepare_reference_box_terrain", lambda experiment, **_: experiment)
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"output={tmp_path}", "train.seed=21", "holosoma.num_envs=4"])
    experiment, layout = train.build_experiment(cfg)
    assert layout is scene_ids
    assert experiment.training.num_envs == 4
    assert experiment.training.seed == 21
    assert not cfg.log.wandb.enabled
    groups = experiment.observation.groups
    assert set(groups) == {"supermimic", "supermimic_proprio"}
    assert set(groups["supermimic"].terms) == {"state", "applied_targets"}
    assert experiment.command.setup_terms["motion_command"].func.endswith(":MotionCommand")


def test_trainer_reads_policy_update_from_hydra(tmp_path):
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(cfg_dir), version_base="1.3"):
        cfg = compose(config_name="smoke", overrides=[f"output={tmp_path}", "policy.update.microbatch=8"])
    env = SimpleNamespace(device="cpu", num_envs=cfg.holosoma.num_envs)
    trainer = training.Trainer(cfg, env)
    assert trainer.cfg is cfg
    assert trainer.cfg.policy["update"].microbatch == 8
    trainer.counters["next_iteration"] = 3
    trainer.save()
    teacher = torch.load(tmp_path / "teacher.pt", weights_only=True)
    assert set(teacher) == {"format", "policy", "iteration", "config"}
    assert teacher["format"] == "supermimic-teacher-v1"
    assert teacher["iteration"] == 3
    assert teacher["config"]["policy"]["update"]["microbatch"] == 8
    torch.testing.assert_close(teacher["policy"], trainer.policy.state_dict())

    trainer.counters["next_iteration"] = 5
    trainer.restore(str(tmp_path / "last.pt"))
    assert trainer.counters["next_iteration"] == 3


def test_replay_wrap_preserves_physics_and_history_segments():
    replay = Replay(5, 2, seed=17)
    for frame in range(7):
        segment_start = torch.tensor([frame in (0, 4), frame in (0, 5)])
        state = torch.full((2, 1), float(frame))
        replay.append(Transition(
            state, state, state + 1, segment_start, scene_id=torch.tensor([31, 57]),
            proprio=state, reference_frame=state[:, 0].long(), reset_start=segment_start,
        ))
    saved = replay.get_rng_state()
    window = replay.sample_sequences(128, 2)
    assert window is not None
    env_ids = window["env_ids"]
    assert set(env_ids.tolist()) == {0, 1}
    assert (window["scene_id"][env_ids == 1] == 57).all()
    assert (window["state"][:, 1] == window["next_state"][:, 0]).all()
    assert not ((env_ids == 1) & (window["state"][:, 0, 0] == 4)).any()

    replay.set_rng_state(saved)
    for key, value in replay.sample_sequences(128, 2).items():
        torch.testing.assert_close(value, window[key])
    starts = replay.sample_starts(128, 4)
    history = starts["history"].squeeze(-1)
    assert (history[:, -1] == starts["reference_frame"]).all()
    assert (history[starts["env_ids"] == 1] >= 5).all()


def test_replay_validates_before_overwriting_a_slot():
    replay = Replay(1, 1)
    state = torch.ones(1, 2)
    frame = torch.zeros(1, dtype=torch.long)
    start = torch.ones(1, dtype=torch.bool)
    step = Transition(state, state, state + 1, start, frame, state, frame, start)
    replay.append(step)

    with pytest.raises(ValueError, match="reference_frame.*shape or dtype"):
        replay.append(replace(step, state=state * 2, reference_frame=frame.float()))
    with pytest.raises(RuntimeError, match="resets must start segments"):
        replay.append(replace(step, state=state * 2, segment_start=~start))

    sampled = replay.sample_sequences(1, 1)
    torch.testing.assert_close(sampled["state"][0], state)


def test_lambda_returns_stop_gradients():
    reward = torch.tensor([[2.], [3.]], requires_grad=True)
    done = torch.tensor([[0.], [.5]])
    value = torch.tensor([[0.], [8.], [4.]], requires_grad=True)
    returns = lambda_value_targets(reward, done, value, .5, .5)
    torch.testing.assert_close(returns, torch.tensor([[5.], [4.]]))
    assert not returns.requires_grad


def test_physical_loss_channels_and_gradient():
    reference = torch.zeros(1, 2, 71)
    reference[..., 6] = 1.
    pred = reference.clone()
    pred[0, 0, 0] = .01
    pred[0, 0, 6] = -1.  # Opposite quaternion sign represents the same rotation.
    pred[0, 1] = float("nan")
    pred.requires_grad_()
    total, terms = WorldModelLoss()(pred, reference, torch.tensor([[True, False]]))
    torch.testing.assert_close(total, torch.tensor(1 / 70))
    torch.testing.assert_close(terms["loss_root_orientation"], torch.tensor(0.))
    total.backward()
    expected = torch.zeros_like(pred)
    expected[0, 0, 0] = 2 / (.01 * 70)
    torch.testing.assert_close(pred.grad, expected)


def test_actor_critic_update_keeps_world_model_frozen():
    torch.manual_seed(7)
    actor, model, critic = nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 1)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=.01)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=.01)
    cfg = SimpleNamespace(gamma=.99, lam=.95, microbatch=2, critic_epochs=2,
                          critic_minibatches=2, cuda_graph=False)
    batch = {"state": torch.tensor([[1., 2.], [2., 4.], [3., 6.]]), "reference": {}}

    def rollout(chunk):
        state = chunk["state"]
        action = actor(state)
        next_state = model(state + action)
        return ImaginedTrace(torch.stack((state, next_state)), action[None], torch.stack((state, next_state)))

    def feedback(trace, _):
        reward = trace.states[1:].square().mean(-1)
        return reward, torch.zeros_like(reward)

    critic_calls = []
    handle = critic.register_forward_pre_hook(
        lambda _, args: critic_calls.append((args[0].ndim, torch.is_grad_enabled())),
    )
    before = [module.weight.detach().clone() for module in (actor, model, critic)]
    learner = PolicyLearner(
        cfg, rollout=rollout, feedback=feedback, critic=critic, actor=actor, world=model,
        optimizers=([actor_opt], [critic_opt]), max_step_reward=2.,
    )
    parts = learner(batch)
    handle.remove()
    assert critic_calls[:4] == [(2, True), (3, False)] * 2
    assert parts["actor_grad_norm"] > 0
    assert not torch.equal(actor.weight, before[0])
    assert torch.equal(model.weight, before[1])
    assert not torch.equal(critic.weight, before[2])


def test_remote_logging_does_not_advance_random_stream(tmp_path):
    random.seed(20)
    np.random.seed(20)
    torch.manual_seed(20)

    def draws():
        return random.random(), float(np.random.random()), float(torch.rand(()))

    expected = draws()
    random.seed(20)
    np.random.seed(20)
    torch.manual_seed(20)
    MetricLogger(tmp_path / "metrics.jsonl", remote_sink=lambda _: draws()).log({"loss": torch.tensor(1.)})
    assert draws() == expected


@pytest.mark.parametrize(("enabled", "failure"), [(False, None), (True, None), (True, "init"), (True, "log")])
def test_wandb_upload_is_optional_and_keeps_local_metrics(monkeypatch, tmp_path, enabled, failure):
    calls = []
    definitions = {}
    summary = {}

    def log(record, *, step, commit):
        assert commit
        calls.append(("log", step, record))
        torch.rand(())
        if failure == "log":
            raise RuntimeError("offline")

    def finish():
        calls.append(("finish",))
        torch.rand(())

    def init(**kwargs):
        calls.append(("init", kwargs["project"], kwargs["mode"]))
        torch.rand(())
        if failure == "init":
            raise RuntimeError("offline")
        return SimpleNamespace(log=log, finish=finish, summary=summary,
                               define_metric=lambda key, **kwargs: definitions.update({key: kwargs}))

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init, Settings=lambda **kwargs: kwargs))
    cfg = SimpleNamespace(enabled=enabled, project="php-supermimic")
    logger = MetricLogger(tmp_path / "metrics.jsonl")
    rng = torch.get_rng_state()
    with logger.wandb_upload(cfg):
        logger.add_scalar("WorldModel/loss", torch.tensor(1.), global_step=8)
        logger.log({"iteration": 8, "next_iteration": 9, "phase": "world_model", "environment_steps": 160})

    expected = {"iteration": 8, "WorldModel/loss": 1., "environment_steps": 160}
    assert json.loads(logger.path.read_text()) == expected | {
        "phase": "world_model", "next_iteration": 9,
    }
    assert torch.equal(torch.get_rng_state(), rng)
    assert logger.remote_sink is None
    expected_calls = [("init", "php-supermimic", "online")] if enabled else []
    if enabled and failure != "init":
        expected_calls.extend([("log", 8, expected), ("finish",)])
        assert definitions["WorldModel/loss"]["step_metric"] == "iteration"
        assert definitions["WorldModel/loss"]["summary"] == "copy"
        assert definitions["Perf/total_fps"]["hidden"]
        assert definitions["Perf/total_fps"]["summary"] == "copy"
        assert summary == {"training_iteration": 9, "training_phase": "world_model"}
    assert calls == expected_calls


def test_logger_uses_native_episode_returns_and_both_dashboard_names(tmp_path):
    logger = MetricLogger(tmp_path / "metrics.jsonl")
    helper = LoggingHelper(writer=logger, log_dir=tmp_path, num_envs=2, num_steps_per_env=2,
                           num_learning_iterations=10)
    trainer = training.Trainer.__new__(training.Trainer)
    trainer.logger, trainer.logging_helper = logger, helper
    trainer._record_environment_terms(torch.tensor([1., 2.]), torch.tensor([True, False]), {
        "episode": {"rew_action_rate_l2": torch.tensor([.5])},
        "to_log": {"motion/error_ref_pos": torch.tensor([1., 2.])},
    })
    trainer._record_environment_terms(torch.tensor([3., 4.]), torch.tensor([False, True]), {
        "episode": {"rew_action_rate_l2": torch.tensor([1.5])},
        "to_log": {"motion/error_ref_pos": torch.tensor([3., 4.])},
    })
    helper.collection_time, helper.learn_time = .2, .8
    trainer.control = SimpleNamespace(dt=.02)
    trainer.device, trainer.replay = torch.device("cpu"), []
    trainer.cfg = SimpleNamespace(train=SimpleNamespace(wm_only_iterations=0))
    trainer.counters = {"next_iteration": 1, "real_env_steps": 4}
    trainer._log_iteration(0, 2, True, {
        "Loss": {"reference_actor_loss": -2.},
        "WorldModel": {"loss": .1},
    }, {})
    row = json.loads(logger.path.read_text())
    assert row["Train/mean_reward"] == 3.5
    assert row["Train/mean_episode_length_seconds"] == .03
    assert row["Train/mean_episode_length"] == 1.5
    assert row["Tracking/error_ref_pos_m"] == row["Env/motion/error_ref_pos"] == 2.5
    assert row["Reward/rew_action_rate_l2"] == row["Episode/rew_action_rate_l2"] == 1.
    assert row["Runtime/collection_time_seconds"] == row["Perf/collection_time"] == .2
    assert row["Runtime/learning_time_seconds"] == row["Perf/learning_time"] == .8
    assert row["Runtime/total_fps"] == row["Perf/total_fps"] == 3
    assert row["Loss/reference_actor_loss"] == -2.


def test_world_rmse_matches_legacy_physical_channels():
    rng = torch.Generator().manual_seed(23)
    pred = torch.randn(3, 4, 71, generator=rng, requires_grad=True)
    ref = torch.randn(3, 4, 71, generator=rng)
    legacy = LegacyWorldModel.physical_state_error(None, pred, ref)
    measured = world_model_rmse(pred, ref)
    for name, values in zip(measured, legacy.split((3, 3, 3, 3, 29, 29), -1), strict=True):
        torch.testing.assert_close(measured[name], values.square().mean().sqrt())
        assert not measured[name].requires_grad


def test_collect_uses_raw_world_positions_and_aligned_reset_successors(monkeypatch):
    def pose(*positions):
        state = torch.zeros(3, 71)
        state[:, 0] = torch.tensor(positions)
        state[:, 6] = 1.
        return state

    instance = training.Trainer.__new__(training.Trainer)
    instance.logging_helper = None
    instance.device = torch.device("cpu")
    instance.motion_command = SimpleNamespace(
        time_steps=torch.tensor([0, 0, 1]), motion_end_reset=torch.zeros(3, dtype=torch.bool),
    )
    proprio = torch.arange(3.)[:, None].expand(3, 93)
    next_proprio = proprio + 10.
    instance.proprio = proprio
    instance._physics_hook = SimpleNamespace(enable=lambda: None, disable=lambda: None)
    instance._previous_step = instance._frame_end_snapshot = None
    instance._real_actions = lambda: torch.zeros(3, 29)
    instance.frame_scene_ids = torch.tensor([4, 4, 9])
    target = torch.ones(3, 29)
    env = instance.env = SimpleNamespace(
        dr_episode_count=torch.zeros(3, dtype=torch.long), episode_length_buf=torch.tensor([5, 4, 3]),
        raw=pose(400, 500, 600), target=target,
    )
    monkeypatch.setattr(training, "physical_state", lambda env: env.raw.clone())
    monkeypatch.setattr(training, "applied_targets", lambda env: env.target.clone())

    def step(_):
        env.raw = pose(401, 511, 601)
        env.target = target * torch.tensor([[2.], [3.], [2.]])
        instance._capture_frame_end()
        done = torch.tensor([False, True, False])
        instance.motion_command.motion_end_reset[:] = torch.tensor([False, False, True])
        instance.motion_command.time_steps[:] = torch.tensor([1, 2, 2])
        extras = {"final_observations": {"supermimic": {"state": pose(401, 501, 611), "applied_targets": target * 2}}}
        env.raw = pose(401, 701, 801)
        env.target = target * torch.tensor([[2.], [3.], [4.]])
        env.dr_episode_count += done
        env.episode_length_buf += 1
        env.episode_length_buf[done] = 0
        observations = {"supermimic": {"state": pose(100, 100, 100)}, "supermimic_proprio": next_proprio}
        return observations, torch.zeros(3), done, extras

    env.step = step
    transition, _ = instance.collect()
    torch.testing.assert_close(transition.state[:, 0], torch.tensor([400., 500., 600.]))
    torch.testing.assert_close(transition.next_state[:, 0], torch.tensor([401., 501., 601.]))
    torch.testing.assert_close(transition.applied_targets, target * 2)
    torch.testing.assert_close(transition.scene_id, torch.tensor([4, 4, 4]))
    torch.testing.assert_close(instance.history, proprio[:, None].expand(-1, 10, -1))
    torch.testing.assert_close(transition.proprio, proprio)
    torch.testing.assert_close(instance.proprio, next_proprio)
    transition, _ = instance.collect()
    assert transition.segment_start.tolist() == [False, True, True]
    assert transition.reset_start.tolist() == [False, True, True]
    torch.testing.assert_close(transition.scene_id, torch.tensor([4, 9, 9]))
    torch.testing.assert_close(instance.history[0, :-1], proprio[0].expand(9, -1))
    torch.testing.assert_close(instance.history[:, -1], next_proprio)
    torch.testing.assert_close(instance.history[1:], next_proprio[1:, None].expand(-1, 10, -1))


def test_collection_batch_updates_each_normalizer_and_refreshes_statistics_once(monkeypatch):
    trainer = training.Trainer.__new__(training.Trainer)
    trainer.env = SimpleNamespace(num_envs=2)
    trainer.counters = {"real_env_steps": 0}
    trainer.replay = Replay(4, trainer.env.num_envs)
    trainer.normalizers = {"state": EmpiricalNormalization(CANONICAL_STATE_DIM),
                           "target": EmpiricalNormalization(NUM_JOINTS)}
    trainer.statistics = {f"{name}_{stat}": torch.full_like(normalizer.mean, initial)
                          for name, normalizer in trainer.normalizers.items()
                          for stat, initial in (("mean", 0.), ("std", 1.))}
    statistics = trainer.statistics.copy()

    transitions = []
    flags = torch.zeros(2, dtype=torch.bool)
    ids = torch.zeros(2, dtype=torch.long)
    for value in (0., 2.):
        state = torch.zeros(2, PHP_STATE_DIM)
        state[:, 2], state[:, 6] = value, 1.
        target = torch.full((2, NUM_JOINTS), value)
        transitions.append(Transition(state, target, state, flags, ids, target, ids, flags))
    terms = [{"step": 0}, {"step": 1}]
    results = iter(zip(transitions, terms, strict=True))
    trainer.collect = lambda: next(results)
    refresh = trainer._refresh_normalization
    refreshed_at = []

    def refresh_and_record():
        refreshed_at.append(len(trainer.replay))
        refresh()

    monkeypatch.setattr(trainer, "_refresh_normalization", refresh_and_record)
    assert trainer.record_transitions(0) == []
    assert trainer.record_transitions(2) == terms
    assert refreshed_at == [2] and trainer.counters["real_env_steps"] == 4
    for name, observations in {
        "state": canonical_state(torch.cat([transition.state for transition in transitions])),
        "target": torch.cat([transition.applied_targets for transition in transitions]),
    }.items():
        normalizer = trainer.normalizers[name]
        assert normalizer.count == 4
        assert trainer.statistics[f"{name}_mean"] is statistics[f"{name}_mean"]
        assert trainer.statistics[f"{name}_std"] is statistics[f"{name}_std"]
        torch.testing.assert_close(trainer.statistics[f"{name}_mean"], observations.mean(0))
        torch.testing.assert_close(trainer.statistics[f"{name}_std"], observations.std(0, unbiased=False) + normalizer.eps)


def test_policy_batch_fills_only_complete_reference_windows():
    trainer = training.Trainer.__new__(training.Trainer)
    trainer.device = torch.device("cpu")
    trainer.cfg = SimpleNamespace(policy=SimpleNamespace(batch_size=3, horizon=2))
    trainer.clip_ends = torch.tensor([4, 9])
    trainer.origins = torch.zeros(3, 3)
    trainer.context = torch.arange(3.)[:, None]
    trainer.default_joint_pos = torch.zeros(3, 29)
    trainer.com_offsets = torch.zeros(3, 1, 3)
    trainer._reference = lambda frames, _: {"frame": frames}
    starts = dict(state=torch.zeros(3, 71), env_ids=torch.arange(3), reference_frame=torch.tensor([1, 7, 0]),
                  history=torch.zeros(3, 10, 93), scene_id=torch.tensor([1, 2, 3]))

    batch = trainer._policy_batch(starts)
    assert batch["state"].shape == (3, 71)
    assert set(batch["context"].flatten().tolist()) == {0., 2.}
    frames = batch["reference"]["frame"]
    torch.testing.assert_close(frames[1:] - frames[:-1], torch.ones(2, 3, dtype=torch.long))
    assert (frames[-1] < 4).all()

    trainer.cfg.policy.batch_size = 1
    assert trainer._policy_batch(starts)["state"].shape == (1, 71)
    trainer._reference = lambda frames, _: {"frame": frames[:-1]}
    with pytest.raises(ValueError, match="each reference tensor must have shape"):
        trainer._policy_batch(starts)

    starts["reference_frame"][:] = 7
    assert trainer._policy_batch(starts) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
@pytest.mark.parametrize("warm_start", [False, True], ids=["cold", "restored"])
def test_policy_cuda_graph_matches_eager(warm_start):
    torch.manual_seed(40)
    state = torch.tensor([[.1, .2], [.2, .4]], device="cuda")

    def make_batch(step):
        return {"state": state + step * .1, "reference": {
            "joint_pos": torch.stack((state, -.5 * state)) + step * .2,
            "joint_vel": torch.stack((-state, state)) - step * .15,
        }}

    def build(cuda_graph):
        cfg = SimpleNamespace(gamma=.99, lam=.95, microbatch=2, critic_epochs=2,
                              critic_minibatches=2, cuda_graph=cuda_graph)
        actor, world, critic = nn.Linear(2, 2).cuda(), nn.Linear(2, 2).cuda(), nn.Linear(2, 1).cuda()
        optimizers = tuple([
            torch.optim.Adam([module.bias], lr=torch.tensor(.01, device=state.device), fused=True, capturable=True),
            Muon([module.weight], lr=.01),
        ] for module in (actor, critic))

        def rollout(chunk):
            s = chunk["state"]
            action = actor(s + chunk["reference"]["joint_pos"][0])
            successor = world(s + action) + torch.rand_like(s) * .01
            return ImaginedTrace(torch.stack((s, successor)), action[None], torch.stack((s, successor)))

        def feedback(trace, chunk):
            reward = -(trace.states[1:] - chunk["reference"]["joint_vel"][:1]).square().mean(-1)
            return reward, torch.zeros_like(reward)

        learner = PolicyLearner(cfg, rollout=rollout, feedback=feedback, critic=critic, actor=actor, world=world,
                                optimizers=optimizers, max_step_reward=4.)
        return learner, (actor, world, critic), [opt for group in optimizers for opt in group]

    eager, source_modules, source_opts = build(cuda_graph=False)
    graph, captured_modules, captured_opts = build(cuda_graph=True)
    if warm_start:
        eager(make_batch(-1))
    for source, destination in zip(source_modules, captured_modules, strict=True):
        destination.load_state_dict(source.state_dict())
    for source, destination in zip(source_opts, captured_opts, strict=True):
        destination.load_state_dict(deepcopy(source.state_dict()))

    for step in range(3):
        batch = make_batch(step)
        rng = torch.cuda.get_rng_state()
        expected = eager(batch)
        after_eager = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(rng)
        actual = graph(batch)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(torch.cuda.get_rng_state(), after_eager)
        for source, destination in zip(source_modules, captured_modules, strict=True):
            torch.testing.assert_close(destination.state_dict(), source.state_dict())
            for source_param, captured_param in zip(source.parameters(), destination.parameters(), strict=True):
                torch.testing.assert_close(captured_param.grad, source_param.grad)
        for source, destination in zip(source_opts, captured_opts, strict=True):
            torch.testing.assert_close(destination.state_dict(), source.state_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Hot-path compile targets CUDA")
def test_compiled_mimic_goal_preserves_values_gradients_and_noise():
    torch.manual_seed(87)
    device = torch.device("cuda")
    start_pos = torch.randn(4, 3, device=device, requires_grad=True)
    start_quat = torch.randn(4, 4, device=device, requires_grad=True)
    ref = {"ref_pos_w": torch.randn(4, 3, device=device), "ref_quat_w": torch.randn(4, 4, device=device),
           "joint_pos": torch.randn(4, 29, device=device), "joint_vel": torch.randn(4, 29, device=device)}
    rng = torch.cuda.get_rng_state()
    value = reference_goal(ref, start_pos, start_quat, noisy=False)
    target = reference_goal(ref, start_pos, start_quat, noisy=True)
    after_eager = torch.cuda.get_rng_state()
    grad = torch.autograd.grad(target.square().sum(), (start_pos, start_quat))

    torch.cuda.set_rng_state(rng)
    compiled, compiled_value = _imagined_reference_goals(ref, start_pos, start_quat)
    compiled_grad = torch.autograd.grad(compiled.square().sum(), (start_pos, start_quat))
    torch.testing.assert_close(compiled, target)
    torch.testing.assert_close(compiled_value, value)
    torch.testing.assert_close(compiled_grad, grad)
    torch.testing.assert_close(torch.cuda.get_rng_state(), after_eager)
    assert not compiled_value.requires_grad
