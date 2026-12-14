"""CPU checks for PHP's integration with the Holosoma compatibility branch."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from holosoma.agents.distillation_ppo.distillation_ppo import DistillationPPO
from holosoma.agents.modules.logging_utils import LoggingHelper
from holosoma.agents.ppo.ppo import PPO
from holosoma.config_types.algo import (
    DistillationConfig,
    DistillationPPOConfig,
    StudentTeacherModuleConfig,
)
from holosoma.config_types.observation import (
    ObservationManagerCfg,
    ObsGroupCfg,
    ObsTermCfg,
)
from holosoma.config_values.algo import ppo
from holosoma.managers.observation.manager import ObservationManager
from holosoma.managers.randomization.terms.locomotion import PushRandomizerState
from holosoma.managers.utils import resolve_callable
from holosoma.utils.sampler import STAGE_SETUP, TermSampler
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from wbt_training.config_values.terrain import (
    g1_29dof_wbt_terrain_termination,
    wbt_terrain_randomization,
)
from wbt_training.utils.student_teacher import PhpDistillation, PhpDistillationPPO


def _write_rank_logs(rank, root, world_size, separate_log_dir):
    env = SimpleNamespace(
        num_envs=1,
        reset_all=lambda: None,
        robot_config=SimpleNamespace(actions_dim=1),
        observation_manager=SimpleNamespace(
            get_obs_dims=lambda: {"actor_obs": 2, "critic_obs": 2},
            cfg=SimpleNamespace(
                groups={
                    name: SimpleNamespace(history_length=1)
                    for name in ("actor_obs", "critic_obs")
                }
            ),
        ),
    )
    ranks = (
        {"global_rank": rank, "local_rank": rank, "world_size": world_size}
        if world_size > 1
        else None
    )
    for algo_cls, config in (
        (PPO, ppo.config),
        (
            PhpDistillationPPO,
            DistillationPPOConfig(module=StudentTeacherModuleConfig()),
        ),
        (PhpDistillation, DistillationConfig(module=StudentTeacherModuleConfig())),
    ):
        log_dir = root / algo_cls.__name__
        tensorboard_dir = root / "tensorboard" / algo_cls.__name__ if separate_log_dir else log_dir
        if separate_log_dir:
            os.environ["TENSORBOARD_LOG_DIR"] = str(tensorboard_dir)
        else:
            os.environ.pop("TENSORBOARD_LOG_DIR", None)
        algo = algo_cls(env, config, log_dir, device="cpu", multi_gpu_cfg=ranks)
        try:
            assert str(algo.log_dir) == str(log_dir)
            assert algo.logging_helper.log_dir == str(log_dir)
            assert (algo.writer is not None) == (rank == 0)
            if rank == 0:
                reader = EventAccumulator(str(tensorboard_dir))
            for step in range(2):
                algo.logging_helper._logging_to_writer(
                    step, {"loss": float(rank + step)}, {}, {}, 1, {}
                )
                if rank == 0:
                    algo.writer.flush()
                    reader.Reload()
                    assert [e.step for e in reader.Scalars("Loss/loss")] == list(
                        range(step + 1)
                    )
        finally:
            if algo.writer is not None:
                algo.writer.close()


@pytest.mark.parametrize("world_size", [1, 4])
@pytest.mark.parametrize("separate_log_dir", [False, True])
def test_tensorboard_only_main_process_creates_event_files(tmp_path, world_size, separate_log_dir):
    torch.multiprocessing.start_processes(
        _write_rank_logs,
        args=(tmp_path, world_size, separate_log_dir),
        nprocs=world_size,
        start_method="spawn",
    )
    for algo_cls in (PPO, PhpDistillationPPO, PhpDistillation):
        log_dir = tmp_path / algo_cls.__name__
        tensorboard_dir = tmp_path / "tensorboard" / algo_cls.__name__ if separate_log_dir else log_dir
        if separate_log_dir:
            assert not list(log_dir.glob("events.out.tfevents*"))
        assert len(list(tensorboard_dir.glob("events.out.tfevents*"))) == 1
        reader = EventAccumulator(str(tensorboard_dir)).Reload()
        assert [e.value for e in reader.Scalars("Loss/loss")] == [0.0, 1.0]


def observation(env, name):
    return env.observations[name]


@pytest.mark.parametrize("interval", [(0.5, 1.0), (1.0, 3.0)])
def test_push_schedule_preserves_fractional_seconds(interval):
    cfg = wbt_terrain_randomization.setup_terms["push_randomizer_state"]
    cfg = replace(cfg, params={**cfg.params, "push_interval_s": interval})
    env = SimpleNamespace(device="cpu", num_envs=64)
    state = PushRandomizerState(cfg, env)
    sampler = TermSampler.bind(base_seed=42, term_name="push_randomizer_state", stage=STAGE_SETUP)
    state.setup(sampler)

    assert (state.push_interval_s >= interval[0]).all()
    assert (state.push_interval_s <= interval[1]).all()
    assert state.push_interval_s.std() > 0
    # At 50 Hz, each environment becomes due at its sampled interval.
    state.push_robot_counter[:] = (state.push_interval_s / 0.02).int() - 1
    assert state.due_envs(0.02).numel() == 0
    state.step(sampler)
    assert torch.equal(state.due_envs(0.02), torch.arange(env.num_envs))


def build_algo(algo_cls):
    env = SimpleNamespace(
        observations={
            "which_motion": torch.tensor([[0.0], [1.0], [-1.0]]),
            "proprio": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        },
    )
    # Insert routing first: the live manager must still sort it after proprio.
    terms = {
        name: ObsTermCfg(func=f"{__name__}:observation", params={"name": name})
        for name in env.observations
    }
    env.observation_manager = ObservationManager(
        ObservationManagerCfg(groups={"teacher_obs": ObsGroupCfg(terms=terms)}),
        env,
        "cpu",
    )
    module = StudentTeacherModuleConfig(
        student_hidden_dims=[8], teacher_hidden_dims=[8], critic_hidden_dims=[8]
    )
    cfg_cls = (
        DistillationPPOConfig if algo_cls is PhpDistillationPPO else DistillationConfig
    )
    algo = object.__new__(algo_cls)
    algo.config = cfg_cls(module=module, init_noise_std=0.0123)
    algo.env = env
    algo.device = "cpu"
    algo.actor_obs_dim = algo.critic_obs_dim = 2
    algo.teacher_obs_dim = 3
    algo.num_act = 1
    algo.num_teachers = 2
    algo._build_policy()
    return algo


@pytest.mark.parametrize("algo_cls", [PhpDistillation, PhpDistillationPPO])
def test_policy_build_preserves_noise_and_named_teacher_routing(algo_cls):
    algo = build_algo(algo_cls)
    policy = algo.policy
    for index, teacher in enumerate(policy.teachers):
        with torch.no_grad():
            for parameter in teacher.parameters():
                parameter.zero_()
            teacher[-1].bias.fill_(index + 1)
    policy.set_loaded_teachers([True, True])

    teacher_obs = algo.env.observation_manager.compute_group("teacher_obs")
    torch.testing.assert_close(
        policy.teacher_act(teacher_obs), torch.tensor([[1.0], [2.0], [0.0]])
    )
    torch.testing.assert_close(policy.std, torch.tensor([0.0123]))


def test_core_gated_update_uses_php_expert_lost_mask():
    algo = build_algo(PhpDistillationPPO)
    algo.config = DistillationPPOConfig(
        module=algo.config.module,
        value_loss_coef=0.0,
        entropy_coef=0.0,
        dagger_loss_coef=1.0,
        schedule="fixed",
    )
    algo.distill_loss_fn = torch.nn.functional.mse_loss
    algo.ppo_coef = 0.8
    algo._warmup_active = False
    algo._optimizer_step = lambda loss: loss.backward()
    with torch.no_grad():
        for parameter in algo.policy.student.parameters():
            parameter.zero_()
        algo.policy.student[-1].bias.fill_(0.5)

    actor_obs = torch.zeros(3, 2)
    depth_obs = torch.zeros(3, 58, 87)
    with torch.no_grad():
        actions = algo.policy.act({"actor_obs": actor_obs, "depth_obs": depth_obs})
        old_log_prob = algo.policy.get_actions_log_prob(actions).unsqueeze(-1)
        old_mu = algo.policy.action_mean.clone()
        old_sigma = algo.policy.action_std.clone()

    losses = algo._update_step(
        {
            "actor_obs": actor_obs,
            "depth_obs": depth_obs,
            "critic_obs": actor_obs,
            "actions": actions,
            "teacher_actions": torch.tensor([[1.0], [2.0], [0.0]]),
            "values": torch.zeros(3, 1),
            "returns": torch.zeros(3, 1),
            "advantages": torch.zeros(3, 1),
            "actions_log_prob": old_log_prob,
            "action_mean": old_mu,
            "action_sigma": old_sigma,
            "ppo_gate": torch.tensor([[1.0], [0.5], [1.0]]),
        }
    )

    # The first two samples have imitation weights 0.2 and 0.6; the lost
    # expert contributes no imitation loss, despite the student's nonzero action.
    torch.testing.assert_close(losses["total_loss"], torch.tensor(1.4 / 3.0))
    torch.testing.assert_close(
        algo.policy.student[-1].bias.grad, torch.tensor([-2.0 / 3.0])
    )


def _teacher_stats_command(algo, frame_indices=(1, 3, 2)):
    command = SimpleNamespace(
        motion=SimpleNamespace(motion_idxs=torch.tensor([1, 0, 0, 1])),
        time_steps=torch.tensor(frame_indices),
    )
    algo.env.command_manager = SimpleNamespace(get_state=lambda name: command)
    return command


def test_teacher_stats_record_original_slot_before_environment_step():
    algo = build_algo(PhpDistillationPPO)
    command = _teacher_stats_command(algo)
    assert algo._teacher_counts.dtype == torch.int64
    assert algo._teacher_counts.shape == (2, 2)
    assert algo._teacher_counts.device.type == "cpu"

    # Even a valid teacher can output all zeros: routing alone defines lost.
    with torch.no_grad():
        for parameter in algo.policy.teachers.parameters():
            parameter.zero_()
    algo.policy.set_loaded_teachers([True, True])
    algo.env.observations["which_motion"][:] = torch.tensor([[0.0], [-1.0], [-1.0]])
    teacher_obs = algo.env.observation_manager.compute_group("teacher_obs")
    assert torch.count_nonzero(algo.policy.teacher_act(teacher_obs)) == 0
    actor_obs = torch.zeros(3, 2)
    algo._extract_groups = lambda obs: (
        actor_obs, teacher_obs, actor_obs, torch.zeros(3, 58, 87)
    )
    algo._get_ppo_gate = lambda: torch.ones(3)
    algo._update_ppo_gate_stats = lambda *args: None
    algo._warmup_active = False
    algo.is_multi_gpu = False

    class FirstStepReached(Exception):
        pass

    def step(actions):
        # Execute the real core rollout up to env.step, then avoid simulation.
        torch.testing.assert_close(algo._teacher_counts, torch.tensor([[2, 1], [1, 1]]))
        command.time_steps[:] = torch.tensor([0, 1, 0])
        raise FirstStepReached

    algo.env.step = step
    with pytest.raises(FirstStepReached):
        algo._rollout_step({})
    torch.testing.assert_close(algo._teacher_counts, torch.tensor([[2, 1], [1, 1]]))


def test_teacher_stats_omit_unsampled_ratio_and_preserve_policy_lr_logs(tmp_path):
    algo = build_algo(PhpDistillationPPO)
    _teacher_stats_command(algo, frame_indices=(1, 1, 2))
    algo.env.observations["which_motion"][:] = torch.tensor([[0.0], [-1.0], [0.0]])
    algo._record_teacher_stats(algo.env.observation_manager.compute_group("teacher_obs"))
    algo.ppo_coef = 0.4
    algo.learning_rate = 0.001
    algo._STD_GROUP_IDX = 3
    algo.optimizer = SimpleNamespace(
        param_groups=[{"lr": 0.001}, {"lr": 0.001}, {"lr": 0.001}, {"lr": 0.0002}]
    )

    metrics = algo._get_extra_log_dicts()
    assert metrics["Teacher"] == {
        "teacher_0/samples": 3,
        "teacher_0/lost_ratio": pytest.approx(1 / 3),
        "teacher_1/samples": 0,
    }
    assert metrics["Policy"]["ppo_coef"] == 0.4
    assert metrics["Policy"]["mean_noise_std"] == pytest.approx(0.0123)
    assert metrics["LR"] == {"student_critic_lr": 0.001, "std_lr": 0.0002}

    with SummaryWriter(str(tmp_path)) as writer:
        helper = LoggingHelper(writer, tmp_path, 3, 1, 1)
        helper._logging_to_writer(7, {}, {}, metrics, 1, {})
        writer.flush()
    events = EventAccumulator(str(tmp_path)).Reload()
    assert events.Scalars("Teacher/teacher_0/samples")[0].value == 3
    lost = events.Scalars("Teacher/teacher_0/lost_ratio")[0]
    assert lost.step == 7
    assert lost.value == pytest.approx(1 / 3)
    assert events.Scalars("Teacher/teacher_1/samples")[0].value == 0
    assert "Teacher/teacher_1/lost_ratio" not in events.Tags()["scalars"]
    assert events.Scalars("Policy/ppo_coef")[0].value == pytest.approx(0.4)
    assert events.Scalars("LR/std_lr")[0].value == pytest.approx(0.0002)


@pytest.mark.parametrize("rank", [0, 1])
def test_teacher_stats_reset_each_rollout_and_reduce_counts_on_every_rank(monkeypatch, rank):
    algo = build_algo(PhpDistillationPPO)
    _teacher_stats_command(algo)
    algo.env.observations["which_motion"][:] = torch.tensor([[0.0], [-1.0], [-1.0]])
    teacher_obs = algo.env.observation_manager.compute_group("teacher_obs")
    algo.is_multi_gpu = True
    algo.gpu_global_rank = rank
    algo.gpu_world_size = 2
    algo.is_main_process = rank == 0
    algo._teacher_counts.fill_(99)
    next_obs = {"next": torch.tensor([1.0])}
    reductions = []

    def core_rollout(self, obs_dict):
        assert torch.count_nonzero(self._teacher_counts) == 0
        self._record_teacher_stats(obs_dict["teacher_obs"])
        return next_obs

    def all_reduce(counts, op):
        assert op == torch.distributed.ReduceOp.SUM
        assert counts.dtype == torch.int64
        torch.testing.assert_close(counts, torch.tensor([[2, 1], [1, 1]]))
        reductions.append(rank)
        # Unequal rank sample counts distinguish sum-then-divide from mean ratios.
        counts.add_(torch.tensor([[8, 3], [1, 0]]))

    monkeypatch.setattr(DistillationPPO, "_rollout_step", core_rollout)
    monkeypatch.setattr(DistillationPPO, "_get_extra_log_dicts", lambda self: {})
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    for _ in range(2):
        assert algo._rollout_step({"teacher_obs": teacher_obs}) is next_obs
        assert algo._get_extra_log_dicts()["Teacher"] == {
            "teacher_0/samples": 10,
            "teacher_0/lost_ratio": pytest.approx(0.2),
            "teacher_1/samples": 4,
            "teacher_1/lost_ratio": pytest.approx(0.25),
        }
    assert reductions == [rank, rank]


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_terrain_termination_detects_end_effector_error_on_every_axis(axis):
    cfg = g1_29dof_wbt_terrain_termination.terms["bad_tracking"]
    term = resolve_callable(cfg.func)(cfg, SimpleNamespace(device="cpu"))
    positions = torch.zeros(1, len(cfg.params["body_names_to_track"]), 3)
    positions[0, term.bad_motion_body_pos_body_indexes[0], axis] = 0.6
    command = SimpleNamespace(
        body_pos_relative_w=positions,
        robot_body_pos_w=torch.zeros_like(positions),
    )

    assert term.bad_motion_body_pos(command).item()
