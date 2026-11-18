"""Training configuration and update scheduling."""

import json
import random
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from wbt_training.supermimic import trainer
from wbt_training.supermimic.data import make_box_mesh
from wbt_training.supermimic.logger import MetricLogger
from wbt_training.supermimic.tests.test_replay import filled_replay
from wbt_training.supermimic.tools.train_teachers import run_curriculum


def test_curriculum_and_cli_share_one_configuration_source(tmp_path):
    config = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/teachers.yaml")
    assert [item["name"] for item in config.curriculum.teachers] == [
        "locomotion",
        "low-step",
        "high-step",
        "low-climb-76",
        "high-climb-76",
    ]
    config.env.num_envs = 137
    config.optimizer.world.lr = 0.000123
    OmegaConf.save(config, tmp_path / "teachers.yaml")
    with initialize_config_dir(version_base="1.3", config_dir=str(tmp_path)):
        composed = compose(config_name="teachers", overrides=["teacher=high-step", "train.policy_batch=777"])
    assert composed.teacher == "high-step"
    assert composed.env.num_envs == 137
    assert composed.optimizer.world.lr == 0.000123
    assert composed.train.policy_batch == 777
    assert composed.optimizer.actor.lr == 0.000123
    assert composed.rollout.horizon == 32


def test_hydra_cli_prints_resolved_configuration_without_starting_isaac():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "wbt_training.supermimic.train",
            "--cfg",
            "job",
            "--resolve",
            "teacher=low-climb-76",
            "optimizer.world.lr=0.000123",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    config = OmegaConf.create(result.stdout)
    assert config.teacher == "low-climb-76"
    assert config.optimizer.actor.lr == 0.000123
    assert config.train.iterations == 32000


def test_curriculum_preserves_hydra_overrides_and_world_transfer(monkeypatch, tmp_path):
    import wbt_training.supermimic.tools.train_teachers as train

    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/teachers.yaml")
    cfg.output = str(tmp_path)
    cfg.data.max_boxes = 9
    cfg.reset_sampling.explore = 0.6
    cfg.learner.gamma = 0.97
    calls = []

    def launch(command, check):
        assert check
        child = OmegaConf.load(tmp_path / "curriculum-config.yaml")
        overrides = command[command.index("--config-name") + 2 :]
        child = OmegaConf.merge(child, OmegaConf.from_dotlist(overrides))
        assert child.data.max_boxes == 9
        assert child.reset_sampling.explore == 0.6
        assert child.learner.gamma == 0.97
        assert child.train.iterations == 32000
        assert child.log.wandb.name == child.teacher
        if calls:
            assert child.checkpoint.world_model_init == str(tmp_path / calls[-1] / "world_model.pt")
        else:
            assert child.checkpoint.world_model_init is None
        calls.append(child.teacher)

    monkeypatch.setattr(subprocess, "run", launch)
    monkeypatch.setattr(train, "validate_completed_teacher", lambda *a, **kw: 32000)
    run_curriculum(cfg)
    assert calls == [row["name"] for row in cfg.curriculum.teachers]


def test_entry_lifecycle_and_failure_cleanup(monkeypatch, tmp_path, capsys):
    from wbt_training.supermimic import train

    for failure in (None, "init", "train", "interrupt", "close_exit"):
        config = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/teachers.yaml")
        config.pop("hydra")
        config.output = str(tmp_path)
        events = []

        def draw():
            return random.random(), float(np.random.rand()), float(torch.rand(()))

        run = NS(finish=lambda exit_code=0: events.append(("run_finish", exit_code)))

        def create_run(config, runtime):
            assert runtime["policy_mlp_dtype"] == "float32"
            assert runtime["critic_mlp_dtype"] == "float32"
            assert runtime["world_mlp_dtype"] == ("bfloat16" if config.model.world_bf16 else "float32")
            events.append("run")
            draw()
            return run, {}

        monkeypatch.setattr(train, "create_training_run", create_run)

        def save(path):
            events.append("save")
            draw()

        def prepare(*args, **kwargs):
            events.append("prepare")
            draw()
            return NS(save_config=save), "boxes", "cases", "clips", "variants"

        sim = types.ModuleType("holosoma.utils.sim_utils")
        sim.setup_simulation_environment = lambda cfg: (events.append("environment") or (NS(), "cpu", "app"))

        def close(app):
            stderr = capsys.readouterr().err
            if failure:
                assert "Traceback (most recent call last):" in stderr
                expected_error = (
                    "KeyboardInterrupt" if failure == "interrupt"
                    else f"RuntimeError: {'init' if failure == 'init' else 'train'} failed"
                )
                assert expected_error in stderr
            else:
                assert stderr == ""
            events.append("close")
            # Isaac 可能在清理时直接退出；原始训练异常必须已打印。
            if failure == "close_exit":
                raise SystemExit(0)

        sim.close_simulation_app = close
        monkeypatch.setitem(sys.modules, sim.__name__, sim)
        monkeypatch.setattr(train, "make_environment_config", prepare)

        class Runner:
            def __init__(self, *args, **kwargs):
                assert args[3:] == ("boxes", "cases", "clips", "variants")
                assert kwargs["run"] is run
                events.append(("init", draw()))
                if failure == "init":
                    raise RuntimeError("init failed")

            def train(self):
                events.append("train")
                if failure in ("train", "close_exit"):
                    raise RuntimeError("train failed")
                if failure == "interrupt":
                    raise KeyboardInterrupt

        monkeypatch.setattr(train, "Trainer", Runner)
        if failure:
            error = (
                KeyboardInterrupt if failure == "interrupt"
                else SystemExit if failure == "close_exit" else RuntimeError
            )
            with pytest.raises(error) as raised:
                train.main.__wrapped__(config)
            if failure == "close_exit":
                assert raised.value.code == 0
        else:
            train.main.__wrapped__(config)
        random.seed(config.train.seed)
        np.random.seed(config.train.seed)
        torch.manual_seed(config.train.seed)
        expected = ["run", "prepare", "save", "environment", ("init", draw())]
        if failure != "init":
            expected += ["train"]
        expected += [("run_finish", int(failure is not None)), "close"]
        assert events == expected


def test_setup_registers_fresh_parameters_after_reset(monkeypatch, tmp_path):
    config = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/teachers.yaml")
    config.pop("hydra")
    config.env.num_envs = 6
    config.data.num_variants = 1
    config.model.world.hidden = [8]
    config.replay.capacity = 8
    config.replay.device = "cpu"
    config.log.wandb.mode = "disabled"

    class Actor(torch.nn.Linear):
        def __init__(self):
            super().__init__(4, 29)
            self.std = torch.nn.Parameter(torch.ones(29))

        def act_inference(self, obs):
            return self(obs["actor_obs"])

    from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale

    modules = types.ModuleType("holosoma.agents.modules.module_utils")
    modules.setup_ppo_actor_module = lambda *args: Actor()
    modules.setup_ppo_critic_module = lambda *args: torch.nn.Linear(5, 1)
    monkeypatch.setitem(sys.modules, modules.__name__, modules)
    for mode in ("fresh", "resume", "transfer"):
        output = tmp_path / mode
        output.mkdir()
        runner = object.__new__(trainer.Trainer)
        config.output = str(output)
        config.checkpoint.resume = str(output / "last.pt") if mode == "resume" else None
        config.checkpoint.world_model_init = str(output / "world.pt") if mode == "transfer" else None
        env_config = g1_wbt_terrain_ref_noscale
        reset = []
        obs = {"actor_obs": torch.ones(6, 4), "critic_obs": torch.ones(6, 5)}
        cmd = NS(
            adaptive_timesteps_sampler=None,
            tracked_body_indexes=list(range(14)),
            motion=NS(motion_ends=torch.tensor([False, False, True]), _body_pos_w=torch.zeros(3, 1, 3)),
            _root_body_index_in_motion=0,
        )
        names = [str(i) for i in range(29)]
        env = NS(
            num_envs=6,
            common_step_counter=4,
            default_dof_pos=torch.zeros(6, 29),
            device="cpu",
            dt=0.02,
            dof_names=names,
            action_scales=torch.ones(29),
            obs_buf_dict=obs,
            robot_config=NS(actions_dim=29, init_state=NS(default_joint_angles=dict.fromkeys(names, 0.0))),
            simulator=NS(scene=NS(env_origins=torch.zeros(6, 3))),
            command_manager=NS(get_state=lambda _: cmd),
            step=lambda action: (obs, None, None, None),
            reset_all=lambda: (reset.append(True) or obs),
        )
        env.observation_manager = NS(
            get_obs_dims=lambda: {"actor_obs": 4, "critic_obs": 5},
            cfg=NS(groups={name: NS(history_length=1) for name in obs}),
        )
        task = NS(kinematics=NS(names=list(range(32))), max_step_reward=.1)
        helpers = types.ModuleType("holosoma.utils.inference_helpers")
        helpers.get_urdf_text_from_robot_config = lambda *args: (None, "urdf")
        monkeypatch.setitem(sys.modules, helpers.__name__, helpers)
        monkeypatch.setattr(trainer, "prepare_kinematics", lambda *args: {})
        monkeypatch.setattr(trainer, "Kinematics", lambda **kwargs: NS(to=lambda device: task.kinematics))
        monkeypatch.setattr(trainer, "TerrainScanner", lambda *args: NS(to=lambda device: None))
        monkeypatch.setattr(trainer, "prepare_heightmap", lambda *args, **kwargs: (None, None, None))
        monkeypatch.setattr(trainer, "HeightMap", lambda *args, **kwargs: NS(to=lambda device: None))
        monkeypatch.setattr(trainer, "TensorTask", lambda *args: task)
        env.simulator._robot = NS(body_names=[str(i) for i in range(32)])
        env.simulator.body_ids = range(32)
        mesh = NS(vertices=np.zeros((3, 3)), faces=np.zeros((1, 3), dtype=int))
        env.terrain_manager = NS(get_state=lambda name: NS(mesh=mesh))
        env.simulator.scene.sensors = {"height_scanner": NS(ray_starts=torch.zeros(1, 1, 3))}
        monkeypatch.setattr(trainer, "ReturnQualitySampler", lambda *args: None)

        def restore(state):
            assert state == "loaded"
            assert callable(runner.world_loss)
            runner.schedule.collection_remainder = 0.5
            runner.replay.load_state_dict(filled_replay(5).state_dict())
            runner.counters = {
                "iteration": 17,
                "world_updates": 34,
                "policy_updates": 3,
                "real_env_steps": 123,
                "training_wall_seconds": 9.0,
            }

        monkeypatch.setattr(trainer, "load_training", lambda path: "loaded")
        runner.load_state_dict = restore
        monkeypatch.setattr(
            trainer, "physical_context33", lambda env: torch.full((6, 33), 2.0 if len(reset) > 1 else 0.0)
        )
        monkeypatch.setattr(trainer, "kinematic_com", lambda env, fk: torch.ones(6, 32, 3))
        monkeypatch.setattr(trainer, "initialize_world_model", lambda path, model: (16000, "previous"))
        captured = []
        monkeypatch.setattr(
            trainer, "TransitionCapture", lambda env, clip, variant: captured.append((clip, variant))
        )
        boxes = torch.zeros(1, 5, 10)
        boxes[..., 6] = 1.0
        boxes[0, :4, 7:] = 1.0
        # 包含恒等旋转、普通旋转以及旧 trimesh 判定阈值两侧；最后一项为 padding。
        for i, angle in enumerate((0.0, 0.3, 5e-7, 2e-6)):
            boxes[0, i, 5:7] = torch.tensor([np.sin(angle / 2), np.cos(angle / 2)])
        before_rng = np.random.get_state()
        make_box_mesh(boxes, ground_bounds=[[0.0, 0.0], [2.0, 2.0]])
        expected_rng = np.random.get_state()
        np.random.set_state(before_rng)
        case_ids = torch.tensor([0, 0, 0])
        clip_ids = torch.tensor([2, 3, 4])
        variant_ids = torch.tensor([6, 7, 8])
        runner.__init__(config, env, env_config, boxes, case_ids, clip_ids, variant_ids,
                        started=0.0)
        actual_rng = np.random.get_state()
        assert actual_rng[0] == expected_rng[0] and actual_rng[2:] == expected_rng[2:]
        np.testing.assert_array_equal(actual_rng[1], expected_rng[1])
        assert torch.equal(captured[0][0], clip_ids)
        assert torch.equal(captured[0][1], variant_ids)
        assert runner.rollout is runner.learner.rollout
        assert runner.actor is runner.rollout.actor
        assert runner.critic is runner.learner.critic
        assert len(runner.actor_optimizers) == len(runner.learner.actor_optimizers)
        assert len(runner.critic_optimizers) == len(runner.learner.critic_optimizers)
        assert all(a is b for a,b in zip(runner.actor_optimizers,runner.learner.actor_optimizers))
        assert all(a is b for a,b in zip(runner.critic_optimizers,runner.learner.critic_optimizers))
        assert set(vars(runner.schedule)) == {'utd', 'collection_remainder'}
        for model, optimizers in ((runner.model,runner.world_optimizers),
                                  (runner.actor,runner.actor_optimizers),
                                  (runner.critic,runner.critic_optimizers)):
            assert isinstance(optimizers,list) and optimizers
            owned=[p for optimizer in optimizers for group in optimizer.param_groups for p in group['params']]
            assert {id(p) for p in owned} == {id(p) for p in model.parameters()}
            assert len(owned)==len({id(p) for p in owned})
        if mode == "resume":
            assert len(reset) == 2 and runner.schedule.collection_remainder == 0.5
            assert runner.replay.parameters["context"][:6].eq(0).all()
            assert runner.replay.parameters["context"][runner.parameter_ids].eq(2).all()
            assert runner.replay.size == 5
        else:
            assert len(reset) == 1 and runner.schedule.collection_remainder == 0.0
            assert runner.replay.parameters["context"].eq(0).all()
        if mode == "transfer":
            assert runner.counters["world_model_transfer"]["source_teacher"] == "previous"
        assert not (output / "resume.json").exists()
        assert not hasattr(runner, "collection_remainder") and not hasattr(runner, "recipe")
        assert type(runner.logging_helper) is trainer.LoggingHelper
        assert runner.logging_helper.writer is runner.logger
        assert runner.logging_helper.num_envs == 6
        runner.logger.close()


def test_completed_run_still_exports_without_updates(monkeypatch, tmp_path):
    config = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/teachers.yaml")
    config.train.prefill_steps = 0
    runner = object.__new__(trainer.Trainer)
    runner.cfg = config
    runner.device = "cpu"
    runner.output = tmp_path
    runner.logger = MetricLogger(tmp_path / "metrics.jsonl", teacher=config.teacher, control_dt=.02)
    runner.run = None
    runner.started = time.monotonic()
    runner.counters = {"iteration": config.train.iterations, "training_wall_seconds": 1.0, "real_env_steps": 0}
    runner.replay = NS(size=0)
    runner.model = NS()
    runner.task = None
    runner.learner = NS(state_dict=lambda: {})
    runner.env_config = None
    runner.actor = runner.critic = None
    events = []
    monkeypatch.setattr(trainer.torch, "compile", lambda func, **kwargs: func)
    monkeypatch.setattr(trainer.torch.cuda, "synchronize", lambda: None)
    def export_teacher(path, *, actor, critic, value_scale, config, iteration, infos):
        events.append(("teacher", iteration))
    monkeypatch.setattr(trainer, "teacher_checkpoint", export_teacher)
    monkeypatch.setattr(
        trainer, "export_world_model", lambda *args: events.append(("world", args[2]["iteration"]))
    )
    runner.world_loss = None
    runner.train()
    assert events == [("teacher", 32000), ("world", 32000)]


def test_validation_precedes_rng_snapshot_and_save_has_no_validation(monkeypatch, tmp_path):
    from wbt_training.supermimic.checkpoint import rng_state, restore_rng

    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/teachers.yaml")
    cfg.pop("hydra")
    cfg.train.iterations = 3
    cfg.train.prefill_steps = 0
    cfg.checkpoint.every = 2
    cfg.log.wandb.mode = "disabled"
    runner = object.__new__(trainer.Trainer)
    runner.cfg = cfg
    runner.device = "cpu"
    runner.output = tmp_path
    logged = []
    runner.run = NS(summary={}, define_metric=lambda *args, **kwargs: None,
                    log=lambda record, step, commit: logged.append((step, record)))
    runner.run.update_summary = runner.run.summary.update
    runner.logger = MetricLogger(tmp_path / "metrics.jsonl", teacher=cfg.teacher, control_dt=.02,
                                 run=runner.run)
    runner.logging_helper = trainer.LoggingHelper(runner.logger, tmp_path, 4, 2, 3)
    runner.started = time.monotonic()
    runner.counters = {"iteration": 0, "training_wall_seconds": 0.0,
                       "real_env_steps": 0, "policy_updates": 0}
    runner.replay = NS(size=0)
    runner.actor = runner.critic = runner.model = None
    runner.env_config = runner.sampler = runner.schedule = None
    runner.learner = NS(state_dict=lambda: {})
    events = []
    snapshots = []

    def step(it):
        runner.counters["iteration"] = it + 1
        runner.counters["real_env_steps"] += 8
        events.append(("step", it + 1))
        return {"world_loss": 1.0}

    def validate(replay):
        events.append(("validate", runner.counters["iteration"]))
        random.random()
        np.random.rand()
        torch.rand(5)
        return {"loss": 1.0}

    runner.state_dict = lambda: {"rng": rng_state()}

    def save(path, state):
        events.append(("save", runner.counters["iteration"]))
        snapshots.append(state["rng"])

    runner.train_step = step
    runner.world_loss = NS(validate=validate)
    monkeypatch.setattr(trainer.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(trainer, "save_training", save)
    monkeypatch.setattr(
        trainer, "teacher_checkpoint", lambda *args, **kw: events.append(("teacher", kw["iteration"]))
    )
    monkeypatch.setattr(
        trainer, "export_world_model", lambda *args: events.append(("world", runner.counters["iteration"]))
    )
    runner.train()
    assert events == [
        ("step", 1),
        ("step", 2),
        ("validate", 2),
        ("save", 2),
        ("teacher", 2),
        ("step", 3),
        ("validate", 3),
        ("save", 3),
        ("teacher", 3),
        ("world", 3),
    ]
    assert json.loads((tmp_path / "world-diagnostic.json").read_text()) == {"loss": 1.0}
    assert runner.logger.file.closed
    # W&B/曲线从 0 计数，每轮上报；保存预算仍是已完成更新数。
    assert [step for step, _ in logged] == [0, 1, 2]
    assert [record["iteration"] for _, record in logged] == [0, 1, 2]
    assert [record["WorldModel/loss"] for _, record in logged] == [1.0] * 3
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [record["iteration"] for record in records] == [0, 1, 2]
    assert [record["environment_steps"] for record in records] == [8, 16, 24]
    assert runner.counters["iteration"] == 3
    expected = random.random(), float(np.random.rand()), torch.rand(5)
    restore_rng(snapshots[-1])
    actual = random.random(), float(np.random.rand()), torch.rand(5)
    assert actual[:2] == expected[:2]
    assert torch.equal(actual[2], expected[2])

    events.clear()
    before = rng_state()
    runner.save()
    after = rng_state()
    assert events == [("save", 3), ("teacher", 3)]
    assert before["python"] == after["python"]
    np.testing.assert_array_equal(before["numpy"][1], after["numpy"][1])
    assert torch.equal(before["torch"], after["torch"])


def test_trainer_reuses_php_logging_without_changing_checkpoint_count(tmp_path, monkeypatch):
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/teachers.yaml")
    cfg.train.iterations = 2
    cfg.train.wm_only_iterations = 0
    runner = object.__new__(trainer.Trainer)
    runner.cfg = cfg
    runner.training_started = time.monotonic() - 1.
    runner.initialization_seconds = .5
    runner.training_step_offset = 64
    cfg.optimizer.world.lr = .0003
    cfg.optimizer.actor.lr = .0001
    cfg.optimizer.critic.lr = .0002
    runner.counters = {"training_wall_seconds": 1.5}
    logged = []
    run = NS(summary={}, define_metric=lambda *args, **kwargs: None,
             log=lambda record, step, commit: logged.append((step, record)))
    run.update_summary = run.summary.update

    def forbidden_memory_query():
        raise AssertionError("Trainer must leave GPU memory telemetry to NVML")

    for name in ("max_memory_allocated", "memory_allocated", "memory_reserved"):
        monkeypatch.setattr(trainer.torch.cuda, name, forbidden_memory_query)
    metrics = dict.fromkeys((
        "actor_loss", "critic_loss", "world_loss", "imagined_termination_mean", "imagined_reward_mean",
        "world_root_position_rmse", "world_root_orientation_rmse", "world_joint_position_rmse",
        "world_root_linear_velocity_rmse", "world_root_angular_velocity_rmse", "world_joint_velocity_rmse",
        "actor_grad_norm", "critic_grad_norm", "world_grad_norm", "explained_variance",
    ), 1.)
    with MetricLogger(tmp_path / "metrics.jsonl", teacher=cfg.teacher, control_dt=.02, run=run) as runner.logger:
        runner.logging_helper = trainer.LoggingHelper(runner.logger, tmp_path, 4, 2, 2)
        for it in range(2):
            runner.logging_helper.update_episode_stats(
                rewards=torch.tensor([1., 2., 3., 4.]),
                dones=torch.tensor([True, True, False, False]),
                infos={"episode": {"rew_action_rate_l2": torch.tensor([-.1, -.3])},
                       "to_log": {"motion/error_body_pos": torch.tensor([.1, .3])}},
            )
            runner.logging_helper.collection_time = .125
            runner.logging_helper.learn_time = .375
            runner.counters.update(iteration=it + 1, real_env_steps=64 + (it + 1) * 8, policy_updates=it + 1)
            before_rng = torch.get_rng_state()
            runner.log(it, metrics)
            assert torch.equal(torch.get_rng_state(), before_rng)
            assert runner.counters["iteration"] == it + 1
    assert [step for step, _ in logged] == [0, 1]
    expected = {
        "iteration", "environment_steps", "Train/mean_reward", "Train/mean_episode_length_seconds",
        "Reward/rew_action_rate_l2", "Tracking/error_body_pos_m", "Loss/actor_loss", "Loss/critic_loss",
        "WorldModel/loss", "WorldModel/analytic_termination_probability",
        "WorldModel/imagined_trajectory_reward_mean", "WorldModel/root_position_rmse_m",
        "WorldModel/root_orientation_rmse_rad", "WorldModel/joint_position_rmse_rad",
        "WorldModel/root_linear_velocity_rmse_m_per_s", "WorldModel/root_angular_velocity_rmse_rad_per_s",
        "WorldModel/joint_velocity_rmse_rad_per_s", "Runtime/total_fps",
        "Runtime/collection_time_seconds", "Runtime/learning_time_seconds",
    }
    for it, record in logged:
        assert record.keys() == expected
        assert record["iteration"] == it
        assert record["environment_steps"] == 64 + (it + 1) * 8
        assert record["Train/mean_reward"] == 1.5
        assert record["Train/mean_episode_length_seconds"] == .02
        assert record["Reward/rew_action_rate_l2"] == pytest.approx(-.2)
        assert record["Tracking/error_body_pos_m"] == pytest.approx(.2)
        assert record["Runtime/total_fps"] == 15  # PHP truncates 8 / (0.5 + 1e-8).
        assert record["Runtime/collection_time_seconds"] == .125
        assert record["Runtime/learning_time_seconds"] == .375
    assert runner.counters["iteration"] == 2
    assert run.summary == {"teacher": cfg.teacher, "training_iteration": 2, "training_phase": "joint"}
    local = [json.loads(row) for row in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert all(row["teacher"] == cfg.teacher for row in local)
    assert all(row['learning_rate'] == row['world_learning_rate'] == .0003
               and row['actor_learning_rate'] == .0001 and row['critic_learning_rate'] == .0002
               for row in local)
    assert all(not {"peak_memory_allocated_mb", "memory_allocated_mb", "memory_reserved_mb"} & row.keys()
               for row in local)
    assert runner.logging_helper.tot_timesteps == 16
    assert runner.logging_helper.collection_time == runner.logging_helper.learn_time == 0.
    assert not runner.logging_helper.ep_infos


@pytest.mark.parametrize("completed", [True, False])
@pytest.mark.parametrize("chunks", [(2,), (1, 1)])
def test_collection_uses_php_episode_stats_without_changing_actions_or_rng(completed, chunks, tmp_path):
    runner = object.__new__(trainer.Trainer)
    runner.device = "cpu"
    runner.env = NS(num_envs=4)
    runner.obs = {"actor_obs": torch.zeros(4, 2)}
    runner.actor = NS(act_inference=lambda obs: torch.zeros(4, 2), std=torch.full((2,), .25))
    runner.counters = {"real_env_steps": 0}
    runner.logging_helper = trainer.LoggingHelper(None, tmp_path, 4, 0, 2)
    helper = runner.logging_helper
    runner.parameter_ids = torch.arange(4)
    actions, appended = [], []
    rewards = [torch.tensor([1., 2., 3., 4.]), torch.tensor([3., 4., 5., 6.])]

    def step(action):
        i = len(actions)
        actions.append(action.clone())
        terminated = torch.tensor([True, False, False, False]) & completed
        truncated = torch.tensor([False, True, False, False]) & (completed and i == 1)
        clip_end = torch.tensor([False, False, True, False]) & (completed and i == 1)
        transition = {
            "action": torch.full_like(action, .2 * i), "terminated": terminated, "truncated": truncated,
            "state": torch.zeros(4, 71), "target_q": action.clone(),
        }
        infos = {
            "episode": {"rew_action_rate_l2": torch.tensor([-.1 - .2 * i])},
            "to_log": {"motion/error_body_pos": torch.tensor(.2 + .4 * i), "unrelated": 999.},
        }
        return transition, (runner.obs, rewards[i], terminated | truncated | clip_end, infos)

    runner.capture = NS(step=step)
    runner.replay = NS(append=lambda transition, ids: appended.append((transition, ids)))
    normalized = []
    runner.model = NS(update_normalization=lambda state, target: normalized.append((state, target)))
    before_python, before_numpy, before_torch = random.getstate(), np.random.get_state(), torch.get_rng_state()
    expected_actions = [torch.randn(4, 2) * .25 for _ in range(2)]
    expected_torch = torch.get_rng_state()
    torch.set_rng_state(before_torch)

    for count in chunks:
        runner.collect(count)

    assert runner.counters["real_env_steps"] == 8 and len(appended) == 2
    assert len(normalized) == 2
    for (state, target), (transition, _) in zip(normalized, appended):
        assert state is transition["state"] and target is transition["target_q"]
    for actual, expected in zip(actions, expected_actions):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), expected_torch)
    assert random.getstate() == before_python
    after_numpy = np.random.get_state()
    assert after_numpy[0] == before_numpy[0] and after_numpy[2:] == before_numpy[2:]
    np.testing.assert_array_equal(after_numpy[1], before_numpy[1])
    assert runner.logging_helper is helper
    assert len(helper.ep_infos) == 2
    assert helper.episode_env_tensors.mean_and_clear() == {"motion/error_body_pos": pytest.approx(.4)}
    assert list(helper.rewbuffer) == ([1., 3., 6., 8.] if completed else [])
    assert list(helper.lenbuffer) == ([1., 1., 2., 2.] if completed else [])
    torch.testing.assert_close(helper.cur_reward_sum, torch.tensor([0., 0., 0., 10.] if completed else [4., 6., 8., 10.]))
    torch.testing.assert_close(helper.cur_episode_length, torch.tensor([0., 0., 0., 2.] if completed else [2., 2., 2., 2.]))


def test_native_timing_preserves_schedule_and_update_order(tmp_path):
    runner = object.__new__(trainer.Trainer)
    runner.cfg = NS(train=NS(world_batches=2, model_batch=4, world_horizon=2,
                            wm_only_iterations=1, policy_batch=3))
    runner.device = "cpu"
    runner.counters = {"world_updates": 0, "policy_updates": 0}
    events = []
    runner.timer = NS(reset=lambda: None, start=lambda name: None, stop=lambda name: None,
                      compute=lambda: {})
    runner.logging_helper = trainer.LoggingHelper(NS(add_scalar=lambda *args, **kw: None), tmp_path, 4, 0, 2)
    runner.schedule = NS(step=lambda it: events.append(("schedule", it)) or it + 2)
    runner.collect = lambda steps: events.append(("collect", steps))
    runner.model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        runner.model.weight.fill_(.7)
    runner.world_optimizers = [torch.optim.SGD(runner.model.parameters(), lr=.1)]

    class WorldLoss:
        fit_metrics = {"world_root_position_rmse": torch.tensor(.25)}

        def __call__(self, window):
            events.append(("world", window))
            return runner.model.weight.square().sum()

    runner.world_loss = WorldLoss()
    def sample_sequences(*args, **kwargs):
        assert 'valid_starts' not in kwargs
        return 'window'
    runner.replay = NS(sample_sequences=sample_sequences)
    runner.rollout = NS(sample_starts=lambda replay, count: events.append(("seeds", count)) or "starts")
    runner.learner = NS(update=lambda starts: events.append(("policy", starts)) or {"actor_loss": -.5})
    before = torch.get_rng_state()
    for it in range(2):
        metrics = runner.train_step(it)
        assert metrics["collection_steps"] == it + 2
        assert runner.logging_helper.num_steps_per_env == it + 2
        assert runner.logging_helper.collection_time >= 0.
        assert runner.logging_helper.learn_time > 0.
        assert ("actor_loss" in metrics) == bool(it)
        assert metrics["world_root_position_rmse"] == .25
        runner.logging_helper.post_epoch_logging(it, {}, {})
    assert events == [
        ("schedule", 0), ("collect", 2), ("world", "window"), ("world", "window"),
        ("schedule", 1), ("collect", 3), ("world", "window"), ("world", "window"),
        ("seeds", 3), ("policy", "starts"),
    ]
    assert runner.counters == {"world_updates": 4, "policy_updates": 1, "iteration": 2}
    assert runner.logging_helper.tot_timesteps == 20
    torch.testing.assert_close(runner.model.weight, torch.tensor([[.32]]))
    assert torch.equal(torch.get_rng_state(), before)
