import copy
import random
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from holosoma.agents.distillation.distillation import Distillation
from holosoma.agents.modules.module_utils import setup_ppo_actor_module
from holosoma.agents.modules.student_teacher_modules import StudentTeacher
from omegaconf import OmegaConf

from wbt_training.supermimic.checkpoint import (
    TRAINING_FORMAT,
    WORLD_FORMAT,
    export_world_model,
    initialize_world_model,
    load_world_model,
    restore_rng,
    load_training,
    rng_state,
    save_training,
    teacher_checkpoint,
    world_model_config,
)
from wbt_training.supermimic.tests.test_environment import return_sampler_fixture
from wbt_training.supermimic.tests.test_replay import empty_replay, filled_replay
from wbt_training.supermimic.tools.train_teachers import validate_completed_teacher
from wbt_training.supermimic.world_model import WorldModel
from wbt_training.supermimic.trainer import Trainer
"""Checkpoint restoration, exports and world-model transfer."""


def test_rng_roundtrip_restores_python_numpy_and_torch():
    state = rng_state()
    try:
        expected = (random.random(), np.random.random(), torch.rand(4))
        restore_rng(state)
        actual = (random.random(), np.random.random(), torch.rand(4))
        assert expected[:2] == actual[:2]
        torch.testing.assert_close(expected[2], actual[2])
    finally:
        restore_rng(state)


def test_compatible_critic_bakes_return_scale_without_mutating_training_model(tmp_path):
    actor = torch.nn.Linear(3, 2)
    critic = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ELU(), torch.nn.Linear(3, 1))
    config = NS(to_serializable_dict=lambda: {"test": "unchanged network structure"})
    observations = torch.randn(10, 4)
    original = critic(observations).detach()
    path = tmp_path / "teacher.pt"
    teacher_checkpoint(path, actor=actor, critic=critic,
        value_scale={"mean": torch.tensor(3.), "std": torch.tensor(2.5)}, config=config, iteration=12, infos={})
    saved = torch.load(path, weights_only=True)
    exported = copy.deepcopy(critic)
    exported.load_state_dict(saved["critic_model_state_dict"])
    torch.testing.assert_close(exported(observations), original*2.5+3.)
    torch.testing.assert_close(critic(observations), original)
    assert saved["iter"] == 12 and not path.with_suffix(".pt.tmp").exists()
    assert not any("optimizer" in key for key in saved)
    assert saved["experiment_config"] == config.to_serializable_dict()
    assert saved["actor_obs_normalizer_state_dict"] is None
    assert saved["critic_obs_normalizer_state_dict"] is None


def test_legacy_snapshot_requires_its_replay_file(tmp_path):
    payload = {"format": TRAINING_FORMAT, "replay_snapshot": "missing-replay.pt"}
    path = tmp_path/"last.pt"
    torch.save(payload, path)
    with pytest.raises(FileNotFoundError):
        load_training(path)


def test_training_io_moves_as_one_file_without_replay(tmp_path):
    folder = tmp_path/"original"
    state = {"format": TRAINING_FORMAT, "rng": rng_state(),
        "counters": {"iteration": 9}, "actor": {"weight": torch.arange(8)}}
    save_training(folder/"last.pt", state)
    assert "replay" not in state and "replay_snapshot" not in state
    disk = torch.load(folder/"last.pt", weights_only=False)
    assert "replay" not in disk and "replay_snapshot" not in disk
    assert sorted(path.name for path in folder.iterdir()) == ["last.pt"]
    moved = tmp_path/"moved"
    moved.mkdir()
    (folder/"last.pt").rename(moved/"last.pt")
    loaded = load_training(moved/"last.pt")
    assert loaded.keys() == state.keys()
    assert loaded["counters"] == state["counters"]
    torch.testing.assert_close(loaded["actor"]["weight"], state["actor"]["weight"])
    actual_rng = rng_state()
    assert actual_rng["python"] == state["rng"]["python"]
    np.testing.assert_array_equal(actual_rng["numpy"][1], state["rng"]["numpy"][1])
    assert torch.equal(actual_rng["torch"], state["rng"]["torch"])


def exports(path):
    counters = {"teacher":"low-step","iteration":16000}
    model_config = {"terrain_dim":32,"heightmap_shape":[15,23],"dt":.02}
    model = {"weight":torch.tensor([1.,2.])}
    actor = {"weight":torch.tensor([3.,4.])}
    last = {"format":TRAINING_FORMAT,"world_model":model,
            "model_config":deepcopy(model_config),"counters":counters,"actor":actor}
    world = {"format":WORLD_FORMAT,"world_model":deepcopy(model),
             "model_config":deepcopy(model_config),"counters":deepcopy(counters)}
    teacher = {"iteration":16000,"infos":deepcopy(counters),"actor_model_state_dict":deepcopy(actor)}
    for name,value in (("last.pt",last),("world_model.pt",world),("teacher.pt",teacher)):
        torch.save(value,path/name)
    return last,world,teacher


def test_course_requires_matching_completed_actor_dynamics_and_resume(tmp_path):
    exports(tmp_path)
    assert validate_completed_teacher(tmp_path,"low-step",16000) == 16000


@pytest.mark.parametrize("fault", ["teacher", "iteration", "actor_iteration", "budget"])
def test_curriculum_rejects_wrong_teacher_or_unfinished_exports(tmp_path, fault):
    last, world, teacher = exports(tmp_path)
    if fault == "teacher":
        world["counters"]["teacher"] = "locomotion"
    elif fault == "iteration":
        world["counters"]["iteration"] = 15500
    elif fault == "actor_iteration":
        teacher["iteration"] = 15500
    torch.save(world, tmp_path/"world_model.pt")
    torch.save(teacher, tmp_path/"teacher.pt")
    with pytest.raises(ValueError):
        validate_completed_teacher(tmp_path, "low-step", 32000 if fault == "budget" else 16000)


def test_missing_final_actor_is_not_complete(tmp_path):
    exports(tmp_path)
    (tmp_path/"teacher.pt").unlink()
    with pytest.raises(FileNotFoundError):validate_completed_teacher(tmp_path,"low-step",16000)


@pytest.mark.parametrize("fault", ["missing_parameter", "parameter_shape", "unexpected_parameter"])
def test_native_strict_loading_rejects_broken_parameter_structure(tmp_path, fault):
    model = WorldModel(hidden=(32,16))
    path = tmp_path/"world_model.pt"
    export_world_model(path,model,
        {"iteration":16000,"teacher":"locomotion","ppo_data_or_policy_used":False})
    saved = torch.load(path,weights_only=True)
    key = "dynamics.0.weight"
    if fault == "missing_parameter":
        saved["world_model"].pop(key)
    elif fault == "parameter_shape":
        saved["world_model"][key] = saved["world_model"][key][:1]
    else:
        saved["world_model"]["unexpected_weight"] = torch.ones(1)
    torch.save(saved,path)
    with pytest.raises(RuntimeError,match="Error\\(s\\) in loading state_dict"):
        initialize_world_model(path,model)


@pytest.mark.parametrize("legacy_snapshot", [False, True], ids=["lightweight", "legacy_replay"])
def test_learning_state_resume_preserves_state_without_accessing_physics(tmp_path, legacy_snapshot):
    sampler=return_sampler_fixture(num_envs=6)
    sampler.value.fill_(3.);sampler.count.fill_(2.);sampler.effort.fill_(.2)
    sampler.probabilities.copy_(torch.arange(1, sampler.bin_count+1)/sum(range(1, sampler.bin_count+1)))
    sampler.record(torch.arange(6), torch.ones(6), torch.zeros(6, dtype=torch.bool),
                   torch.zeros(6, dtype=torch.bool), torch.zeros(6, dtype=torch.bool))
    actor = torch.nn.Sequential(torch.nn.Linear(3,4), torch.nn.ELU(),
        torch.nn.Linear(4,4), torch.nn.ELU(), torch.nn.Linear(4,2))
    critic = torch.nn.Sequential(torch.nn.Linear(3,4), torch.nn.ELU(),
        torch.nn.Linear(4,4), torch.nn.ELU(), torch.nn.Linear(4,1))
    model=WorldModel(hidden=(16,16,16))
    actor.std = torch.nn.Parameter(torch.ones(2))
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1]/"configs/teachers.yaml")
    with torch.no_grad():
        actor.std.fill_(cfg.exploration_std)
    actor.std.requires_grad_(False)
    rollout = instantiate(cfg.rollout, actor=actor, model=model, task=NS(max_step_reward=.1))
    actor_optimizers = instantiate(cfg.optimizer.actor, modules=[actor], device="cpu", _convert_='all')
    critic_optimizers = instantiate(cfg.optimizer.critic, modules=[critic], device="cpu", _convert_='all')
    learner = instantiate(
        cfg.learner, rollout=rollout, critic=critic,
        actor_optimizers=actor_optimizers, critic_optimizers=critic_optimizers,
    )
    learner.value_mean.fill_(.3); learner.value_std.fill_(1.7); learner.value_initialized.fill_(True)
    world_optimizers = instantiate(cfg.optimizer.world, modules=[model], device="cpu", _convert_='all')
    optimizer_groups = (actor_optimizers, critic_optimizers, world_optimizers)
    for module, optimizers in zip((actor,critic,model), optimizer_groups):
        assert len(optimizers) == 2  # Adam and Muon both have state to restore.
        sum(p.square().sum() for p in module.parameters()).backward()
        for optimizer in optimizers:
            optimizer.step()
    replay=filled_replay(ticks=8)
    replay.parameters['com_offsets'].fill_(.1)
    config=NS(to_serializable_dict=lambda:{})
    schedule=instantiate(cfg.schedule)
    schedule.step(0)
    runner = object.__new__(Trainer)
    runner.actor, runner.critic, runner.model = actor, critic, model
    runner.actor_optimizers, runner.critic_optimizers, runner.world_optimizers = optimizer_groups
    runner.learner, runner.replay, runner.sampler, runner.schedule = learner, replay, sampler, schedule
    runner.env_config = config
    runner.cfg = OmegaConf.create({"learner": {"gamma":.99}, "train": {"iterations":32000}})
    runner.counters = {"iteration":32000}
    path=tmp_path/'last.pt'
    state = runner.state_dict()
    assert "replay" not in state and "replay_snapshot" not in state
    if legacy_snapshot:
        torch.save(replay.state_dict(), tmp_path/'replay.pt')
        state["replay_snapshot"] = "replay.pt"
    save_training(path, state)
    saved=torch.load(path,weights_only=False)
    assert 'environment' not in saved and 'replay' not in saved
    if legacy_snapshot:
        assert saved['replay_snapshot']=='replay.pt'
    else:
        assert 'replay_snapshot' not in saved
        assert sorted(file.name for file in tmp_path.iterdir()) == ['last.pt']
    assert 'options' not in saved and 'replay_size' not in saved
    assert saved['training_config']=={'learner':{'gamma':.99},'train':{'iterations':32000}}
    assert set(saved['sampler'])=={'value','count','effort','probabilities'}
    expected={name:deepcopy(module.state_dict()) for name,module in
              (("actor",actor),("critic",critic),("model",model))}
    expected_optimizers = [[deepcopy(opt.state_dict()) for opt in group] for group in optimizer_groups]
    for name, expected_group in zip(("actor_optimizers", "critic_optimizers", "world_optimizers"), expected_optimizers):
        assert len(saved[name]) == len(expected_group)
        for actual_opt, expected_opt in zip(saved[name], expected_group):
            assert actual_opt["param_groups"] == expected_opt["param_groups"]
            torch.testing.assert_close(actual_opt["state"], expected_opt["state"], atol=0, rtol=0)
    expected_rng = random.random(), float(np.random.rand()), torch.rand(4)
    with torch.no_grad():
        for module in (actor,critic,model):
            for p in module.parameters():p.zero_()
        for group in optimizer_groups:
            for optimizer in group:
                optimizer.state.clear()
    sampler.value.zero_();sampler.count.zero_();sampler.effort.fill_(1.)
    sampler.probabilities.fill_(1/sampler.bin_count)
    learner.value_mean.zero_();learner.value_std.fill_(1.);learner.value_initialized.zero_()
    learner.gamma = .95  # Resume restores state; caller owns training configuration.
    schedule.step(1)
    runner.counters = {"iteration":-1}
    fresh_replay = empty_replay()
    runner.replay = fresh_replay
    runner.load_state_dict(load_training(path))
    assert runner.replay is fresh_replay
    assert schedule.collection_remainder==.5
    assert schedule.state_dict() == saved['schedule']
    assert runner.counters['iteration']==32000
    for name,module in (("actor",actor),("critic",critic),("model",model)):
        for k,v in module.state_dict().items():
            torch.testing.assert_close(v,expected[name][k],atol=0,rtol=0)
    for group, expected_group in zip(optimizer_groups, expected_optimizers):
        for optimizer, expected_opt in zip(group, expected_group):
            actual_opt = optimizer.state_dict()
            assert actual_opt["param_groups"] == expected_opt["param_groups"]
            torch.testing.assert_close(actual_opt["state"], expected_opt["state"], atol=0, rtol=0)
            for values in optimizer.state.values():
                if "step" in values:
                    assert values["step"].device.type == "cpu"
    actual_rng = random.random(), float(np.random.rand()), torch.rand(4)
    assert actual_rng[:2] == expected_rng[:2]
    assert torch.equal(actual_rng[2], expected_rng[2])
    assert learner.value_mean.item()==saved['value_scale']['mean'].item()
    assert learner.value_std.item()==saved['value_scale']['std'].item()
    assert learner.value_initialized.item()==saved['value_scale']['initialized'].item()
    assert learner.gamma == .95
    torch.testing.assert_close(sampler.state_dict(), saved['sampler'], atol=0, rtol=0)
    assert sampler._step == 0
    for name in ("_frames", "_rewards", "_terminated", "_clip_end", "_timed_out"):
        assert not getattr(sampler, name).any()
    if legacy_snapshot:
        assert fresh_replay.size == replay.size and fresh_replay.cursor == replay.cursor
        for name, value in replay.fields.items():
            torch.testing.assert_close(fresh_replay.fields[name], value, atol=0, rtol=0)
        for name, value in replay.parameters.items():
            torch.testing.assert_close(fresh_replay.parameters[name], value, atol=0, rtol=0)
    else:
        assert fresh_replay.size == fresh_replay.cursor == 0
        assert all(len(value) == 0 for value in fresh_replay.parameters.values())
    for actual, expected in ((learner.actor_optimizers, actor_optimizers),
                             (learner.critic_optimizers, critic_optimizers)):
        assert all(a is b for a, b in zip(actual, expected, strict=True))
    assert all(optimizer.state for group in optimizer_groups for optimizer in group)


@pytest.mark.parametrize('existing_model', [False, True])
def test_world_restore_uses_saved_values_without_physics_metadata(tmp_path, existing_model):
    source = WorldModel(24, hidden=(16,), heightmap_shape=(17, 21), dt=.03, decimation=6)
    path = tmp_path/'world.pt'
    export_world_model(path, source, {'iteration':32, 'teacher':'flat'})
    saved = torch.load(path, weights_only=False)
    assert set(saved) == {'format','world_model','model_config','counters'}
    target = WorldModel(24, hidden=(16,), heightmap_shape=(17, 21)) if existing_model else None
    loaded = load_world_model(saved, target)
    if existing_model: assert loaded is target
    assert world_model_config(loaded) == world_model_config(source)
    assert saved['model_config']['terrain_dim'] == 24
    assert saved['model_config']['heightmap_shape'] == [17, 21]
    for name,value in source.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)
    assert initialize_world_model(path, loaded) == (32, 'flat')


def test_box_architecture_checkpoints_cannot_resume_or_transfer(tmp_path):
    path = tmp_path/'old.pt'
    torch.save({'format': 'php-supermimic-world-v7'}, path)
    with pytest.raises(ValueError, match='heightmap/CNN'):
        initialize_world_model(path, WorldModel(hidden=(8,)))
    torch.save({'format': 'php-supermimic-training-v7'}, path)
    with pytest.raises(ValueError, match='training checkpoint'):
        load_training(path)


def test_legacy_world_keys_are_not_implicitly_migrated():
    model = WorldModel(hidden=(16,))
    state = dict(model.state_dict())
    state['spec.err_scale'] = state.pop('err_scale')
    with pytest.raises(RuntimeError, match='Missing key'):
        load_world_model({'model_config':world_model_config(model),'world_model':state})


def test_training_save_exports_the_same_actor_and_world_parameters(tmp_path):
    runner = object.__new__(Trainer)
    runner.output = tmp_path
    runner.actor = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ELU(), torch.nn.Linear(4, 2))
    runner.critic = torch.nn.Linear(3, 1)
    runner.model = WorldModel(hidden=(8,))
    runner.actor_optimizers = runner.critic_optimizers = runner.world_optimizers = []
    runner.learner = NS(state_dict=lambda: {"mean": torch.tensor(.3), "std": torch.tensor(1.7)})
    runner.sampler = return_sampler_fixture()
    runner.cfg = OmegaConf.create({"teacher": "low-step", "train": {"iterations": 32000}})
    runner.schedule = instantiate(OmegaConf.load(Path(__file__).resolve().parents[1]/"configs/teachers.yaml").schedule)
    runner.env_config = NS(to_serializable_dict=lambda: {"robot": "g1"})
    runner.counters = {"teacher": "low-step", "iteration": 32000}

    runner.save()
    export_world_model(tmp_path/"world_model.pt", runner.model, runner.counters)
    saved = load_training(tmp_path/"last.pt")
    actor = torch.load(tmp_path/"teacher.pt", weights_only=True)
    world = torch.load(tmp_path/"world_model.pt", weights_only=True)
    torch.testing.assert_close(actor["actor_model_state_dict"], saved["actor"], atol=0, rtol=0)
    torch.testing.assert_close(world["world_model"], saved["world_model"], atol=0, rtol=0)
    assert world["model_config"] == saved["model_config"]
    assert actor["infos"] == world["counters"] == saved["counters"]
    assert actor["iteration"] == saved["counters"]["iteration"]
    assert not {"replay", "replay_snapshot"} & saved.keys()
    assert not (tmp_path/"replay.pt").exists()
    assert validate_completed_teacher(tmp_path, "low-step", 32000) == 32000


def test_exported_teachers_load_into_php_distiller_and_route_mixed_samples(tmp_path):
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1]/"configs/teachers.yaml")
    observations = torch.randn(6, 7)
    actors, paths = [], []
    for index in range(2):
        actor = setup_ppo_actor_module(
            obs_dim_dict={"actor_obs": 7}, module_config=instantiate(cfg.model.actor),
            num_actions=2, init_noise_std=cfg.model.init_noise_std,
            device="cpu", history_length={"actor_obs": 1},
        )
        path = tmp_path/f"teacher-{index}.pt"
        teacher_checkpoint(path, actor=actor, critic=torch.nn.Linear(7, 1),
            value_scale={"mean": torch.tensor(0.), "std": torch.tensor(1.)},
            config=NS(to_serializable_dict=lambda: {}), iteration=32000, infos={})
        actors.append(actor)
        paths.append(str(path))
    policy = StudentTeacher(num_actor_obs=3, num_teacher_obs=7, num_actions=2,
        student_hidden_dims=[4], teacher_hidden_dims=list(cfg.model.actor.layer_config.hidden_dims),
        activation=cfg.model.actor.layer_config.activation, num_teachers=2)
    Distillation.load_teacher(NS(device="cpu", policy=policy), paths)
    routes = torch.tensor([1, 0, 1, 0, 0, 1])
    expected = torch.stack([actor.act_inference({"actor_obs": observations}) for actor in actors], dim=1)
    expected = expected[torch.arange(len(routes)), routes]
    torch.testing.assert_close(policy.teacher_act(observations, routes), expected, atol=1e-6, rtol=1e-5)
    order = torch.tensor([4, 2, 1, 5, 0, 3])
    torch.testing.assert_close(policy.teacher_act(observations[order], routes[order]), expected[order], atol=1e-6, rtol=1e-5)
    assert all(policy.loaded_teachers)
