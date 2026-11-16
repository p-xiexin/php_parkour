"""Physical context, task observations, sampling and tracking."""


import inspect
import random
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.managers.termination.terms.wbt import BadTracking

from wbt_training.supermimic import environment as module
from wbt_training.supermimic.environment import (
    TransitionCapture,
    compact_context_config,
    compact_friction_startup,
    kinematic_com,
    make_environment_config,
    physical_context33,
    physical_parameters,
)
from wbt_training.supermimic.imagination import TaskObservation, TaskTransition, TensorTask
from wbt_training.supermimic.reset_sampler import ReturnQualitySampler
from wbt_training.supermimic.tools.mujoco import observation_specs, observations, relative_targets, resolve


class View:
    def __init__(self, **fields):
        for name, value in fields.items():
            setattr(self, name, value)


class CommandManager:
    def __init__(self, command):
        self.command = command

    def get_state(self, name):
        assert name == "motion_command"
        return self.command


class ReferenceCommand(MotionCommand):
    """Keep PHP robot-state properties; cache read-only reference properties."""
    def __init__(self, template, env, reference):
        self._env = env
        self.motion_cfg = template.motion_cfg
        self.tracked_body_indexes = template.tracked_body_indexes
        self.ref_body_index = template.ref_body_index
        self.reference = reference

    @property
    def joint_pos(self):
        return self.reference["joint_pos"]

    @property
    def joint_vel(self):
        return self.reference["joint_vel"]

    @property
    def body_pos_w(self):
        return self.reference["body_pos_w"]

    @property
    def body_quat_w(self):
        return self.reference["body_quat_w"]

    @property
    def body_lin_vel_w(self):
        return self.reference["body_lin_vel_w"]

    @property
    def body_ang_vel_w(self):
        return self.reference["body_ang_vel_w"]

    @property
    def ref_pos_w(self):
        return self.reference["ref_pos_w"]

    @property
    def ref_quat_w(self):
        return self.reference["ref_quat_w"]


def rays():
    y,x = torch.meshgrid(torch.linspace(-.8,.8,17),torch.linspace(-.8,.8,17),indexing="ij")
    return torch.stack((x,y,torch.full_like(x,20)),-1).reshape(289,3)


def test_actor_height_grid_preserves_heading_axes_and_obstacle_location():
    starts = rays()
    # Positive-x obstacles occupy the right-hand columns of the actor grid.
    image = (starts[:,0]>.4).reshape(17,17)
    assert image[:,-1].all() and not image[:,0].any()


def return_sampler_fixture(*, lengths=(7, 5), num_envs=3, gamma=.5, **overrides):
    ends = torch.tensor(lengths).cumsum(0)
    starts = torch.cat((torch.zeros(1, dtype=torch.long), ends[:-1]))
    markers = torch.zeros(int(ends[-1]), dtype=torch.bool)
    markers[ends-1] = True
    command = NS(
        motion=NS(motion_start_idx=starts, motion_end_idx=ends, motion_ends=markers,
                  time_step_total=int(ends[-1])),
        adaptive_timesteps_sampler=NS(num_bins=int(ends[-1]) // 4 + 1),
    )
    env = NS(device="cpu", num_envs=num_envs, dt=.25, is_evaluating=False,
             command_manager=NS(get_state=lambda name: command),
             reward_manager=NS(_term_cfgs=[NS(weight=4.), NS(weight=-.5)]))
    config = dict(horizon=20, memory=256, steepness=25., explore=.5, keep=.1)
    config.update(overrides)
    return ReturnQualitySampler(env, config, gamma)


NAMES = ["root", "right_wrist", "torso", "left_foot", "left_wrist", "right_foot", "other"]


TRACKED = [5, 2, 4, 3, 1]


EE = [3, 0, 2, 4]


def rotation(q):
    """Independent xyzw matrix oracle, used instead of production rotations."""
    x,y,z,w = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)


def quaternion(axis,angle):
    axis = torch.as_tensor(axis,dtype=angle.dtype,device=angle.device)
    return torch.cat((angle[...,None].sin()*axis,angle[...,None].cos()),-1)


def tracking_fixture(count=12,dtype=torch.float64):
    torch.manual_seed(732)
    state = torch.randn(count,71,dtype=dtype)*.12
    state[:,2] += .9
    state[:,3:7] /= state[:,3:7].norm(dim=-1,keepdim=True)
    local = torch.tensor([[0.,0.,0.],[.4,-.2,.1],[0.,0.,.3],
        [.1,.1,-.8],[.3,.2,.1],[-.1,-.1,-.8],[.1,.2,.2]],dtype=state.dtype)

    def kinematics(s,com):
        R = rotation(s[:,3:7])
        pos = s[:,:3,None]+R@local.T
        pos = pos.transpose(-1,-2)
        # Depend on joints too, so EE gradients cannot be replaced by root
        # tracking alone. Com offsets are not relevant to these test bodies.
        offsets = torch.zeros_like(pos)
        offsets[:,[TRACKED[i] for i in EE],0] = s[:,13,None]
        offsets[:,[TRACKED[i] for i in EE],1] = s[:,14,None]
        pos = pos+offsets
        quat = s[:,None,3:7].expand(-1,len(NAMES),-1)
        return pos,quat,torch.zeros_like(pos),torch.zeros_like(pos)

    task = object.__new__(TensorTask)
    task.command_template = NS(ref_body_index=2,tracked_body_indexes=TRACKED,
        motion_cfg=NS(body_names_to_track=[NAMES[i] for i in TRACKED]))
    task.body_ids,task.anchor_id = TRACKED,2
    task.tracking_ee_indices = EE
    task.termination_thresholds = (.5,.8,.5)
    task.gravity = torch.tensor([[0.,0.,-1.]],dtype=state.dtype)
    task.kinematics = kinematics
    com = torch.zeros(count,len(NAMES),3,dtype=state.dtype)
    bodies = kinematics(state,com)
    ref_pos = bodies[0][:,TRACKED].detach().clone()+torch.randn(count,len(TRACKED),3,dtype=state.dtype)*.14
    ref_q = torch.randn(count,len(TRACKED),4,dtype=state.dtype)
    ref_q /= ref_q.norm(dim=-1,keepdim=True)
    reference = {"ref_pos_w":ref_pos[:,1],"ref_quat_w":ref_q[:,1],
        "body_pos_w":ref_pos,"body_quat_w":ref_q}
    return task,state,com,bodies,reference


def reference_oracle(bodies,reference):
    bp,bq,_,_ = bodies
    ap,aR = bp[:,2],rotation(bq[:,2])
    rp,rR = reference["ref_pos_w"],rotation(reference["ref_quat_w"])
    delta = aR@rR.transpose(-1,-2)
    yaw = torch.atan2(delta[:,1,0],delta[:,0,0])
    c,s = yaw.cos(),yaw.sin()
    z,o = torch.zeros_like(c),torch.ones_like(c)
    H = torch.stack((c,-s,z,s,c,z,z,z,o),-1).reshape(-1,3,3)
    anchor = torch.cat((ap[:,:2],rp[:,2:3]),-1)
    ref_bp = anchor[:,None]+(H[:,None]@(reference["body_pos_w"]-rp[:,None])[...,None]).squeeze(-1)
    errors = torch.stack(((rp-ap).norm(dim=-1),(rR[:,2,2]-aR[:,2,2]).abs(),
        (ref_bp[:,EE]-bp[:,TRACKED][:,EE]).norm(dim=-1).amax(-1)),-1)
    return errors,ref_bp


def test_tracking_errors_match_pinned_reference_matrix_definition_with_tilt_and_body_reordering():
    task,state,com,bodies,reference = tracking_fixture()
    expected,_ = reference_oracle(bodies,reference)
    actual = task.tracking_errors(state,reference,com,bodies=bodies)
    assert actual.shape == (len(state),3)
    torch.testing.assert_close(actual,expected,atol=2e-14,rtol=2e-14)


def test_error_tilt_ignores_heading_but_keeps_roll_and_pitch():
    task,state,com,bodies,reference = tracking_fixture(4)
    q = quaternion([0.,0.,1.],torch.tensor([0.,.3,.7,1.1],dtype=state.dtype))
    bq = q[:,None].expand(-1,len(NAMES),-1)
    reference["ref_quat_w"] = torch.tensor([0.,0.,0.,1.],dtype=state.dtype).expand(4,-1)
    errors = task.tracking_errors(state,reference,com,bodies=(bodies[0],bq,*bodies[2:]))
    torch.testing.assert_close(errors[:,1],torch.zeros(4,dtype=state.dtype))
    tilt_q = quaternion([1.,0.,0.],torch.tensor([0.,.2,.5,1.],dtype=state.dtype))
    errors = task.tracking_errors(state,reference,com,bodies=(bodies[0],tilt_q[:,None].expand(-1,len(NAMES),-1),*bodies[2:]))
    torch.testing.assert_close(errors[:,1],1-rotation(tilt_q)[:,2,2])


def test_cached_targets_reproduce_native_php_post_control_hard_termination():
    task,state,com,bodies,reference = tracking_fixture(96,dtype=torch.float32)
    # Cache a target at a different (pre-control) pose, as real PHP does.
    pre = state.clone()
    pre[:,:3] -= .17
    pre[:,3:7] = quaternion([0.,0.,1.],torch.linspace(-1.,1.,len(state),dtype=state.dtype))
    # Include exact tracking alongside failures; no all-true classifier can
    # satisfy this parity check.
    pre[:8] = state[:8]
    reference["body_pos_w"][:8] = bodies[0][:8,TRACKED]
    reference["body_quat_w"][:8] = bodies[1][:8,TRACKED]
    before = task.kinematics(pre,com)
    command = ReferenceCommand(task.command_template,
        View(simulator=View(_rigid_body_pos=before[0],_rigid_body_rot=before[1])),reference)
    relative_targets(command)
    relative = command.body_pos_relative_w,command.body_quat_relative_w
    # Evaluate post-control state while preserving command f's cached targets.
    command._env = View(simulator=View(_rigid_body_pos=bodies[0],_rigid_body_rot=bodies[1]))
    command.motion = NS(has_object=False)
    env = View(num_envs=len(state),device="cpu",command_manager=CommandManager(command))
    native = object.__new__(BadTracking)
    native.env = env
    native.body_names_to_track = task.command_template.motion_cfg.body_names_to_track
    native.bad_motion_body_pos_body_indexes = torch.tensor(EE)
    native.bad_ref_pos_threshold,native.bad_ref_ori_threshold,native.bad_motion_body_pos_threshold = task.termination_thresholds
    expected = native(env)
    error = task.tracking_errors(state,reference,com,bodies=bodies,relative=relative)
    actual = (error>torch.tensor(task.termination_thresholds,dtype=error.dtype)).any(-1)
    assert expected.any() and (~expected).any()
    assert torch.equal(actual,expected)
    # Re-aligning after the control step changes the EE label; this is why
    # real BCE labels carry their cached same-frame targets explicitly.
    immediate = task.tracking_errors(state,reference,com,bodies=bodies)
    assert (error[:,2]-immediate[:,2]).abs().max() > .1


def test_supplied_frame_is_used_without_implicit_reference_advance():
    task,state,com,bodies,reference = tracking_fixture(2)
    first = task.tracking_errors(state,reference,com,bodies=bodies)
    next_reference = dict(reference)
    next_reference["ref_pos_w"] = reference["ref_pos_w"]+torch.tensor([0.,0.,.6])
    next_reference["body_pos_w"] = reference["body_pos_w"]+torch.tensor([0.,0.,.6])
    following = task.tracking_errors(state,next_reference,com,bodies=bodies)
    assert not torch.equal(first[:,0],following[:,0])
    torch.testing.assert_close(first,task.tracking_errors(state,reference,com,bodies=bodies))


@pytest.mark.parametrize("zero_error",[False,True])
def test_tracking_errors_keep_finite_state_gradients_including_exact_tracking(zero_error):
    task,state,com,_,reference = tracking_fixture(5)
    state.requires_grad_()
    if zero_error:
        # Identity orientation makes exact alignment robust to roundoff.
        with torch.no_grad():
            state[:,3:7] = torch.tensor([0.,0.,0.,1.],dtype=state.dtype)
        bodies = task.kinematics(state,com)
        reference = {"ref_pos_w":bodies[0][:,2].detach(),"ref_quat_w":bodies[1][:,2].detach(),
            "body_pos_w":bodies[0][:,TRACKED].detach(),"body_quat_w":bodies[1][:,TRACKED].detach()}
    errors = task.tracking_errors(state,reference,com)
    errors.sum().backward()
    assert state.grad is not None and torch.isfinite(state.grad).all()
    if not zero_error:
        assert state.grad[:,:3].abs().sum() > 0
        assert state.grad[:,3:7].abs().sum() > 0
        assert state.grad[:,13:15].abs().sum() > 0


def test_state_only_heads_do_not_read_force_fields_or_scan_twice():
    task,state,com,bodies,reference = tracking_fixture(3)
    scans = []
    task.dt,task.joint_limits = .02,torch.zeros(29,2)
    def scan(s):
        scans.append(True)
        return s[:,:3],s[:,None,:3]
    task.scanner = scan
    from holosoma.config_values.wbt.g1.reward import g1_29dof_wbt_reward
    from wbt_training.config_values.terrain import g1_29dof_wbt_terrain_observation
    task.reward_cfg = {k:v for k,v in g1_29dof_wbt_reward.terms.items() if k != "undesired_contacts"}
    groups = g1_29dof_wbt_terrain_observation.groups
    task.actor_terms = tuple(v for _,v in sorted(groups["actor_obs"].terms.items()))
    task.critic_terms = tuple(v for _,v in sorted(groups["critic_obs"].terms.items()))
    task.actor_noise = False
    task.height_offset,task.observation_bound = .5,100.
    reference["joint_pos"] = state[:,13:42]
    reference["joint_vel"] = state[:,42:71]
    reference["body_lin_vel_w"] = bodies[2][:,task.command_template.tracked_body_indexes]
    reference["body_ang_vel_w"] = bodies[3][:,task.command_template.tracked_body_indexes]
    action = torch.zeros(len(state),29,dtype=state.dtype)
    obs = task.observe(state,action,action,reference,com,bodies=bodies,noisy=False)
    assert isinstance(obs,TaskObservation) and len(scans) == 1
    result = task.transition_terms(state,action,action,action,reference,com,
        relative=(obs.relative_position,obs.relative_orientation),bodies=bodies)
    assert isinstance(result,TaskTransition) and result._fields == ("reward","reward_terms")
    torch.testing.assert_close(result.reward_terms["motion_global_ref_position_error_exp"],torch.exp(-(reference["ref_pos_w"]-bodies[0][:,task.anchor_id]).square().sum(-1)/.3**2))
    assert len(scans) == 1
    task.tracking_errors(state,reference,com,bodies=bodies)
    assert len(scans) == 1
    for method in (TensorTask.observe,TensorTask.transition_terms):
        assert "forces" not in inspect.signature(method).parameters


def test_supermimic_config_removes_only_contact_reward_from_a_fresh_php_copy(tmp_path,monkeypatch):
    from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale
    original = deepcopy(g1_wbt_terrain_ref_noscale.reward)
    # Exercise make_environment_config without preparing terrain or constructing Isaac.
    monkeypatch.setattr(module.RegistryResolver, "resolve", lambda *args: [NS(directory=tmp_path)])
    monkeypatch.setattr(module, "build_reference_scene", lambda *args: (None, None, None, None, None, None))
    monkeypatch.setattr(module, "prepare_reference_box_terrain", lambda cfg, **kwargs: cfg)
    cfg, _, _, _, _ = make_environment_config("locomotion",2,42,tmp_path,registry="motions-locomotion",variants=10,max_boxes=15)
    assert "undesired_contacts" not in cfg.reward.terms
    assert g1_wbt_terrain_ref_noscale.reward == original
    assert cfg.reward.terms == {name:term for name,term in original.terms.items() if name != "undesired_contacts"}


def test_fused_observations_preserve_noise_clipping_and_gradients():
    calls = []
    x = torch.tensor([[.2, -.7, 1.4]], requires_grad=True)

    def feature(env):
        calls.append(1)
        return env

    actor_term = NS(func=feature, params={}, noise=.3, scale=[2., -3., .5], clip=(-1., 1.))
    critic_term = NS(func=feature, params={}, noise=0., scale=1., clip=None)
    adapter = TensorTask.__new__(TensorTask)
    adapter.source = NS(observation_manager=NS(cfg=NS(clip_observations=.8)))
    adapter.groups = {
        "actor_obs": NS(history_length=1, concatenate=True, enable_noise=True, terms={"feature": actor_term}),
        "critic_obs": NS(history_length=1, concatenate=True, enable_noise=False, terms={"feature": critic_term}),
    }
    adapter.observation_specs = tuple((name, cfg, tuple(sorted(cfg.terms.items())))
        for name, cfg in adapter.groups.items())
    observe = partial(observations,observation_specs=adapter.observation_specs,bound=.8)
    clean = observe(x)
    torch.manual_seed(17)
    noisy = observe(x, noise=True)
    calls.clear()
    torch.manual_seed(17)
    fused = observe(x, include_noisy_actor=True)
    assert len(calls) == 2  # Each feature is evaluated once per group.
    for group in ("actor_obs", "critic_obs"):
        torch.testing.assert_close(fused[group], clean[group], rtol=0, atol=0)
    torch.testing.assert_close(fused["noisy_actor_obs"], noisy["actor_obs"], rtol=0, atol=0)
    old_grad = torch.autograd.grad(noisy["actor_obs"].sum(), x, retain_graph=True)[0]
    new_grad = torch.autograd.grad(fused["noisy_actor_obs"].sum(), x)[0]
    torch.testing.assert_close(new_grad, old_grad, rtol=0, atol=0)


def capture_input_fixture(env, command):
    """Minimal real-input surfaces shared by capture timing tests."""
    n = len(env.value)
    env.device = "cpu"
    env.base_quat = torch.tensor([[0., 0., 0., 1.]]).expand(n, -1)
    sensor = NS(data=NS(pos_w=torch.zeros(n, 3), quat_w=env.base_quat[:, [3, 0, 1, 2]]))
    env.simulator = NS(scene=NS(env_origins=torch.zeros(n, 3), sensors={"height_scanner": sensor}))
    env._supermimic_frame_clip = torch.zeros(10, dtype=torch.long)
    env._supermimic_frame_layout = torch.zeros(10, dtype=torch.long)
    env.dr_episode_count = torch.zeros(n, dtype=torch.long)
    env.default_dof_pos = torch.zeros(n, 29)
    env._supermimic_static_context = torch.zeros(n, 33)
    env._supermimic_kinematic_com = torch.zeros(n, 32, 3)
    env.action_manager.action = torch.zeros(n, 29)
    command.body_pos_relative_w = torch.zeros(n, 14, 3)
    command.body_quat_relative_w = torch.zeros(n, 14, 4)
    env.extras = {}


def test_terminal_capture_precedes_auto_reset(monkeypatch):
    recorded = []
    recorded_state = []
    command = NS(time_steps=torch.tensor([0]),
        motion=NS(time_step_total=2, motion_ends=torch.tensor([False, True])),
        motion_end_reset=torch.tensor([False]),
        adaptive_timesteps_sampler=NS(record=lambda *args: recorded.append(tuple(x.clone() for x in args))))
    env = NS(value=torch.tensor([[1.]]), obs_buf_dict={"actor_obs": torch.tensor([[1.]])},
        rew_buf=torch.tensor([2.]), time_out_buf=torch.tensor([False]),
        episode_length_buf=torch.tensor([1]), command_manager=NS(get_state=lambda name: command),
        termination_manager=NS(terminated=torch.tensor([True])),
        reward_manager=object(), is_evaluating=False,
        randomization_manager=NS(get_state=lambda _: NS(enabled=False)))  # No reward recomputation.
    monkeypatch.setattr(module, "physical_state", lambda e: torch.cat((e.value, torch.zeros(len(e.value), 5), torch.ones(len(e.value), 1), torch.zeros(len(e.value), 64)), -1))
    control=NS(_applied_position_targets=torch.ones(1,1))
    env.action_manager=NS(iter_terms=lambda: [("joint_control",control)])
    env._compute_reward = lambda: None
    def record(*args):
        recorded.append(tuple(value.clone() for value in args))
        recorded_state.append(env.value.item())
    command.adaptive_timesteps_sampler.record = record
    def step(action):
        env.value.fill_(3.)
        env._compute_reward()
        env.value.fill_(-7.)
        # PHP reset clears processed actions, but not the applied-target cache.
        env.termination_manager.terminated.zero_()
        return env.obs_buf_dict, env.rew_buf, torch.tensor([True]), env.extras
    env.step = step
    original = env._compute_reward
    capture_input_fixture(env, command)
    capture = module.TransitionCapture(env, torch.zeros(32, dtype=torch.long), torch.zeros(32, dtype=torch.long))
    current, _ = capture.step(torch.ones(1, 1))
    assert current["state"][0,0].item() == 1
    assert current["next_state"][0,0].item() == 3
    assert current["state_valid"].item()
    assert current["target_q"].item()==1
    assert env.value.item() == -7
    assert current["terminated"].item() and not current["truncated"].item()
    assert len(recorded) == 1 and len(recorded[0]) == 5
    assert [value.item() for value in recorded[0]] == [0,2.,False,True,False]
    assert recorded_state == [-7.]
    capture.close()
    assert env._compute_reward is original


def test_capture_returns_native_php_tracking_and_episode_infos_unchanged(monkeypatch):
    n = 5
    command = NS(time_steps=torch.arange(n),
        motion=NS(time_step_total=10, motion_ends=torch.tensor([False, False, False, True, True] + [False] * 5)),
        motion_end_reset=torch.zeros(n, dtype=torch.bool), adaptive_timesteps_sampler=NS())
    env = NS(value=torch.ones(n, 1), obs_buf_dict={"actor_obs": torch.ones(n, 1)},
        rew_buf=torch.arange(1., n + 1), time_out_buf=torch.tensor([False, True, False, True, False]),
        episode_length_buf=torch.arange(10, 10 + n), command_manager=NS(get_state=lambda _: command),
        termination_manager=NS(terminated=torch.tensor([True, False, False, True, False])),
        is_evaluating=False, randomization_manager=NS(get_state=lambda _: NS(enabled=False)),
        action_manager=NS(iter_terms=lambda: [("joint_control", NS(_applied_position_targets=torch.ones(n, 29)))]))
    capture_input_fixture(env, command)
    sampler = command.adaptive_timesteps_sampler
    tracking = {f"motion/error_{name}": torch.arange(n, dtype=torch.float32)+i for i, name in enumerate((
        "ref_pos", "ref_rot", "ref_lin_vel", "ref_ang_vel", "body_pos", "body_rot",
        "body_lin_vel", "body_ang_vel", "joint_pos", "joint_vel"))}
    episode = {"rew_motion_relative_body_position_error_exp": torch.tensor([.2,.3,.4]),
               "rew_action_rate_l2": torch.tensor([-.2,-.3,-.4])}
    env.extras = {"episode": episode, "to_log": tracking, "raw_episode": {"raw_rew_action_rate_l2": torch.ones(3)}}
    expected = deepcopy(env.extras)
    native_output = env.obs_buf_dict, env.rew_buf, torch.tensor([True, True, False, True, False]), env.extras
    events = []
    recorded = []
    def reward():
        events.append("reward")
    def record(*args):
        events.append("record")
        recorded.append(tuple(value.clone() for value in args))
        assert env.value.eq(99.).all()
    sampler.record = record
    env._compute_reward = reward
    monkeypatch.setattr(module, "physical_state", lambda _: torch.cat((env.value, torch.zeros(n, 5), torch.ones(n, 1), torch.zeros(n, 64)), -1))
    def step(action):
        env._compute_reward()
        # PHP 已在重置前生成原生infos；之后可以更新参考帧及物理状态。
        events.append("reset")
        command.time_steps.zero_()
        command.motion_end_reset.zero_()
        env.value.fill_(99.)
        env.termination_manager.terminated.zero_()
        return native_output
    env.step = step
    capture = module.TransitionCapture(env, torch.zeros(32, dtype=torch.long), torch.zeros(32, dtype=torch.long))
    current, output = capture.step(torch.zeros(n, 29))
    assert events == ["reward", "reset", "record"]
    assert len(recorded) == 1 and len(recorded[0]) == 5
    assert recorded[0][0].tolist() == list(range(n))
    torch.testing.assert_close(recorded[0][1], native_output[1], rtol=0, atol=0)
    assert recorded[0][2].tolist() == [True,False,False,False,False]
    assert recorded[0][3].tolist() == [False,False,True,True,False]
    assert recorded[0][4].tolist() == [False,True,False,False,False]
    assert capture.clip_end.tolist() == [False, False, True, True, False]
    assert output is native_output and output[3] is env.extras
    assert output[3]["to_log"] is tracking and len(tracking) == 10
    assert output[3]["episode"] is episode
    for section, values in expected.items():
        for name, value in values.items():
            torch.testing.assert_close(output[3][section][name], value, rtol=0, atol=0)
    assert current["next_state"][:,0].eq(1.).all()
    capture.close()


def context_fixture():
    n=3
    names=[f"joint_{i}" for i in reversed(range(29))]
    pose={name:(i-14)*.02 for i,name in enumerate(names)}
    nominal=torch.tensor([pose[name] for name in names])
    calibration=torch.stack((torch.linspace(-.01,.01,29),torch.zeros(29),torch.linspace(.01,-.01,29)))
    mu=torch.tensor([[.3],[.75],[1.2]])
    material=torch.zeros(n,4,3);material[...,:2]=mu[:,None]
    base=torch.zeros(n,3,7);base[...,6]=1.;base[:,1,0]=.012
    actual=base.clone();offset=torch.tensor([[.02,-.04,.03],[0.,0.,0.],[-.02,.04,-.03]])
    actual[:,1,:3]+=offset
    data=NS(joint_stiffness=torch.arange(29.)[None].expand(n,-1)+1,
            joint_damping=torch.arange(29.)[None].expand(n,-1)*.1+.1,
            joint_armature=torch.full((n,29),.01),
            joint_effort_limits=torch.full((n,29),88.),joint_vel_limits=torch.full((n,29),32.),
            joint_pos_limits=torch.tensor([-2.,2.])[None,None].expand(n,29,2).clone(),
            joint_friction_coeff=torch.full((n,29),.01),
            joint_dynamic_friction_coeff=torch.full((n,29),.02),
            joint_viscous_friction_coeff=torch.full((n,29),.03))
    view=NS(**{method:(lambda field=field:getattr(data,field)) for field,method in (
        ('joint_stiffness','get_dof_stiffnesses'),('joint_damping','get_dof_dampings'),
        ('joint_armature','get_dof_armatures'),('joint_effort_limits','get_dof_max_forces'),
        ('joint_vel_limits','get_dof_max_velocities'),('joint_pos_limits','get_dof_limits'))})
    view.get_dof_friction_properties=lambda:torch.stack((data.joint_friction_coeff,
        data.joint_dynamic_friction_coeff,data.joint_viscous_friction_coeff),-1)
    spawn=NS(articulation_props={'enabled_self_collisions':True,'solver_position_iteration_count':8},
             rigid_props={'linear_damping':0.,'angular_damping':0.},collision_props=None,mass_props=None)
    resolved=NS(dt=.002,gravity=(0.,0.,-9.81),
        physx={'solver_type':1,'max_position_iteration_count':8,'max_velocity_iteration_count':4},
        physics_material={'static_friction':1.,'dynamic_friction':1.,'restitution':0.})
    sim=NS(default_coms=base,_robot=NS(body_names=['pelvis','torso_link','foot'],data=data,
        root_physx_view=view,cfg=NS(spawn=spawn)),sim=NS(cfg=resolved))
    ground=NS(static_friction=1.,dynamic_friction=1.,restitution=0.,mesh_type='load_obj',obj_file_path='flat.obj')
    env=NS(num_envs=n,device='cpu',simulator=sim,dof_names=names,default_dof_pos=nominal[None]+calibration,
           terrain_manager=NS(get_state=lambda _:ground),
           robot_config=NS(torso_name='torso_link',init_state=NS(default_joint_angles=pose),
               asset=NS(link_physics=None),control=NS(control_mode='implicit_position_target')))
    physical={'mass':torch.tensor([[1.,2.,3.]]).expand(n,-1).clone(),
              'inertia':torch.eye(3).flatten()[None,None].expand(n,3,-1).clone(),
              'com':actual,'material':material}
    return env,physical,mu,calibration,offset


def test_context_order_is_mu_then_config_joint_offsets_then_actual_torso_delta():
    env,physical,mu,calibration,offset=context_fixture()
    actual=physical_context33(env,physical)
    assert actual.shape==(3,33)
    torch.testing.assert_close(actual[:,:1],mu)
    torch.testing.assert_close(actual[:,1:30],calibration)
    torch.testing.assert_close(actual[:,30:],offset)


def test_scalar_friction_writer_sets_all_shapes_and_both_channels_once():
    values=torch.zeros(3,4,3);values[...,2]=.7;written=[]
    view=NS(get_material_properties=lambda:values,
            set_material_properties=lambda array,ids:written.append((array,ids)))
    env=NS(num_envs=3,simulator=NS(_robot=NS(root_physx_view=view)))
    sampler=NS(draw=lambda spec,env_ids,device:torch.tensor([.3,.75,1.2])[env_ids])
    compact_friction_startup(env,sampler=sampler)
    array,ids=written[0]
    assert ids.dtype==torch.int32
    torch.testing.assert_close(array[:,:,0],torch.tensor([.3,.75,1.2])[:,None].expand(-1,4))
    torch.testing.assert_close(array[:,:,1],array[:,:,0])
    assert torch.count_nonzero(array[:,:,2])==0
    torch.testing.assert_close(values[:,:,2],torch.full((3,4),.7))


@dataclass
class Term:
    func:str
    params:dict


@dataclass
class Randomization:
    setup_terms:dict
    reset_terms:dict


@dataclass
class Config:
    randomization:Randomization


def test_compact_randomization_is_a_config_copy_and_has_no_ankle_or_shape_draws():
    names=['randomize_robot_rigid_body_material_startup','setup_dof_pos_bias','actuator_randomizer_state',
           'setup_action_delay_buffers','randomize_base_com_startup','push_randomizer_state']
    setup={name:Term('original:'+name,{'enabled':True}) for name in names}
    setup['setup_dof_pos_bias'].params['dof_pos_bias_additive_overrides']={'ankle':[-.05,.05]}
    original=Config(Randomization(setup,{'randomize_dof_state':Term('reset',{})}))
    old=deepcopy(original)
    updated=compact_context_config(original)
    assert original==old
    assert 'randomize_robot_rigid_body_material_startup' not in updated.randomization.setup_terms
    material=updated.randomization.setup_terms['compact_friction_startup']
    assert material.func.endswith(':compact_friction_startup') and material.params['friction_range']==[.3,1.2]
    assert updated.randomization.setup_terms['setup_dof_pos_bias'].params['dof_pos_bias_additive_overrides']=={}
    assert updated.randomization.setup_terms['actuator_randomizer_state'].params['enable_pd_gain'] is False
    assert updated.randomization.setup_terms['setup_action_delay_buffers'].params['enabled'] is False


def test_unknown_setup_draw_is_not_silently_excluded_from_the_context():
    names=['randomize_robot_rigid_body_material_startup','setup_dof_pos_bias','actuator_randomizer_state',
           'setup_action_delay_buffers','randomize_base_com_startup','push_randomizer_state','randomize_mass']
    cfg=Config(Randomization({name:Term(name,{}) for name in names},{}))
    with pytest.raises(ValueError,match='Unrepresented'):compact_context_config(cfg)


def test_real_php_preset_keeps_other_tasks_unchanged_and_replaces_material_draw():
    from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale
    before=deepcopy(g1_wbt_terrain_ref_noscale.randomization)
    updated=compact_context_config(deepcopy(g1_wbt_terrain_ref_noscale))
    assert g1_wbt_terrain_ref_noscale.randomization==before
    assert updated.randomization.setup_terms['compact_friction_startup'].params['friction_range']==[.3,1.2]
    assert updated.randomization.setup_terms['setup_dof_pos_bias'].params['dof_pos_bias_additive_overrides']=={}


@pytest.mark.parametrize("cached_targets", [False, True])
@pytest.mark.parametrize("custom_scaling", [False, True])
def test_direct_task_outputs_and_gradients_match_php(cached_targets, custom_scaling):
    from wbt_training.config_values.terrain import g1_29dof_wbt_terrain_observation
    from holosoma.config_values.wbt.g1.reward import g1_29dof_wbt_reward
    task,s,com,_,ref = tracking_fixture(3)
    cfg = deepcopy(g1_29dof_wbt_terrain_observation)
    if custom_scaling:
        cfg = replace(cfg,clip_observations=.15,groups={name:replace(group,terms={key:replace(term,
            scale=-.3 if i%2 else 1.7,clip=(-.2,.2),noise=.07)
            for i,(key,term) in enumerate(sorted(group.terms.items()))}) for name,group in cfg.groups.items()})
    specs = observation_specs(NS(observation_manager=NS(cfg=cfg)))
    task.actor_terms = tuple(v for _,v in sorted(cfg.groups["actor_obs"].terms.items()))
    task.critic_terms = tuple(v for _,v in sorted(cfg.groups["critic_obs"].terms.items()))
    task.actor_noise = cfg.groups["actor_obs"].enable_noise
    task.observation_bound,task.height_offset = cfg.clip_observations,.5
    task.reward_cfg = {k:v for k,v in g1_29dof_wbt_reward.terms.items() if k != "undesired_contacts"}
    limits = torch.stack((torch.full((29,),-.2),torch.full((29,),.2)),1).to(s)
    task.dt,task.joint_limits = .02,limits
    task.scanner = lambda x: (x[:,:3],x[:,None,:3].expand(-1,289,-1)*.5)
    for key,width in (("joint_pos",29),("joint_vel",29)):
        ref[key] = torch.randn(3,width,dtype=s.dtype)
    ref["body_lin_vel_w"] = torch.randn(3,len(TRACKED),3,dtype=s.dtype)
    ref["body_ang_vel_w"] = torch.randn(3,len(TRACKED),3,dtype=s.dtype)
    previous,default = torch.zeros_like(s[:,13:42]),torch.full_like(s[:,13:42],.05)
    cached = task.aligned_reference(ref,task.kinematics(s+.01,com)) if cached_targets else None

    def run(direct):
        x = s.clone().requires_grad_()
        a = torch.full_like(previous,.1,requires_grad=True)
        bodies = task.kinematics(x,com)
        torch.manual_seed(91)
        if direct:
            obs = task.observe(x,a,default,ref,com,bodies=bodies)
            transition = task.transition_terms(x,a,previous,default,ref,com,relative=cached,bodies=bodies)
            values = [obs.actor,obs.critic,obs.actor_noisy,transition.reward,*transition.reward_terms.values()]
        else:
            pos,hits = task.scanner(x)
            sim = NS(robot_root_states=x,dof_pos=x[:,13:42],dof_vel=x[:,42:71],hard_dof_pos_limits=limits,
                _rigid_body_pos=bodies[0],_rigid_body_rot=bodies[1],_rigid_body_vel=bodies[2],_rigid_body_ang_vel=bodies[3],
                scene=NS(sensors={"height_scanner":NS(data=NS(pos_w=pos,ray_hits_w=hits))}))
            env = NS(num_envs=3,device=x.device,simulator=sim,base_quat=x[:,3:7],default_dof_pos=default,
                action_manager=NS(action=a,prev_action=previous))
            cmd = ReferenceCommand(task.command_template,env,ref)
            relative_targets(cmd)
            env.command_manager = CommandManager(cmd)
            obs = observations(env,specs,task.observation_bound,include_noisy_actor=True)
            if cached is not None: cmd.body_pos_relative_w,cmd.body_quat_relative_w = cached
            terms = [resolve(c.func)(env,**c.params) for c in task.reward_cfg.values()]
            reward = torch.zeros(3)
            for value,(_,c) in zip(terms,task.reward_cfg.items()): reward=reward+value*c.weight*.02
            values = [obs["actor_obs"],obs["critic_obs"],obs["noisy_actor_obs"],reward,*terms]
        loss = sum(v.square().mean() for v in values)
        return values,torch.autograd.grad(loss,(x,a))

    expected,expected_grad = run(False)
    actual,actual_grad = run(True)
    for x,y in zip(expected,actual): torch.testing.assert_close(x,y,rtol=0,atol=0)
    for x,y in zip(expected_grad,actual_grad): torch.testing.assert_close(x,y,rtol=1e-10,atol=1e-10)


def test_collection_copies_only_replay_inputs_before_step():
    root=torch.zeros(2,13);root[:,6]=1.
    sensor=NS(data=NS(pos_w=root[:,:3],quat_w=root[:,[6,3,4,5]]))
    # No contacts, rigid-body states, PD diagnostics, delay queues or ray hits exist.
    sim=NS(robot_root_states=root,dof_pos=torch.zeros(2,29),dof_vel=torch.zeros(2,29),
        scene=NS(env_origins=torch.zeros(2,3),sensors={"height_scanner":sensor}))
    cmd=NS(time_steps=torch.tensor([0,1]),body_pos_relative_w=torch.zeros(2,5,3),
        body_quat_relative_w=torch.zeros(2,5,4))
    env=NS(simulator=sim,command_manager=NS(get_state=lambda _:cmd),device="cpu",
        action_manager=NS(action=torch.zeros(2,29)),_supermimic_frame_clip=torch.tensor([0,0]),
        _supermimic_frame_layout=torch.tensor([0,0]),dr_episode_count=torch.zeros(2),episode_length_buf=torch.zeros(2),
        default_dof_pos=torch.zeros(2,29),base_quat=root[:,3:7],
        _supermimic_static_context=torch.zeros(2,33),_supermimic_kinematic_com=torch.zeros(2,7,3))
    # Only the step method is needed here; callback timing is tested separately.
    capture = object.__new__(TransitionCapture)
    capture.previous = None
    capture.frame_clip = capture.frame_layout = torch.zeros(32, dtype=torch.long)
    capture.env = env
    capture.command = cmd
    capture.sampler = NS(record=lambda *args: None)
    capture.clip_end = torch.zeros(2, dtype=torch.bool)
    cmd.motion_end_reset = torch.zeros(2, dtype=torch.bool)
    capture.terminated = torch.zeros(2, dtype=torch.bool)
    capture.truncated = torch.zeros(2, dtype=torch.bool)
    env.time_out_buf = torch.zeros(2, dtype=torch.bool)
    control = NS(_applied_position_targets=torch.ones(2, 29))
    env.action_manager.iter_terms = lambda: [("joint_control", control)]
    env.obs_buf_dict = {"actor_obs": torch.ones(2, 3), "critic_obs": torch.ones(2, 4)}
    def step(_):
        root[:, 0] = 9.
        capture.next_state = module.physical_state(env)
        root[:, 0] = 99.
        cmd.time_steps.fill_(7)
        cmd.body_pos_relative_w.fill_(9.)
        env._supermimic_static_context.fill_(9.)
        return env.obs_buf_dict, torch.zeros(2), torch.zeros(2, dtype=torch.bool), {}
    env.step = step
    record, _ = capture.step(torch.zeros(2, 29))
    assert record["frame"].tolist() == [0, 1]
    assert (record["next_state"][:, 0] == 9.).all()
    assert {"continuous", "state_valid", "target_q", "next_state"} <= record.keys()
    assert "episode" not in record
    root[:,0]=9.;cmd.body_pos_relative_w.fill_(9.);env._supermimic_static_context.fill_(9.)
    assert (record["state"][:,0]==0).all()
    assert not record["relative_body_target_pos"].any()


def test_task_initialization_reads_config_without_executing_observation_functions():
    from wbt_training.config_values.terrain import g1_29dof_wbt_terrain_observation
    from holosoma.config_values.wbt.g1.reward import g1_29dof_wbt_reward
    original=g1_29dof_wbt_terrain_observation
    cfg=replace(original,groups={name:replace(group,terms={key:replace(term,func="must_not_import_this_module:observe")
        for key,term in group.terms.items()}) for name,group in original.groups.items()})
    motion=NS(motion_ends=torch.zeros(64,dtype=torch.bool))
    cmd=NS(motion=motion,tracked_body_indexes=TRACKED,ref_body_index=2,
        _tracked_body_indexes_in_motion=TRACKED,_ref_body_index_in_motion=2)
    tracking={"body_names_to_track":NAMES,"bad_motion_body_pos_body_names":[NAMES[0]],
        "bad_ref_pos_threshold":.5,"bad_ref_ori_threshold":.8,"bad_motion_body_pos_threshold":.5}
    rewards={k:v for k,v in g1_29dof_wbt_reward.terms.items() if k!="undesired_contacts"}
    env=NS(device="cpu",num_envs=2,dt=.02,max_episode_length=500,default_dof_pos=torch.zeros(2,29),
        robot_config=NS(control=NS(clip_actions=True,action_clip_value=10.)),action_scales=1.,
        simulator=NS(hard_dof_pos_limits=torch.zeros(29,2)),observation_manager=NS(cfg=cfg),
        command_manager=NS(get_state=lambda _:cmd),termination_manager=NS(cfg=NS(terms={"bad_tracking":NS(params=tracking)})),
        reward_manager=NS(_term_names=list(rewards),_term_cfgs=list(rewards.values())))
    task=TensorTask(env,object(),NS(ray_starts=torch.zeros(289,3)))
    assert task.height_slice==slice(93,382)
    assert task.motion is motion and task.body_ids is TRACKED
    assert not hasattr(task,"source") and not hasattr(task,"command_template")
    for term,(_,original_term) in zip(task.actor_terms,sorted(cfg.groups["actor_obs"].terms.items())):
        assert term is original_term


@pytest.mark.parametrize('failure,timeout,clip_end,push',[
    (False,False,False,False),(True,False,False,False),(False,True,False,False),
    (True,True,False,False),(False,False,True,False),(False,False,False,True),
    (False,True,True,False),(True,True,True,False),(True,False,True,False)])
def test_capture_preserves_terminal_state_before_reset_or_push(monkeypatch,failure,timeout,clip_end,push):
    events=[]
    recorded=[]
    command=NS(time_steps=torch.tensor([4]),motion=NS(time_step_total=10,motion_ends=torch.zeros(10,dtype=torch.bool)),
        motion_end_reset=torch.tensor([False]),adaptive_timesteps_sampler=NS(record=lambda *args:events.append('record')))
    command.motion.motion_ends[5] = clip_end
    control=NS(_applied_position_targets=torch.zeros(1,1))
    env=NS(value=torch.tensor([[1.]]),obs_buf_dict={'actor_obs':torch.ones(1,1)},
        command_manager=NS(get_state=lambda _:command),
        action_manager=NS(iter_terms=lambda:[('joint_control',control)]),is_evaluating=False,
        termination_manager=NS(terminated=torch.tensor([failure])),time_out_buf=torch.tensor([timeout]),
        episode_length_buf=torch.tensor([7]),rew_buf=torch.ones(1))
    capture_input_fixture(env, command)
    reads=[]
    def state(e):
        reads.append(e.value.item())
        return torch.cat((e.value, torch.zeros(len(e.value), 5), torch.ones(len(e.value), 1), torch.zeros(len(e.value), 64)), -1)
    monkeypatch.setattr(module,'physical_state',state)
    env._compute_reward=lambda:events.append('reward')
    def record(*args):
        events.append('record')
        recorded.append(tuple(value.clone() for value in args))
    command.adaptive_timesteps_sampler.record=record
    def step(action):
        control._applied_position_targets.fill_(2.)
        env.value.fill_(3.)  # Physical result, before reset or external perturbation.
        env._compute_reward()
        events.append('reset')
        env.termination_manager.terminated.zero_()
        env.time_out_buf.zero_()
        command.time_steps.fill_(8 if failure or timeout or clip_end else 5)
        command.motion_end_reset.fill_(clip_end)
        env.value.fill_(99. if failure or timeout or clip_end or push else 3.)
        events.append('returned')
        return env.obs_buf_dict,env.rew_buf,torch.tensor([failure or timeout]),env.extras
    env.step=step
    rng_python, rng_numpy, rng_torch = random.getstate(), np.random.get_state(), torch.get_rng_state()
    capture=module.TransitionCapture(env, torch.zeros(32, dtype=torch.long), torch.zeros(32, dtype=torch.long))
    current,result=capture.step(torch.ones(1,1))
    assert events==['reward','reset','returned','record']
    assert len(recorded)==1 and len(recorded[0])==5
    assert [value.item() for value in recorded[0]]==[
        4,1.,failure and not (timeout or clip_end),clip_end,timeout and not clip_end]
    assert reads == [1., 3.]
    assert current['terminated'].item()==failure and current['truncated'].item()==timeout
    assert current['state_valid'].item()
    assert current['next_state'][0,0].item()==3.
    assert env.value.item()==(99. if failure or timeout or clip_end or push else 3.)
    assert current['frame'].item()==4 and current['state'][0,0].item()==1.
    assert current['target_q'].item()==2.
    assert not current['relative_body_target_pos'].any()
    assert result[1].item()==1. and result[2].item()==(failure or timeout)
    second,_ = capture.step(torch.ones(1,1))
    assert second['continuous'].item() == (not (failure or timeout or clip_end or push))
    assert second['state_valid'].item()
    assert random.getstate() == rng_python
    after_numpy = np.random.get_state()
    assert after_numpy[0] == rng_numpy[0] and after_numpy[2:] == rng_numpy[2:]
    np.testing.assert_array_equal(after_numpy[1], rng_numpy[1])
    assert torch.equal(torch.get_rng_state(), rng_torch)
    capture.close()


def test_php_push_counter_zero_identifies_only_executed_pushes():
    from holosoma.managers.randomization.terms.locomotion import PushRandomizerState, apply_pushes
    pushed=[]
    env=NS(device='cpu',dt=.02,is_evaluating=False,num_envs=2,_push_robots=lambda ids:pushed.extend(ids.tolist()))
    state=object.__new__(PushRandomizerState)
    state.env=env;state.enabled=True;state.push_robot_counter=torch.tensor([24,0]);state.push_robot_plot_counter=torch.zeros(2,dtype=torch.long)
    state.push_interval_s=torch.tensor([.5,.5]);state._max_push_vel_tensor=torch.ones(6)*.1
    state.resample=lambda ids,sampler:None
    env.randomization_manager=NS(get_state=lambda _:state)
    state.step(None)
    apply_pushes(env,sampler=None)
    assert pushed==[0] and state.push_robot_counter.tolist()==[0,1]
    state.reset(torch.tensor([0]),None)
    state.step(None)
    assert state.push_robot_counter.tolist()==[1,2]  # A reset alone is not a push.


def test_php_action_reset_preserves_actual_pd_target_cache():
    from holosoma.managers.action.terms.joint_control import JointPositionTargetActionTerm
    term=object.__new__(JointPositionTargetActionTerm)
    term._raw_actions=torch.ones(2,29);term._processed_actions=torch.ones(2,29)*2
    term._applied_position_targets=torch.ones(2,29)*3
    term.reset(torch.tensor([0]))
    assert not term._raw_actions[0].any() and not term._processed_actions[0].any()
    torch.testing.assert_close(term._applied_position_targets,torch.ones(2,29)*3)


def test_kinematic_com_reads_physics_in_kinematic_order_without_env_cache():
    com = torch.zeros(2, 2, 7)
    com[:, 0, :3] = torch.tensor([1., 2., 3.])
    com[:, 1, :3] = torch.tensor([4., 5., 6.])
    view = NS(get_coms=lambda:com, get_masses=lambda:torch.ones(2, 2),
              get_inertias=lambda:torch.zeros(2, 2, 9), get_material_properties=lambda:torch.ones(2, 2, 3))
    env = NS(num_envs=2, device='cpu', simulator=NS(_robot=NS(
        body_names=['torso', 'pelvis'], root_physx_view=view)))
    fk = NS(names=['pelvis', 'extra', 'torso'], com=torch.tensor([[0.,0.,0.],[7.,8.,9.],[0.,0.,0.]]))
    keys = set(vars(env))
    actual = kinematic_com(env, fk)
    expected = torch.tensor([[4.,5.,6.],[7.,8.,9.],[1.,2.,3.]]).expand(2,-1,-1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert set(vars(env)) == keys
    physics = physical_parameters(env)
    com.zero_()
    assert physics['com'][:,0,:3].eq(torch.tensor([1.,2.,3.])).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('change', ['none', 'quaternion_sign', 'position', 'velocity', 'episode', 'frame', 'clip', 'terrain'])
def test_capture_owns_continuity_between_steps(monkeypatch, change):
    command = NS(time_steps=torch.tensor([4]), motion=NS(time_step_total=32, motion_ends=torch.zeros(32,dtype=torch.bool)),
        motion_end_reset=torch.tensor([False]), adaptive_timesteps_sampler=NS(record=lambda *args:None))
    env = NS(value=torch.ones(1,1), obs_buf_dict={'actor_obs':torch.ones(1,4),'critic_obs':torch.ones(1,5)},
        command_manager=NS(get_state=lambda _:command), randomization_manager=NS(get_state=lambda _:NS(enabled=False)),
        action_manager=NS(iter_terms=lambda:[('joint_control',NS(_applied_position_targets=torch.zeros(1,29)))]),
        is_evaluating=False, termination_manager=NS(terminated=torch.tensor([False])),
        time_out_buf=torch.tensor([False]), episode_length_buf=torch.tensor([7]), rew_buf=torch.ones(1))
    capture_input_fixture(env,command)
    s=torch.zeros(1,71);s[:,6]=1
    monkeypatch.setattr(module,'physical_state',lambda env:s.clone())
    env._compute_reward=lambda:None
    def step(action):
        s[:,0].add_(1);env._compute_reward();command.time_steps.add_(1)
        return env.obs_buf_dict,env.rew_buf,torch.tensor([False]),env.extras
    env.step=step
    clip,terrain=torch.zeros(32,dtype=torch.long),torch.zeros(32,dtype=torch.long)
    capture=module.TransitionCapture(env,clip,terrain)
    first,_=capture.step(torch.zeros(1,29));assert not first['continuous'].any()
    if change=='quaternion_sign':s[:,3:7].neg_()
    if change=='position':s[:,0].add_(.1)
    if change=='velocity':s[:,7].add_(.1)
    if change=='episode':env.dr_episode_count.add_(1)
    if change=='frame':command.time_steps.add_(1)
    if change=='clip':clip[5]=1
    if change=='terrain':terrain[5]=1
    second,_=capture.step(torch.zeros(1,29))
    assert second['continuous'].item()==(change in ('none','quaternion_sign'))
    capture.close()
