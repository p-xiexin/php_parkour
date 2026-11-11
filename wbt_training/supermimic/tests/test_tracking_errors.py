"""State-only task heads preserve reference errors and real PHP labels."""

from copy import deepcopy
from types import SimpleNamespace as NS
import inspect

import pytest
import torch

from holosoma.managers.termination.terms.wbt import BadTracking
from wbt_training.supermimic.environment import (
    CommandManager, ReferenceCommand, TaskObservation, TaskTransition, TensorTask, View,
    configure_world_model, make_config,
)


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


def fixture(count=12,dtype=torch.float64):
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
    task,state,com,bodies,reference = fixture()
    expected,_ = reference_oracle(bodies,reference)
    actual = task.tracking_errors(state,reference,com,bodies=bodies)
    assert actual.shape == (len(state),3)
    torch.testing.assert_close(actual,expected,atol=2e-14,rtol=2e-14)


def test_error_tilt_ignores_heading_but_keeps_roll_and_pitch():
    task,state,com,bodies,reference = fixture(4)
    q = quaternion([0.,0.,1.],torch.tensor([0.,.3,.7,1.1],dtype=state.dtype))
    bq = q[:,None].expand(-1,len(NAMES),-1)
    reference["ref_quat_w"] = torch.tensor([0.,0.,0.,1.],dtype=state.dtype).expand(4,-1)
    errors = task.tracking_errors(state,reference,com,bodies=(bodies[0],bq,*bodies[2:]))
    torch.testing.assert_close(errors[:,1],torch.zeros(4,dtype=state.dtype))
    tilt_q = quaternion([1.,0.,0.],torch.tensor([0.,.2,.5,1.],dtype=state.dtype))
    errors = task.tracking_errors(state,reference,com,bodies=(bodies[0],tilt_q[:,None].expand(-1,len(NAMES),-1),*bodies[2:]))
    torch.testing.assert_close(errors[:,1],1-rotation(tilt_q)[:,2,2])


def test_cached_targets_reproduce_native_php_post_control_hard_termination():
    task,state,com,bodies,reference = fixture(96,dtype=torch.float32)
    # Cache a target at a different (pre-control) pose, as real PHP does.
    pre = state.clone()
    pre[:,:3] -= .17
    pre[:,3:7] = quaternion([0.,0.,1.],torch.linspace(-1.,1.,len(state),dtype=state.dtype))
    # Include exact tracking alongside failures; no all-true classifier can
    # satisfy this parity check.
    pre[:8] = state[:8]
    reference["body_pos_w"][:8] = bodies[0][:8,TRACKED]
    reference["body_quat_w"][:8] = bodies[1][:8,TRACKED]
    before = task.body_state(pre,com)
    command = ReferenceCommand(task.command_template,
        View(simulator=View(_rigid_body_pos=before[0],_rigid_body_rot=before[1])),reference)
    task.relative_targets(command)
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
    task,state,com,bodies,reference = fixture(2)
    first = task.tracking_errors(state,reference,com,bodies=bodies)
    next_reference = dict(reference)
    next_reference["ref_pos_w"] = reference["ref_pos_w"]+torch.tensor([0.,0.,.6])
    next_reference["body_pos_w"] = reference["body_pos_w"]+torch.tensor([0.,0.,.6])
    following = task.tracking_errors(state,next_reference,com,bodies=bodies)
    assert not torch.equal(first[:,0],following[:,0])
    torch.testing.assert_close(first,task.tracking_errors(state,reference,com,bodies=bodies))


@pytest.mark.parametrize("zero_error",[False,True])
def test_tracking_errors_keep_finite_state_gradients_including_exact_tracking(zero_error):
    task,state,com,_,reference = fixture(5)
    state.requires_grad_()
    if zero_error:
        # Identity orientation makes exact alignment robust to roundoff.
        with torch.no_grad():
            state[:,3:7] = torch.tensor([0.,0.,0.,1.],dtype=state.dtype)
        bodies = task.body_state(state,com)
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
    task,state,com,bodies,reference = fixture(3)
    scans = []
    task.source = NS(dt=.02,simulator=NS(hard_dof_pos_limits=torch.zeros(29,2)))
    def scan(s):
        scans.append(True)
        return s[:,:3],s[:,None,:3]
    task.scanner = scan
    def tracking_reward(env):
        assert not hasattr(env.simulator,"contact_forces_history")
        assert not hasattr(env,"compact_contact_strengths")
        return env.simulator.dof_pos[:,0].square()
    task.reward_specs = [("tracking",NS(weight=2.,params={}),tracking_reward)]
    task.observations = lambda env,include_noisy_actor: {
        "actor_obs":env.simulator.dof_pos,"critic_obs":env.simulator.dof_vel}
    action = torch.zeros(len(state),29,dtype=state.dtype)
    obs = task.observe(state,action,action,reference,com,bodies=bodies,noisy=False)
    assert isinstance(obs,TaskObservation) and len(scans) == 1
    result = task.transition_terms(state,action,action,action,reference,com,
        relative=(obs.relative_position,obs.relative_orientation),bodies=bodies)
    assert isinstance(result,TaskTransition) and result._fields == ("reward","reward_terms")
    torch.testing.assert_close(result.reward,state[:,13].square()*.04)
    assert len(scans) == 1
    task.tracking_errors(state,reference,com,bodies=bodies)
    assert len(scans) == 1
    for method in (TensorTask.observe,TensorTask.transition_terms,TensorTask.body_state):
        assert "forces" not in inspect.signature(method).parameters


def test_full_reference_settings_are_stored_without_contact_configuration():
    settings = {"context_dim":33,"max_boxes":15,"terrain_representation":"heading_local_boxes",
        "backend":"yhx1203-supermimic-parkour-f398519-full-world-model"}
    env = NS()
    configure_world_model(env,settings)
    assert env._supermimic_world_settings == settings
    assert not hasattr(env,"_supermimic_contact_settings")
    with pytest.raises(ValueError,match="no custom contact"):
        configure_world_model(env,{**settings,"contact_dim":5})


def test_supermimic_config_removes_only_contact_reward_from_a_fresh_php_copy(tmp_path,monkeypatch):
    from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale
    from wbt_training.utils import checkpoint
    original = deepcopy(g1_wbt_terrain_ref_noscale.reward)
    # Exercise make_config without preparing terrain or constructing Isaac.
    monkeypatch.setattr(checkpoint,"apply_preprocess_hook",lambda cfg:cfg)
    cfg,_ = make_config("locomotion",2,42,tmp_path,registry="motions-locomotion",variants=10)
    assert "undesired_contacts" not in cfg.reward.terms
    assert g1_wbt_terrain_ref_noscale.reward == original
    assert cfg.reward.terms == {name:term for name,term in original.terms.items() if name != "undesired_contacts"}
