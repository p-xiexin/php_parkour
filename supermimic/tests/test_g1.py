"""G1 task interfaces with CPU tensors and the Holosoma G1 robot description."""

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from holosoma.config_values.wbt.g1.command import motion_config
from holosoma.config_values.wbt.g1.reward import g1_29dof_wbt_reward
from holosoma.config_values.wbt.g1.termination import g1_29dof_wbt_termination
from hydra.utils import instantiate
from omegaconf import OmegaConf

from supermimic.g1.model import G1Model, _RunningNorm
from supermimic.g1.observation import Context, Reference
from supermimic.g1.reward import bind_reward
from thirdparty.supermimic import PolicyBatch, SuperMimic, WorldModelBatch, frozen


PACKAGE = Path(__file__).resolve().parents[1]


def test_running_norm_resumes_with_unequal_batches_and_a_constant_channel():
    samples = torch.tensor([[2., 3.], [-2., 3.], [6., 3.], [2., 3.], [7., 3.]])
    norm = _RunningNorm(2)
    norm.update(samples[:4].reshape(2, 2, 2))
    restored = _RunningNorm(2)
    restored.load_state_dict(norm.state_dict())
    restored.update(samples[4:])

    restored.eval()
    restored.update(samples)
    assert restored.count == len(samples)
    x = torch.tensor([[1., 4.]], requires_grad=True)
    scale = samples.std(0, unbiased=False) + 1e-2
    y = restored(x)
    torch.testing.assert_close(y, (x - samples.mean(0)) / scale)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], scale.reciprocal()[None])


def _environment():
    assets = PACKAGE.parent / "thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1"
    urdf = assets / "main_mesh_arm_collision_halfspherehand.urdf"
    joints = [j.get("name") for j in ET.parse(urdf).findall("joint") if j.get("type") != "fixed"]
    asset = SimpleNamespace(asset_root=str(assets), urdf_file=urdf.name)
    control = SimpleNamespace(clip_actions=True, action_clip_value=.2)
    sim_cfg = SimpleNamespace(sim=SimpleNamespace(control_decimation_steps=4))
    return SimpleNamespace(
        device="cpu", dt=.02, action_scales=torch.full((29,), .25), dof_names=joints,
        robot_config=SimpleNamespace(asset=asset, control=control),
        simulator=SimpleNamespace(simulator_config=sim_cfg, hard_dof_pos_limits=torch.tensor([[-2., 2.]]).expand(29, 2)),
        command_manager=SimpleNamespace(get_state=lambda name: SimpleNamespace(motion_cfg=motion_config)),
        termination_manager=SimpleNamespace(cfg=g1_29dof_wbt_termination),
        reward_manager=SimpleNamespace(get_term_cfg=g1_29dof_wbt_reward.terms.__getitem__),
    )


def test_imagination_and_replay_use_the_same_control_and_dynamics():
    torch.manual_seed(27)
    cfg = OmegaConf.load(PACKAGE / "configs/g1.yaml")
    env = _environment()

    def ramp(pose, scene_id, offsets):
        x = pose[..., 0, None, None] + offsets[..., 0]
        return .1 * x - pose[..., 2, None, None], torch.ones_like(x, dtype=torch.bool)

    model = G1Model(cfg.model, env, SimpleNamespace(scan=ramp))
    model.actor.eval()
    with torch.no_grad():
        model.actor.network[-1].bias[0] = 1.
    algo = SuperMimic(model, bind_reward(env), {}, horizon=2, wm_loss=instantiate(cfg.wm_loss))

    state = torch.zeros(2, 71)
    state[:, 2], state[:, 6] = .8, 1.
    q = torch.zeros(2, 29)
    p = torch.zeros(2, 14, 3)
    p[..., 2] = .8
    ref = Reference(q, q, p, state[:, None, 3:7].expand(-1, 14, -1), torch.zeros_like(p), torch.zeros_like(p))
    physics = Context(torch.zeros(2, 3), torch.zeros(2, dtype=torch.long), torch.zeros(2, 33), model.tree.com_b)
    context = physics._replace(reference=ref, default_joint_pos=q)
    start = context._replace(aligned_reference=(ref.body_pos_w, ref.body_quat_w))

    # The last observation bootstraps the value without drawing an extra action.
    rng = torch.get_rng_state()
    with frozen(model.wm, model.critic):
        trace = algo.imagine(PolicyBatch(state, q, (start, context, context)))
        assert torch.equal(rng, torch.get_rng_state())
        assert trace.rewards.shape == trace.dones.shape == (2, 2)
        (trace.rewards.sum() + model.evaluate(trace.terminal_obs).sum()).backward()
    grad = model.actor.network[-1].weight.grad
    assert grad.isfinite().all() and grad.abs().sum() > 0
    assert all(p.grad is None for m in (model.wm, model.critic) for p in m.parameters())

    # The next observation retains the raw action, while replay consumes clipped PD targets.
    actions = torch.stack((trace.obs_v[1, :, :29], trace.terminal_obs[:, :29])).detach()
    assert (actions[..., 0] > .2).all()
    controls = env.action_scales * actions.clamp(-.2, .2)
    batch = WorldModelBatch(state, controls, None, (physics,) * 2)
    predicted = algo.predict(batch)
    last = model.observe(predicted[-1], actions[-1], context)
    torch.testing.assert_close(last.obs_v, trace.terminal_obs)
    assert model.state_normalizer.count == model.target_normalizer.count == 0

    std = model.target_normalizer.get_buffer("_std")
    model.update_stats(state, controls[0])
    assert model.state_normalizer.count == model.target_normalizer.count == 2
    assert model.target_normalizer.get_buffer("_std") is std
    torch.testing.assert_close(std[0], controls[0].std(0, unbiased=False))
    with pytest.raises(ValueError, match="PD targets"):
        model.transition(state, controls[0, :, :1], physics)


def test_world_model_loss_supervises_pose_and_joints_only():
    loss = instantiate(OmegaConf.load(PACKAGE / "configs/g1.yaml").wm_loss)
    targets = torch.zeros(2, 3, 71)
    targets[..., 6] = 1.
    prediction = targets.clone()
    prediction[..., 0] = .01
    prediction[..., 6] = -1.
    prediction[..., 7:13] = 4.
    batch = WorldModelBatch(targets[0], torch.zeros(2, 3, 29), targets)
    total, terms = loss(prediction.requires_grad_(), batch)
    torch.testing.assert_close(total, torch.tensor(1 / 70))
    torch.testing.assert_close(terms["WorldModel/root_linear_velocity_rmse_m_per_s"], torch.tensor(4.))
    total.backward()
    assert not prediction.grad[..., 7:13].any()
    assert all(not value.requires_grad for value in terms.values())
