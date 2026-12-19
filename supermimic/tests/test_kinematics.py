"""Numerical and gradient checks for floating-base forward kinematics."""

import math

import pytest
import torch

from supermimic.geom.kinematics import build_tree, forward_kinematics, link_pose


# Link order, joint order and output order differ. A fixed joint attaches the tip.
URDF = """
<robot name="fork">
  <link name="tip"><inertial><origin xyz=".25 0 0"/></inertial></link>
  <link name="arm"/>
  <link name="root"><inertial><origin xyz=".5 0 0"/></inertial></link>
  <link name="side"/>
  <joint name="tool" type="fixed">
    <parent link="arm"/><child link="tip"/><origin xyz="1 0 0"/>
  </joint>
  <joint name="hinge" type="revolute">
    <parent link="root"/><child link="arm"/><origin xyz="1 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="spin" type="continuous">
    <parent link="root"/><child link="side"/><origin xyz="0 1 0" rpy="0 0 1.5707963267948966"/>
  </joint>
</robot>
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp FK runs on CUDA")
def test_warp_fk_matches_torch_state_gradients():
    # Repeated outputs and shared ancestors must accumulate into the same state gradient.
    state = torch.randn(2, 3, 17, generator=torch.Generator().manual_seed(12))
    state[..., 3:7] = torch.nn.functional.normalize(state[..., 3:7], dim=-1)

    def evaluate(device):
        tree = build_tree(URDF, ["spin", "hinge"], device)
        ids = torch.tensor([tree.body_names.index(k) for k in ("tip", "side", "arm", "tip")], device=device)
        x = state.to(device).requires_grad_()
        outputs = forward_kinematics(tree, *x.split((13, 2, 2), -1), ids)
        grad, = torch.autograd.grad(sum(t.sin().sum() for t in outputs), x)
        return tuple(t.detach().cpu() for t in (*outputs, grad))

    torch.testing.assert_close(evaluate("cuda"), evaluate("cpu"), atol=1e-5, rtol=1e-5)


def test_link_poses_and_com_velocities():
    tree = build_tree(URDF, ["spin", "hinge"], "cpu")
    ids = torch.tensor([tree.body_names.index(name) for name in ("tip", "root", "side")])
    state = torch.tensor([2., -3., .9, 0., 0., 0., 1., 0., .25, 0., 0., 0., .5, 0., math.pi/2, -3., 2.])
    p_w, quat_w_b, v_w, omega_w = forward_kinematics(tree, *state.split((13, 2, 2)), ids)
    c = math.sqrt(.5)
    torch.testing.assert_close(p_w, torch.tensor([[3., -2., .9], [2., -3., .9], [2., -2., .9]]))
    torch.testing.assert_close(quat_w_b, torch.tensor([[0., 0., c, c], [0., 0., 0., 1.], [0., 0., c, c]]))
    # The root origin is stationary. The tip COM adds a 0.25 m lever arm.
    torch.testing.assert_close(v_w, torch.tensor([[-3.125, .5, 0.], [0., .25, 0.], [-.5, 0., 0.]]))
    torch.testing.assert_close(omega_w, torch.tensor([[0., 0., 2.5], [0., 0., .5], [0., -3., .5]]))


def test_stationary_root_com_with_rotated_offsets():
    tree = build_tree(URDF, ["spin", "hinge"], "cpu")
    ids = torch.tensor([tree.body_names.index(name) for name in ("root", "tip")])
    state = torch.zeros(2, 17)
    state[:, 5:7] = math.sqrt(.5)
    state[:, 12] = 1.
    com_b = tree.com_b.repeat(2, 1, 1)
    com_b[1, 0, 0] = 1.

    # At 90 degrees yaw, both COM offsets lie along world Y. The tip COM is 2.25 m from the root origin.
    p_w, _, v_w, _ = forward_kinematics(tree, *state.split((13, 2, 2), -1), ids, com_b)
    torch.testing.assert_close(p_w[:, 0], state[:, :3])
    torch.testing.assert_close(v_w[:, 0], state[:, 7:10])
    torch.testing.assert_close(v_w[:, 1], torch.tensor([[-1.75, 0., 0.], [-1.25, 0., 0.]]))


def test_com_offsets_cannot_expand_the_state_batch():
    tree = build_tree(URDF, ["spin", "hinge"], "cpu")
    ids = torch.tensor([tree.body_names.index(name) for name in ("root", "tip")])
    state = torch.zeros(2, 1, 17)
    state[..., 6] = 1.
    root, q, qd = state.split((13, 2, 2), -1)
    with pytest.raises(RuntimeError):
        forward_kinematics(tree, root, q, qd, ids, tree.com_b.expand(3, -1, -1))
    with pytest.raises(ValueError, match="xyz"):
        forward_kinematics(tree, root, q, qd, ids, tree.com_b[:, :1])


def test_pose_matches_batched_tree_and_gradients():
    tree = build_tree(URDF, ["spin", "hinge"], "cpu", dtype=torch.double)
    links = [tree.body_names.index(name) for name in ("tip", "side", "root")]
    ids = torch.tensor(links)
    state = torch.randn(2, 3, 17, dtype=torch.double, generator=torch.Generator().manual_seed(42))
    state[..., 3:7] = torch.nn.functional.normalize(state[..., 3:7], dim=-1)
    state.requires_grad_()
    com_b = tree.com_b.repeat(3, 1, 1)
    com_b[:, tree.body_names.index("tip"), 1] += torch.tensor([0., .2, -.1])
    root, q, qd = state.split((13, 2, 2), -1)
    p_w, quat_w_b, v_w, omega_w = forward_kinematics(tree, root, q, qd, ids, com_b)
    assert p_w.shape == v_w.shape == omega_w.shape == (2, 3, 3, 3)
    assert quat_w_b.shape == (2, 3, 3, 4)
    for i, body_id in enumerate(links):
        single = forward_kinematics(tree, root[:, i], q[:, i], qd[:, i], ids, com_b[i])
        torch.testing.assert_close(v_w[:, i], single[2])
        expected = p_w[..., i, :], quat_w_b[..., i, :]
        actual = link_pose(tree, root[..., :7], q, body_id)
        torch.testing.assert_close(actual, expected)
        full_grad = torch.autograd.grad(sum(x.sum() for x in expected), state, retain_graph=True)[0]
        pose_grad = torch.autograd.grad(sum(x.sum() for x in actual), state)[0]
        torch.testing.assert_close(pose_grad, full_grad)


def test_forward_gradcheck_and_compilation():
    tree = build_tree(URDF, ["hinge", "spin"], "cpu", dtype=torch.double)
    tip = tree.body_names.index("tip")
    ids = torch.tensor([tree.body_names.index("side"), tip])
    state = torch.linspace(-.4, .4, 17, dtype=torch.double).requires_grad_()
    com_b = tree.com_b.clone().requires_grad_()

    def fk(s, offsets):
        return forward_kinematics(tree, *s.split((13, 2, 2)), ids, offsets)

    assert torch.autograd.gradcheck(fk, (state, com_b), fast_mode=True)

    def evaluate(s, offsets):
        return fk(s, offsets), link_pose(tree, s[:7], s[13:15], tip)

    compiled = torch.compile(evaluate, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(state, com_b), evaluate(state, com_b))


def test_fixed_chain_without_dofs():
    urdf = """<robot name="rigid"><link name="base"/><link name="sensor"/>
    <joint name="mount" type="fixed"><parent link="base"/><child link="sensor"/>
      <origin xyz="0 1 0"/></joint></robot>"""
    tree = build_tree(urdf, [], "cpu")
    sensor = tree.body_names.index("sensor")
    state = torch.zeros(2, 13)
    state[:, 6] = 1.
    state[:, 12] = 2.
    q = state[:, 13:]
    p_w, quat_w_b, v_w, _ = forward_kinematics(tree, state, q, q, torch.tensor([sensor]))
    torch.testing.assert_close(link_pose(tree, state[:, :7], q, sensor), (p_w[:, 0], quat_w_b[:, 0]))
    torch.testing.assert_close(v_w[:, 0], torch.tensor([[-2., 0., 0.], [-2., 0., 0.]]))
