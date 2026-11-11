import torch

from wbt_training.supermimic.geometry import Kinematics
from wbt_training.supermimic.world_model import vector_quat


def test_level_batched_fk_preserves_branching_com_velocities_and_state_gradients():
    urdf = '''<robot name="branching">
      <link name="root"/><link name="left"/><link name="right"/>
      <link name="fixed_tip"/><link name="moving_tip"/>
      <joint name="a" type="revolute"><parent link="root"/><child link="left"/>
        <origin xyz="0 .2 -.1" rpy=".1 .2 .3"/><axis xyz="1 0 0"/></joint>
      <joint name="b" type="revolute"><parent link="root"/><child link="right"/>
        <origin xyz="0 -.2 -.1"/><axis xyz="0 1 0"/></joint>
      <joint name="fixed" type="fixed"><parent link="left"/><child link="fixed_tip"/>
        <origin xyz=".2 0 .1"/></joint>
      <joint name="c" type="revolute"><parent link="right"/><child link="moving_tip"/>
        <origin xyz="-.2 0 -.1"/><axis xyz="0 0 1"/></joint></robot>'''
    fk = Kinematics(urdf, ["a", "b", "c"], ["moving_tip", "root", "fixed_tip", "right"])
    torch.manual_seed(17)
    state = torch.randn(12, 19)
    state[:, :3] *= 100
    state[:, 3:7] = vector_quat(torch.randn(12, 3)*.4)
    state.requires_grad_(True)
    randomized_com = torch.randn(12, 5, 3)*.1
    serial = fk.forward_serial(state, randomized_com)
    batched = fk.forward_batched(state, randomized_com)
    weights = [torch.randn_like(value) for value in serial]
    for a, b in zip(serial, batched):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    loss_a = sum((value*weight).sum() for value, weight in zip(serial, weights))
    loss_b = sum((value*weight).sum() for value, weight in zip(batched, weights))
    grad_a = torch.autograd.grad(loss_a, state)[0]
    grad_b = torch.autograd.grad(loss_b, state)[0]
    torch.testing.assert_close(grad_a, grad_b, atol=1e-5, rtol=1e-5)
    compiled = torch.compile(fk.forward_batched, fullgraph=True, backend="eager")
    for a, b in zip(batched, compiled(state, randomized_com)):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_level_batched_fk_supports_an_all_fixed_tree():
    urdf = '''<robot name="fixed"><link name="root"/><link name="tip"/>
      <joint name="fixed" type="fixed"><parent link="root"/><child link="tip"/>
      <origin xyz="1 0 0"/></joint></robot>'''
    fk = Kinematics(urdf, [], ["root", "tip"])
    state = torch.zeros(2, 13)
    state[:, 6] = 1
    state[:, 12] = 2
    for a, b in zip(fk.forward_serial(state), fk.forward_batched(state)):
        torch.testing.assert_close(a, b)
