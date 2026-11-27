"""动作/地形保持同一坐标系，只加载当前选择的原始配对。"""
import numpy as np
import torch

from wbt_training.supermimic.tools.preview_motion import PreviewMotion, _MOTION_FILES


def test_preview_loads_one_pair_and_shifts_only_terrain(tmp_path):
    folder = tmp_path / "motions-low-step"
    folder.mkdir()
    source = folder / _MOTION_FILES["low-step"]
    q = np.zeros((3, 9)); q[:, 7:] = [.1, .2]
    p = np.tile([[[10., 20., .8], [10., 20., .05]]], (3, 1, 1))
    quat = np.tile([1., 0., 0., 0.], (3, 2, 1))
    np.savez(source, fps=np.array([50]), joint_pos=q, joint_vel=np.zeros((3, 8)),
             body_pos_w=p, body_quat_w=quat, body_lin_vel_w=np.zeros_like(p),
             body_ang_vel_w=np.zeros_like(p), body_names=np.array(["pelvis", "left_ankle_roll_link"]),
             joint_names=np.array(["j1", "j2"]))
    terrain = np.array([[[12., 20., .5, np.sqrt(.5), 0., 0., np.sqrt(.5), 2., 1., 1.],
                         [25., 30., 2., 1., 0., 0., 0., 8., 8., 4.]]])
    np.save(folder / source.name.replace("_motion.npz", "_terrain.npy"), terrain)
    # 未选中的文件故意不是合法动作；装载整个 registry 会报错。
    np.savez(folder / "unused_motion.npz", unused=np.zeros(1))
    np.save(folder / "unused_terrain.npy", np.empty((0, 2, 10)))

    pair = PreviewMotion("low-step", ["pelvis", "left_foot_contact_point"], ["j2", "j1"], tmp_path)
    assert pair.source == source and pair.start == 0 and pair.end == 2
    np.testing.assert_array_equal(pair.offset, [10., 20., 0.])
    torch.testing.assert_close(pair.motion.get_joint_pos(torch.tensor([0])), torch.tensor([[.2, .1]]))
    torch.testing.assert_close(pair.motion._body_quat_w[0, 0], torch.tensor([0., 0., 0., 1.]))
    np.testing.assert_allclose(pair.motion._body_pos_w.numpy(), p)
    assert pair.motion._body_indexes.tolist() == [0, 1]
    obstacles = [part for part in pair.mesh.split() if part.bounds[1, 2] > .5]
    assert len(obstacles) == 1
    np.testing.assert_allclose(obstacles[0].bounds, [[1.5, -1., 0.], [2.5, 1., 1.]], atol=1e-6)
    np.testing.assert_array_equal(np.load(folder / source.name.replace("_motion.npz", "_terrain.npy")), terrain)


def test_preview_motion_only_locomotion_gets_ground(tmp_path):
    folder = tmp_path / "motions-locomotion"
    folder.mkdir()
    source = folder / _MOTION_FILES["locomotion"]
    p = np.array([[[0., 0., .8]], [[1., 0., .8]]])
    np.savez(source, fps=np.array([50]), joint_pos=np.zeros((2, 8)), joint_vel=np.zeros((2, 7)),
             body_pos_w=p, body_quat_w=np.tile([1., 0., 0., 0.], (2, 1, 1)),
             body_lin_vel_w=np.zeros_like(p), body_ang_vel_w=np.zeros_like(p),
             body_names=np.array(["pelvis"]), joint_names=np.array(["joint"]))
    pair = PreviewMotion("locomotion", ["pelvis"], ["joint"], tmp_path)
    assert len(pair.mesh.split()) == 1
    np.testing.assert_allclose(pair.mesh.bounds, [[-2., -2., -.1], [3., 2., 0.]])
