"""每类任务的一组原始动作与地形，用于浏览器预览。"""
from pathlib import Path

import numpy as np
import torch
import trimesh
from holosoma.managers.command.terms.wbt import FAKE_BODY_NAME_ALIASES, MotionLoader

from wbt_training.utils.registry import bundle_pairs
from ..env.data import make_box_mesh


TASK_LABELS = {
    "locomotion": "平地行走",
    "low-step": "低速台阶",
    "high-step": "高速台阶",
    "low-climb-76": "低速攀爬",
    "high-climb-76": "高速攀爬",
}
_MOTION_FILES = {
    "locomotion": "cfg0006_stand_2.0s_run_forward_1.4s_stand_2.0s_motion.npz",
    "low-step": "forward_walk0.5s_step0.5s_motion.npz",
    "high-step": "run_forward_0.6s_step0.5s_motion.npz",
    "low-climb-76": "forward_walk0.6s_step0.7s_motion.npz",
    "high-climb-76": "run_forward_0.6s_step0.8s_motion.npz",
}


class PreviewMotion:
    def __init__(self, task, body_names, joint_names, registry_root=None, *, source_dir=None):
        root = Path.home() / ".cache/php-parkour" if registry_root is None else Path(registry_root)
        directory = root / f"motions-{task}" if source_dir is None else Path(source_dir)
        pairs = bundle_pairs(directory)
        self.source, terrain, _ = next((pair for pair in pairs if pair[0].name == _MOTION_FILES[task]), pairs[0])
        self.task, self.label = task, self.source.stem.removesuffix("_motion")
        aliases = [FAKE_BODY_NAME_ALIASES.get(name, name) for name in body_names]
        self.body_names, self.joint_names = aliases, list(joint_names)
        self.motion = MotionLoader(str(self.source), self.body_names, self.joint_names, "cpu")
        self.start, self.end = 0, int(self.motion.motion_ends.nonzero()[-1, 0])
        root_body = int(self.motion._body_indexes[0])
        self.offset = self.motion._body_pos_w[0, root_body].numpy().copy()
        self.offset[2] = 0.

        # 只取匹配 NPY 的第 0 个变体；原始箱体四元数为 wxyz。
        boxes = np.load(terrain, allow_pickle=False)[:, 0].copy() if terrain else np.empty((0, 10))
        boxes[:, 3:7] = boxes[:, [4, 5, 6, 3]]
        obstacles = make_box_mesh(torch.as_tensor(boxes, dtype=torch.float32))
        points = np.concatenate((self.motion._body_pos_w.numpy().reshape(-1, 3), obstacles.vertices))
        bounds = np.stack((points[:, :2].min(0) - 2., points[:, :2].max(0) + 2.))
        ground = make_box_mesh(torch.empty(0, 10), ground_bounds=bounds)
        self.mesh = trimesh.util.concatenate((obstacles, ground))
        # 地形移到局部原点；动作保留原坐标，由控制器统一减 offset。
        self.mesh.vertices = np.asarray(self.mesh.vertices, dtype=np.float32).astype(np.float64) - self.offset
