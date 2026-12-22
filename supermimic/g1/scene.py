"""Pack paired PHP clips and exact obstacle boxes for one WBT MotionLoader."""

import math
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from wbt_training.utils.registry import RegistryResolver, bundle_pairs


_METADATA = ("fps", "joint_names", "body_names")
_FIELDS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")


def _clips(sources, num_variants):
    for family, source in enumerate(sources):
        for path, terrain, obj in bundle_pairs(source.directory):
            with np.load(path, allow_pickle=False) as archive:
                motion = {key: archive[key] for key in (*_METADATA, *_FIELDS)}
                if "motion_ends" in archive and archive["motion_ends"][:-1].any():
                    raise ValueError(f"Expected one reference clip per terrain pair: {path}")
            if terrain is None:
                if obj is not None:
                    raise ValueError(f"Expected PHP box variants for {path}, found only {obj}")
                boxes = np.empty((0, num_variants, 10))
            else:
                boxes = np.load(terrain, allow_pickle=False)[:, :num_variants].astype(np.float64)
                if boxes.shape[1:] != (num_variants, 10) or (boxes[..., 7:] <= 0).any():
                    raise ValueError(f"Expected [obstacle, variant, xyz + wxyz + size] in {terrain}")
            yield family, motion, boxes


def prepare_scene(host, folder: Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Write WBT's NPZ and OBJ. Task names follow the same source order as motion_idxs."""
    sources = RegistryResolver().resolve(host.registry)
    names = [Path(s.reference).name.partition(":")[0].removeprefix("motions-").replace("-", "_") for s in sources]
    if len(set(names)) != len(names):
        raise ValueError("Motion sources must have distinct names for per-task metrics")
    cube = trimesh.creation.box()
    clips, bounds = [], []
    for family, motion, boxes in _clips(sources, host.num_variants):
        if clips and any(not np.array_equal(motion[k], clips[0][1][k]) for k in _METADATA):
            raise ValueError("Motion FPS, body and joint order must agree across clips")
        # Transform the actual vertices once. All variants of a clip use the same footprint.
        vertices = np.empty((0, host.num_variants, 8, 3))
        if len(boxes):
            quat = boxes[..., [4, 5, 6, 3]].reshape(-1, 4)
            rotations = Rotation.from_quat(quat).as_matrix().reshape(*boxes.shape[:2], 3, 3)
            corners = cube.vertices * boxes[..., None, 7:]
            vertices = corners @ rotations.swapaxes(-1, -2) + boxes[..., None, :3]
        points = np.concatenate((motion["body_pos_w"].reshape(-1, 3), vertices.reshape(-1, 3)))[:, :2]
        bounds.append([points.min(0), points.max(0)])
        clips.append((family, motion, vertices))

    # Keep a two-meter guard around each path for the yaw-aligned scans.
    bounds = np.asarray(bounds)
    stride = (bounds[:, 1] - bounds[:, 0]).max(0) + 4.
    count = len(clips) * host.num_variants
    cols = math.ceil(math.sqrt(count))
    # ReturnSampler folds these identical, variant-major timelines onto one motion axis.
    lengths = np.tile([len(m["joint_pos"]) for _, m, _ in clips], host.num_variants)
    ends = lengths.cumsum() - 1
    frames = int(lengths.sum())
    first = clips[0][1]
    payload = {key: first[key] for key in _METADATA}
    payload.update({key: np.empty((frames, *first[key].shape[1:]), dtype=first[key].dtype) for key in _FIELDS})
    payload["motion_ends"] = np.zeros(frames, dtype=bool)
    payload["motion_ends"][ends] = True
    payload["motion_idxs"] = np.empty(frames, dtype=np.int64)
    regions = np.empty((count, 2, 2), dtype=np.float32)
    obstacles = []
    start = 0
    for scene, end in enumerate(ends):
        variant, index = divmod(scene, len(clips))
        family, motion, vertices = clips[index]
        lower = np.array([scene % cols, scene // cols]) * stride
        shift = np.r_[lower + 2. - bounds[index, 0], 0.]
        regions[scene] = lower, lower + (bounds[index, 1] - bounds[index, 0]) + 4.
        obstacles.append(vertices[:, variant] + shift)

        # Reuse the same translation for the free root, reference bodies and collision mesh.
        rows = slice(start, end + 1)
        for key in _FIELDS:
            payload[key][rows] = motion[key]
        payload["joint_pos"][rows, :3] += shift
        payload["body_pos_w"][rows] += shift
        payload["motion_idxs"][rows] = family
        start = end + 1
    np.savez(folder / "motion.npz", **payload)

    extent = stride * [cols, math.ceil(count / cols)]
    ground = cube.vertices * np.r_[extent, .1] + np.r_[extent / 2, -.05]
    boxes = np.concatenate([ground[None], *obstacles]).astype(np.float32)
    faces = cube.faces + 8 * np.arange(len(boxes))[:, None, None]
    mesh = trimesh.Trimesh(boxes.reshape(-1, 3), faces.reshape(-1, 3), process=False)
    mesh.export(folder / "terrain.obj")
    return torch.from_numpy(np.repeat(np.arange(count), lengths)), torch.from_numpy(regions), names
