"""Pack paired PHP clips and exact obstacle boxes for one WBT MotionLoader."""

import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from wbt_training.utils.registry import RegistryResolver, bundle_pairs


_METADATA = ("fps", "joint_names", "body_names")
_FIELDS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
EVAL_VARIANTS = range(8, 10)


@dataclass(frozen=True)
class Clip:
    motion: str  # Paths relative to the corresponding registry bundle.
    terrain: str | None
    php5_eval: bool


@dataclass(frozen=True)
class Scene:
    scene_ids: torch.Tensor
    bounds: torch.Tensor
    task_names: list[str]
    boxes: torch.Tensor  # [scene, obstacle, xyz + wxyz + size], zero-padded.
    split: list[list[Clip]]


@dataclass(frozen=True)
class PHP5Scene(Scene):
    direction: torch.Tensor  # One command timeline shared by all terrain variants.
    clip_names: list[str]


def resolve_split(host, *, evaluation=False):
    """Keep clip order and PHP5 membership fixed across restarts and evaluation."""
    if not 1 <= host.num_variants <= EVAL_VARIANTS.start:
        raise ValueError("Training requires 1–8 terrain variants. Variants 8 and 9 are reserved for evaluation.")
    sources = RegistryResolver().resolve(host.registry)
    split = getattr(host, "split", None)
    if split is not None:
        return sources, split
    if evaluation:
        warnings.warn("No saved motion split. Reconstructing PHP5 from the current registry order.", stacklevel=2)

    split = []
    for source in sources:
        bundle = []
        for i, (motion, terrain, obj) in enumerate(bundle_pairs(source.directory)):
            if terrain is None and obj is not None:
                raise ValueError(f"Expected PHP box variants for {motion}, found only {obj}")
            boxes = terrain.relative_to(source.directory).as_posix() if terrain is not None else None
            # SuperVisualMimic, Sec. 4.1. Select zero-based index 4 in each group of ten once.
            bundle.append(Clip(motion.relative_to(source.directory).as_posix(), boxes, i % 10 == 4))
        split.append(bundle)
    return sources, split


def load_clip(directory: Path, clip: Clip, variants: range, *, extra_fields=()):
    """Read one PHP motion and the requested consecutive variants of its box terrain."""
    path = directory / clip.motion
    with np.load(path, allow_pickle=False) as archive:
        motion = {key: archive[key] for key in (*_METADATA, *_FIELDS, *extra_fields)}
        if "motion_ends" in archive and archive["motion_ends"][:-1].any():
            raise ValueError(f"Expected one reference clip per terrain pair: {path}")
    if clip.terrain is None:
        boxes = np.empty((0, len(variants), 10))
    else:
        terrain = directory / clip.terrain
        boxes = np.load(terrain, allow_pickle=False)[:, variants.start:variants.stop].astype(np.float64)
        if boxes.shape[1:] != (len(variants), 10) or (boxes[..., 7:] <= 0).any():
            raise ValueError(f"Expected [obstacle, variant, xyz + wxyz + size] in {terrain}")
    return motion, boxes


def prepare_scene(host, folder: Path) -> Scene:
    """Use every motion in each teacher bundle."""
    sources, split = resolve_split(host)
    variants = range(host.num_variants)
    clips = [(family, *load_clip(source.directory, clip, variants))
             for family, (source, bundle) in enumerate(zip(sources, split, strict=True)) for clip in bundle]
    return pack_scene(sources, split, clips, folder)


def prepare_php5_scene(host, folder: Path, *, evaluation: bool = False) -> PHP5Scene:
    """Reserve every tenth motion per bundle and the last two terrain variants for evaluation."""
    sources, split = resolve_split(host, evaluation=evaluation)
    variants = EVAL_VARIANTS if evaluation else range(host.num_variants)
    clips, names, commands = [], [], []
    for family, (source, bundle) in enumerate(zip(sources, split, strict=True)):
        for clip in bundle:
            if clip.php5_eval != evaluation:
                continue
            motion, boxes = load_clip(source.directory, clip, variants, extra_fields=("vel_cmd",))
            q, v = motion["joint_pos"], motion["joint_vel"]
            if motion["vel_cmd"].shape != (len(q), 15):
                raise ValueError(f"Expected one 15-way direction command per motion frame in {clip.motion}")

            # WBT reads the cached body table. Use the generalized root with continuous quaternion signs.
            root = motion["body_names"].tolist().index("pelvis")
            quat = q[:, 3:7]
            quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
            signs = np.where((quat[1:] * quat[:-1]).sum(-1) < 0., -1., 1.)
            quat[1:] *= signs.cumprod()[:, None]
            if quat[0, 0] < 0.:
                quat *= -1.
            motion["body_pos_w"][:, root] = q[:, :3]
            motion["body_quat_w"][:, root] = quat
            motion["body_lin_vel_w"][:, root] = v[:, :3]
            motion["body_ang_vel_w"][:, root] = v[:, 3:6]
            clips.append((family, motion, boxes))
            names.append(Path(clip.motion).stem)
            commands.append(motion["vel_cmd"])

    scene = pack_scene(sources, split, clips, folder)
    direction = torch.from_numpy(np.concatenate(commands, dtype=np.float32))
    return PHP5Scene(scene.scene_ids, scene.bounds, scene.task_names, scene.boxes, split, direction, names)


def pack_scene(sources, split, clips, folder: Path) -> Scene:
    """Place each variant once, sharing the same origins between WBT, raycasts and FK."""
    names = [Path(s.reference).name.partition(":")[0].removeprefix("motions-").replace("-", "_") for s in sources]
    if len(set(names)) != len(names):
        raise ValueError("Motion sources must have distinct names for per-task metrics")
    cube = trimesh.creation.box()
    _, first, first_boxes = clips[0]
    num_variants = first_boxes.shape[1]
    bounds, corners_w = [], []
    for _, motion, boxes in clips:
        if any(not np.array_equal(motion[k], first[k]) for k in _METADATA):
            raise ValueError("Motion FPS, body and joint order must agree across clips")
        # Transform the actual vertices once. All variants of a clip use the same footprint.
        vertices = np.empty((0, num_variants, 8, 3))
        if len(boxes):
            quat = boxes[..., [4, 5, 6, 3]].reshape(-1, 4)
            rotations = Rotation.from_quat(quat).as_matrix().reshape(*boxes.shape[:2], 3, 3)
            corners = cube.vertices * boxes[..., None, 7:]
            vertices = corners @ rotations.swapaxes(-1, -2) + boxes[..., None, :3]
        points = np.concatenate((motion["body_pos_w"].reshape(-1, 3), vertices.reshape(-1, 3)))[:, :2]
        bounds.append([points.min(0), points.max(0)])
        corners_w.append(vertices)

    # Keep a two-meter guard around each path for the yaw-aligned scans.
    bounds = np.asarray(bounds)
    stride = (bounds[:, 1] - bounds[:, 0]).max(0) + 4.
    count = len(clips) * num_variants
    cols = math.ceil(math.sqrt(count))
    # ReturnSampler folds these identical, variant-major timelines onto one motion axis.
    lengths = np.tile([len(m["joint_pos"]) for _, m, _ in clips], num_variants)
    ends = lengths.cumsum() - 1
    frames = int(lengths.sum())
    payload = {key: first[key] for key in _METADATA}
    payload.update({key: np.empty((frames, *first[key].shape[1:]), dtype=first[key].dtype) for key in _FIELDS})
    payload["motion_ends"] = np.zeros(frames, dtype=bool)
    payload["motion_ends"][ends] = True
    payload["motion_idxs"] = np.empty(frames, dtype=np.int64)
    regions = np.empty((count, 2, 2), dtype=np.float32)
    scene_boxes = np.zeros((count, max(len(boxes) for _, _, boxes in clips), 10), dtype=np.float32)
    obstacles = []
    start = 0
    for scene, end in enumerate(ends):
        variant, index = divmod(scene, len(clips))
        family, motion, boxes = clips[index]
        lower = np.array([scene % cols, scene // cols]) * stride
        shift = np.r_[lower + 2. - bounds[index, 0], 0.]
        regions[scene] = lower, lower + (bounds[index, 1] - bounds[index, 0]) + 4.
        obstacles.append(corners_w[index][:, variant] + shift)
        scene_boxes[scene, :len(boxes)] = boxes[:, variant]
        scene_boxes[scene, :len(boxes), :3] = boxes[:, variant, :3] + shift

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
    vertices = np.concatenate([ground[None], *obstacles]).astype(np.float32)
    faces = cube.faces + 8 * np.arange(len(vertices))[:, None, None]
    mesh = trimesh.Trimesh(vertices.reshape(-1, 3), faces.reshape(-1, 3), process=False)
    mesh.export(folder / "terrain.obj")
    scene_ids = torch.from_numpy(np.repeat(np.arange(count), lengths))
    return Scene(scene_ids, torch.from_numpy(regions), names, torch.from_numpy(scene_boxes), split)
