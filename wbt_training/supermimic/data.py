"""机器人与场景数据准备，以及 PHP 文件输入。"""
from __future__ import annotations

import atexit
import dataclasses
import io
import json
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from holosoma.config_types.terrain import MeshType

from .geometry import quat_mul, quat_rotate, vector_quat
from wbt_training.utils.registry import RegistryResolver, bundle_pairs


def prepare_kinematics(urdf, joints, bodies):
    """解析 URDF，准备按树层执行 FK 所需的张量与索引。"""
    tree = ET.fromstring(urdf)
    names = [link.attrib["name"] for link in tree.findall("link")]
    links = {name: i for i, name in enumerate(names)}
    rows = []
    children = set()
    for joint in tree.findall("joint"):
        parent = links[joint.find("parent").attrib["link"]]
        child = links[joint.find("child").attrib["link"]]
        children.add(child)
        origin = joint.find("origin")
        xyz = [float(v) for v in (origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.attrib.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        axis = joint.find("axis")
        axis = [float(v) for v in (axis.attrib.get("xyz", "1 0 0") if axis is not None else "1 0 0").split()]
        if joint.attrib["type"] != "fixed" and joint.attrib["name"] not in joints:
            raise ValueError(f"Unmodelled moving joint {joint.attrib['name']}")
        index = joints.index(joint.attrib["name"]) if joint.attrib["name"] in joints else -1
        rows.append((parent, child, index, xyz, rpy, axis))
    roots = set(range(len(names)))-children
    if len(roots) != 1:
        raise ValueError("Expected single URDF root")
    root = roots.pop()
    ordered = []
    known = {root}
    while rows:
        remaining = []
        for row in rows:
            if row[0] in known:
                ordered.append(row)
                known.add(row[1])
            else:
                remaining.append(row)
        if len(remaining) == len(rows):
            raise ValueError("Disconnected/cyclic URDF")
        rows = remaining
    edges = [(r[0], r[1], r[2]) for r in ordered]
    output_indices = [links[b] for b in bodies]
    offset = torch.tensor([r[3] for r in ordered], dtype=torch.float32)
    axis = torch.tensor([r[5] for r in ordered], dtype=torch.float32)
    rpy = torch.tensor([r[4] for r in ordered], dtype=torch.float32)
    quat_x = vector_quat(torch.stack((rpy[:, 0], torch.zeros(len(rpy)), torch.zeros(len(rpy))), -1))
    quat_y = vector_quat(torch.stack((torch.zeros(len(rpy)), rpy[:, 1], torch.zeros(len(rpy))), -1))
    quat_z = vector_quat(torch.stack((torch.zeros(len(rpy)), torch.zeros(len(rpy)), rpy[:, 2]), -1))
    origin_quat = quat_mul(quat_mul(quat_z, quat_y), quat_x)
    com_b = []
    for link in tree.findall("link"):
        origin = link.find("inertial/origin")
        com_b.append([float(v) for v in (origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()])
    com = torch.tensor(com_b, dtype=torch.float32)

    depths = {root: 0}
    for parent, child, _ in edges:
        depths[child] = depths[parent]+1
    groups = [[i for i, (_, child, _) in enumerate(edges) if depths[child] == depth]
        for depth in range(1, max(depths.values())+1)]
    previous, packed, levels = [root], [root], []
    for edge_ids in groups:
        rows = [edges[i] for i in edge_ids]
        levels.append((torch.tensor([previous.index(p) for p, _, _ in rows]),
            torch.tensor(edge_ids), torch.tensor([max(j, 0) for _, _, j in rows]),
            torch.tensor([j >= 0 for _, _, j in rows], dtype=torch.float32)))
        previous = [child for _, child, _ in rows]
        packed.extend(previous)
    return dict(names=names, root=root, joint_count=len(joints), offset=offset, axis=axis,
        origin_quat=origin_quat, com=com, levels=levels,
        packed_output_ids=torch.tensor([packed.index(i) for i in output_indices]),
        output_link_ids=torch.tensor(output_indices))


def prepare_box_cases(cases, frame_layout, *, max_boxes, quaternion="wxyz"):
    if not isinstance(max_boxes, int) or max_boxes < 1 or not len(cases):
        raise ValueError("Require at least one case and a positive fixed max_boxes")
    if quaternion not in ("xyzw", "wxyz"):
        raise ValueError("Specify box quaternion order explicitly as xyzw or wxyz")
    table = torch.zeros(len(cases), max_boxes, 10)
    valid = torch.zeros(len(cases), max_boxes, dtype=torch.bool)
    for i,case in enumerate(cases):
        value = torch.as_tensor(case, dtype=torch.float32)
        if value.ndim != 2 or value.shape[-1] != 10:
            raise ValueError(f"Case {i} must have shape [boxes,10]")
        if len(value) > max_boxes:
            raise ValueError(f"Case {i} has {len(value)} boxes, exceeding fixed K={max_boxes}")
        value = value.clone()
        if quaternion == "wxyz":
            value[:, 3:7] = value[:, [4,5,6,3]]
        table[i,:len(value)] = value
        valid[i,:len(value)] = True
    padding = torch.zeros_like(table)
    padding[..., 2], padding[..., 6] = -50., 1.
    return torch.where(valid[..., None], table, padding), torch.as_tensor(frame_layout, dtype=torch.long)


def make_box_mesh(boxes, valid=None, *, ground_bounds=None, ground_z=0., ground_thickness=.1):
    """Build the exact same OBBs used by the model, without vertex/yaw noise.

    ``ground_bounds`` is [[xmin,ymin],[xmax,ymax]]. An optional thin ground box
    has its TOP at ground_z; it is separate from all world-model obstacle slots.
    """
    import trimesh
    array = torch.as_tensor(boxes).detach().cpu().numpy().reshape(-1,10)
    mask = (array[:,7:] > 0).all(-1) if valid is None else torch.as_tensor(valid).cpu().numpy().reshape(-1)
    pieces = []
    for box in array[mask]:
        if not np.isfinite(box).all() or np.any(box[7:] <= 0) or not np.isclose(np.linalg.norm(box[3:7]),1,atol=1e-5):
            raise ValueError("Mesh construction requires valid finite exact boxes")
        transform = trimesh.transformations.quaternion_matrix(box[[6,3,4,5]])
        transform[:3,3] = box[:3]
        pieces.append(trimesh.creation.box(extents=box[7:],transform=transform))
    if ground_bounds is not None:
        bounds = np.asarray(ground_bounds,dtype=np.float64)
        if bounds.shape != (2,2) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]) or ground_thickness <= 0:
            raise ValueError("Ground needs finite ordered XY bounds and positive thickness")
        ground = trimesh.creation.box(extents=[*(bounds[1]-bounds[0]),ground_thickness])
        ground.apply_translation([*((bounds[0]+bounds[1])/2),ground_z-ground_thickness/2])
        pieces.append(ground)
    return trimesh.util.concatenate(pieces) if pieces else trimesh.Trimesh(vertices=np.empty((0,3)),faces=np.empty((0,3),dtype=np.int64))


def build_reference_scene(registry, variants, max_boxes):
    """Reconstruct the original motion/box layout directly from paired PHP data."""

    pairs = bundle_pairs(Path(registry).resolve())
    metadata_keys = {"fps","joint_names","body_names"}
    required = metadata_keys | {"joint_pos","joint_vel","body_pos_w","body_quat_w",
                                "body_lin_vel_w","body_ang_vel_w"}
    sources, terrains, lengths, bounds = [], [], [], []
    for motion_path,terrain_path,obj_path in pairs:
        if terrain_path is None and obj_path is not None:
            raise ValueError("Original exact-box preparation does not approximate legacy OBJ terrain")
        with np.load(motion_path,allow_pickle=False) as archive:
            data = {key:archive[key] for key in archive.files}
        if required-set(data):
            raise ValueError(f"Missing motion fields in {motion_path}: {sorted(required-set(data))}")
        length = len(data["joint_pos"])
        if length < 2:
            raise ValueError(f"Motion needs at least two frames: {motion_path}")
        ends = data.get("motion_ends",np.r_[np.zeros(length-1,dtype=bool),True])
        if ends.shape != (length,) or not bool(ends[-1]) or bool(ends[:-1].any()):
            raise ValueError("Each original motion/terrain pair must represent exactly one source clip")
        data["motion_ends"] = ends.astype(bool)
        data["motion_idxs"] = np.zeros(length,dtype=np.int64)  # this registry is one motion family
        if sources:
            if set(data) != set(sources[0]) or any(not np.array_equal(data[k],sources[0][k]) for k in metadata_keys):
                raise ValueError("Motion metadata/keys differ across the paired registry")
        for key,value in data.items():
            if key not in metadata_keys and (value.ndim < 1 or len(value) != length):
                raise ValueError(f"Unsupported non-frame motion field: {key}")
            if value.dtype.kind in "fc" and not np.isfinite(value).all():
                raise ValueError(f"Nonfinite motion field {key} in {motion_path}")
        terrain = np.load(terrain_path,allow_pickle=False) if terrain_path is not None else np.zeros((0,variants,10))
        if (terrain.ndim != 3 or terrain.shape[-1] != 10 or terrain.shape[1] < variants or
            terrain.shape[0] > max_boxes or not np.isfinite(terrain).all() or
            np.any(terrain[...,7:] <= 0) or
            not np.allclose(np.linalg.norm(terrain[...,3:7],axis=-1),1.,atol=1e-5,rtol=0)):
            raise ValueError(f"Expected finite positive original boxes/wxyz with enough variants and K<={max_boxes}: {terrain_path}")
        terrain = terrain[:,:variants].astype(np.float64)
        points = data["body_pos_w"].reshape(-1,3)
        low,high = points[:,:2].min(0),points[:,:2].max(0)
        for box in terrain.reshape(-1,10):
            # Exact corner bounds, not an AABB replacement of the obstacle.
            quat_box_wb = box[[4,5,6,3]]
            corner_signs = np.array([[a,b,c] for a in (-1,1) for b in (-1,1) for c in (-1,1)])
            local = torch.tensor(corner_signs*box[7:]/2,dtype=torch.float64)
            corners = quat_rotate(torch.tensor(quat_box_wb,dtype=torch.float64).expand(8,-1),local).numpy()+box[:3]
            low,high = np.minimum(low,corners[:,:2].min(0)),np.maximum(high,corners[:,:2].max(0))
        sources.append(data);terrains.append(terrain);lengths.append(length);bounds.append((low,high))

    count = len(sources)*variants
    columns = math.ceil(math.sqrt(count))
    margin = 2.
    stride = np.max([high-low for low,high in bounds],axis=0)+2*margin
    case_boxes, case_sources, translations = [], [], []
    case_ids, clip_ids, variant_ids = [], [], []
    for variant in range(variants):
        for source_id,(data,terrain,length,(low,_)) in enumerate(zip(sources,terrains,lengths,bounds)):
            case_id = len(case_boxes)
            translation = np.array([(case_id%columns)*stride[0],(case_id//columns)*stride[1],0.])
            translation[:2] += margin-low
            boxes = terrain[:,variant].copy()
            boxes[:,:3] += translation
            case_boxes.append(boxes);case_sources.append(source_id);translations.append(translation)
            # 场景编号用于几何；原始动作/变体编号用于训练与验证分区。
            case_ids.append(np.full(length,case_id,dtype=np.int64))
            clip_ids.append(np.full(length,source_id,dtype=np.int64))
            variant_ids.append(np.full(length,variant,dtype=np.int64))
    boxes, case_ids = prepare_box_cases(case_boxes, np.concatenate(case_ids),
        max_boxes=max_boxes, quaternion="wxyz")
    payload = {key:sources[0][key] for key in sorted(metadata_keys)}
    for key in sources[0]:
        if key in metadata_keys:
            continue
        parts = []
        for source_id,translation in zip(case_sources,translations):
            value = sources[source_id][key]
            if key.endswith("_pos_w"):
                if value.shape[-1] != 3 or value.dtype.kind != "f":
                    raise ValueError(f"Expected floating world positions in {key}")
                value = (value.astype(np.float64)+translation).astype(value.dtype)
            elif key == "joint_pos" and value.shape[-1] == len(payload["joint_names"])+7:
                value = value.copy()
                value[:,:3] = (value[:,:3].astype(np.float64)+translation).astype(value.dtype)
            parts.append(value)
        payload[key] = np.concatenate(parts,axis=0)
    ground_bounds = np.array([[0.,0.],[columns*stride[0],math.ceil(count/columns)*stride[1]]]).tolist()
    mesh = make_box_mesh(boxes, ground_bounds=ground_bounds)
    clip_ids = torch.as_tensor(np.concatenate(clip_ids), dtype=torch.long)
    variant_ids = torch.as_tensor(np.concatenate(variant_ids), dtype=torch.long)
    return payload, mesh, boxes, case_ids, clip_ids, variant_ids


def reference_scene(config):
    """Use saved dataset/settings, including the original 32k configuration."""
    settings = json.loads(config.training.preprocess_hook_kwargs)
    registry, = RegistryResolver().resolve(config.training.registry_name)
    import trimesh
    data, mesh, boxes, case_ids, _, _ = build_reference_scene(registry.directory, settings["num_variants"], settings["max_boxes"])
    # Match the OBJ precision consumed by PHP's simulator without saving a copy.
    mesh = trimesh.load(io.StringIO(mesh.export(file_type="obj")), file_type="obj", process=False)
    return data, mesh, boxes, case_ids


def reference_motion(data, body_names, joint_names, device="cpu"):
    """Feed reconstructed arrays to PHP's existing file-based motion loader."""
    from holosoma.managers.command.terms.wbt import MotionLoader
    with tempfile.TemporaryDirectory(prefix="php-motion-") as folder:
        path = Path(folder)/"motion.npz"
        np.savez(path, **data)
        return MotionLoader(str(path), body_names, joint_names, str(device))


def prepare_heightmap(mesh, reference_positions, frame_layout, resolution=.05, margin=2.):
    """按动作场景一次性栅格化物理 mesh，存最高表面；不改变仿真碰撞。"""
    positions = torch.as_tensor(reference_positions).detach().cpu().numpy()
    layout = torch.as_tensor(frame_layout).detach().cpu().numpy()
    count = int(layout.max())+1
    lower, upper = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(lower, layout, positions[:, :2])
    np.maximum.at(upper, layout, positions[:, :2])
    lower = np.floor((lower-margin)/resolution)*resolution
    upper = np.ceil((upper+margin)/resolution)*resolution
    sizes = np.rint((upper-lower)/resolution).astype(np.int64)+1
    cols, rows = sizes.max(0)
    heights = np.full((count, rows, cols), -np.inf, dtype=np.float32)
    triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    a, b, c = triangles.transpose(1, 0, 2)
    det = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    triangles = triangles[np.abs(det)>1e-10]
    tri_lo, tri_hi = triangles[:, :, :2].min(1), triangles[:, :, :2].max(1)
    for case in range(count):
        overlapping = (tri_hi>=lower[case]).all(1)&(tri_lo<=upper[case]).all(1)
        for triangle in triangles[overlapping]:
            a, b, c = triangle
            first = np.maximum(np.ceil((triangle[:, :2].min(0)-lower[case])/resolution-1e-7).astype(int), 0)
            last = np.minimum(np.floor((triangle[:, :2].max(0)-lower[case])/resolution+1e-7).astype(int), sizes[case]-1)
            if (first>last).any():
                continue
            x = lower[case, 0]+np.arange(first[0], last[0]+1)*resolution
            y = lower[case, 1]+np.arange(first[1], last[1]+1)*resolution
            dx, dy = x[None]-a[0], y[:, None]-a[1]
            ab, ac = b-a, c-a
            det = ab[0]*ac[1]-ab[1]*ac[0]
            u, v = (dx*ac[1]-dy*ac[0])/det, (ab[0]*dy-ab[1]*dx)/det
            inside = (u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
            h = np.where(inside, a[2]+u*ab[2]+v*ac[2], -np.inf)
            patch = heights[case, first[1]:last[1]+1, first[0]:last[0]+1]
            np.maximum(patch, h, out=patch)
    valid = np.isfinite(heights)
    heights[~valid] = 0.
    return torch.from_numpy(heights), torch.from_numpy(valid), torch.as_tensor(lower, dtype=torch.float32)


def scanner_ray_starts():
    # PHP IsaacSim uses GridPatternCfg(resolution=0.1, size=[1.6, 1.6])
    # and a (0, 0, 20) sensor offset; preserve IsaacLab's xy ordering.
    # CUDA arange uses double accumulation before float32 storage.
    axis = torch.arange(-0.8, 0.8 + 1e-9, 0.1, dtype=torch.float64).float()
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    return torch.stack((x.flatten(), y.flatten(), torch.full_like(x.flatten(), 20.)), -1)


def prepare_reference_box_terrain(cfg, *, num_variants, max_boxes, scene=None):
    """Prepare exact paired PHP boxes; never apply the old vertex-noise path."""
    # 训练复用已经准备的数据；PHP 独立调用预处理钩子时才读取数据集。
    if scene is None:
        registry, = RegistryResolver().resolve(cfg.training.registry_name)
        scene = build_reference_scene(registry.directory, num_variants, max_boxes)
    motion_data, mesh, _, _, _, _ = scene
    # PHP loaders require paths. These are process-local inputs, not run assets.
    temporary = tempfile.TemporaryDirectory(prefix="php-scene-")
    atexit.register(temporary.cleanup)
    folder = Path(temporary.name)
    np.savez(folder/"motion.npz", **motion_data)
    mesh.export(folder/"terrain.obj")
    term = cfg.command.setup_terms["motion_command"]
    params = dict(term.params)
    motion = params["motion_config"]
    params["motion_config"] = ({**motion, "motion_file": str(folder/"motion.npz"),"motion_dir":"","shard_motions":False}
        if isinstance(motion,dict) else dataclasses.replace(motion,motion_file=str(folder/"motion.npz"),motion_dir="",shard_motions=False))
    terms = {**cfg.command.setup_terms,"motion_command":dataclasses.replace(term,params=params)}
    return dataclasses.replace(cfg,
        command=dataclasses.replace(cfg.command,setup_terms=terms),
        terrain=dataclasses.replace(cfg.terrain,terrain_term=dataclasses.replace(cfg.terrain.terrain_term,
            mesh_type=MeshType.LOAD_OBJ,obj_file_path=str(folder/"terrain.obj"),num_rows=1,num_cols=1)),
        scene=dataclasses.replace(cfg.scene,env_spacing=0.0))

