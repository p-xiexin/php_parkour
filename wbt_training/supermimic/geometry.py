"""Differentiable URDF kinematics and exact terrain triangle queries."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
import torch
from torch import nn
from .world_model import quat_mul, quat_rotate, vector_quat


@torch.no_grad()
def position_roundoff_bound(predicted, actual):
    """Combined half-ULP uncertainty of two fp32 world-position readings.

    Large translated terrain tiles can exceed 1 km. Report this separately
    from physical tolerance; it must not excuse a different ray-hit surface.
    """
    a, b = predicted.detach().abs().float(), actual.detach().abs().float()
    return .5*((torch.nextafter(a,torch.full_like(a,torch.inf))-a)+
               (torch.nextafter(b,torch.full_like(b,torch.inf))-b))
from .world_model import quat_rotate


def box_terrain_features(state, boxes):
    """Pinned SuperMimic box features in the current robot heading frame.

    PHP's external state and box quaternions are xyzw. A box row contains
    center xyz, quaternion xyzw, and full xyz dimensions. Zero dimensions
    identify padding, independently of world Z or environment translation.
    The six rotation entries are the first two matrix columns, row-major.
    """
    if state.shape[-1] < 7 or boxes.shape[-1] != 10:
        raise ValueError("Expected root pose in state and (..., K, 10) boxes")
    q = torch.nn.functional.normalize(state[..., 3:7], dim=-1)
    x, y, z, w = q.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    c, s = yaw.cos()[..., None], yaw.sin()[..., None]
    delta = boxes[..., :3]-state[..., None, :3]
    local_center = torch.stack((c*delta[..., 0]+s*delta[..., 1],
                                -s*delta[..., 0]+c*delta[..., 1], delta[..., 2]), -1)
    bq = torch.nn.functional.normalize(boxes[..., 3:7], dim=-1)
    x, y, z, w = bq.unbind(-1)
    rotation = torch.stack((
        1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).reshape(*bq.shape[:-1], 3, 3)
    heading_rotation = torch.stack((
        c[..., None]*rotation[..., 0, :]+s[..., None]*rotation[..., 1, :],
        -s[..., None]*rotation[..., 0, :]+c[..., None]*rotation[..., 1, :],
        torch.broadcast_to(rotation[..., 2, :], local_center.shape)), -2)
    dimensions = torch.broadcast_to(boxes[..., 7:], local_center.shape)
    valid = (dimensions > 0).all(-1, keepdim=True).to(local_center.dtype)
    result = torch.cat((local_center*valid,
        heading_rotation[..., :, :2].flatten(-2)*valid, dimensions*valid, valid), -1)
    return result.flatten(-2)


class BoxTerrain(nn.Module):
    """Exact per-reference-case boxes; selection never guesses the nearest tile.

    ``boxes[C,K,10]`` live in reference-world coordinates BEFORE adding the
    simulator's env_origin. ``frame_layout[T]`` maps every global motion frame
    to its case/layout row. The caller must establish that explicit association
    while preparing the motion and geometry together.
    """
    FORMAT = "php-box-terrain-v1"

    def __init__(self, boxes, frame_layout, *, valid=None):
        super().__init__()
        boxes = torch.as_tensor(boxes, dtype=torch.float32).detach().clone()
        frame_layout = torch.as_tensor(frame_layout)
        if boxes.ndim != 3 or boxes.shape[-1] != 10 or min(boxes.shape[:2]) < 1:
            raise ValueError("Box table must have shape [cases, positive fixed K, 10]")
        if not bool(torch.isfinite(boxes).all()):
            raise ValueError("Box table contains nonfinite values")
        if frame_layout.ndim != 1 or not len(frame_layout) or frame_layout.dtype not in (torch.int32, torch.int64):
            raise ValueError("frame_layout must be a nonempty integer vector")
        if bool(((frame_layout < 0) | (frame_layout >= len(boxes))).any()):
            raise ValueError("frame_layout indexes an unknown box case")
        if valid is None:
            valid = (boxes[..., 7:] > 0).all(-1)
            if bool(((~valid) & (boxes[..., 7:] != 0).any(-1)).any()):
                raise ValueError("Dimensions must be positive for boxes or all-zero for padding")
        else:
            valid = torch.as_tensor(valid, device=boxes.device, dtype=torch.bool)
            if valid.shape != boxes.shape[:2]:
                raise ValueError("Box validity must have shape [cases, K]")
        if bool((boxes[..., 7:][valid] <= 0).any()):
            raise ValueError("Valid boxes require positive full dimensions")
        if not torch.allclose(boxes[..., 3:7][valid].norm(dim=-1),
                              torch.ones_like(boxes[..., 3][valid]), atol=1e-5, rtol=0):
            raise ValueError("Valid box quaternions must be unit xyzw")
        padding = torch.zeros_like(boxes)
        padding[..., 2], padding[..., 6] = -50., 1.
        boxes = torch.where(valid[..., None], boxes, padding)
        self.register_buffer("boxes", boxes)
        self.register_buffer("valid", valid.clone())
        self.register_buffer("frame_layout", frame_layout.to(device=boxes.device, dtype=torch.long).clone())
        self.max_boxes = boxes.shape[1]
        self.feature_dim = 13*self.max_boxes

    def select(self, frames, origins):
        if frames.dtype not in (torch.int32, torch.int64):
            raise ValueError("Reference frames must be integers")
        layout = self.frame_layout.index_select(0, frames.flatten().long())
        boxes = self.boxes.index_select(0, layout).reshape(*frames.shape, self.max_boxes, 10)
        valid = self.valid.index_select(0, layout).reshape(*frames.shape, self.max_boxes, 1)
        origin = torch.broadcast_to(origins, (*frames.shape, 3))
        centers = torch.where(valid, boxes[..., :3]+origin[..., None, :], boxes[..., :3])
        return torch.cat((centers, boxes[..., 3:]), -1)

    @staticmethod
    def features(state, boxes):
        return box_terrain_features(state, boxes)

    def forward(self, state, origins, frames):
        return self.features(state, self.select(frames, origins))

    def metadata(self):
        return {"format":self.FORMAT, "boxes":self.boxes.detach().cpu().clone(),
            "valid":self.valid.detach().cpu().clone(), "frame_layout":self.frame_layout.detach().cpu().clone(),
            "quaternion":"xyzw", "box_dimensions":"full", "max_boxes":self.max_boxes,
            "representation":"exact_oriented_boxes", "coordinates":"reference_world_plus_env_origin",
            "padding":"zero dimensions, identity xyzw quaternion, center(0,0,-50); features all zero"}

    @classmethod
    def from_metadata(cls, metadata):
        required = {"format":cls.FORMAT, "quaternion":"xyzw", "box_dimensions":"full",
                    "representation":"exact_oriented_boxes", "coordinates":"reference_world_plus_env_origin"}
        if any(metadata.get(name) != value for name,value in required.items()):
            raise ValueError("Incompatible exact-box terrain metadata")
        result = cls(metadata["boxes"], metadata["frame_layout"], valid=metadata["valid"])
        if metadata.get("max_boxes") != result.max_boxes:
            raise ValueError("Box metadata K differs from its table")
        return result

    @classmethod
    def from_cases(cls, cases, frame_layout, *, max_boxes, quaternion="wxyz"):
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
        return cls(table, frame_layout, valid=valid)

    @classmethod
    def from_pieces(cls, pieces, piece_layout, frame_layout, *, max_boxes, tolerance=1e-4):
        """Strict box fitting only; explicitly omit the separate ground plane.

        Every supplied piece must be a real box and have a caller-provided
        case ID. No AABB substitution, component dropping or nearest-layout
        association is performed. PHP's old vertex-noised pieces must fail.
        """
        if len(pieces) != len(piece_layout):
            raise ValueError("Each obstacle piece needs an explicit layout ID")
        mapping = torch.as_tensor(frame_layout)
        count = int(mapping.max())+1
        cases = [[] for _ in range(count)]
        for piece,layout in zip(pieces,piece_layout):
            if not isinstance(layout,int) or not 0 <= layout < count:
                raise ValueError("Invalid explicit piece layout")
            cases[layout].append(exact_oriented_box(piece.vertices,piece.faces,tolerance=tolerance))
        cases = [torch.tensor(case).reshape(-1,10) for case in cases]
        return cls.from_cases(cases,frame_layout,max_boxes=max_boxes,quaternion="xyzw")


def exact_oriented_box(vertices, faces, *, tolerance=1e-4):
    """Return an OBB only if the supplied mesh itself is that closed box."""
    import numpy as np
    import trimesh
    mesh = trimesh.Trimesh(vertices=np.asarray(vertices,dtype=np.float64), faces=np.asarray(faces), process=True)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("Obstacle is not a closed consistently oriented box")
    primitive = mesh.bounding_box_oriented.primitive
    transform, dimensions = primitive.transform, primitive.extents
    local = (mesh.vertices-transform[:3,3]) @ transform[:3,:3]
    half = dimensions/2
    if np.any(dimensions <= tolerance) or np.max(np.abs(np.abs(local)-half)) > tolerance:
        raise ValueError("Obstacle is not an exact oriented box; vertex-noised/non-box geometry is unsupported")
    triangles = local[mesh.faces]
    on_face = np.isclose(triangles, half, atol=tolerance, rtol=0).all(1) | np.isclose(triangles, -half, atol=tolerance, rtol=0).all(1)
    if not on_face.any(-1).all() or not np.isclose(abs(mesh.volume),np.prod(dimensions),rtol=1e-5,atol=tolerance**3):
        raise ValueError("Obstacle mesh faces do not form an exact box surface")
    quat = trimesh.transformations.quaternion_from_matrix(transform)
    return np.concatenate((transform[:3,3],quat[[1,2,3,0]],dimensions)).tolist()


def make_box_mesh(boxes, valid=None, *, ground_bounds=None, ground_z=0., ground_thickness=.1):
    """Build the exact same OBBs used by the model, without vertex/yaw noise.

    ``ground_bounds`` is [[xmin,ymin],[xmax,ymax]]. An optional thin ground box
    has its TOP at ground_z; it is separate from all world-model obstacle slots.
    """
    import numpy as np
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


def prepare_reference_box_assets(registry, output, variants, max_boxes):
    """Prepare paired original PHP boxes and reference motion without deformation.

    Cases are layout-major: variant0/all sources, variant1/all sources, ... .
    Every case occupies a disjoint tile containing BOTH its whole motion and
    every original box variant. Source wxyz boxes are converted once to xyzw.
    The per-frame table, translated motion and physical mesh are published
    together under ``output``; this path never uses the old vertex-noise chain.
    """
    import hashlib
    import json
    from pathlib import Path
    import numpy as np
    from wbt_training.utils.registry import bundle_pairs

    registry, output = Path(registry).resolve(), Path(output).resolve()
    if not isinstance(variants,int) or variants < 1 or not isinstance(max_boxes,int) or max_boxes < 1:
        raise ValueError("variants and fixed max_boxes must be positive integers")
    pairs = bundle_pairs(registry)
    def digest(path):
        result = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda:stream.read(1024*1024),b""):
                result.update(block)
        return result.hexdigest()
    request = {"format":"php-original-box-assets-v1", "registry":str(registry),
        "variants":variants,"max_boxes":max_boxes,"source_quaternion":"wxyz",
        "sources":[{"motion":str(m),"motion_sha256":digest(m),
                    "terrain":str(t) if t is not None else None,
                    "terrain_sha256":digest(t) if t is not None else None} for m,t,_ in pairs]}
    manifest_path = output/"prepared-manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["request"] != request:
            raise ValueError("Prepared asset identity differs; use a new output directory")
        for name,expected in manifest["files"].items():
            if not (output/name).is_file() or digest(output/name) != expected:
                raise ValueError(f"Prepared asset failed its SHA256 check: {name}")
        return {"motion_file":str(output/"motion.npz"),"terrain_obj":str(output/"terrain.obj"),
                "world_terrain_file":str(output/"world-terrain.pt"),"counts":manifest["counts"]}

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
            q = box[[4,5,6,3]]
            corner_signs = np.array([[a,b,c] for a in (-1,1) for b in (-1,1) for c in (-1,1)])
            local = torch.tensor(corner_signs*box[7:]/2,dtype=torch.float64)
            corners = quat_rotate(torch.tensor(q,dtype=torch.float64).expand(8,-1),local).numpy()+box[:3]
            low,high = np.minimum(low,corners[:,:2].min(0)),np.maximum(high,corners[:,:2].max(0))
        sources.append(data);terrains.append(terrain);lengths.append(length);bounds.append((low,high))

    count = len(sources)*variants
    columns = math.ceil(math.sqrt(count))
    margin = 2.
    stride = np.max([high-low for low,high in bounds],axis=0)+2*margin
    case_boxes, case_sources, translations, records, frame_layout = [], [], [], [], []
    offset = 0
    for variant in range(variants):
        for source_id,(data,terrain,length,(low,_)) in enumerate(zip(sources,terrains,lengths,bounds)):
            case_id = len(case_boxes)
            translation = np.array([(case_id%columns)*stride[0],(case_id//columns)*stride[1],0.])
            translation[:2] += margin-low
            boxes = terrain[:,variant].copy()
            boxes[:,:3] += translation
            case_boxes.append(boxes);case_sources.append(source_id);translations.append(translation)
            frame_layout.append(np.full(length,case_id,dtype=np.int64))
            records.append({"source_clip":source_id,"variant":variant,"translation_xyz":translation.tolist(),
                            "box_count":len(boxes),"frame_start":offset,"frame_end_exclusive":offset+length})
            offset += length
    geometry = BoxTerrain.from_cases(case_boxes,np.concatenate(frame_layout),max_boxes=max_boxes,quaternion="wxyz")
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
    mesh = make_box_mesh(geometry.boxes,geometry.valid,ground_bounds=ground_bounds)
    table = geometry.metadata()
    table.update({"ground_z":0.,"ground_bounds":ground_bounds,"case_records":records,
                  "source_motion_files":[str(m) for m,_,_ in pairs],"variants":variants,
                  "source_clips":len(sources),"case_order":"variant_major_then_source_clip"})
    counts = {"source_clips":len(sources),"variants":variants,"cases":count,"max_boxes":max_boxes,
              "observed_max_boxes":max(t.shape[0] for t in terrains),"motion_frames":offset,
              "obstacle_instances":int(geometry.valid.sum())}
    output.mkdir(parents=True,exist_ok=True)
    with (output/"motion.npz.tmp").open("wb") as stream:
        np.savez(stream,**payload)
    (output/"motion.npz.tmp").replace(output/"motion.npz")
    mesh.export(output/"terrain.obj.tmp",file_type="obj")
    (output/"terrain.obj.tmp").replace(output/"terrain.obj")
    torch.save(table,output/"world-terrain.pt.tmp")
    (output/"world-terrain.pt.tmp").replace(output/"world-terrain.pt")
    manifest = {"request":request,"counts":counts,"files":{
        name:digest(output/name) for name in ("motion.npz","terrain.obj","world-terrain.pt")}}
    (output/"prepared-manifest.json.tmp").write_text(json.dumps(manifest,indent=2)+"\n")
    (output/"prepared-manifest.json.tmp").replace(manifest_path)
    return {"motion_file":str(output/"motion.npz"),"terrain_obj":str(output/"terrain.obj"),
            "world_terrain_file":str(output/"world-terrain.pt"),"counts":counts}


class Kinematics(nn.Module):
    def __init__(self, urdf: str, joints: list[str], bodies: list[str]):
        super().__init__()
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
        self.root = roots.pop()
        ordered = []
        known = {self.root}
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
        self.edges = [(r[0], r[1], r[2]) for r in ordered]
        self.joint_count = len(joints)
        self.level_batching = True
        self.names = names
        self.output_indices = [links[b] for b in bodies]
        self.register_buffer("offset", torch.tensor([r[3] for r in ordered], dtype=torch.float32))
        self.register_buffer("axis", torch.tensor([r[5] for r in ordered], dtype=torch.float32))
        rpy = torch.tensor([r[4] for r in ordered], dtype=torch.float32)
        rx = vector_quat(torch.stack((rpy[:, 0], torch.zeros(len(rpy)), torch.zeros(len(rpy))), -1))
        ry = vector_quat(torch.stack((torch.zeros(len(rpy)), rpy[:, 1], torch.zeros(len(rpy))), -1))
        rz = vector_quat(torch.stack((torch.zeros(len(rpy)), torch.zeros(len(rpy)), rpy[:, 2]), -1))
        self.register_buffer("origin_quat", quat_mul(quat_mul(rz, ry), rx))
        com = []
        for link in tree.findall("link"):
            origin = link.find("inertial/origin")
            com.append([float(v) for v in (origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()])
        self.register_buffer("com", torch.tensor(com, dtype=torch.float32))
        # Sibling links are independent once the preceding tree level is known.
        # Pack each level into a single tensor instead of launching quaternion
        # and cross-product kernels separately for every individual link.
        depths = {self.root: 0}
        for parent, child, _ in self.edges:
            depths[child] = depths[parent]+1
        groups = [[i for i, (_, child, _) in enumerate(self.edges) if depths[child] == depth]
            for depth in range(1, max(depths.values())+1)]
        previous, packed = [self.root], [self.root]
        self.tree_levels = len(groups)
        for level, edge_ids in enumerate(groups):
            rows = [self.edges[i] for i in edge_ids]
            self.register_buffer(f"level_parents_{level}", torch.tensor([previous.index(p) for p, _, _ in rows]))
            self.register_buffer(f"level_edges_{level}", torch.tensor(edge_ids))
            self.register_buffer(f"level_joints_{level}", torch.tensor([max(j, 0) for _, _, j in rows]))
            self.register_buffer(f"level_moving_{level}", torch.tensor([j >= 0 for _, _, j in rows], dtype=torch.float32))
            previous = [child for _, child, _ in rows]
            packed.extend(previous)
        self.register_buffer("packed_output_ids", torch.tensor([packed.index(i) for i in self.output_indices]))
        self.register_buffer("output_link_ids", torch.tensor(self.output_indices))

    def forward(self, state: torch.Tensor, com_offsets: torch.Tensor | None = None):
        if self.level_batching:
            return self.forward_batched(state, com_offsets)
        return self.forward_serial(state, com_offsets)

    def forward_serial(self, state: torch.Tensor, com_offsets: torch.Tensor | None = None):
        n = state.shape[0]
        q = state[:, 13:13+(state.shape[-1]-13)//2]
        qd = state[:, 13+q.shape[-1]:]
        com = self.com.unsqueeze(0).expand(n, -1, -1) if com_offsets is None else com_offsets
        poses, rotations, lin_vels, ang_vels = {}, {}, {}, {}
        # Accumulate link offsets relative to the root. Adding a large world
        # translation at every joint loses several fp32 ULPs on distant tiles.
        poses[self.root] = torch.zeros_like(state[:, :3])
        rotations[self.root] = state[:, 3:7]
        ang_vels[self.root] = state[:, 10:13]
        lin_vels[self.root] = state[:, 7:10]-torch.cross(state[:, 10:13],
            quat_rotate(state[:, 3:7], com[:, self.root]), dim=-1)
        for i, (parent, child, index) in enumerate(self.edges):
            pquat = rotations[parent]
            offset = quat_rotate(pquat, self.offset[i].expand(n, -1))
            poses[child] = poses[parent]+offset
            joint_frame = quat_mul(pquat, self.origin_quat[i].expand(n, -1))
            rotations[child] = joint_frame if index < 0 else quat_mul(joint_frame, vector_quat(q[:, index:index+1]*self.axis[i]))
            lin_vels[child] = lin_vels[parent]+torch.cross(ang_vels[parent], offset, dim=-1)
            ang_vels[child] = ang_vels[parent] if index < 0 else ang_vels[parent]+quat_rotate(joint_frame, self.axis[i].expand(n, -1))*qd[:, index:index+1]
        ids = self.output_indices
        return (
            torch.stack([poses[i] for i in ids], 1)+state[:, None, :3],
            torch.stack([rotations[i] for i in ids], 1),
            torch.stack([lin_vels[i]+torch.cross(ang_vels[i], quat_rotate(rotations[i], com[:, i]), dim=-1) for i in ids], 1),
            torch.stack([ang_vels[i] for i in ids], 1),
        )

    def forward_batched(self, state: torch.Tensor, com_offsets: torch.Tensor | None = None):
        n = state.shape[0]
        q, qd = state[:, 13:13+self.joint_count], state[:, 13+self.joint_count:]
        com = self.com[None].expand(n, -1, -1) if com_offsets is None else com_offsets
        positions = [torch.zeros_like(state[:, None, :3])]
        rotations = [state[:, None, 3:7]]
        angular = [state[:, None, 10:13]]
        linear = [(state[:, 7:10]-torch.cross(state[:, 10:13],
            quat_rotate(state[:, 3:7], com[:, self.root]), dim=-1))[:, None]]
        for level in range(self.tree_levels):
            parents = getattr(self, f"level_parents_{level}")
            edges = getattr(self, f"level_edges_{level}")
            joints = getattr(self, f"level_joints_{level}")
            moving = getattr(self, f"level_moving_{level}")
            pquat = rotations[-1].index_select(1, parents)
            pomega = angular[-1].index_select(1, parents)
            offset = quat_rotate(pquat, self.offset[edges][None].expand(n, -1, -1))
            frame = quat_mul(pquat, self.origin_quat[edges][None].expand(n, -1, -1))
            axis = self.axis[edges][None].expand(n, -1, -1)
            if self.joint_count:
                angle = q[:, joints, None]*moving[None, :, None]
                speed = qd[:, joints, None]*moving[None, :, None]
                rotation = quat_mul(frame, vector_quat(angle*axis))
                omega = pomega+quat_rotate(frame, axis)*speed
            else:
                rotation, omega = frame, pomega
            positions.append(positions[-1].index_select(1, parents)+offset)
            rotations.append(rotation)
            linear.append(linear[-1].index_select(1, parents)+torch.cross(pomega, offset, dim=-1))
            angular.append(omega)
        ids = self.packed_output_ids
        pos = torch.cat(positions, 1).index_select(1, ids)+state[:, None, :3]
        rot = torch.cat(rotations, 1).index_select(1, ids)
        omega = torch.cat(angular, 1).index_select(1, ids)
        velocity = torch.cat(linear, 1).index_select(1, ids)
        velocity = velocity+torch.cross(omega, quat_rotate(rot, com[:, self.output_link_ids]), dim=-1)
        return pos, rot, velocity, omega


class TerrainScanner(nn.Module):
    def __init__(self, vertices, faces, ray_starts):
        super().__init__()
        triangles = vertices[faces]
        a, b, c = triangles.unbind(1)
        det = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
        self.register_buffer("triangles", triangles[det.abs()>1e-10])
        self.register_buffer("ray_starts", ray_starts)
        # Exact broad phase: each cell lists every projected triangle whose
        # AABB intersects it. Queries still solve the original triangle planes,
        # not a sampled/smoothed height map. This avoids testing all 320 motion
        # sites for every ray of every imagined state.
        cpu = self.triangles.detach().cpu()
        lower = cpu[..., :2].amin(1)
        upper = cpu[..., :2].amax(1)
        extent = upper.amax(0)-lower.amin(0)
        self.cell_size = max(2., math.sqrt(float(extent.prod())/60000))
        origin = (lower.amin(0)/self.cell_size).floor()*self.cell_size-self.cell_size
        grid_shape = ((upper.amax(0)-origin)/self.cell_size).ceil().long()+2
        self.grid_x, self.grid_y = int(grid_shape[0]), int(grid_shape[1])
        buckets = [[] for _ in range(self.grid_x*self.grid_y)]
        margin = (upper-lower)*2e-6+2e-4
        first = ((lower-margin-origin)/self.cell_size).floor().long()
        last = ((upper+margin-origin)/self.cell_size).floor().long()
        for face_id in range(len(cpu)):
            for i in range(max(0, int(first[face_id, 0])), min(self.grid_x-1, int(last[face_id, 0]))+1):
                for j in range(max(0, int(first[face_id, 1])), min(self.grid_y-1, int(last[face_id, 1]))+1):
                    buckets[i*self.grid_y+j].append(face_id)
        max_candidates = max(1, max(map(len, buckets)))
        table = torch.full((len(buckets), max_candidates), -1, dtype=torch.long)
        for i, values in enumerate(buckets):
            if values:
                table[i, :len(values)] = torch.tensor(values)
        self.register_buffer("cell_origin", origin.to(vertices.device))
        self.register_buffer("candidate_faces", table.to(vertices.device))

    def forward(self, state):
        # Startup/audit queries do not benefit from Inductor's fused candidate
        # reduction. Bound their temporary (rays x candidates x xyz) arrays.
        # Compiled training still processes the complete configured batch.
        if not torch.compiler.is_compiling() and len(state)>128:
            chunks = [self.forward(chunk) for chunk in state.split(128)]
            return tuple(torch.cat([chunk[i] for chunk in chunks],0) for i in range(2))
        q = state[:, 3:7]
        # IsaacLab yaw_quat, xyzw convention; full roll/pitch never tilt grid.
        x, y, z, w = q.unbind(-1)
        yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        zero = torch.zeros_like(yaw)
        yaw_q = torch.stack((zero, zero, torch.sin(yaw/2), torch.cos(yaw/2)), -1)
        yaw_q = torch.nn.functional.normalize(yaw_q,dim=-1)
        offsets = self.ray_starts[None].expand(len(state), -1, -1)
        # Match IsaacLab yaw_quat normalization and quat_apply operation order.
        # Equivalent rearrangements can move world XY by one fp32 ULP, which
        # becomes millimetres of height on nearly vertical triangle faces.
        xyz = yaw_q[:,None,:3].expand(-1,offsets.shape[1],-1)
        t = torch.cross(xyz,offsets,dim=-1)*2
        rotated = offsets+yaw_q[:,None,3:]*t+torch.cross(xyz,t,dim=-1)
        starts = rotated+state[:,None,:3]
        xy = starts[..., :2].flatten(0, 1)
        zmax = starts[..., 2].flatten()
        # Discrete selection has no gradient. Retain only the winning face,
        # avoiding an O(rays*triangles*horizon) autograd graph during rollout.
        with torch.no_grad():
            cell = ((xy-self.cell_origin)/self.cell_size).floor().long()
            in_grid = (cell[:, 0]>=0)&(cell[:, 0]<self.grid_x)&(cell[:, 1]>=0)&(cell[:, 1]<self.grid_y)
            index = cell[:, 0].clamp(0, self.grid_x-1)*self.grid_y+cell[:, 1].clamp(0, self.grid_y-1)
            candidates = self.candidate_faces[index]
            a, b, c = self.triangles[candidates.clamp_min(0)].unbind(2)
            v0, v1 = b-a, c-a
            det = v0[..., 0]*v1[..., 1]-v0[..., 1]*v1[..., 0]
            p = xy[:, None]-a[..., :2]
            u = (p[..., 0]*v1[..., 1]-p[..., 1]*v1[..., 0])/det
            v = (v0[..., 0]*p[..., 1]-v0[..., 1]*p[..., 0])/det
            h = a[..., 2]+u*v0[..., 2]+v*v1[..., 2]
            # Match closed triangle membership. Expanding barycentric bounds
            # admits rays just OUTSIDE an overhanging top face, potentially
            # selecting a surface centimetres above the actual nearest hit.
            # Broad-phase AABB margins must not enlarge the physical surface.
            hit = (u>=0)&(v>=0)&(u+v<=1)&(h<=zmax[:, None])
            hit &= (candidates>=0)&in_grid[:, None]
            best, winner = h.masked_fill(~hit, -torch.inf).max(-1)
            face = candidates.gather(1, winner[:, None]).squeeze(1).clamp_min(0)
        a, b, c = self.triangles[face].unbind(1)
        v0, v1 = b-a, c-a
        det = v0[:, 0]*v1[:, 1]-v0[:, 1]*v1[:, 0]
        p = xy-a[:, :2]
        u = (p[:, 0]*v1[:, 1]-p[:, 1]*v1[:, 0])/det
        v = (v0[:, 0]*p[:, 1]-v0[:, 1]*p[:, 0])/det
        height = a[:, 2]+u*v0[:, 2]+v*v1[:, 2]
        height = torch.where(torch.isneginf(best), torch.inf, height).view(starts.shape[:2])
        hits = torch.cat((starts[..., :2], height[..., None]), -1)
        # Sensor.data.pos_w is the attachment body origin, NOT ray origin +20m.
        return state[:, :3], hits
