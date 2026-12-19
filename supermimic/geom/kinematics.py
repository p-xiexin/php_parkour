"""Differentiable FK and floating-base integration. CUDA FP32 uses Warp, quaternions use xyzw."""

import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from functools import cache

import torch
import warp as wp
from torch import Tensor
from torch.nn import functional as F

from .rotations import axis_angle_to_quat, quat_apply, quat_from_rpy, quat_mul, quat_norm, quat_standardize


@dataclass(frozen=True)
class KinematicTree:
    """Static geometry in breadth-first order. Body 0 is the root, joint i leads to body i + 1."""

    body_names: tuple[str, ...]
    joint_names: tuple[str, ...]  # Order of q and qd, excluding fixed joints.
    levels: tuple[tuple[slice, Tensor, Tensor], ...]  # Joint slice, previous-level parents, DOFs.
    paths: tuple[tuple[tuple[int, int], ...], ...]  # (joint, DOF) pairs from root to each body.
    chains: Tensor  # [link, depth + 1, 2], starting with (link, length), then the joint path.
    joint_offsets: Tensor
    joint_rotations: Tensor
    joint_axes: Tensor
    com_b: Tensor


def build_tree(urdf: str, joint_names: list[str], device: torch.device | str, *,
               dtype: torch.dtype = torch.float32) -> KinematicTree:
    """Parse URDF text once. joint_names lists all revolute and continuous joints in input order."""
    # Standalone FK may run without a simulator or a terrain mesh initializing Warp.
    if torch.device(device).type == "cuda":
        wp.init()
    robot = ET.fromstring(urdf)
    links = {link.attrib["name"]: link for link in robot.findall("link")}
    dof_ids = {name: i for i, name in enumerate(joint_names)}
    if len(dof_ids) != len(joint_names):
        raise ValueError("Each joint must have a unique DOF index")
    children = defaultdict(list)
    roots = set(links)
    for joint in robot.findall("joint"):
        kind = joint.attrib["type"]
        if kind not in ("revolute", "continuous", "fixed"):
            raise ValueError(f"Unsupported joint type: {kind}")
        parent = joint.find("parent").attrib["link"]
        child = joint.find("child").attrib["link"]
        roots.remove(child)
        # Fixed joints read a single zero appended to q and qd, including on rigid trees.
        dof = len(joint_names) if kind == "fixed" else dof_ids.pop(joint.attrib["name"])
        children[parent].append((child, joint, dof))
    if dof_ids:
        raise ValueError(f"Unmatched DOFs in joint_names: {list(dof_ids)}")

    # The same traversal builds both the parallel levels and the individual link paths.
    root, = roots
    paths = {root: ()}
    previous, ordered, levels = [root], [], []
    while previous:
        start = len(ordered)
        current, parents, dofs = [], [], []
        for parent_id, parent in enumerate(previous):
            for child, joint, dof in children[parent]:
                paths[child] = paths[parent] + ((len(ordered), dof),)
                ordered.append(joint)
                current.append(child)
                parents.append(parent_id)
                dofs.append(dof)
        if current:
            levels.append((slice(start, len(ordered)), torch.tensor(parents, device=device),
                           torch.tensor(dofs, device=device)))
        previous = current

    if len(paths) != len(links):
        raise ValueError("URDF links must form one connected tree")

    def vectors(nodes, path, attribute="xyz", default="0 0 0"):
        rows = []
        for node in nodes:
            element = node.find(path)
            value = default if element is None else element.get(attribute, default)
            rows.append([float(x) for x in value.split()])
        return torch.tensor(rows, device=device, dtype=dtype).reshape(-1, 3)

    # Pack all paths once. Selecting a link never needs to read its index back from CUDA.
    depth = len(levels)
    chains = [[(i, len(path)), *path] + [(-1, -1)] * (depth - len(path)) for i, path in enumerate(paths.values())]
    return KinematicTree(
        body_names=tuple(paths), joint_names=tuple(joint_names), levels=tuple(levels), paths=tuple(paths.values()),
        chains=torch.tensor(chains, dtype=torch.int32, device=device),
        joint_offsets=vectors(ordered, "origin"),
        joint_rotations=quat_from_rpy(vectors(ordered, "origin", "rpy")),
        joint_axes=F.normalize(vectors(ordered, "axis", default="1 0 0"), dim=-1),
        com_b=vectors([links[name] for name in paths], "inertial/origin"),
    )


def _joint_pose(tree: KinematicTree, joint: int | slice, quat_w_parent: Tensor,
                angle: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Apply the fixed mount before rotating about the joint-local axis."""
    dp_w = quat_apply(quat_w_parent, tree.joint_offsets[joint])
    quat_w_joint = quat_mul(quat_w_parent, tree.joint_rotations[joint])
    quat_joint_child = axis_angle_to_quat(tree.joint_axes[joint] * angle.unsqueeze(-1))
    return dp_w, quat_mul(quat_w_joint, quat_joint_child), quat_w_joint


def link_pose(tree: KinematicTree, root_pose: Tensor, q: Tensor, body_id: int) -> tuple[Tensor, Tensor]:
    """Compute one link's world pose along its ancestor path from [p_w, quat_w_root]."""
    if q.shape != (*root_pose.shape[:-1], len(tree.joint_names)):
        raise ValueError("Expected one joint configuration per root pose")
    p_w, quat_w_b = root_pose.split((3, 4), -1)
    offset_w = torch.zeros_like(p_w)
    q = F.pad(q, (0, 1))
    for joint, dof in tree.paths[body_id]:
        dp_w, quat_w_b, _ = _joint_pose(tree, joint, quat_w_b, q[..., dof])
        offset_w = offset_w + dp_w
    return p_w + offset_w, quat_w_b


@wp.func
def _rotate(q: wp.quat, v: wp.vec3):
    # Match quat_apply and its ambient quaternion derivative, including off the unit sphere.
    xyz = wp.vec3(q[0], q[1], q[2])
    t = 2.0 * wp.cross(xyz, v)
    return v + q[3] * t + wp.cross(xyz, t)


@cache
def _fk_kernel(depth: int):
    """Unroll each path so Warp's reverse pass can reuse all intermediate poses and velocities."""
    @wp.kernel(module="unique")
    def fk(state: wp.array2d(dtype=float), chains: wp.array2d(dtype=wp.vec2i),
           offsets: wp.array(dtype=wp.vec3), rotations: wp.array(dtype=wp.quat),
           axes: wp.array(dtype=wp.vec3), com: wp.array2d(dtype=wp.vec3),
           positions: wp.array2d(dtype=wp.vec3), orientations: wp.array2d(dtype=wp.quat),
           velocities: wp.array2d(dtype=wp.vec3), spins: wp.array2d(dtype=wp.vec3)):
        k, b = wp.tid()
        link = chains[k, 0][0]
        length = chains[k, 0][1]
        nq = (state.shape[1] - 13) // 2
        p = wp.vec3(state[b, 0], state[b, 1], state[b, 2])
        r = wp.quat(state[b, 3], state[b, 4], state[b, 5], state[b, 6])
        v = wp.vec3(state[b, 7], state[b, 8], state[b, 9])
        w = wp.vec3(state[b, 10], state[b, 11], state[b, 12])
        v = v - wp.cross(w, _rotate(r, com[b, 0]))
        shift = wp.vec3(0.0)

        # One thread follows one link from the root. Fixed mounts have no velocity increment.
        for j in range(wp.static(depth)):
            if j < length:
                joint = chains[k, j + 1][0]
                dof = chains[k, j + 1][1]
                dp = _rotate(r, offsets[joint])
                shift = shift + dp
                v = v + wp.cross(w, dp)
                r = r * rotations[joint]
                if dof < nq:
                    axis = axes[joint]
                    half = 0.5 * state[b, 13 + dof]
                    w = w + _rotate(r, axis) * state[b, 13 + nq + dof]
                    r = r * wp.normalize(wp.quat(wp.sin(half) * axis, wp.cos(half)))

        positions[b, k] = p + shift
        orientations[b, k] = r
        velocities[b, k] = v + wp.cross(w, _rotate(r, com[b, link]))
        spins[b, k] = w

    fk.module.options["max_unroll"] = depth
    return fk


def _fk_outputs(state, chains, offsets, rotations, axes, com):
    return tuple(state.new_empty((state.shape[0], chains.shape[0], n)) for n in (3, 4, 3, 3))


def _launch_fk(inputs, outputs, grads=None):
    state, chains, offsets, rotations, axes, com = inputs
    arrays = [wp.from_torch(state.detach()), wp.from_torch(chains, dtype=wp.vec2i),
              wp.from_torch(offsets, dtype=wp.vec3), wp.from_torch(rotations, dtype=wp.quat),
              wp.from_torch(axes, dtype=wp.vec3), wp.from_torch(com, dtype=wp.vec3)]

    def vectors(values):
        return [wp.from_torch(t.detach().contiguous(), dtype=dtype)
                for t, dtype in zip(values, (wp.vec3, wp.quat, wp.vec3, wp.vec3), strict=True)]

    kernel = _fk_kernel(chains.shape[1] - 1)
    dim = (chains.shape[0], state.shape[0])
    stream = wp.stream_from_torch(state.device)
    if grads is None:
        wp.launch(kernel, dim, inputs=arrays, outputs=vectors(outputs), stream=stream)
        return

    # Several paths contribute to the same joint, so the adjoint accumulates into zeros.
    grad_state = torch.zeros_like(state)
    wp.launch(kernel, dim, inputs=arrays, outputs=vectors(outputs), stream=stream, adjoint=True,
              adj_inputs=[wp.from_torch(grad_state)] + [None] * (len(arrays) - 1), adj_outputs=vectors(grads))
    return grad_state


@torch.library.custom_op("supermimic::fk", mutates_args=())
def _fk(state: Tensor, chains: Tensor, offsets: Tensor, rotations: Tensor, axes: Tensor,
        com: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    inputs = state, chains, offsets, rotations, axes, com
    outputs = _fk_outputs(*inputs)
    _launch_fk(inputs, outputs)
    return outputs


@torch.library.custom_op("supermimic::fk_backward", mutates_args=())
def _fk_backward(inputs: list[Tensor], outputs: list[Tensor], grads: list[Tensor]) -> Tensor:
    return _launch_fk(inputs, outputs, grads)


def _save_fk(ctx, inputs, output):
    ctx.save_for_backward(*inputs, *output)


def _backward(ctx, *grads):
    tensors = ctx.saved_tensors
    grad = _fk_backward(list(tensors[:-4]), list(tensors[-4:]), list(grads))
    return grad, None, None, None, None, None


_fk.register_fake(_fk_outputs)
_fk_backward.register_fake(lambda inputs, outputs, grads: torch.empty_like(inputs[0]))
_fk.register_autograd(_backward, setup_context=_save_fk)


def forward_kinematics(
    tree: KinematicTree, root_state: Tensor, q: Tensor, qd: Tensor, body_ids: Tensor, com_b: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return link poses, COM linear velocities and angular velocities in world axes, in body_ids order.

    root_state is [p_w, quat_w_root, v_com_w, omega_w]. Optional COM offsets follow tree.body_names
    for the entire tree, so [B, L, 3] can be shared across [T, B, 13] root states.
    """
    if root_state.shape[-1] != 13 or q.shape != (*root_state.shape[:-1], len(tree.joint_names)) or qd.shape != q.shape:
        raise ValueError("Expected one joint configuration and velocity per root state")
    if com_b is None:
        com_b = tree.com_b
    if com_b.shape[-2:] != tree.com_b.shape:
        raise ValueError("Expected one xyz COM offset per link in tree.body_names order")
    batch = root_state.shape[:-1]
    com_b = com_b.expand(*batch, *tree.com_b.shape)
    # The Warp adjoint differentiates motion only. Preserve autograd for trainable COMs.
    if (root_state.is_cuda and root_state.dtype == torch.float32 and not com_b.requires_grad
            and tree.levels and body_ids.numel() and root_state.numel()):
        state = torch.cat((root_state, q, qd), -1).reshape(-1, 13 + 2 * len(tree.joint_names))
        chains = tree.chains.index_select(0, body_ids)
        results = _fk(state, chains, tree.joint_offsets, tree.joint_rotations, tree.joint_axes,
                      com_b.reshape(-1, *tree.com_b.shape))
        return tuple(t.reshape(*batch, *t.shape[1:]) for t in results)

    p_w, quat_w_b, v_com_w, omega_w = root_state.split((3, 4, 3, 3), -1)
    q, qd = F.pad(q, (0, 1)), F.pad(qd, (0, 1))

    # Propagate velocities at link origins. The root velocity is given at its COM.
    r_w = quat_apply(quat_w_b, com_b[..., 0, :])
    v_w = v_com_w - torch.cross(omega_w, r_w, dim=-1)
    # Accumulate short offsets before adding a potentially large environment origin.
    positions, rotations = [torch.zeros_like(p_w).unsqueeze(-2)], [quat_w_b.unsqueeze(-2)]
    velocities, spins = [v_w.unsqueeze(-2)], [omega_w.unsqueeze(-2)]

    for joints, parents, dofs in tree.levels:
        quat_w_parent = rotations[-1].index_select(-2, parents)
        omega_parent_w = spins[-1].index_select(-2, parents)
        dp_w, quat_w_child, quat_w_joint = _joint_pose(tree, joints, quat_w_parent, q.index_select(-1, dofs))
        axis_w = quat_apply(quat_w_joint, tree.joint_axes[joints])
        positions.append(positions[-1].index_select(-2, parents) + dp_w)
        rotations.append(quat_w_child)
        velocities.append(velocities[-1].index_select(-2, parents) + torch.cross(omega_parent_w, dp_w, dim=-1))
        spins.append(omega_parent_w + axis_w * qd.index_select(-1, dofs).unsqueeze(-1))

    # Shift only the requested link velocities back to their COMs.
    p_w = torch.cat(positions, -2).index_select(-2, body_ids) + p_w.unsqueeze(-2)
    quat_w_b = torch.cat(rotations, -2).index_select(-2, body_ids)
    v_w = torch.cat(velocities, -2).index_select(-2, body_ids)
    omega_w = torch.cat(spins, -2).index_select(-2, body_ids)
    r_w = quat_apply(quat_w_b, com_b.index_select(-2, body_ids))
    return p_w, quat_w_b, v_w + torch.cross(omega_w, r_w, dim=-1), omega_w


def integrate_state(state: Tensor, state_dot: Tensor, *, dt: float, physics_substeps: int,
                    root_com_b: Tensor | None = None) -> Tensor:
    """Advance [p_w, quat_w_b, v_com_w, omega_w, q, qd] by one control period.

    state_dot contains velocity increments [dv_b, domega_b, dqd] over the whole period.
    Omit root_com_b only when the root origin coincides with its COM.
    """
    if state.shape[:-1] != state_dot.shape[:-1]:
        raise ValueError("State and velocity increments must have the same batch axes")
    joints = state_dot.shape[-1] - 6
    p_w, quat_w_b, v_com_w, omega_w, q, qd = state.split((3, 4, 3, 3, joints, joints), -1)
    dv_b, domega_b, dqd = state_dot.split((3, 3, joints), -1)

    # Both predicted increments use the body frame at the start of the step.
    quat_w_b = quat_norm(quat_w_b)
    dv_w = quat_apply(quat_w_b, dv_b)
    domega_w = quat_apply(quat_w_b, domega_b)

    # Mean velocity over N semi-implicit substeps with uniform increments.
    c = (physics_substeps + 1) / (2 * physics_substeps)
    dp_w = dt * (v_com_w + c * dv_w)
    q_next = q + dt * (qd + c * dqd)

    # A world-frame rotation increment acts on the left.
    delta_w = axis_angle_to_quat(dt * (omega_w + c * domega_w))
    quat_w_b_next = quat_standardize(quat_mul(delta_w, quat_w_b))

    # Convert COM displacement to link-origin displacement, consistent with FK.
    if root_com_b is not None:
        r_b = root_com_b.expand_as(p_w)
        dp_w = dp_w + (quat_apply(quat_w_b, r_b) - quat_apply(quat_w_b_next, r_b))
    return torch.cat((p_w + dp_w, quat_w_b_next, v_com_w + dv_w, omega_w + domega_w, q_next, qd + dqd), -1)
