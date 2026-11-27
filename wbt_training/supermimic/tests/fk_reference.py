"""串行 FK 数值对照，仅用于测试。"""
import xml.etree.ElementTree as ET
import torch
from torch import nn
from wbt_training.supermimic.env.geometry import quat_mul, quat_rotate, vector_quat

class SerialKinematics(nn.Module):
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
        self.names = names
        self.output_indices = [links[b] for b in bodies]
        self.register_buffer("offset", torch.tensor([r[3] for r in ordered], dtype=torch.float32))
        self.register_buffer("axis", torch.tensor([r[5] for r in ordered], dtype=torch.float32))
        rpy = torch.tensor([r[4] for r in ordered], dtype=torch.float32)
        quat_x = vector_quat(torch.stack((rpy[:, 0], torch.zeros(len(rpy)), torch.zeros(len(rpy))), -1))
        quat_y = vector_quat(torch.stack((torch.zeros(len(rpy)), rpy[:, 1], torch.zeros(len(rpy))), -1))
        quat_z = vector_quat(torch.stack((torch.zeros(len(rpy)), torch.zeros(len(rpy)), rpy[:, 2]), -1))
        self.register_buffer("origin_quat", quat_mul(quat_mul(quat_z, quat_y), quat_x))
        com_b = []
        for link in tree.findall("link"):
            origin = link.find("inertial/origin")
            com_b.append([float(v) for v in (origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()])
        self.register_buffer("com", torch.tensor(com_b, dtype=torch.float32))
    def forward(self, state: torch.Tensor, com_offsets: torch.Tensor | None = None):
        B = state.shape[0]
        q = state[:, 13:13+(state.shape[-1]-13)//2]
        qd = state[:, 13+q.shape[-1]:]
        com_b = self.com.unsqueeze(0).expand(B, -1, -1) if com_offsets is None else com_offsets
        p_links_w, quat_links_wb, v_links_w, omega_links_w = {}, {}, {}, {}
        # Accumulate link offsets relative to the root. Adding a large world
        # translation at every joint loses several fp32 ULPs on distant tiles.
        p_links_w[self.root] = torch.zeros_like(state[:, :3])
        quat_links_wb[self.root] = state[:, 3:7]
        omega_links_w[self.root] = state[:, 10:13]
        v_links_w[self.root] = state[:, 7:10]-torch.cross(state[:, 10:13],
            quat_rotate(state[:, 3:7], com_b[:, self.root]), dim=-1)
        for i, (parent, child, index) in enumerate(self.edges):
            quat_parent_wb = quat_links_wb[parent]
            dp_w = quat_rotate(quat_parent_wb, self.offset[i].expand(B, -1))
            p_links_w[child] = p_links_w[parent]+dp_w
            quat_joint_wb = quat_mul(quat_parent_wb, self.origin_quat[i].expand(B, -1))
            quat_links_wb[child] = quat_joint_wb if index < 0 else quat_mul(quat_joint_wb, vector_quat(q[:, index:index+1]*self.axis[i]))
            v_links_w[child] = v_links_w[parent]+torch.cross(omega_links_w[parent], dp_w, dim=-1)
            omega_links_w[child] = omega_links_w[parent] if index < 0 else omega_links_w[parent]+quat_rotate(quat_joint_wb, self.axis[i].expand(B, -1))*qd[:, index:index+1]
        ids = self.output_indices
        return (
            torch.stack([p_links_w[i] for i in ids], 1)+state[:, None, :3],
            torch.stack([quat_links_wb[i] for i in ids], 1),
            torch.stack([v_links_w[i]+torch.cross(omega_links_w[i], quat_rotate(quat_links_wb[i], com_b[:, i]), dim=-1) for i in ids], 1),
            torch.stack([omega_links_w[i] for i in ids], 1),
        )
