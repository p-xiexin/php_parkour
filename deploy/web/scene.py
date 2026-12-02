"""Viser scene for the body poses measured by the Web state reader."""

import mujoco
import numpy as np
from booster_deploy.robots.t2 import T2_31DOF_CFG


class RobotScene:
    def __init__(self, server, model, source):
        self.server = server
        self.bodies = {}
        scene = server.scene
        scene.set_up_direction("+z")
        scene.configure_default_lights(cast_shadow=False)
        scene.configure_environment_map(environment_intensity=.35)
        self.robot = scene.add_frame("/T2", show_axes=False, visible=False)
        self.center = np.array([0., 0., .9])
        self.eye_offset = np.array([2.1, -2.7, .65])
        server.initial_camera.look_at = self.center
        server.initial_camera.position = self.center + self.eye_offset
        server.initial_camera.fov = np.deg2rad(42.)

        if source == "sim":
            scene.add_grid("/Terrain/Grid", width=80, height=80, plane="xy",
                           cell_size=.5, section_size=2., position=(0., 0., .003),
                           cell_thickness=.5, section_thickness=1., shadow_opacity=0.)

        for index in range(model.ngeom):
            geom = model.geom(index)
            kind = geom.type[0]
            if geom.group[0] == 3 or geom.rgba[3] == 0 or kind == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            body = int(geom.bodyid[0])
            if body:
                path = f"/T2/{model.body(body).name}"
                if body not in self.bodies:
                    self.bodies[body] = scene.add_frame(path, show_axes=False)
            elif source == "sim":
                path = "/Terrain"
            else:
                continue
            name = f"{path}/{geom.name or index}"
            appearance = dict(color=geom.rgba[:3], position=geom.pos, wxyz=geom.quat,
                              cast_shadow=False, receive_shadow=False)
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.mesh(geom.dataid[0])
                vertices = model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]]
                faces = model.mesh_face[mesh.faceadr[0]:mesh.faceadr[0] + mesh.facenum[0]]
                scene.add_mesh_simple(name, vertices, faces, **appearance)
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                scene.add_box(name, dimensions=2 * geom.size, **appearance)
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                scene.add_icosphere(name, radius=float(geom.size[0]), **appearance)
            else:
                raise ValueError(f"Unsupported Web geometry type {kind} for {name}")

        reference = mujoco.MjData(model)
        for name, angle in zip(T2_31DOF_CFG.joint_names, T2_31DOF_CFG.default_joint_pos, strict=True):
            reference.qpos[model.joint(name).qposadr[0]] = angle
        mujoco.mj_kinematics(model, reference)
        self._place_bodies(reference.xpos, reference.xquat)
        self.robot.visible = True

    def _place_bodies(self, positions, quaternions):
        with self.server.atomic():
            for index, frame in self.bodies.items():
                frame.position = tuple(positions[index])
                frame.wxyz = tuple(quaternions[index])

    def update(self, pose):
        """Retain the model reference or last received pose between samples."""
        if pose is None:
            return
        self._place_bodies(pose["bodies"]["position"], pose["bodies"]["quaternion"])
        if pose["position_known"]:
            # Translate the orbit with the simulated robot. Preserve each client's
            # viewing angle, zoom and pan, including when a new client joins.
            center = np.asarray(pose["position"])
            shift = center - self.center
            if np.linalg.norm(shift) > .01:
                self.center = center
                self.server.initial_camera.look_at = center
                self.server.initial_camera.position = center + self.eye_offset
                for client in self.server.get_clients().values():
                    with client.atomic():
                        client.camera.position = client.camera.position + shift
