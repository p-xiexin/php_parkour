"""Official Booster T2 model with the PHP camera and optional terrain."""

from pathlib import Path
from copy import deepcopy
import xml.etree.ElementTree as ET

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from booster_assets import BOOSTER_ASSETS_DIR
from booster_deploy.robots.t2 import T2_31DOF_CFG


TEST_COURSE = Path(__file__).resolve().parents[1] / "sim/assets/php_official_course.npy"

def robot_spec():
    """Keep SDK joints/dynamics; use PHP's exact hand and foot contact geometry."""
    path = Path(T2_31DOF_CFG.mjcf_path.replace("{BOOSTER_ASSETS_DIR}", str(BOOSTER_ASSETS_DIR)))
    source = Path(__file__).resolve().parents[2] / (
        "motion_matching/motion_matching/assets/robots/booster_t2/mjcf/t2_31dof_sphere_locked.xml")
    root, training = ET.parse(path).getroot(), ET.parse(source).getroot()
    mesh_dir = path.parent / root.find("compiler").get("meshdir")
    training_dir = source.parent / training.find("compiler").get("meshdir")
    # Absolute assets also allow the assembled XML to be compiled from memory.
    root.find("compiler").set("meshdir", str(mesh_dir.resolve()))
    assets = root.find("asset")
    for name in ("g1_half_sphere", "left_ankle_roll_link", "right_ankle_roll_link"):
        mesh = deepcopy(training.find(f"asset/mesh[@name='{name}']"))
        mesh.set("file", str((training_dir / mesh.get("file")).resolve()))
        previous = assets.find(f"mesh[@name='{name}']")
        if previous is not None:
            assets.remove(previous)
        assets.append(mesh)
    for side in ("left", "right"):
        wrist = root.find(f".//body[@name='{side}_wrist_roll_link']")
        for geom in list(wrist.findall("geom")):
            wrist.remove(geom)
        wrist.append(deepcopy(training.find(f".//body[@name='{side}_hand_ee_link']")))
        foot = root.find(f".//body[@name='{side}_ankle_roll_link']")
        foot.remove(foot.find(f"geom[@name='{side}_ankle_collision']"))
        foot.append(deepcopy(training.find(f".//geom[@name='{side}_ankle_collision']")))
        source_foot = training.find(f".//body[@name='{side}_ankle_roll_link']")
        for body in source_foot.findall("body"):
            if body.get("name", "").startswith(f"{side}_foot_sphere_"):
                contact = deepcopy(body)
                # Collision proxies must not appear in the depth image or Web mesh.
                for geom in contact.findall("geom"):
                    geom.set("group", "3")
                foot.append(contact)
    # No wrist equality constraints are copied from the source asset.
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def make_scene(terrain=None):
    spec = robot_spec()
    # MuJoCo cameras look along -Z, with +Y pointing up.
    basis = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    rotation = Rotation.from_euler("y", 27, degrees=True) * Rotation.from_matrix(basis)
    vfov = np.rad2deg(2 * np.arctan(np.tan(np.deg2rad(89.5 / 2)) * 60 / 106))
    spec.body("trunk").add_camera(
        name="php_depth", pos=[.18, 0, .35],
        quat=rotation.as_quat(scalar_first=True), fovy=vfov,
    )
    spec.add_sensor(name="php_accelerometer", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    if terrain is not None and Path(terrain).resolve() == TEST_COURSE:
        # The official course includes its own finite 80 x 80 m ground slab.
        for geom in spec.geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
                geom.contype = geom.conaffinity = 0
                geom.rgba = [0., 0., 0., 0.]
    if terrain is not None:
        boxes = np.load(terrain, allow_pickle=False)
        if boxes.ndim == 3:
            boxes = boxes[:, 0]
        for index, box in enumerate(boxes):
            spec.worldbody.add_geom(
                name=f"obstacle_{index}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=box[:3], quat=box[3:7], size=box[7:] / 2,
                friction=[1., .005, .0001], rgba=[.48, .57, .68, 1.],
            )
    model = spec.compile()
    # MuJoCo clip planes are multiples of model.stat.extent. Large terrain must
    # not move the depth camera's near plane beyond nearby obstacles.
    model.vis.map.znear = .02 / model.stat.extent
    model.vis.map.zfar = 100. / model.stat.extent
    return model


def sole_height(model, data):
    heights = []
    for side in ("left", "right"):
        geom = model.geom(f"{side}_ankle_collision")
        rotation = data.geom_xmat[geom.id].reshape(3, 3)
        mesh = model.mesh(geom.dataid[0])
        vertices = model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]]
        heights.append(float((vertices @ rotation[2]).min() + data.geom_xpos[geom.id, 2]))
        for index in range(1, 6):
            sphere = model.geom(f"{side}_foot_sphere_{index}_link")
            heights.append(float(data.geom_xpos[sphere.id, 2] - sphere.size[0]))
    return min(heights)
