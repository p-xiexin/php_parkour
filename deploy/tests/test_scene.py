"""The scene keeps the SDK layout and uses PHP contact surfaces."""
import unittest
from pathlib import Path
import mujoco
import numpy as np
from booster_deploy.robots.t2 import T2_31DOF_CFG
from deploy.robots.scene import make_scene, sole_height


class SceneTests(unittest.TestCase):
    def test_geometry_and_sdk_layout(self):
        model = make_scene()
        source = Path(__file__).resolve().parents[2] / 'motion_matching/motion_matching/assets/robots/booster_t2/mjcf/t2_31dof_sphere_locked.xml'
        reference = mujoco.MjModel.from_xml_path(str(source))
        data, ref_data = mujoco.MjData(model), mujoco.MjData(reference)
        for name in T2_31DOF_CFG.joint_names:
            value = .1 if 'wrist' in name else 0.
            data.qpos[model.joint(name).qposadr[0]] = value
            ref_data.qpos[reference.joint(name).qposadr[0]] = value
        ref_data.qpos[:7] = data.qpos[:7]
        mujoco.mj_forward(model, data)
        mujoco.mj_forward(reference, ref_data)
        self.assertEqual((model.nq, model.nv, model.nu, model.neq), (38,37,31,0))
        self.assertEqual([model.actuator(i).name for i in range(31)], T2_31DOF_CFG.joint_names)
        def vertices(m, d, name):
            geom = m.geom(name)
            mesh = m.mesh(geom.dataid[0])
            v = m.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0]+mesh.vertnum[0]]
            return v @ d.geom_xmat[geom.id].reshape(3,3).T + d.geom_xpos[geom.id]
        soles = []
        for side in ('left','right'):
            self.assertEqual(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,side+'_wrist_roll_link_collision'),-1)
            for suffix in ('_g1_sphere_collision','_ankle_collision'):
                name = side+suffix
                np.testing.assert_allclose(vertices(model,data,name),vertices(reference,ref_data,name),atol=1e-6)
            soles.append(vertices(model,data,side+'_ankle_collision')[:,2].min())
            for index in range(1,6):
                name = f'{side}_foot_sphere_{index}_link'
                sphere, ref_sphere = model.geom(name), reference.geom(name)
                np.testing.assert_allclose(data.geom_xpos[sphere.id], ref_data.geom_xpos[ref_sphere.id], atol=1e-7)
                self.assertAlmostEqual(sphere.size[0], .005)
                self.assertEqual(sphere.contype[0], 1)
                self.assertEqual(sphere.conaffinity[0], 1)
                self.assertEqual(sphere.group[0], 3)
                soles.append(data.geom_xpos[sphere.id,2]-sphere.size[0])
        self.assertAlmostEqual(sole_height(model,data),min(soles),places=7)
        data.qpos[2] += .002 - sole_height(model,data)
        mujoco.mj_forward(model,data)
        self.assertAlmostEqual(sole_height(model,data),.002,places=7)
