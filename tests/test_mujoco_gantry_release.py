"""Release must remove real MuJoCo support, not merely change the UI flag."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from holosoma.simulator.shared.virtual_gantry import VirtualGantry


def gantry_for(forces, body_ids, link_id):
    gantry = VirtualGantry.__new__(VirtualGantry)
    gantry.sim = SimpleNamespace(applied_forces=forces, body_ids=body_ids)
    gantry.body_link_id = link_id
    gantry._enabled = True
    gantry._clear_forces_impl = gantry._clear_forces_mujoco
    return gantry


@pytest.mark.parametrize("use_torch", [False, True])
def test_disabling_gantry_clears_only_the_mapped_body(use_torch):
    forces = np.arange(42, dtype=float).reshape(7, 6) + 1
    if use_torch:
        forces = torch.tensor(forces).unsqueeze(0)
    before = forces.clone() if use_torch else forces.copy()
    gantry = gantry_for(forces, [2, 5], 1)
    gantry.set_enable(False)
    assert not gantry.enabled
    if use_torch:
        before[0, 5, :] = 0
        torch.testing.assert_close(forces, before)
    else:
        before[5, :] = 0
        np.testing.assert_array_equal(forces, before)


def test_released_classic_mujoco_body_falls_under_gravity():
    model = mujoco.MjModel.from_xml_string('''
      <mujoco><option timestep="0.002"/>
        <worldbody><body pos="0 0 1"><freejoint/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body></worldbody>
      </mujoco>''')
    data = mujoco.MjData(model)
    data.xfrc_applied[1, 2] = 9.81
    for _ in range(10):
        mujoco.mj_step(model, data)
    # mj_step leaves this input intact; assuming automatic clearing levitates it.
    assert data.xfrc_applied[1, 2] == pytest.approx(9.81)
    assert abs(data.qvel[2]) < 1e-8
    gantry = gantry_for(data.xfrc_applied, [1], 0)
    gantry.set_enable(False)
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert data.qvel[2] < -0.1
    assert data.qpos[2] < 1.0
