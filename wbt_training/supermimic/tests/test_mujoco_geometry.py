import numpy as np
import pytest
import trimesh
from wbt_training.supermimic.tools.evaluate import terrain_convex_parts


def test_convex_decomposition_preserves_concave_terrain_instead_of_filling_it():
    terrain=trimesh.creation.box(extents=(2.,2.,2.))
    terrain.vertices[7,2]=.4
    assert not terrain.is_convex
    hull=terrain.convex_hull
    parts=terrain_convex_parts(terrain)
    assert len(parts)==12
    assert all(part.is_convex and part.is_watertight for part in parts)
    assert sum(part.volume for part in parts)==pytest.approx(terrain.volume,abs=1e-10)
    # This concavity has meaningful volume, so a single hull would change it.
    assert hull.volume-terrain.volume>.3
    for part in parts:
        assert np.all(part.bounds[0]>=terrain.bounds[0]-1e-12)
        assert np.all(part.bounds[1]<=terrain.bounds[1]+1e-12)


def test_open_terrain_cannot_be_silently_convexified():
    terrain=trimesh.creation.box()
    terrain.update_faces(np.arange(len(terrain.faces))!=0)
    with pytest.raises(ValueError,match="closed"):
        terrain_convex_parts(terrain)
