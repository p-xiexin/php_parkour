import json
import pytest
import torch
from wbt_training.supermimic.tools.check_teacher import archive_teacher_assets,resolve_teacher_motion


def fixture_checkpoint(tmp_path,source_name="temporary_motion.npz"):
    source=tmp_path/source_name
    source.write_bytes(b"frozen reference motion "+source_name.encode())
    run=tmp_path/"teacher"
    run.mkdir(exist_ok=True)
    for name in ("robot.urdf","terrain.obj","ray-starts.pt"):
        (run/name).write_bytes(name.encode())
    checkpoint=run/"teacher.pt"
    torch.save({"iteration":500,"experiment_config":{"command":{"setup_terms":{"motion_command":{
        "params":{"motion_config":{"motion_file":str(source),"motion_dir":""}}}}}}},checkpoint)
    return checkpoint,source


def test_motion_archive_survives_temporary_source_cleanup_without_rewriting_checkpoint(tmp_path):
    checkpoint,source=fixture_checkpoint(tmp_path)
    original=checkpoint.read_bytes()
    report=archive_teacher_assets(checkpoint)
    source.unlink()
    archived=resolve_teacher_motion(source,checkpoint.parent)
    assert archived.read_bytes()==b"frozen reference motion temporary_motion.npz"
    assert checkpoint.read_bytes()==original
    assert report["checkpoint_and_configuration_rewritten"] is False
    archived.write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="SHA256"):
        resolve_teacher_motion(source,checkpoint.parent)


def test_existing_motion_provenance_cannot_be_overwritten_by_another_source(tmp_path):
    checkpoint,_=fixture_checkpoint(tmp_path)
    archive_teacher_assets(checkpoint)
    archived=checkpoint.parent/"assets/motion.npz"
    before=archived.read_bytes()
    checkpoint,_=fixture_checkpoint(tmp_path,"different_motion.npz")
    with pytest.raises(ValueError,match="refusing to overwrite"):
        archive_teacher_assets(checkpoint)
    assert archived.read_bytes()==before


def test_box_world_geometry_is_recorded_without_breaking_legacy_actor_assets(tmp_path):
    checkpoint,_=fixture_checkpoint(tmp_path)
    legacy=archive_teacher_assets(checkpoint)
    assert "world-terrain.pt" not in legacy["geometry"]
    boxes=checkpoint.parent/"world-terrain.pt"
    boxes.write_bytes(b"exact oriented boxes and reference layout mapping")
    current=archive_teacher_assets(checkpoint)
    assert current["geometry"]["world-terrain.pt"]["filename"]==boxes.name
    assert len(current["geometry"]["world-terrain.pt"]["sha256"])==64
