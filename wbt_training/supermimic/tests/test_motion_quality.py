import math

import pytest
import torch

from wbt_training.supermimic.tools.evaluate import MotionQuality, aggregate_motion_quality, evaluation_identity, verify_output_identity


def identity_quats(envs, bodies):
    result = torch.zeros(envs, bodies, 4)
    result[..., 3] = 1.
    return result


def test_completed_trajectory_does_not_hide_rotated_shoulder_and_wrong_pd_target():
    quality = MotionQuality(1, ["pelvis", "left_shoulder_roll_link"],
        ["waist_yaw_joint", "left_shoulder_pitch_joint"])
    reference = identity_quats(1, 2)
    physical = reference.clone()
    physical[0, 1] = torch.tensor([0., math.sin(1.5), 0., math.cos(1.5)])
    q = torch.tensor([[.3, -2.7]])
    target = torch.tensor([[.3, -2.71]])
    quality.update(physical, reference, q, torch.tensor([[0., .25]]),
        target, target, torch.zeros_like(q))
    record = {"completed_without_tracking_failure": True, "motion_quality": quality.summary()}
    summary = aggregate_motion_quality([record])
    assert record["completed_without_tracking_failure"] is True
    assert summary["completion_is_motion_quality_acceptance"] is False
    assert summary["assessment"] == "not_assessed_no_quality_thresholds_configured"
    body = record["motion_quality"]["body_orientation_by_body"]["left_shoulder_roll_link"]
    assert body["mean_rad"] == pytest.approx(3., abs=1e-6)
    joint = record["motion_quality"]["joint_tracking_by_joint"]["left_shoulder_pitch_joint"]
    assert joint["rmse_rad"] == pytest.approx(2.95, abs=1e-6)
    assert joint["pd_tracking_rmse_rad"] == pytest.approx(.01, abs=1e-6)
    assert summary["trajectory_action_max_abs"] == pytest.approx(2.71)


def test_motion_quality_quaternion_sign_equivalence_and_finished_env_mask():
    quality = MotionQuality(2, ["pelvis"], ["waist_roll_joint"])
    reference = identity_quats(2, 1)
    physical = -reference
    physical[1, 0] = torch.tensor([1., 0., 0., 0.])
    q = torch.tensor([[0.], [99.]])
    quality.update(physical, reference, q, torch.zeros_like(q), q, q,
        torch.zeros_like(q), live=torch.tensor([True, False]))
    assert quality.summary(0)["body_orientation_max_rad"] == 0.
    assert quality.summary(0)["control_steps_measured"] == 1
    assert quality.summary(1)["control_steps_measured"] == 0
    assert quality.summary(1)["joint_tracking_max_abs_rad"] == 0.


def test_corpus_joint_rmse_is_pooled_by_control_steps_and_empty_corpus_is_unassessed():
    summaries = []
    for count, error in ((1, 1.), (3, 3.)):
        quality = MotionQuality(1, ["pelvis"], ["waist_yaw_joint"])
        reference = identity_quats(1, 1)
        q = torch.tensor([[error]])
        for _ in range(count):
            quality.update(reference, reference, q, torch.zeros_like(q), q, q, torch.zeros_like(q))
        summaries.append({"motion_quality": quality.summary()})
    result = aggregate_motion_quality(summaries)
    assert result["control_steps_measured"] == 4
    assert result["joint_tracking_rmse_rad"] == pytest.approx(math.sqrt(7.))
    assert result["joint_tracking_by_joint"]["waist_yaw_joint"]["rmse_rad"] == pytest.approx(math.sqrt(7.))
    assert result["joint_tracking_max_abs_rad"] == 3.
    empty = aggregate_motion_quality([])
    assert empty["assessment"] == "not_assessed_no_quality_thresholds_configured"
    assert empty["control_steps_measured"] == 0


def test_output_identity_does_not_overwrite_old_evidence(tmp_path):
    import json
    checkpoint = tmp_path/"teacher.pt"
    checkpoint.write_bytes(b"frozen-teacher")
    path = tmp_path/"evaluation.json"
    path.write_text(json.dumps({"completion_rate": .9}))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="new output directory"):
        verify_output_identity(tmp_path, path.name, checkpoint)
    assert path.read_bytes() == original
    path.write_text(json.dumps(evaluation_identity(checkpoint)))
    verify_output_identity(tmp_path, path.name, checkpoint)
    checkpoint.write_bytes(b"different-teacher")
    with pytest.raises(ValueError, match="new output directory"):
        verify_output_identity(tmp_path, path.name, checkpoint)
