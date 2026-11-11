import pytest
import torch

from wbt_training.supermimic.tools.audit import termination_error_metrics
from wbt_training.supermimic.tools.evaluate import physical_collision_frames


def test_learned_termination_metrics_use_real_binary_labels_and_explicit_coverage():
    logits=torch.tensor([[-3.,2.],[-1.,4.]])
    labels=torch.tensor([[False,True],[False,True]])
    result=termination_error_metrics(logits,labels)
    assert result["termination_bce"]==pytest.approx(float(torch.nn.functional.binary_cross_entropy_with_logits(logits,labels.float())))
    assert result["termination_accuracy"]==1.
    assert result["termination_samples"]==4 and result["termination_positive_labels"]==2
    assert result["termination_brier"]==pytest.approx(float((logits.sigmoid()-labels.float()).square().mean()))


def test_no_observed_failures_are_reported_as_zero_positive_coverage():
    result=termination_error_metrics(torch.full((8,),-5.),torch.zeros(8,dtype=torch.bool))
    assert result["termination_positive_labels"]==0
    assert result["termination_accuracy"]==1.


@pytest.mark.parametrize("logits,labels",[
    (torch.zeros(2),torch.zeros(3)),
    (torch.empty(0),torch.empty(0)),
    (torch.tensor([float("nan")]),torch.zeros(1)),
    (torch.zeros(1),torch.tensor([.5])),
])
def test_invalid_or_nonbinary_termination_inputs_are_rejected(logits,labels):
    with pytest.raises(ValueError):termination_error_metrics(logits,labels)


def test_physical_collision_diagnostic_survives_removal_of_collision_reward():
    forces=torch.zeros(3,3,4,3)
    forces[0,0,0,0]=200.  # A permitted foot is outside the supplied body IDs.
    forces[1,2,2,1]=1.01
    forces[2,0,2,1]=1.    # Original comparison is strictly greater than 1 N.
    assert physical_collision_frames(forces,[1,2]).tolist()==[False,True,False]
    assert not physical_collision_frames(forces,[]).any()
