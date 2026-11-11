import torch
import pytest

from wbt_training.supermimic.tools.audit import compare_term


def test_large_world_position_roundoff_is_reported_and_cannot_excuse_real_geometry_errors():
    from wbt_training.supermimic.geometry import position_roundoff_bound
    world = torch.tensor([[1300.,1300.,1.]])
    bound = position_roundoff_bound(world,world)
    predicted = torch.tensor([[.000116,0.,0.]])
    actual = torch.zeros_like(predicted)
    assert not compare_term("robot_body_pos_b",predicted,actual)["gate_passed"]
    result = compare_term("robot_body_pos_b",predicted,actual,roundoff_bound=bound)
    assert result["gate_passed"] and result["passed_only_after_position_roundoff_budget"]
    assert result["gate_atol"] == 1e-4 and result["max_abs"] > 1e-4
    assert not compare_term("robot_body_pos_b",predicted+.001,actual,roundoff_bound=bound)["gate_passed"]
    with pytest.raises(ValueError,match="only to position"):
        compare_term("height_scan",predicted,actual,roundoff_bound=bound)


def test_geometry_tolerance_does_not_hide_action_or_reward_error():
    a = torch.zeros(4)
    b = torch.full((4,), 5e-5)
    assert compare_term("robot_body_pos_b", a, b)["gate_passed"]
    assert not compare_term("robot_body_pos_b", a, b)["allclose"]
    assert not compare_term("actions", a, b)["gate_passed"]


def test_wrong_step_surface_fails_query_gate():
    assert not compare_term("height_scan", torch.zeros(4), torch.full((4,), .76))["gate_passed"]
