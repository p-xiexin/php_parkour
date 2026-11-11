import pytest
import torch

from wbt_training.supermimic.environment import terrain_grid_contract


def rays():
    y,x = torch.meshgrid(torch.linspace(-.8,.8,17),torch.linspace(-.8,.8,17),indexing="ij")
    return torch.stack((x,y,torch.full_like(x,20)),-1).reshape(289,3)


def test_actor_height_grid_preserves_heading_axes_and_obstacle_location():
    starts = rays()
    layout = terrain_grid_contract(starts)
    assert layout["axes"] == ["heading_y","heading_x"]
    assert layout["spacing_m"] == pytest.approx([.1,.1],abs=1e-6)
    # Positive-x obstacles occupy the right-hand columns of the actor grid.
    image = (starts[:,0]>.4).reshape(17,17)
    assert image[:,-1].all() and not image[:,0].any()


@pytest.mark.parametrize("corruption",["transpose","scramble","irregular","nonfinite"])
def test_actor_height_grid_rejects_spatially_incorrect_layout(corruption):
    starts = rays()
    if corruption == "transpose":
        starts = starts.reshape(17,17,3).transpose(0,1).reshape(289,3)
    elif corruption == "scramble":
        starts[[0,20]] = starts[[20,0]]
    elif corruption == "irregular":
        starts.reshape(17,17,3)[:,5,0] += .02
    else:
        starts[0,0] = float("nan")
    with pytest.raises(ValueError,match="Actor height grid"):
        terrain_grid_contract(starts)
