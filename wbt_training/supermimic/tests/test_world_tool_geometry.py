"""Offline tools restore exact world boxes, independently of actor height scans."""
import pytest
import torch

from wbt_training.supermimic.geometry import BoxTerrain
from wbt_training.supermimic.tools.benchmark import load_world_geometry
from wbt_training.supermimic.world_model import WorldModel


def archived_geometry(tmp_path):
    boxes=torch.tensor([[[.4,0.,.3,0.,0.,0.,1.,.5,.6,.6]],
                        [[.8,.1,.5,0.,0.,0.,1.,.8,.7,1.]]])
    geometry=BoxTerrain(boxes,torch.tensor([0,1,1,0]))
    torch.save(geometry.metadata(),tmp_path/"world-terrain.pt")
    return geometry


def test_offline_box_fixture_drives_reference_model_and_retains_state_action_gradients(tmp_path):
    archived_geometry(tmp_path)
    model=WorldModel(71,29,13,33,hidden=(16,))
    geometry=load_world_geometry(tmp_path,model.model_config,"cpu")
    state=torch.zeros(2,71)
    state[:,2]=.8;state[:,6]=1.
    state[1,0]=10.
    state.requires_grad_()
    origins=torch.tensor([[0.,0.,0.],[10.,0.,0.]])
    frames=torch.tensor([1,0])
    terrain=geometry.features(state,geometry.select(frames,origins))
    assert terrain.shape==(2,13)
    # Reordered frames select different archived layouts despite common actor
    # interfaces and independent environment translations.
    assert not torch.equal(terrain[0],terrain[1])
    context=torch.zeros(2,33);context[:,0]=.75
    action=torch.zeros(2,29,requires_grad=True)
    with torch.no_grad():
        model.dynamics.mlp.net[-1].weight.normal_(std=.01)
    prediction=model(state,action,terrain,context)
    assert prediction.shape==(2,71)
    errors=torch.stack((prediction[:,2].abs(),prediction[:,0].abs(),prediction[:,13].abs()),-1)
    logits=model.termination_logits(errors)
    assert logits.shape==(2,)
    loss=prediction[:,2].sum()+logits.sum()
    ds,da=torch.autograd.grad(loss,(state,action))
    assert torch.isfinite(ds).all() and torch.isfinite(da).all()
    assert da.abs().sum()>0


def test_offline_fixture_rejects_missing_or_incompatible_box_assets(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_world_geometry(tmp_path,{"terrain_dim":13},"cpu")
    archived_geometry(tmp_path)
    with pytest.raises(ValueError,match="construction schema"):
        load_world_geometry(tmp_path,{"terrain_dim":26},"cpu")
