from types import SimpleNamespace as NS

import pytest
import torch

from wbt_training.supermimic.checkpoint import WORLD_FORMAT, export_world_model, initialize_world_model
from wbt_training.supermimic.world_model import MODEL_FORMAT_VERSION, WorldModel


def test_world_transfer_keeps_parameters_and_fixed_scales_and_rejects_changed_physics_contract(tmp_path):
    source = WorldModel(71,29,195,33,hidden=(32,16))
    target = WorldModel(71,29,195,33,hidden=(32,16))
    with torch.no_grad():
        next(source.parameters()).fill_(.7)
    interface = {"version":5,"world_model_version":MODEL_FORMAT_VERSION,
        "joint_names":[str(i) for i in range(29)],"control_dt":.02,"physics_dt":.002,
        "context_dim":33,"terrain_dim":195,"termination_thresholds":[.5,.8,.5]}
    env = NS(_supermimic_world_interface=interface)
    path = tmp_path/"world_model.pt"
    export_world_model(path,source,env,{"iteration":16000,"teacher":"locomotion","ppo_data_or_policy_used":False})
    metadata = initialize_world_model(path,target,interface)
    for name,value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[name],value,rtol=0,atol=0)
    assert metadata["actor_critic_reinitialized"] and metadata["world_optimizer_reinitialized"]
    assert metadata["source_teacher"] == "locomotion" and metadata["source_iteration"] == 16000
    with pytest.raises(ValueError,match="interface mismatch"):
        initialize_world_model(path,target,{**interface,"control_dt":.04})
    saved = torch.load(path,weights_only=False)
    assert saved["model_config"] == source.model_config
    saved["counters"]["ppo_data_or_policy_used"] = True
    torch.save(saved,path)
    with pytest.raises(ValueError,match="PPO-assisted"):
        initialize_world_model(path,target,interface)


@pytest.mark.parametrize("envelope,version,message", [
    ("php-supermimic-world-v1",7,"checkpoint format"),
    ("php-supermimic-world-v2",8,"checkpoint format"),
    ("php-supermimic-world-v3",9,"checkpoint format"),
    ("php-supermimic-training-v3",9,"checkpoint format"),
    ("php-supermimic-world-v4",10,"checkpoint format"),
    ("php-supermimic-training-v4",10,"checkpoint format"),
    (WORLD_FORMAT,10,"world-model version"),
    (WORLD_FORMAT,9,"world-model version"),
    (WORLD_FORMAT,8,"world-model version"),
    (WORLD_FORMAT,MODEL_FORMAT_VERSION+.5,"world-model version"),
])
def test_legacy_force_weights_rejected_before_target_mutation(tmp_path,envelope,version,message):
    source = WorldModel(71,29,195,33,hidden=(32,16))
    target = WorldModel(71,29,195,33,hidden=(32,16))
    before = {name:value.clone() for name,value in target.state_dict().items()}
    state = source.state_dict()
    state["format_version"] = torch.tensor(version)
    path = tmp_path/"legacy.pt"
    torch.save({"format":envelope,"world_model":state,"world_interface":{},"model_config":source.model_config,
        "counters":{"ppo_data_or_policy_used":False}},path)
    with pytest.raises(ValueError,match=message):
        initialize_world_model(path,target,{})
    for name,value in target.state_dict().items():
        torch.testing.assert_close(value,before[name],atol=0,rtol=0)


@pytest.mark.parametrize("fault",["missing", "dt", "nominal_dof_pos", "backend", "action_scales", "termination_thresholds"])
def test_model_schema_mismatch_rejected_before_target_mutation(tmp_path,fault):
    source = WorldModel(71,29,195,33,hidden=(32,16))
    target = WorldModel(71,29,195,33,hidden=(32,16))
    before = {name:value.clone() for name,value in target.state_dict().items()}
    path = tmp_path/"world_model.pt"
    export_world_model(path,source,NS(_supermimic_world_interface={}),
        {"iteration":16000,"teacher":"locomotion","ppo_data_or_policy_used":False})
    saved = torch.load(path,weights_only=True)
    if fault == "missing":saved.pop("model_config")
    elif fault == "dt":saved["model_config"]["dt"] = .01
    elif fault == "nominal_dof_pos":saved["model_config"]["nominal_dof_pos"][0] += .01
    elif fault == "backend":saved["model_config"]["backend"] = "cnn-state-increment"
    elif fault == "action_scales":saved["model_config"]["action_scales"][0] *= .5
    elif fault == "termination_thresholds":saved["model_config"]["termination_thresholds"][0] *= .5
    torch.save(saved,path)
    with pytest.raises(ValueError,match="schema"):
        initialize_world_model(path,target,{})
    for name,value in target.state_dict().items():
        torch.testing.assert_close(value,before[name],atol=0,rtol=0)


@pytest.mark.parametrize("buffer",["action_scales","nominal_dof_pos","spec.out_scale","spec.err_scale","term_scale"])
def test_declared_schema_cannot_hide_changed_fixed_buffers(tmp_path,buffer):
    source = WorldModel(71,29,195,33,hidden=(32,16))
    target = WorldModel(71,29,195,33,hidden=(32,16))
    before = {name:value.clone() for name,value in target.state_dict().items()}
    path = tmp_path/"world_model.pt"
    export_world_model(path,source,NS(_supermimic_world_interface={}),
        {"iteration":16000,"teacher":"locomotion","ppo_data_or_policy_used":False})
    saved = torch.load(path,weights_only=True)
    saved["world_model"][buffer].flatten()[0] += .01
    torch.save(saved,path)
    with pytest.raises(ValueError,match="fixed physical scale or control metadata"):
        initialize_world_model(path,target,{})
    for name,value in target.state_dict().items():
        torch.testing.assert_close(value,before[name],atol=0,rtol=0)
