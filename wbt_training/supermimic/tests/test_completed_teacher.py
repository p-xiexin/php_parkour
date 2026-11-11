from copy import deepcopy

import pytest
import torch

from wbt_training.supermimic.checkpoint import TRAINING_FORMAT,WORLD_FORMAT,validate_completed_teacher
from wbt_training.supermimic.world_model import MODEL_FORMAT_VERSION


def exports(path):
    counters = {"teacher":"low-step","iteration":16000}
    interface = {"version":5,"world_model_version":MODEL_FORMAT_VERSION,"context_dim":33,
        "terrain_dim":195,"termination_thresholds":[.5,.8,.5]}
    model_config = {"state_dim":71,"terrain_dim":195,"dt":.02,"backend":"explicit-integration"}
    model = {"format_version":torch.tensor(MODEL_FORMAT_VERSION),"weight":torch.tensor([1.,2.])}
    actor = {"weight":torch.tensor([3.,4.])}
    last = {"format":TRAINING_FORMAT,"world_model":model,"world_interface":interface,
            "model_config":deepcopy(model_config),"counters":counters,"actor":actor}
    world = {"format":WORLD_FORMAT,"world_model":deepcopy(model),"world_interface":deepcopy(interface),
             "model_config":deepcopy(model_config),"counters":deepcopy(counters)}
    teacher = {"iteration":16000,"infos":deepcopy(counters),"actor_model_state_dict":deepcopy(actor)}
    for name,value in (("last.pt",last),("world_model.pt",world),("teacher.pt",teacher)):
        torch.save(value,path/name)
    return last,world,teacher


def test_course_requires_matching_completed_actor_dynamics_and_resume(tmp_path):
    exports(tmp_path)
    assert validate_completed_teacher(tmp_path,"low-step",16000) == 16000


@pytest.mark.parametrize("fault",["format","teacher","iteration","world_weights","actor_weights","actor_iteration","interface","model_config","missing_model_config"])
def test_stale_or_incompatible_export_never_advances_course(tmp_path,fault):
    last,world,teacher = exports(tmp_path)
    if fault == "format":world["format"] = "php-supermimic-world-v1"
    elif fault == "teacher":world["counters"]["teacher"] = "locomotion"
    elif fault == "iteration":world["counters"]["iteration"] = 15500
    elif fault == "world_weights":world["world_model"]["weight"].add_(1.)
    elif fault == "actor_weights":teacher["actor_model_state_dict"]["weight"].add_(1.)
    elif fault == "actor_iteration":teacher["iteration"] = 15500
    elif fault == "interface":world["world_interface"]["termination_thresholds"][0] = .1
    elif fault == "model_config":world["model_config"]["dt"] = .01
    elif fault == "missing_model_config":world.pop("model_config")
    torch.save(world,tmp_path/"world_model.pt")
    torch.save(teacher,tmp_path/"teacher.pt")
    with pytest.raises(ValueError):validate_completed_teacher(tmp_path,"low-step",16000)


def test_missing_final_actor_is_not_complete(tmp_path):
    exports(tmp_path)
    (tmp_path/"teacher.pt").unlink()
    with pytest.raises(FileNotFoundError):validate_completed_teacher(tmp_path,"low-step",16000)
