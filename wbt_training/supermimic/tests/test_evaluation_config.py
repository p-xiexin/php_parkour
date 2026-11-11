"""The Isaac evaluator uses the job's frozen configuration throughout."""
import json
import sys
import types
from types import SimpleNamespace as NS

from wbt_training.supermimic import environment
from wbt_training.supermimic.tools import evaluate


def test_isaac_evaluation_selects_and_forwards_one_frozen_configuration(monkeypatch,tmp_path):
    config={"teachers":[{"name":"frozen-teacher","registry":"frozen-registry"}],
            "training":{"num_variants":3},"world_model":{"max_boxes":7},
            "reset_sampling":{"mode":"frozen-sampling"}}
    path=tmp_path/"job-config.json"
    path.write_text(json.dumps(config))
    calls={}
    cfg=NS(algo=NS(config=NS(gamma=.97)))
    env=NS()
    app=object()

    def make_config(*args,**kwargs):
        calls["construction"]=(args,kwargs)
        return cfg,None

    def attach_context(*args,**kwargs):
        calls["context"]=(args,kwargs)

    class Networks:
        def __init__(self,*args,**kwargs):pass
        def setup(self):pass
        def load(self,checkpoint):calls["checkpoint"]=checkpoint
        def get_inference_policy(self):return object()

    sim=types.ModuleType("holosoma.utils.sim_utils")
    sim.setup_simulation_environment=lambda selected:(env,"cpu",app)
    sim.close_simulation_app=lambda selected:calls.update(closed=selected is app)
    ppo=types.ModuleType("holosoma.agents.ppo.ppo")
    ppo.PPO=Networks
    monkeypatch.setitem(sys.modules,sim.__name__,sim)
    monkeypatch.setitem(sys.modules,ppo.__name__,ppo)
    monkeypatch.setattr(environment,"make_config",make_config)
    monkeypatch.setattr(environment,"attach_context",attach_context)
    monkeypatch.setattr(evaluate,"verify_output_identity",lambda *args,**kwargs:None)
    monkeypatch.setattr(evaluate,"evaluate_complete_clips",lambda *args,**kwargs:calls.update(evaluated=True))
    monkeypatch.setattr(sys,"argv",["evaluate","--config",str(path),"--teacher","frozen-teacher",
        "--checkpoint",str(tmp_path/"teacher.pt"),"--output",str(tmp_path/"evaluation")])
    evaluate.main()
    args,kwargs=calls["construction"]
    assert args[0]=="frozen-teacher"
    assert kwargs["registry"]=="frozen-registry" and kwargs["variants"]==3
    assert kwargs["model_settings"]==config["world_model"]
    args,kwargs=calls["context"]
    assert args==(env,3)
    assert kwargs=={"reset_sampling":config["reset_sampling"],"gamma":.97,
                    "model_settings":config["world_model"]}
    assert calls["evaluated"] and calls["closed"]
