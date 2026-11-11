"""The Isaac evaluator uses the job's frozen configuration throughout."""
import json
import sys
import types
from types import SimpleNamespace as NS

import pytest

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
    assert kwargs=={"headless":True,"registry":"frozen-registry","variants":3,
                    "model_settings":config["world_model"]}
    args,kwargs=calls["context"]
    assert args==(env,3)
    assert kwargs=={"reset_sampling":config["reset_sampling"],"gamma":.97,
                    "model_settings":config["world_model"]}
    assert calls["evaluated"] and calls["closed"]


@pytest.mark.parametrize("simulator",["isaac","mujoco"])
def test_old_visualize_cli_reports_migration_before_constructing_a_runtime(monkeypatch,tmp_path,capsys,simulator):
    config={"teachers":[{"name":"low-climb-76"}],"training":{"iterations":16000}}
    path=tmp_path/"config.json";path.write_text(json.dumps(config))
    def forbidden(*args,**kwargs):
        pytest.fail("A retired visualization command must not construct or evaluate a simulator")
    monkeypatch.setattr(evaluate,"MujocoTeacher",forbidden)
    monkeypatch.setattr(evaluate,"evaluate_mujoco",forbidden)
    monkeypatch.setattr(evaluate,"verify_output_identity",forbidden)
    monkeypatch.setattr(environment,"make_config",forbidden)
    output=tmp_path/"viewer"
    monkeypatch.setattr(sys,"argv",["evaluate","--config",str(path),"--teacher","low-climb-76",
        "--checkpoint",str(tmp_path/"teacher.pt"),"--output",str(output),"--simulator",simulator,
        "--visualize","--host","0.0.0.0","--port","8080"])
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code==2
    message=capsys.readouterr().err
    assert "scripts/view_ppo_world_ghosts.py" in message
    assert "PPO/SuperMimic" in message and not output.exists()


def test_direct_mujoco_visualization_call_cannot_start_a_second_viewer(monkeypatch):
    monkeypatch.setattr(evaluate,"MujocoTeacher",lambda *args,**kwargs:pytest.fail("Unexpected runtime construction"))
    with pytest.raises(ValueError,match="view_ppo_world_ghosts"):
        evaluate.evaluate_mujoco(NS(visualize=True))


@pytest.mark.parametrize("all_cases",[False,True])
def test_headless_mujoco_clip_and_corpus_routes_remain_available(monkeypatch,tmp_path,all_cases):
    calls={}
    runtime=NS(cfg=NS(training=NS(name="supermimic-low-climb-76-seed42")))
    args=NS(visualize=False,checkpoint=tmp_path/"teacher.pt",output=tmp_path/"evaluation",
        all_cases=all_cases,case=0,teacher="low-climb-76",allow_intermediate=False,max_steps=0)
    def construct(checkpoint,case,output,**kwargs):
        calls["runtime"]=(checkpoint,case,output,kwargs)
        return runtime
    def identity(*values,**kwargs):calls["identity"]=(values,kwargs)
    def clip(selected,**kwargs):
        assert selected is runtime
        calls["clip"]=kwargs
        return {"complete":True}
    def corpus(selected,first,assets):
        assert selected is args and first is runtime and assets=={}
        calls["corpus"]=True
        return {"cases":400}
    monkeypatch.setattr(evaluate,"MujocoTeacher",construct)
    monkeypatch.setattr(evaluate,"evaluation_identity",lambda checkpoint:{"checkpoint":"fixed"})
    monkeypatch.setattr(evaluate,"verify_output_identity",identity)
    monkeypatch.setattr(evaluate,"run_native_clip",clip)
    monkeypatch.setattr(evaluate,"evaluate_native_corpus",corpus)
    evaluate.evaluate_mujoco(args)
    checkpoint,case,folder,kwargs=calls["runtime"]
    assert checkpoint==args.checkpoint and case==0
    assert folder==(args.output/"case-0000" if all_cases else args.output)
    assert kwargs=={"allow_intermediate":False,"shared_assets":{}}
    assert calls["identity"][0][1]==("mujoco-corpus.json" if all_cases else "mujoco-evaluation.json")
    if all_cases:
        assert calls["corpus"] and "clip" not in calls
    else:
        assert calls["clip"]=={"max_steps":0,"allow_intermediate":False} and "corpus" not in calls
