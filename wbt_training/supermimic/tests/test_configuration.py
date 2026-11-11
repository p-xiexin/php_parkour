import json
import sys

from wbt_training.supermimic.train import read_config, parse_arguments


def test_curriculum_and_cli_share_one_configuration_source(monkeypatch,tmp_path):
    config = read_config()
    assert [item["name"] for item in config["teachers"]] == [
        "locomotion","low-step","high-step","low-climb-76","high-climb-76"]
    config["training"]["num_envs"] = 137
    config["training"]["learning_rate"] = .000123
    config["training"]["compile"] = False
    path=tmp_path/"teachers.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(sys,"argv",["train","--config",str(path),"--teacher","high-step","--policy-batch","777"])
    args,_,_=parse_arguments()
    assert args.teacher == "high-step" and args.registry == "motions-high-step"
    assert args.num_envs == 137 and args.learning_rate == .000123
    assert not args.compile and args.policy_batch == 777
