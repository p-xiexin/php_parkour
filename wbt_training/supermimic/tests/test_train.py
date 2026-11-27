"""正式构造路径、配置归属与生命周期的静态约束。"""
import ast
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def test_module_configuration_preserves_current_training_budget():
    with initialize_config_dir(version_base='1.3', config_dir=str(ROOT/'configs')):
        cfg = OmegaConf.to_container(compose(config_name='train'), resolve=True)
    assert 'defaults' not in cfg and 'curriculum' not in cfg and 'dual' not in cfg
    assert cfg['train']['iterations'] == 32000
    assert cfg['train']['model_batch'] == 2048 and cfg['train']['policy_batch'] == 4096
    assert cfg['train']['wm_only_iterations'] == 500 and cfg['train']['world_batches'] == 10
    assert cfg['replay']['capacity'] == 1000 and cfg['rollout']['horizon'] == 32
    assert cfg['env']['task']['reference_fraction'] == .5
    assert cfg['learner']['microbatch'] == 512 and cfg['learner']['alignment_weight'] == .1
    assert cfg['checkpoint'] == {'every': 1000, 'resume': None}


def test_entry_owns_isaac_and_trainer_owns_learning_state():
    entry = (ROOT/'train.py').read_text()
    source = (ROOT/'training/trainer.py').read_text()
    assert 'setup_simulation_environment' in entry and 'close_simulation_app' in entry
    assert 'setup_simulation_environment' not in source
    assert 'setup_ppo_actor_module' not in source and 'self.dual' not in source
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef))
    methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert {'__init__', 'train', 'train_step', 'collect', 'state_dict', 'load_state_dict'} <= methods
    assert 'self.rollout.actor' not in source and 'self.rollout.model' not in source


def test_capture_and_rollout_have_no_mutual_construction_dependency():
    capture = (ROOT/'env/environment.py').read_text()
    rollout = (ROOT/'training/imagination.py').read_text()
    assert 'rollout' not in capture.lower()
    assert 'capture' not in rollout.lower()
    assert 'reference_commands = self.capture' not in (ROOT/'training/trainer.py').read_text()
