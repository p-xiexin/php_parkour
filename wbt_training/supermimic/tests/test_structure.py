"""只解析源码的职责边界检查，不导入训练模块。"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def local_imports(path):
    prefix = 'wbt_training.supermimic.'
    package = path.relative_to(ROOT).parts[:-1]
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            name = node.module or ''
            if node.level:
                name = '.'.join((*package[:len(package)-node.level+1], name))
                yield name
            elif name.startswith(prefix):
                yield name[len(prefix):]
        elif isinstance(node, ast.Import):
            yield from (alias.name[len(prefix):] for alias in node.names
                        if alias.name.startswith(prefix))


def test_packages_follow_dependency_direction():
    for package in ('policy', 'world_model', 'env', 'utils'):
        for path in (ROOT/package).glob('*.py'):
            for module in local_imports(path):
                dependency = module.split('.')[0]
                assert dependency not in ('training', 'tests', 'tools'), (path, module)
                if package in ('env', 'utils'):
                    assert dependency not in ('policy', 'world_model'), (path, module)
    for path in (ROOT/'tools').glob('*.py'):
        assert not any(name.split('.')[0] == 'training' for name in local_imports(path))


def test_only_current_training_classes_and_entrypoint_exist():
    assert (ROOT/'train.py').exists()
    assert {p.name for p in (ROOT/'configs').glob('*.yaml')} == {
        'train.yaml', 'policy.yaml', 'world_model.yaml', 'env.yaml', 'training.yaml', 'utils.yaml',
    }
    assert not (ROOT/'trainer.py').exists()
    classes = {}
    for package in ('policy', 'world_model', 'env', 'training', 'utils'):
        for path in (ROOT/package).glob('*.py'):
            for node in ast.parse(path.read_text()).body:
                if isinstance(node, ast.ClassDef):
                    classes[node.name] = path.relative_to(ROOT)
    assert classes['ImaginedRollout'] == Path('training/imagination.py')
    assert classes['TransitionCapture'] == Path('env/environment.py')
    assert not {'DualLearner', 'DualRollout', 'DualTaskCapture'} & classes.keys()


def test_utils_do_not_construct_business_networks():
    source = (ROOT/'utils/checkpoint.py').read_text()
    assert 'WorldModel' not in source and 'Policy(' not in source
    source = (ROOT/'utils/cuda_graph.py').read_text()
    assert 'learner.' not in source and 'rollout.' not in source


def test_replay_sampling_mode_is_independent_of_output_fields():
    source = (ROOT/'training/replay.py').read_text()
    tree = ast.parse(source)
    replay = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    method = next(n for n in replay.body if isinstance(n, ast.FunctionDef) and n.name == 'sample_sequences')
    assert 'mode' in [a.arg for a in method.args.kwonlyargs]
    assert 'any(name in fields' not in ast.get_source_segment(source, method)
