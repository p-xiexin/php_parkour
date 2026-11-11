import ast
from pathlib import Path


def test_runtime_layout_and_dependencies_follow_the_eight_module_contract():
    root=Path(__file__).resolve().parents[1]
    runtime={"train","learner","world_model","environment","geometry","replay","checkpoint","acceleration"}
    assert {path.stem for path in root.glob("*.py")} == runtime
    assert {path.name for path in root.glob("*.sh")} == {"run.sh"}
    assert {path.name for path in (root/"configs").glob("*.json")} == {"teachers.json"}
    assert {path.name for path in (root/"tools").glob("*.py")} == {
        "audit.py","benchmark.py","evaluate.py","check_teacher.py"}
    for name in runtime:
        tree=ast.parse((root/f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.level:
                assert not (node.module or "").startswith(("tools","reference")),(name,node.module)
            if name=="learner" and isinstance(node,ast.Attribute):
                assert node.attr not in {"facade","source","scanner","command_manager"},node.attr
