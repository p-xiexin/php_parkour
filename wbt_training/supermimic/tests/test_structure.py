import ast
from pathlib import Path


def test_runtime_layout_and_dependencies():
    root=Path(__file__).resolve().parents[1]
    runtime={"train","learner","world_model","environment","geometry","replay","checkpoint","timer","logger","imagination","reset_sampler","data","trainer","schedule","wm_loss","optimizer"}
    assert {path.stem for path in root.glob("*.py")} == runtime
    assert {path.name for path in root.glob("*.sh")} == {"run.sh"}
    assert {path.name for path in (root/"configs").glob("*.yaml")} == {"teachers.yaml"}
    assert {path.name for path in (root/"tools").glob("*.py")} == {
        "mujoco.py","viewer.py","train_teachers.py"}
    assert not (root/"reference").exists()
    assert not (root/"docs").exists()
    for name in runtime:
        tree=ast.parse((root/f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.level:
                assert not (node.module or "").startswith(("tools","tests")),(name,node.module)
            if name=="learner" and isinstance(node,ast.Attribute):
                assert node.attr not in {"facade","source","scanner","command_manager"},node.attr
