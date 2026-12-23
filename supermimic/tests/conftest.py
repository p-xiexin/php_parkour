"""Compose fresh training configs without launching IsaacSim or touching run directories."""

from pathlib import Path

import hydra
import pytest


def _compose(name):
    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        return hydra.compose(config_name=name, overrides=["run_name=test", "output=.", "log.online=false"])


@pytest.fixture
def g1_cfg():
    return _compose("g1")


@pytest.fixture
def visual_cfg():
    return _compose("g1_visual")
