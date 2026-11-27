"""Compatibility entry point for legacy SuperMimic viewer checkpoints."""
from __future__ import annotations

import torch
from holosoma.config_types.observation import ObservationManagerCfg

from supermimic_refactor.utils.viewer import (
    CAMERA_CONFIG, DEPTH_RANGE, IMAGE_SHAPE, ViewerPolicy, preprocess_depth, scene_xml,
    CommandSimulation as _CommandSimulation,
    main as _main,
)
from ..env.observations import PolicyObservations
from ..policy.model import Policy


def load_legacy_viewer_policy(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy = Policy(**saved["policy_config"]).eval()
    policy.load_state_dict(saved["policy"])
    experiment = saved["experiment_config"]
    observations = PolicyObservations(ObservationManagerCfg(**experiment["observation"]))
    return ViewerPolicy(int(saved["iteration"]), policy, policy.history_length, experiment,
                        saved["depth_config"], observations=observations)


class CommandSimulation(_CommandSimulation):
    def __init__(self, checkpoint, *args, **kwargs):
        super().__init__(load_legacy_viewer_policy(checkpoint), *args, **kwargs)


def main():
    _main(checkpoint_loader=load_legacy_viewer_policy)


if __name__ == "__main__":
    main()
