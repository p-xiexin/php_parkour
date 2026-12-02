"""Read launch settings and validate the T2 hardware gains."""

import argparse
import math
from pathlib import Path
import sys

import yaml
from booster_deploy.robots.t2 import T2_31DOF_CFG
from deploy.bridges.dds_profiles import has_booster_profile
from deploy.bridges.depth import ROBOT_DEPTH_SHM, SIM_DEPTH_SHM
from deploy.sim.control import SIM_WORLD_ENDPOINT


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config/inference.yaml'


def load_inference_settings(path):
    settings = yaml.safe_load(path.read_text())
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise ValueError('Inference configuration must be a mapping')

    if 'sim' in settings and not isinstance(settings['sim'], bool):
        raise ValueError('sim must be true or false')
    pd = settings.pop('pd', None)
    return settings, pd


def require_robot_pd(pd):
    if not pd:
        raise ValueError('sim: false requires pd in the configuration file')
    if not isinstance(pd, dict):
        raise ValueError('pd must be a mapping keyed by T2 joint name')

    names = T2_31DOF_CFG.joint_names
    for name, values in pd.items():
        if name not in names:
            raise ValueError(f'Unknown T2 joint in pd.{name}')
        if not isinstance(values, dict) or set(values) != {'kp', 'kd'}:
            raise ValueError(f'pd.{name} must contain both kp and kd')
        for key, value in values.items():
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f'pd.{name}.{key} must be finite and nonnegative')

    missing = [name for name in names if name not in pd]
    if missing:
        raise ValueError(f'sim: false requires pd for all 31 T2 joints; missing: {", ".join(missing)}')
    return pd


def parse_config(parser, argv=None):
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='Inference launch YAML (default: deploy/config/inference.yaml)')
    parser.add_argument('--source', choices=('sim', 'robot'), help='Override the YAML sim setting')
    parser.add_argument('--robot-ip', help='Local DDS interface address, or auto to use the robot DDS profile')
    probe, _ = parser.parse_known_args(argv)
    try:
        settings, pd = load_inference_settings(probe.config)
        configured_sim = settings.pop('sim', None)
        actions = {a.dest: a for a in parser._actions if a.dest not in ('help', 'config')}
        unknown = set(settings) - set(actions)
        if unknown:
            raise ValueError(f'Unknown inference settings: {sorted(unknown)}')
        for key, value in settings.items():
            if value is not None:
                action = actions[key]
                if isinstance(value, (dict, list, bool)):
                    raise ValueError(f'{key} must be a scalar')
                value = action.type(value) if action.type else str(value)
                if action.choices is not None and value not in action.choices:
                    raise ValueError(f'{key} must be one of {action.choices}')
                settings[key] = value
        parser.set_defaults(**settings)
        args = parser.parse_args(argv)
        for key in ('depth_shm', 'ps5_device', 'robot_ip'):
            if getattr(args, key, None) == 'auto':
                setattr(args, key, None)
        source = probe.source or ('robot' if probe.robot_ip not in (None, '', 'auto') else None)
        if source is None and configured_sim is not None:
            source = 'sim' if configured_sim else 'robot'
        args.source = source or args.source or ('robot' if args.robot_ip else 'sim')
        args.sim = args.source == 'sim'
        if args.sim and args.robot_ip:
            raise ValueError('--robot-ip is incompatible with simulation mode')
        args.pd = None if args.sim else require_robot_pd(pd)
    except (OSError, ValueError, TypeError, OverflowError, yaml.YAMLError) as error:
        parser.error(str(error))
    if not args.bundle:
        parser.error('--bundle or bundle in YAML is required')
    return args


def launch_config(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle')
    parser.add_argument('--depth-shm', help='Raw depth shared memory name, or auto to select it by source')
    parser.add_argument('--ps5-device', help='evdev path, or auto to detect a single PS5 controller')
    parser.add_argument('--world-endpoint', default=SIM_WORLD_ENDPOINT, help='Simulation reset status endpoint')
    parser.add_argument('--log-file', type=Path, default=Path('.local/inference.log'))
    parser.add_argument('--domain-id', type=int, default=0, help='Hardware DDS domain (simulation always 73)')
    args = parse_config(parser, argv)
    real = not args.sim
    if real and not args.robot_ip and not has_booster_profile():
        parser.error('--source robot requires a Booster DDS XML profile or --robot-ip')
    if real and args.robot_ip and has_booster_profile():
        parser.error('Select either the Booster DDS XML profile or --robot-ip')
    if not sys.stdin.isatty():
        parser.error('A terminal is required for the status dashboard')
    args.depth_shm = args.depth_shm or (ROBOT_DEPTH_SHM if real else SIM_DEPTH_SHM)
    if args.sim:
        args.domain_id = 73
    args.interface = (args.robot_ip or '') if real else '127.0.0.1'
    return args
