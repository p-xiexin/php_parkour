"""Interactive terminal entry: read-only until a held L2+R2 and confirmed takeover."""

import argparse
import os
from pathlib import Path
import signal
import sys
import time
import yaml

from loguru import logger
from rich.console import Console
from rich.live import Live

from deploy.inference.console import panel
from deploy.inference.inputs import PS5Input
from deploy.bridges.t2_sdk import BoosterOwnership
from deploy.sim.control import SimulatorOwnership
from deploy.inference.runtime import PolicyRuntime


def parse_config(parser, argv=None):
    parser.add_argument('--config', type=Path, help='Inference launch YAML; CLI overrides YAML')
    probe, _ = parser.parse_known_args(argv)
    if probe.config is not None:
        try:
            settings = yaml.safe_load(probe.config.read_text()) or {}
            if not isinstance(settings, dict):
                raise ValueError('configuration must be a mapping')
            actions = {a.dest: a for a in parser._actions if a.dest not in ('help', 'config')}
            unknown = set(settings) - set(actions)
            if unknown:
                raise ValueError(f'Unknown inference settings: {sorted(unknown)}')
            for key, value in settings.items():
                if value is not None:
                    action = actions[key]
                    if isinstance(value, (dict, list, bool)):
                        raise ValueError(f'{key} must be a scalar')
                    settings[key] = action.type(value) if action.type else str(value)
            parser.set_defaults(**settings)
        except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
            parser.error(str(error))
    args = parser.parse_args(argv)
    if not args.bundle:
        parser.error('--bundle or bundle in YAML is required')
    return args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle')
    parser.add_argument('--depth-endpoint', default='ipc:///tmp/php-t2-depth.sock')
    parser.add_argument('--ps5-device', help='Optional evdev path; auto-detect a single PS5 when omitted')
    parser.add_argument('--log-file', type=Path, default=Path('.local/inference.log'))
    parser.add_argument('--robot-ip', help='Explicit DDS interface address; omitted = loopback simulation')
    parser.add_argument('--domain-id', type=int, default=0, help='Hardware DDS domain (simulation always 73)')
    args = parse_config(parser)
    if not sys.stdin.isatty():
        parser.error('A terminal is required for the status dashboard')
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    # Keep the UI on the original terminal; capture Python, Loguru and native SDK output.
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1) as terminal, args.log_file.open('a', buffering=1) as log:
        stdout_fd, stderr_fd = os.dup(1), os.dup(2)
        runtime = None
        logger.remove()
        logger.add(log, enqueue=True, backtrace=True, diagnose=False)
        try:
            sys.stdout.flush(); sys.stderr.flush()
            os.dup2(log.fileno(), 1); os.dup2(log.fileno(), 2)
            console = Console(file=terminal)
            status = {'state': '只读准备'}
            with Live(console=console, get_renderable=lambda: panel(runtime.status if runtime else status),
                      refresh_per_second=5, redirect_stdout=False, redirect_stderr=False):
                inputs = PS5Input(args.ps5_device)
                # Construct the DDS receiver before the RPC client uses the factory.
                ownership = SimulatorOwnership()
                runtime = PolicyRuntime(args.bundle, args.depth_endpoint, inputs, ownership,
                                        domain=args.domain_id if args.robot_ip else 73,
                                        interface=args.robot_ip or '127.0.0.1')
                if args.robot_ip:
                    runtime.ownership = BoosterOwnership()
                try:
                    while True:
                        start = time.monotonic()
                        try:
                            runtime.step()
                        except Exception as error:
                            if runtime.state != '异常' or runtime.error != str(error):
                                logger.exception('Control fault')
                            runtime.fault(error)
                        time.sleep(max(0., runtime.contract.control_dt-(time.monotonic()-start)))
                except KeyboardInterrupt:
                    logger.info('Operator requested exit')
                finally:
                    signal.signal(signal.SIGINT, signal.SIG_IGN)
                    runtime.stop()
                    inputs.close()
        except Exception as error:
            logger.exception('Inference terminated')
            console.print(f'异常退出：{error}\n完整堆栈：{args.log_file}', style='red', markup=False)
            raise SystemExit(1) from None
        finally:
            logger.complete()
            sys.stdout.flush(); sys.stderr.flush()
            os.dup2(stdout_fd, 1); os.dup2(stderr_fd, 2)
            os.close(stdout_fd); os.close(stderr_fd)


if __name__ == '__main__':
    main()
