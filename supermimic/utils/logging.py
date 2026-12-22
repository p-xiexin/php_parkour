"""Write one scalar record per completed iteration to JSONL and SwanLab."""

import json
import logging
import select
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path


def _log_to_swanlab(output: Path, offset: int):
    # The SDK runs outside IsaacSim so its dependencies and RNGs never enter training.
    import swanlab
    import yaml

    cfg = yaml.safe_load((output / "config.yaml").read_text())
    settings = swanlab.Settings(
        interactive=False, terminal=swanlab.Settings.Terminal(proxy_type="none"),
        probe=swanlab.Settings.Probe(hardware=False, runtime=False, requirements=False, conda=False,
                                     git=False, swanlab=False, monitor=False),
    )
    run = swanlab.init(
        project=cfg["log"]["project"], name=cfg["run_name"], log_dir=str(output / "swanlog"),
        mode="online" if cfg["log"]["online"] else "local", config=cfg, settings=settings,
    )
    try:
        # The parent only closes stdin. Drain complete JSONL rows once more after EOF.
        with (output / "metrics.jsonl").open("rb") as stream:
            stream.seek(offset)
            stopping = False
            while True:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    if stopping:
                        break
                    stream.seek(-len(line), 1)
                    stopping = bool(select.select([sys.stdin], [], [], 1.)[0])
                    continue
                row = json.loads(line)
                try:
                    run.log(row, step=row["iteration"])
                except OSError:
                    logging.exception("SwanLab upload failed at iteration %d", row["iteration"])
    finally:
        run.finish()


@contextmanager
def metric_writer(cfg):
    """Append metrics locally. The SDK reads the file independently of the training loop."""
    import torch

    output = Path(cfg.output)
    path = output / "metrics.jsonl"
    python = Path(sys.prefix) / "share/supermimic/swanlab/bin/python"
    try:
        path.touch(exist_ok=True)
        logger = subprocess.Popen([python, "-I", __file__, output, str(path.stat().st_size)], stdin=subprocess.PIPE)
    except OSError:
        logging.exception("SwanLab unavailable, continuing with local JSONL")
        logger = None

    def write(iteration, metrics):
        nonlocal logger
        if logger is not None and logger.poll() is not None:
            logging.error("SwanLab stopped (exit %s). Metrics remain in %s", logger.returncode, path)
            logger.stdin.close()
            logger = None

        # Transfer the already reduced device scalars in one copy.
        row = {"iteration": iteration}
        tensors = {k: v for k, v in metrics.items() if torch.is_tensor(v)}
        if tensors:
            values = torch.stack([v.detach().reshape(()) for v in tensors.values()]).cpu().tolist()
            row.update(zip(tensors, values, strict=True))
        row.update({k: v for k, v in metrics.items() if k not in tensors})
        try:
            line = json.dumps(row, allow_nan=False) + "\n"
            with path.open("a", encoding="utf-8") as stream:
                stream.write(line)
        except (OSError, ValueError, TypeError):
            logging.exception("Failed to write training metrics to %s", path)
        try:
            print(f"[{iteration}/{cfg.train.iterations}] {row['Perf/iteration_time']:.3f} s  "
                  f"{row['Perf/total_fps']:.0f} steps/s  WM {row.get('Loss/Dynamics', '-')}  "
                  f"Actor {row.get('Loss/Actor', '-')}", flush=True)
        except OSError:
            logging.exception("Failed to print training metrics")

    try:
        yield write
    finally:
        if logger is not None:
            logger.stdin.close()
            try:
                if logger.wait(timeout=15):
                    logging.error("SwanLab exited with status %s. Metrics remain in %s", logger.returncode, path)
            except subprocess.TimeoutExpired:
                logging.warning("SwanLab shutdown timed out. Metrics remain in %s", path)
                logger.kill()
                logger.wait()


if __name__ == "__main__":
    _log_to_swanlab(Path(sys.argv[1]), int(sys.argv[2]))
