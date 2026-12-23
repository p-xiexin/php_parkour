"""Evaluate a G1 teacher or depth policy on the same PHP5 clips and terrain variants."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from thirdparty.supervisualmimic.commander import Commander, CommanderCfg
from thirdparty.supervisualmimic.crossing import CrossingCfg, Crossings, find_obstacles

from .g1.env import simulation
from .g1.php5 import physical_state, reset_env
from .g1.scene import EVAL_VARIANTS


def score_trials(names, crossed, obstacles, lost, finished, distance, invalid):
    """Keep obstacle crossing and reference completion separate, as in the released scorer."""
    trials = []
    for name, count, total, down, end, error, bad in zip(
        names, crossed.tolist(), obstacles.tolist(), lost.tolist(), finished.tolist(),
        distance.tolist(), invalid.tolist(), strict=True,
    ):
        down = down or bad
        trials.append({
            "clip": name, "crossed": count, "obstacles": total, "lost": down,
            "crossed_all_on_feet": total > 0 and count == total and not down,
            "finished": end, "completed": end and not down and error < .5,
            "invalid": bad, "distance": None if bad else error,
        })
    successes = sum(row["crossed_all_on_feet"] for row in trials)
    count = sum(row["obstacles"] > 0 for row in trials)
    return {"crossed_all_on_feet": successes, "clips_with_obstacles": count,
            "success_rate": successes / count if count else None, "clips": trials}


@torch.no_grad()
def evaluate(env, scene, act):
    """Score both modes against the pelvis path, independent of the policy's tracking anchor."""
    from .geom.rotations import yaw_angle

    command = env.command_manager.get_state("motion_command")
    root = command._root_body_index_in_motion
    root_pos = command.motion._body_pos_w[:, root]
    root_quat = command.motion._body_quat_w[:, root]
    n = len(scene.clip_names)
    ends = command.motion.motion_ends.nonzero().flatten()
    split = len(ends)
    starts = torch.cat((ends.new_zeros(1), ends[:-1] + 1))
    lengths = ends - starts + 1
    # First half follows the clock. The second half steers along the same paths.
    command.start_frames.copy_(starts.repeat(2))
    end_frames = ends.repeat(2)
    reset_env(env)
    sim = env.simulator
    origin = sim.scene.env_origins
    boxes = scene.boxes
    frames = torch.minimum(starts[:, None] + torch.arange(int(lengths.max()), device=env.device), ends[:, None])
    path = root_pos[frames, :2]
    yaw = yaw_angle(root_quat[frames])
    directions = scene.direction[frames % len(scene.direction)]
    crossing = CrossingCfg()
    obstacles = find_obstacles(path, lengths, boxes, round(crossing.gap / env.dt))
    clock = Crossings(obstacles, boxes, crossing.beyond)
    steered = Crossings(obstacles, boxes, crossing.beyond)
    commander = Commander(CommanderCfg(), env.dt, env.device)
    commander.reset(path, yaw, directions.argmax(-1), lengths, obstacles)
    limits = torch.cat((lengths, (lengths * commander.cfg.time_limit).ceil().long()))
    finished = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    lost = torch.zeros_like(finished)
    invalid = torch.zeros_like(finished)
    distance = torch.zeros_like(finished, dtype=torch.float32)

    for t in range(int(limits.max())):
        active = ~(finished | invalid) & (t < limits)
        if not active.any():
            break
        state = physical_state(env)
        # A corrupt row cannot recover its score or supply a camera pose.
        finite = torch.isfinite(state).all(1)
        invalid |= active & ~finite
        state = torch.where(finite[:, None], state, 0.)
        pose = state[:, :7]
        xy = pose[:, :2] - origin[:, :2]
        pos, index = commander(xy[split:], yaw_angle(pose[split:, 3:7]))
        at = torch.minimum(starts + t, ends)
        reference = torch.cat((at, starts + pos))
        instruction = torch.nn.functional.one_hot(index, 15).float()
        direction = torch.cat((scene.direction[at % len(scene.direction)], instruction))
        command.set_reference(reference)
        action = act(state, direction)
        invalid |= active & ~torch.isfinite(action).all(1)
        active &= ~invalid

        # Both policies run through tracking deviations until the route ends or time runs out.
        clock.update(xy[:split], active[:split])
        steered.update(xy[split:], active[split:])
        delta = pose[:, :3] - origin - root_pos[reference]
        quat = root_quat[reference]
        tilt = 2 * (pose[:, 3:5].square().sum(1) - quat[:, :2].square().sum(1)).abs()
        lost = torch.where(active, (delta[:, 2].abs() > .25) | (tilt > .8), lost)
        distance = torch.where(active, delta[:, :2].norm(dim=1), distance)
        finished |= active & (reference == end_frames)
        env.step({"actions": torch.where(active[:, None], action, 0.)})

    scores = {}
    for i, (mode, crossings) in enumerate((("clock", clock), ("commander", steered))):
        for j, variant in enumerate(EVAL_VARIANTS):
            rows = slice(j * n, (j + 1) * n)
            trials = slice((2 * i + j) * n, (2 * i + j + 1) * n)
            scores[f"{mode}_v{variant}"] = score_trials(
                scene.clip_names, crossings.crossed[rows], crossings.count[rows],
                lost[trials], finished[trials], distance[trials], invalid[trials],
            )
    return scores


def summarize(rows, expected_steps):
    """Only a complete scheduled set can produce a final PHP5 score."""
    total = sum(row["trials"] for row in rows)
    successes = sum(row["clock"] + row["commander"] for row in rows)
    steps = [row["iteration"] for row in rows]
    complete = steps == expected_steps
    summary = {
        "status": "final" if complete else "preview", "snapshots": rows, "expected_steps": expected_steps,
        "Eval/successes": successes, "Eval/trials": total, "Eval/success_rate": successes / total if total else None,
    }
    if complete:
        summary.update(
            final_over=steps, final=mean(row["mean"] for row in rows),
            final_v8=mean((r["clock_v8"] + r["commander_v8"]) / 2 for r in rows),
            final_v9=mean((r["clock_v9"] + r["commander_v9"]) / 2 for r in rows),
        )
    return summary


def evaluation_config(run: Path):
    """Keep the run's control preset, sensor settings and saved motion split."""
    cfg = OmegaConf.load(run / "config.yaml")
    if "evaluation" not in cfg:
        # Runs predating the package move have retired Actor paths and no evaluation node.
        configs = Path(__file__).parent / "configs"
        current = OmegaConf.load(configs / ("g1_visual.yaml" if "visual" in cfg.model else "g1.yaml"))
        cfg.evaluation = OmegaConf.merge(OmegaConf.load(configs / "common.yaml").evaluation, current.evaluation)
        cfg.model.actor._target_ = current.model.actor._target_
    cfg.task = cfg.evaluation.task
    return cfg


def evaluation_weights(run: Path, train):
    """Use the scheduled weights or preview the latest available one without cherry-picking."""
    if "snapshot_interval" not in train:
        return [train.iterations], [run / "teacher.pt"]

    interval = train.snapshot_interval
    if not interval:
        raise ValueError("This run disabled evaluation snapshots")
    schedule = range(0, train.iterations, interval)
    expected = list(schedule[-4:]) if len(schedule) >= 4 else []
    # A resume owns only steps from its first new iteration onward. Ignore later parent snapshots.
    available = {}
    stop = train.iterations
    while True:
        start = train.get("resume_iteration", 0)
        if start and Path(train.resume).parent == run.resolve():
            start = 0  # In-place resume keeps its earlier snapshots in this directory.
        for step in schedule:
            if start <= step < stop:
                path = run / "snapshots" / str(step) / "model.pt"
                if path.is_file():
                    available[step] = path
        if not start or start >= stop:
            break
        stop = start
        run = Path(train.resume).parent
        if not (run / "config.yaml").is_file():
            break
        train = OmegaConf.load(run / "config.yaml").train

    if not available:
        raise FileNotFoundError("No scheduled snapshots found for this run")
    if expected and all(step in available for step in expected):
        return expected, [available[step] for step in expected]
    return expected, [available[max(available)]]


def policies(paths, cfg, env, scene):
    """Build only the Actor after Isaac has initialized Warp."""
    actor = instantiate(cfg.model.actor).to(env.device).eval()
    for path in paths:
        weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        act = instantiate(cfg.evaluation.policy, actor, env, scene, weights)
        yield weights["iteration"], act


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run
    cfg = evaluation_config(run)
    expected, paths = evaluation_weights(run, cfg.train)
    output = run / "scores"
    output.mkdir(exist_ok=True)
    cfg.output = str(output)
    with simulation(cfg) as (env, scene):
        scene = replace(scene, boxes=scene.boxes.to(env.device), direction=scene.direction.to(env.device))
        rows = []
        for step, act in policies(paths, cfg, env, scene):
            torch.manual_seed(cfg.train.seed)
            scores = evaluate(env, scene, act)
            (output / f"it{step}.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
            row = {name: score["crossed_all_on_feet"] for name, score in scores.items()}
            row["clock"] = row["clock_v8"] + row["clock_v9"]
            row["commander"] = row["commander_v8"] + row["commander_v9"]
            row["mean"] = (row["clock"] + row["commander"]) / 2
            row["trials"] = sum(score["clips_with_obstacles"] for score in scores.values())
            row["iteration"] = step
            rows.append(row)
            print(json.dumps(row), flush=True)
        summary = summarize(rows, expected)
        print(f"PHP5 {summary['status']} over {[row['iteration'] for row in rows]}", flush=True)
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
