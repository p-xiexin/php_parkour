"""Production distiller loading and mixed-batch teacher routing checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import torch


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()


def resolve_teacher_motion(motion_file, run):
    """Use a verified persistent copy, including after /tmp is cleaned."""
    source=Path(motion_file).expanduser().resolve()
    assets=Path(run)/"assets"
    manifest=assets/"manifest.json"
    if manifest.exists():
        record=json.loads(manifest.read_text())["motion"]
        if record["source"]==str(source):
            archived=assets/record["filename"]
            if not archived.is_file() or file_sha256(archived)!=record["sha256"]:
                raise ValueError("Archived teacher motion failed its SHA256 check")
            return archived
    if source.is_file(): return source
    raise FileNotFoundError(f"Teacher motion unavailable; archive its assets before temporary files are cleaned: {source}")


def archive_teacher_assets(checkpoint):
    """Persist source motion without rewriting a live checkpoint or config."""
    import io
    import shutil
    checkpoint=Path(checkpoint).resolve()
    blob=checkpoint.read_bytes()
    saved=torch.load(io.BytesIO(blob),map_location="cpu",weights_only=True)
    motion_cfg=saved["experiment_config"]["command"]["setup_terms"]["motion_command"]["params"]["motion_config"]
    if motion_cfg.get("motion_dir") or not motion_cfg.get("motion_file"):
        raise ValueError("Archive expects the frozen single combined motion file")
    run=checkpoint.parent
    geometry_names = ["robot.urdf","terrain.obj","ray-starts.pt"]
    if (run/"world-terrain.pt").is_file():
        geometry_names.append("world-terrain.pt")
    for name in geometry_names:
        if not (run/name).is_file(): raise FileNotFoundError(run/name)
    original=Path(motion_cfg["motion_file"]).expanduser().resolve()
    source=resolve_teacher_motion(original,run)
    assets=run/"assets";assets.mkdir(parents=True,exist_ok=True)
    destination=assets/"motion.npz"
    digest=file_sha256(source)
    if destination.exists():
        if file_sha256(destination)!=digest:
            raise ValueError("Existing archived motion differs; refusing to overwrite its provenance")
    else:
        temporary=assets/"motion.npz.tmp"
        try:
            shutil.copyfile(source,temporary)
            if file_sha256(temporary)!=digest:
                raise ValueError("Motion source changed during archive copy")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    report={"format":"php-supermimic-assets-v1","checkpoint":str(checkpoint),
        "checkpoint_iteration_at_archive":int(saved["iteration"]),
        "checkpoint_sha256_at_archive":hashlib.sha256(blob).hexdigest(),
        "checkpoint_and_configuration_rewritten":False,
        "motion":{"source":str(original),"filename":destination.name,"sha256":digest,
            "bytes":destination.stat().st_size},
        "geometry":{name:{"filename":name,"sha256":file_sha256(run/name)}
            for name in geometry_names}}
    temporary=assets/"manifest.json.tmp"
    temporary.write_text(json.dumps(report,indent=2)+"\n")
    temporary.replace(assets/"manifest.json")
    return report


def archive_assets_main(argv):
    import time
    from ..train import read_config
    parser=argparse.ArgumentParser(description="Persist teacher reference motion and record asset hashes")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint",type=Path,nargs="+")
    group.add_argument("--teachers-root",type=Path)
    group.add_argument("--watch-root",type=Path,help="Archive each teacher after its first checkpoint becomes available")
    parser.add_argument("--poll-seconds",type=float,default=30.)
    args=parser.parse_args(argv)
    if args.poll_seconds<=0: parser.error("--poll-seconds must be positive")
    root=args.teachers_root or args.watch_root
    paths=args.checkpoint or [root/item["name"]/"teacher.pt" for item in read_config()["teachers"]]
    if args.watch_root:
        pending=list(paths)
        print("TEACHER_ASSET_WATCH_STARTED",json.dumps([str(p) for p in pending]),flush=True)
        while pending:
            for path in pending[:]:
                if path.is_file():
                    report=archive_teacher_assets(path)
                    print("TEACHER_ASSETS_ARCHIVED",json.dumps(report),flush=True)
                    pending.remove(path)
            if pending: time.sleep(args.poll_seconds)
        print("ALL_TEACHER_ASSETS_ARCHIVED",flush=True)
    else:
        reports=[archive_teacher_assets(p) for p in paths]
        print("TEACHER_ASSETS_ARCHIVED",json.dumps(reports),flush=True)


def check_teachers(checkpoints, replays, names, *, samples=256, minimum_iteration=0):
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module
    from holosoma.agents.modules.student_teacher_modules import StudentTeacher
    from holosoma.agents.distillation.distillation import Distillation
    from holosoma.utils.eval_utils import CheckpointConfig
    from wbt_training.utils.checkpoint import load_saved_experiment_config
    if not checkpoints or len(checkpoints)!=len(replays) or len(checkpoints)!=len(names):
        raise ValueError("Each named teacher needs one checkpoint and replay")
    if samples<1: raise ValueError("samples must be positive")
    observed,expected,records=[],[],[]
    signatures={str(p):p.stat().st_mtime_ns for p in checkpoints}
    width=None
    for checkpoint,replay_path,name in zip(checkpoints,replays,names):
        cfg,_=load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint)))
        teacher=torch.load(checkpoint,map_location="cpu",weights_only=True)
        iteration=int(teacher["iteration"])
        if iteration<minimum_iteration:
            raise ValueError(f"Incomplete teacher {name}: {iteration} < {minimum_iteration}")
        if name!="single" and not cfg.training.name.startswith(f"supermimic-{name}-seed"):
            raise ValueError(f"Checkpoint identity does not match teacher {name}")
        replay=torch.load(replay_path,map_location="cpu",weights_only=True,mmap=True)
        actor_obs=replay["fields"]["actor_obs"][0,:samples].clone()
        del replay
        if width is None: width=actor_obs.shape[-1]
        if actor_obs.shape[-1]!=width: raise ValueError("Teacher observation dimensions differ")
        actor=setup_ppo_actor_module(obs_dim_dict={"actor_obs":width},module_config=cfg.algo.config.module_dict.actor,
            num_actions=29,init_noise_std=cfg.algo.config.init_noise_std,device="cpu",history_length={"actor_obs":1})
        actor.load_state_dict(teacher["actor_model_state_dict"],strict=True)
        actor.eval()
        with torch.no_grad(): expected.append(actor.act_inference({"actor_obs":actor_obs}))
        observed.append(actor_obs)
        records.append({"name":name,"checkpoint":str(checkpoint.resolve()),"iteration":iteration,
            "sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"samples":len(actor_obs)})
    count=min(map(len,observed))
    # Interleave every skill in one batch; contiguous skill blocks alone can
    # hide incorrect indexing/assembly when source environment IDs are mixed.
    observations=torch.stack([x[:count] for x in observed],1).flatten(0,1)
    expected_actions=torch.stack([x[:count] for x in expected],1).flatten(0,1)
    routes=torch.arange(len(names)).repeat(count)
    module=StudentTeacher(num_actor_obs=140,num_teacher_obs=width,num_actions=29,
        student_hidden_dims=[2048,1024,512,256,128],teacher_hidden_dims=[512,256,128],num_teachers=len(names))
    distiller=Distillation.__new__(Distillation)
    distiller.device,distiller.policy="cpu",module
    distiller.load_teacher([str(p) for p in checkpoints])
    module.eval()
    with torch.no_grad():
        actual=module.teacher_act(observations,routes)
        torch.testing.assert_close(actual,expected_actions,atol=1e-6,rtol=1e-5)
        # Reorder rows and skill IDs together to exercise noncontiguous routing.
        permutation=torch.arange(len(routes)-1,-1,-1)
        shuffled=module.teacher_act(observations[permutation],routes[permutation])
        torch.testing.assert_close(shuffled,expected_actions[permutation],atol=1e-6,rtol=1e-5)
    if not torch.isfinite(actual).all(): raise FloatingPointError("Nonfinite teacher actions")
    if signatures!={str(p):p.stat().st_mtime_ns for p in checkpoints}:
        raise RuntimeError("Teacher checkpoint changed during the check; repeat on stable snapshots")
    return {"production_distiller_load_teacher":True,"teacher_act_executed":True,
        "mixed_skill_batch_routing":True,"shuffled_batch_routing":True,
        "teacher_order":names,"teachers":records,"actor_input_dim":width,"actions":actual.shape[-1],
        "batch":len(actual),"max_abs_action_difference":float((expected_actions-actual).abs().max()),
        "loaded_teachers":list(module.loaded_teachers),"minimum_iteration":minimum_iteration}


def main():
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="archive-assets":
        archive_assets_main(sys.argv[2:])
        return
    from ..train import read_config
    parser=argparse.ArgumentParser()
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint",type=Path)
    source.add_argument("--teachers-root",type=Path,help="Check all five completed teachers in configured order")
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--samples",type=int,default=256)
    parser.add_argument("--allow-intermediate",action="store_true",help="Engineering only: allow an incomplete curriculum fixture")
    args=parser.parse_args()
    torch.set_num_threads(4)
    config=read_config()
    if args.teachers_root:
        if args.replay: parser.error("--teachers-root resolves one replay per teacher")
        names=[item["name"] for item in config["teachers"]]
        checkpoints=[args.teachers_root/name/"teacher.pt" for name in names]
        replays=[args.teachers_root/name/"replay.pt" for name in names]
        minimum=0 if args.allow_intermediate else config["training"]["iterations"]
    else:
        if not args.replay: parser.error("--checkpoint requires --replay")
        names,checkpoints,replays,minimum=["single"],[args.checkpoint],[args.replay],0
    report=check_teachers(checkpoints,replays,names,samples=args.samples,minimum_iteration=minimum)
    report["engineering_only"]=any(t["iteration"]<config["training"]["iterations"] for t in report["teachers"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print("TEACHER_COMPATIBILITY",json.dumps(report),flush=True)


if __name__=="__main__":
    main()
