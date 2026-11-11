"""Complete real-trajectory teacher evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import torch


def physical_collision_frames(force_history, body_indices, threshold=1.):
    """Original PHP collision diagnostic, independent of the training reward."""
    if force_history.ndim != 4 or force_history.shape[-1] != 3:
        raise ValueError("Expected physical force history [batch,history,bodies,3]")
    if not len(body_indices):
        return torch.zeros(len(force_history),device=force_history.device,dtype=torch.bool)
    return (force_history[:,:,body_indices].norm(dim=-1).amax(1)>threshold).any(-1)


class MotionQuality:
    """Measure pose quality separately from the simulator's termination rules.

    Every update is a pre-command-advance control transition. No quality
    thresholds are invented here: completion remains a trajectory-coverage
    measurement, and these errors require a separately declared acceptance gate.
    """
    def __init__(self, num_envs, body_names, joint_names, *, device="cpu"):
        self.body_names, self.joint_names = list(body_names), list(joint_names)
        self.count = torch.zeros(num_envs, device=device)
        self.body_sum = torch.zeros(num_envs, len(body_names), device=device)
        self.body_max = torch.zeros_like(self.body_sum)
        self.joint_sq = torch.zeros(num_envs, len(joint_names), device=device)
        self.joint_max = torch.zeros_like(self.joint_sq)
        self.pd_tracking_sq = torch.zeros_like(self.joint_sq)
        self.action_max = torch.zeros(num_envs, device=device)
        self.target_max = torch.zeros_like(self.action_max)
        self.target_offset_max = torch.zeros_like(self.action_max)

    @torch.no_grad()
    def update(self, body_quat, reference_quat, joint_pos, reference_joint_pos,
               action, position_target, default_joint_pos, *, live=None):
        if live is None:
            live = torch.ones_like(self.count, dtype=torch.bool)
        actual = torch.nn.functional.normalize(body_quat, dim=-1)
        desired = torch.nn.functional.normalize(reference_quat, dim=-1)
        # Relative quaternion: atan2 is stable near identical rotations and
        # abs(w) makes q and -q represent the same shortest SO(3) distance.
        av, aw, dv, dw = actual[..., :3], actual[..., 3:], desired[..., :3], desired[..., 3:]
        vector = dw*av-aw*dv-torch.cross(dv, av, dim=-1)
        scalar = (desired*actual).sum(-1)
        orientation = 2*torch.atan2(vector.norm(dim=-1), scalar.abs())
        error = joint_pos-reference_joint_pos
        self.count += live
        self.body_sum += torch.where(live[:, None], orientation, 0.)
        self.body_max = torch.maximum(self.body_max, torch.where(live[:, None], orientation, 0.))
        self.joint_sq += torch.where(live[:, None], error.square(), 0.)
        self.joint_max = torch.maximum(self.joint_max, torch.where(live[:, None], error.abs(), 0.))
        self.pd_tracking_sq += torch.where(live[:, None], (joint_pos-position_target).square(), 0.)
        self.action_max = torch.maximum(self.action_max, torch.where(live, action.abs().amax(-1), 0.))
        self.target_max = torch.maximum(self.target_max, torch.where(live, position_target.abs().amax(-1), 0.))
        offset = (position_target-default_joint_pos).abs().amax(-1)
        self.target_offset_max = torch.maximum(self.target_offset_max, torch.where(live, offset, 0.))

    def summary(self, env_id=0, *, detailed=True):
        count = int(self.count[env_id])
        denominator = max(1, count)
        body_mean = self.body_sum[env_id]/denominator
        joint_rmse = (self.joint_sq[env_id]/denominator).sqrt()
        worst_body = int(self.body_max[env_id].argmax())
        worst_joint = int(joint_rmse.argmax())
        result = {"assessment": "not_assessed_no_quality_thresholds_configured",
            "control_steps_measured": count,
            "reference_alignment": "post-control physical state against the reference used for that control, before command advance",
            "body_orientation_mean_rad": float(body_mean.mean()),
            "body_orientation_max_rad": float(self.body_max[env_id].max()),
            "worst_body_orientation": self.body_names[worst_body] if count else None,
            "joint_tracking_rmse_rad": float((self.joint_sq[env_id].mean()/denominator).sqrt()),
            "joint_tracking_max_abs_rad": float(self.joint_max[env_id].max()),
            "worst_joint_tracking": self.joint_names[worst_joint] if count else None,
            "pd_tracking_rmse_rad": float((self.pd_tracking_sq[env_id].mean()/denominator).sqrt()),
            "trajectory_action_max_abs": float(self.action_max[env_id]),
            "pd_target_max_abs_rad": float(self.target_max[env_id]),
            "pd_target_offset_max_abs_rad": float(self.target_offset_max[env_id])}
        result["joint_groups"] = {}
        for group, token in (("shoulders", "shoulder"), ("elbows", "elbow"), ("waist", "waist")):
            ids = [i for i, name in enumerate(self.joint_names) if token in name]
            if ids:
                result["joint_groups"][group] = {
                    "tracking_rmse_rad": float((self.joint_sq[env_id, ids].mean()/denominator).sqrt()),
                    "tracking_max_abs_rad": float(self.joint_max[env_id, ids].max())}
        if detailed:
            result["body_orientation_by_body"] = {name: {
                "mean_rad": float(body_mean[i]), "max_rad": float(self.body_max[env_id, i])}
                for i, name in enumerate(self.body_names)}
            result["joint_tracking_by_joint"] = {name: {
                "rmse_rad": float(joint_rmse[i]), "max_abs_rad": float(self.joint_max[env_id, i]),
                "pd_tracking_rmse_rad": float((self.pd_tracking_sq[env_id, i]/denominator).sqrt())}
                for i, name in enumerate(self.joint_names)}
        return result


def aggregate_motion_quality(records):
    """Pool measured control steps, not an unweighted average of clip RMSEs."""
    qualities = [record["motion_quality"] for record in records if "motion_quality" in record]
    steps = sum(row["control_steps_measured"] for row in qualities)
    result = {"assessment": "not_assessed_no_quality_thresholds_configured",
        "completion_is_motion_quality_acceptance": False,
        "cases_measured": len(qualities), "control_steps_measured": steps}
    if not qualities or not steps:
        return result
    def pooled(name, *, squared=False):
        value = sum((row[name]**2 if squared else row[name])*row["control_steps_measured"] for row in qualities)/steps
        return value**.5 if squared else value
    result.update(body_orientation_mean_rad=pooled("body_orientation_mean_rad"),
        body_orientation_max_rad=max(row["body_orientation_max_rad"] for row in qualities),
        joint_tracking_rmse_rad=pooled("joint_tracking_rmse_rad", squared=True),
        joint_tracking_max_abs_rad=max(row["joint_tracking_max_abs_rad"] for row in qualities),
        pd_tracking_rmse_rad=pooled("pd_tracking_rmse_rad", squared=True),
        trajectory_action_max_abs=max(row["trajectory_action_max_abs"] for row in qualities),
        pd_target_max_abs_rad=max(row["pd_target_max_abs_rad"] for row in qualities),
        pd_target_offset_max_abs_rad=max(row["pd_target_offset_max_abs_rad"] for row in qualities))
    result["body_orientation_by_body"] = {}
    for name in qualities[0].get("body_orientation_by_body", {}):
        result["body_orientation_by_body"][name] = {
            "mean_rad": sum(row["body_orientation_by_body"][name]["mean_rad"]*row["control_steps_measured"] for row in qualities)/steps,
            "max_rad": max(row["body_orientation_by_body"][name]["max_rad"] for row in qualities)}
    result["joint_tracking_by_joint"] = {}
    for name in qualities[0].get("joint_tracking_by_joint", {}):
        result["joint_tracking_by_joint"][name] = {
            "rmse_rad": (sum(row["joint_tracking_by_joint"][name]["rmse_rad"]**2*row["control_steps_measured"] for row in qualities)/steps)**.5,
            "max_abs_rad": max(row["joint_tracking_by_joint"][name]["max_abs_rad"] for row in qualities),
            "pd_tracking_rmse_rad": (sum(row["joint_tracking_by_joint"][name]["pd_tracking_rmse_rad"]**2*row["control_steps_measured"] for row in qualities)/steps)**.5}
    return result


def evaluation_identity(checkpoint):
    return {"checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "evaluate_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def verify_output_identity(output, report_name, checkpoint, *, identity=None):
    """Preserve prior evidence; reuse reports only from this source and weight."""
    previous = Path(output)/report_name
    if previous.exists():
        report = json.loads(previous.read_text())
        expected = evaluation_identity(checkpoint) if identity is None else identity
        if any(report.get(key) != value for key, value in expected.items()):
            raise ValueError("Existing evaluation has different or missing checkpoint/source provenance; use a new output directory")


def reset_to_frames(env, frames):
    """Use PHP manager reset, then its own command.step to establish targets.

    Initial physical state is exactly the chosen reference's first frame for
    both policies. DR and observation noise remain paired by seed. No training
    reset/sampling function or global source file is replaced.
    """
    cmd = env.command_manager.get_state("motion_command")
    ids = torch.arange(env.num_envs, device=env.device)
    env.reset_envs_idx(ids)
    root = cmd._root_body_index_in_motion
    sim = env.simulator
    sim.robot_root_states[ids, :3] = cmd.motion._body_pos_w[frames, root]+sim.scene.env_origins
    sim.robot_root_states[ids, 3:7] = cmd.motion._body_quat_w[frames, root]
    sim.robot_root_states[ids, 7:10] = cmd.motion._body_lin_vel_w[frames, root]
    sim.robot_root_states[ids, 10:13] = cmd.motion._body_ang_vel_w[frames, root]
    sim.dof_pos[ids] = cmd.motion.get_joint_pos(frames)
    sim.dof_vel[ids] = cmd.motion.get_joint_vel(frames)
    env.need_to_refresh_envs[ids] = True
    env._refresh_envs_after_reset(ids)
    sim.sim.forward()
    sim.refresh_sim_tensors()
    env._pre_compute_observations_callback()
    env.episode_length_buf.zero_()
    env.reset_buf.zero_()
    env.time_out_buf.zero_()
    cmd.motion_ids.zero_()
    cmd.time_steps[:] = frames-1
    cmd.step()  # First operation advances to the requested frame.
    env.simulator.scene.sensors["height_scanner"].update(env.dt, force_recompute=True)
    env._compute_observations()
    env._clip_observations()
    return env.obs_buf_dict


def evaluate_complete_clips(env, policy, output: Path, *, max_cases=None, checkpoint=None):
    from ..environment import TransitionCapture
    from holosoma.utils.rotations import quat_error_magnitude
    command = env.command_manager.get_state("motion_command")
    ends = command.motion.motion_ends.nonzero().flatten()
    starts = torch.cat((torch.zeros_like(ends[:1]), ends[:-1]+1))
    cases = torch.arange(len(starts), device=env.device)
    if max_cases is not None:
        # Development probe only: not evidence for the full acceptance gate.
        cases = cases[:max_cases]
    env.is_evaluating = True
    old_timeout = env.max_episode_length
    env.max_episode_length = int((ends-starts).max())+10
    output.mkdir(parents=True, exist_ok=True)
    hook = TransitionCapture(env)
    records = []
    tick_count, begin = 0, time.monotonic()
    tracked = list(command.motion_cfg.body_names_to_track)
    feet = [tracked.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    force_feet = [env.simulator.body_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    # The reference world-model task removes the collision reward. Keep the
    # original physical collision marker as an evaluation-only diagnostic.
    import re
    from wbt_training.config_values.terrain import g1_29dof_wbt_terrain_reward
    collision_cfg=g1_29dof_wbt_terrain_reward.terms["undesired_contacts"].params
    collision_ids=[i for i,name in enumerate(env.simulator.body_names)
        if re.match(collision_cfg["undesired_contacts_body_names"],name)]
    anchor = tracked.index(command.motion_cfg.body_name_ref[0])
    try:
        for wave in cases.split(env.num_envs):
            count = len(wave)
            padded = torch.cat((wave, wave[-1:].expand(env.num_envs-count)))
            frames = starts[padded]
            obs = reset_to_frames(env, frames)
            active = torch.arange(env.num_envs, device=env.device) < count
            finished = torch.zeros_like(active)
            succeeded, fallen = torch.zeros_like(active), torch.zeros_like(active)
            top_support = torch.zeros_like(active)
            lengths = torch.zeros(env.num_envs, device=env.device)
            sums = {k: torch.zeros(env.num_envs, device=env.device) for k in
                ("reward", "body_position_m", "anchor_position_m", "anchor_orientation_rad",
                 "action_change_sq", "collision_frames", "foot_contact_motion_proxy_m_s")}
            max_root_z = torch.full((env.num_envs,), -torch.inf, device=env.device)
            quality = MotionQuality(env.num_envs, tracked, env.dof_names, device=env.device)
            for _ in range(int((ends[padded]-frames).max())+5):
                with torch.no_grad():
                    action = policy(obs)
                    current, terminal, reset, _, step_out = hook.step(action)
                obs = step_out[0]
                tick_count += 1
                live = active & ~finished
                quality.update(terminal["body_quat"], terminal["relative_body_target_quat"],
                    terminal["state"][:, 13:42], command.motion.get_joint_pos(terminal["frame"]), action,
                    terminal["controller/joint_control/_applied_position_targets"],
                    current["default_dof_pos"], live=live)
                lengths += live
                sums["reward"] += live*terminal["reward"]
                error = (terminal["relative_body_target_pos"]-terminal["body_pos"]).norm(dim=-1).mean(-1)
                sums["body_position_m"] += live*error
                sums["anchor_position_m"] += live*(terminal["reference_anchor_pos"]-terminal["body_pos"][:, anchor]).norm(dim=-1)
                sums["anchor_orientation_rad"] += live*quat_error_magnitude(terminal["reference_anchor_quat"], terminal["body_quat"][:, anchor])
                sums["action_change_sq"] += live*(action-current["action"]).square().sum(-1)
                sums["collision_frames"] += live*physical_collision_frames(
                    terminal["contact_forces_history"],collision_ids,collision_cfg.get("threshold",1.))
                foot_force = terminal["contact_forces_history"][:, :, force_feet].norm(dim=-1).amax(1)
                foot_speed = terminal["body_lin_vel"][:, feet, :2].norm(dim=-1)
                sums["foot_contact_motion_proxy_m_s"] += live*((foot_force>10)*foot_speed).sum(-1)/(foot_force>10).sum(-1).clamp_min(1)
                top_support |= live & ((foot_force>10) & (terminal["body_pos"][:, feet, 2]>.65)).any(-1)
                max_root_z = torch.where(live, torch.maximum(max_root_z, terminal["state"][:, 2]), max_root_z)
                failure = terminal["terminated"].bool()
                truncated = terminal["truncated"].bool()
                # Climb motions deliberately crouch and lean. An absolute
                # standing-height/upright cutoff would mislabel valid motion.
                # Classify falls only on actual PHP termination with excessive
                # reference-relative tilt or downward anchor displacement.
                limits = env.termination_manager.cfg.terms["bad_tracking"].params
                q, qr = terminal["body_quat"][:, anchor], terminal["reference_anchor_quat"]
                tilt_error = ((1-2*(q[:, :2].square().sum(-1)))-(1-2*(qr[:, :2].square().sum(-1)))).abs()
                downward_error = terminal["reference_anchor_pos"][:, 2]-terminal["body_pos"][:, anchor, 2]
                fallen |= live & failure & ((tilt_error>limits["bad_ref_ori_threshold"]) |
                    (downward_error>limits["bad_ref_pos_threshold"]))
                # motion_ends marks a resampling marker. The preceding frame is
                # the last one PHP actually commands before its automatic reset.
                reached = terminal["frame"] >= ends[padded]-1
                succeeded |= live & reached & ~failure & ~truncated
                finished |= live & (reached | failure | truncated)
                if bool((finished | ~active).all()):
                    break
            for i in range(count):
                cid = int(wave[i])
                record = {"global_clip": cid, "source_clip": int(env._supermimic_frame_clip[starts[cid]]),
                    "layout": int(env._supermimic_frame_layout[starts[cid]]), "start_frame": int(starts[cid]),
                    "boundary_marker_frame": int(ends[cid]), "expected_command_steps": int(ends[cid]-starts[cid]),
                    "actual_steps": int(lengths[i]), "completed": bool(succeeded[i]),
                    "completed_without_tracking_failure": bool(succeeded[i]),
                    "fall": bool(fallen[i]), "climb_top_support_observed": bool(top_support[i]),
                    "max_root_z_m": float(max_root_z[i])}
                record.update({k: float(v[i]/lengths[i].clamp_min(1)) for k, v in sums.items()})
                record["motion_quality"] = quality.summary(i)
                max_step_reward = sum(max(0., cfg.weight) for cfg in env.reward_manager._term_cfgs)*env.dt
                record["normalized_full_clip_return"] = float(sums["reward"][i])/(max_step_reward*max(1, record["expected_command_steps"]))
                records.append(record)
            print("EVAL_WAVE", json.dumps({"cases": len(records), "complete": sum(r["completed"] for r in records)}), flush=True)
        report = {"cases": len(records), "full_case_set": max_cases is None,
            "completion_rate": sum(r["completed"] for r in records)/len(records),
            "fall_rate": sum(r["fall"] for r in records)/len(records),
            "normalized_full_clip_return": sum(r["normalized_full_clip_return"] for r in records)/len(records),
            "climb_completion_with_top_support_rate": sum(r["completed"] and r["climb_top_support_observed"] for r in records)/len(records),
            "wall_seconds": time.monotonic()-begin, "real_env_steps": tick_count*env.num_envs,
            "eval_timeout_extended_only": True,
            "initial_state": "exact reference first frame; paired DR/noise by seed",
            "last_reference_frame": "PHP motion_ends marker is not executed; last commanded frame is marker-1",
            "fall_definition": "actual PHP termination with reference-relative excessive tilt or downward anchor error; intended crouch/lean is not a fall",
            "motion_quality": aggregate_motion_quality(records),
            "records": records}
        if checkpoint is not None:
            report.update(evaluation_identity(checkpoint))
        (output / "evaluation.json").write_text(json.dumps(report, indent=2)+"\n")
        print("COMPLETE_CLIP_EVALUATION", json.dumps({k:v for k,v in report.items() if k != "records"}), flush=True)
        return report
    finally:
        hook.close()
        env.max_episode_length = old_timeout
        env.is_evaluating = False



def terrain_convex_parts(piece):
    """Exact star-shaped polyhedron decomposition; never fill concave dents."""
    import numpy as np
    import trimesh
    if piece.is_convex:
        return [piece]
    if not piece.is_watertight or not piece.is_winding_consistent or piece.volume<=0:
        raise ValueError("Terrain decomposition requires a closed, outward-oriented surface")
    center=piece.vertices.mean(0)
    # A kernel point lies behind every oriented boundary face, so its cones
    # cover the original solid without overlaps or material outside it.
    signed=np.einsum("ij,ij->i",center-piece.triangles[:,0],piece.face_normals)
    if np.any(signed>1e-8):
        raise ValueError("Non-star-shaped terrain needs a different exact decomposition")
    parts=[]
    for triangle in piece.triangles:
        points=np.concatenate((center[None],triangle))
        if abs(np.linalg.det((points[1:]-center).T))<1e-12: continue
        parts.append(trimesh.convex.convex_hull(points))
    if not np.isclose(sum(p.volume for p in parts),piece.volume,rtol=1e-8,atol=1e-10):
        raise ValueError("Exact terrain decomposition failed volume conservation")
    return parts

class MujocoTeacher:
    """CPU sim2sim adapter; original PHP observation functions remain authoritative."""
    def __init__(self, checkpoint, case, output, *, allow_intermediate=False, shared_assets=None):
        import numpy as np
        import mujoco
        import trimesh
        from ..environment import View, PhpTaskTerms, resolve
        from holosoma.managers.command.terms.wbt import MotionCommand, MotionLoader, FAKE_BODY_NAME_ALIASES
        from holosoma.utils.eval_utils import CheckpointConfig
        from wbt_training.utils.checkpoint import load_saved_experiment_config
        from holosoma.agents.modules.module_utils import setup_ppo_actor_module
        self.np, self.mj = np, mujoco
        self.output = Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        self.checkpoint = Path(checkpoint).resolve()
        assets={} if shared_assets is None else shared_assets
        identity=(str(self.checkpoint),self.checkpoint.stat().st_mtime_ns)
        if "identity" in assets and assets["identity"]!=identity:
            raise ValueError("Shared MuJoCo assets belong to another checkpoint")
        assets["identity"]=identity
        if "saved" not in assets:
            assets["saved"]=torch.load(self.checkpoint,map_location="cpu",weights_only=False)
        saved=assets["saved"]
        self.iteration = int(saved["iteration"])
        from ..train import read_config
        if self.iteration < read_config()["training"]["iterations"] and not allow_intermediate:
            raise ValueError("MuJoCo acceptance requires the complete training budget; use --allow-intermediate only for engineering")
        if saved.get("actor_obs_normalizer_state_dict") is not None:
            raise ValueError("An observation normalizer needs explicit deployment support")
        if "cfg" not in assets:
            assets["cfg"],_=load_saved_experiment_config(CheckpointConfig(checkpoint=str(self.checkpoint)))
        cfg=assets["cfg"]
        self.cfg=cfg
        clock=cfg.simulator.config.sim
        self.physics_dt=1./clock.fps
        self.decimation=clock.control_decimation_steps
        self.control_dt=self.physics_dt*self.decimation
        # The complete checkpoint records observed native clock values.
        resume=self.checkpoint.parent/"last.pt"
        if resume.exists():
            if "interface" not in assets:
                assets["interface"]=torch.load(resume,map_location="cpu",weights_only=False,mmap=True).get("world_interface")
            interface=assets["interface"]
            if interface is not None:
                if abs(interface["physics_dt"]-self.physics_dt)>1e-10 or abs(interface["control_dt"]-self.control_dt)>1e-10:
                    raise ValueError("Observed checkpoint clock differs from the saved configuration")
        self.names=list(cfg.robot.body_names)
        aliases=[FAKE_BODY_NAME_ALIASES.get(n,n) for n in self.names]
        command=MotionCommand.__new__(MotionCommand)
        motion_cfg=cfg.command.setup_terms["motion_command"].params["motion_config"]
        command.motion_cfg=View(**motion_cfg) if isinstance(motion_cfg,dict) else motion_cfg
        from .check_teacher import resolve_teacher_motion
        if "motion" not in assets:
            assets["motion_path"]=resolve_teacher_motion(command.motion_cfg.motion_file,self.checkpoint.parent)
            assets["motion"]=MotionLoader(str(assets["motion_path"]),aliases,cfg.robot.dof_names,"cpu")
        motion_path=assets["motion_path"]
        command.motion=assets["motion"]
        motion=command.motion
        command.ref_body_index=self.names.index(command.motion_cfg.body_name_ref[0])
        command.tracked_body_indexes=torch.tensor([self.names.index(n) for n in command.motion_cfg.body_names_to_track])
        command._root_body_index_in_motion=int(motion._body_indexes[0])
        command._tracked_body_indexes_in_motion=motion._body_indexes[command.tracked_body_indexes]
        command._ref_body_index_in_motion=int(motion._body_indexes[command.ref_body_index])
        ends=motion.motion_ends.nonzero().flatten()
        starts=torch.cat((torch.zeros_like(ends[:1]),ends[:-1]+1))
        if not 0<=case<len(starts):
            raise ValueError(f"case must be in [0,{len(starts)-1}]")
        self.case,self.case_count=case,len(starts)
        self.start,self.end=int(starts[case]),int(ends[case])
        self.offset=motion._body_pos_w[self.start,command._root_body_index_in_motion].numpy().copy()
        self.offset[2]=0.
        path=motion._body_pos_w[self.start:self.end,command._root_body_index_in_motion].numpy()
        lower,upper=path[:,:2].min(0)-2.,path[:,:2].max(0)+2.
        run=self.checkpoint.parent
        if "components" not in assets:
            mesh=trimesh.load(run/"terrain.obj",force="mesh",process=False)
            # Preserve the fp32 world vertices used by Isaac, then work in fp64.
            mesh.vertices=np.asarray(mesh.vertices,dtype=np.float32).astype(np.float64)
            assets["components"]=mesh.split(only_watertight=False)
        components=assets["components"]
        pieces=[p for p in components if np.all(p.bounds[1,:2]>=lower) and np.all(p.bounds[0,:2]<=upper)]
        if not pieces:
            raise ValueError("No original terrain components cover the selected clip")
        # Import each original convex obstacle independently. A single mesh
        # would turn the entire obstacle course into one convex collision hull.
        import xml.etree.ElementTree as ET
        repo=Path(__file__).resolve().parents[3]
        xml=repo/"thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_halfspherehand.xml"
        root=ET.parse(xml).getroot()
        root.find("compiler").set("meshdir",str(xml.parent/"meshes"))
        option=root.find("option")
        if option is None: option=ET.SubElement(root,"option")
        option.set("timestep",str(self.physics_dt))
        option.set("integrator","implicitfast")
        for geom in root.findall(".//geom"): geom.set("group","1")
        asset,world=root.find("asset"),root.find("worldbody")
        floor_index=max(range(len(pieces)),key=lambda i:float(np.prod(pieces[i].extents[:2])))
        collision_parts=0
        concave_components=0
        for i,piece in enumerate(pieces):
            convex_cache=assets.setdefault("convex_parts",{})
            if id(piece) not in convex_cache: convex_cache[id(piece)]=terrain_convex_parts(piece)
            parts=convex_cache[id(piece)]
            concave_components+=len(parts)>1
            for j,part in enumerate(parts):
                vertices=part.vertices-self.offset
                name=f"terrain_{i}_{j}"
                ET.SubElement(asset,"mesh",name=name,vertex=" ".join(map(str,vertices.flatten())),
                    face=" ".join(map(str,part.faces.flatten())))
                ET.SubElement(world,"geom",name="floor" if i==floor_index and j==0 else f"obstacle_{i}_{j}",
                    type="mesh",mesh=name,group="2",contype="1",conaffinity="1",
                    rgba="0.55 0.58 0.62 1",friction="1 0.005 0.0001")
                collision_parts+=1
        self.model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
        self.data=mujoco.MjData(self.model)
        model=self.model
        self.body_ids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n) for n in aliases])
        self.joint_ids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in cfg.robot.dof_names])
        self.actuator_ids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,n) for n in cfg.robot.dof_names])
        if min(self.body_ids.min(),self.joint_ids.min(),self.actuator_ids.min())<0:
            raise ValueError("Native G1 model is missing a named body, joint or actuator")
        self.qids=model.jnt_qposadr[self.joint_ids]
        self.vids=model.jnt_dofadr[self.joint_ids]
        if not np.allclose(model.actuator_gear[self.actuator_ids,0],1.):
            raise ValueError("PD mapping requires unit actuator gear")
        def gains(values):
            result=[]
            for name in cfg.robot.dof_names:
                matched=[v for key,v in values.items() if key in name]
                if len(matched)!=1: raise ValueError(f"Ambiguous PD gain for {name}")
                result.append(matched[0])
            return np.asarray(result)
        self.kp,self.kd=gains(cfg.robot.control.stiffness),gains(cfg.robot.control.damping)
        self.effort=np.asarray(cfg.robot.dof_effort_limit_list)
        model.actuator_ctrlrange[self.actuator_ids]=np.stack((-self.effort,self.effort),-1)
        model.actuator_forcerange[self.actuator_ids]=np.stack((-self.effort,self.effort),-1)
        self.default=torch.tensor([[cfg.robot.init_state.default_joint_angles[n] for n in cfg.robot.dof_names]])
        if cfg.robot.control.action_scales_by_effort_limit_over_p_gain:
            raise ValueError("This deployment requires the frozen unit action-scale configuration")
        self.forces=torch.zeros(1,3,len(self.names),3)
        self.action=torch.zeros(1,len(cfg.robot.dof_names))
        ray_starts=torch.load(run/"ray-starts.pt",map_location="cpu",weights_only=True)
        self.ray_starts=ray_starts
        self.sensor=View(data=View(pos_w=torch.zeros(1,3),ray_hits_w=torch.zeros(1,len(ray_starts),3)))
        sim=View(body_names=self.names,hard_dof_pos_limits=torch.tensor(
            [cfg.robot.dof_pos_lower_limit_list,cfg.robot.dof_pos_upper_limit_list]).T,
            contact_forces_history=self.forces,scene=View(env_origins=-torch.tensor(self.offset)[None],
                sensors={"height_scanner":self.sensor}))
        self.env=View(num_envs=1,device="cpu",simulator=sim,robot_config=cfg.robot,
            default_dof_pos=self.default,action_scales=cfg.robot.control.action_scale,
            action_manager=View(action=self.action,prev_action=self.action.clone()),
            observation_manager=View(cfg=cfg.observation),command_manager=View(get_state=lambda name:command),dt=self.control_dt)
        self.command=command
        self.joint_names=list(cfg.robot.dof_names)
        command._env=self.env
        command.time_steps=torch.tensor([self.start])
        self.reset()
        self.terms=PhpTaskTerms(self.env,None,None)
        failure_cfg=cfg.termination.terms["bad_tracking"]
        self.tracking_failure=resolve(failure_cfg.func)(failure_cfg,self.env)
        first_obs=self.observation()
        dims={k:v.shape[-1] for k,v in first_obs.items()}
        if "actor" not in assets:
            actor=setup_ppo_actor_module(dims,cfg.algo.config.module_dict.actor,len(self.qids),
                cfg.algo.config.init_noise_std,"cpu",{"actor_obs":1})
            actor.load_state_dict(saved["actor_model_state_dict"])
            actor.eval()
            assets["actor"],assets["dims"]=actor,dims
        if assets["dims"]!=dims: raise ValueError("Observation dimensions changed across corpus cases")
        self.actor=assets["actor"]
        self.steps=0
        self.mapping_report={"checkpoint":str(self.checkpoint),"iteration":self.iteration,
            "reference_motion_file":str(motion_path),
            "engineering_only":allow_intermediate,"case":case,"case_count":self.case_count,
            "terrain_components":len(pieces),"terrain_collision_parts":collision_parts,
            "decomposed_concave_components":concave_components,
            "terrain_collision":"original convex components or exact star-shaped tetrahedral decomposition",
            "policy_hz":1./self.control_dt,"physics_hz":1./self.physics_dt,
            "physics_steps_per_control":self.decimation,"actor_dim":dims["actor_obs"],
            "world_offset":self.offset.tolist(),"joint_order":list(cfg.robot.dof_names),
            "root_velocity":"world COM velocity from mj_jacBodyCom @ qvel",
            "ray_geometry_group":2,"external_forces":False,"gantry":False,
            "control":"effort-clipped explicit PD at the saved physics rate; Isaac training uses implicit PD"}
        (self.output/"mujoco-interface.json").write_text(json.dumps(self.mapping_report,indent=2)+"\n")

    def reset(self):
        np,mj=self.np,self.mj
        mj.mj_resetData(self.model,self.data)
        command=self.command
        command.time_steps[:]=self.start
        root=command._root_body_index_in_motion
        motion=command.motion
        q=motion._body_quat_w[self.start,root].numpy()
        self.data.qpos[:3]=motion._body_pos_w[self.start,root].numpy()-self.offset
        self.data.qpos[3:7]=q[[3,0,1,2]]
        self.data.qpos[self.qids]=command.joint_pos[0].numpy()
        self.data.qvel[self.vids]=command.joint_vel[0].numpy()
        mj.mj_forward(self.model,self.data)
        omega=motion._body_ang_vel_w[self.start,root].numpy()
        r=self.data.xmat[self.body_ids[0]].reshape(3,3)
        com_offset=r@self.model.body_ipos[self.body_ids[0]]
        self.data.qvel[:3]=motion._body_lin_vel_w[self.start,root].numpy()-np.cross(omega,com_offset)
        self.data.qvel[3:6]=r.T@omega
        mj.mj_forward(self.model,self.data)
        self.action.zero_();self.forces.zero_();self.steps=0
        self.first_failure_frame=None
        self.maximum_anchor_error=0.
        self.body_error_sum=0.
        self.quality=MotionQuality(1, command.motion_cfg.body_names_to_track, self.joint_names)
        self.env.action_manager.action=self.action
        self.env.action_manager.prev_action=self.action.clone()
        self.refresh()

    def refresh(self):
        np,mj=self.np,self.mj
        model,data=self.model,self.data
        # mj_step integrates qpos after computing body transforms. Refresh
        # kinematics before mixing current joints with body poses/Jacobians.
        mj.mj_forward(model,data)
        pos,rot,vel,ang=[],[],[],[]
        jacp,jacr=np.zeros((3,model.nv)),np.zeros((3,model.nv))
        for bid in self.body_ids:
            mj.mj_jacBodyCom(model,data,jacp,jacr,int(bid))
            pos.append(data.xpos[bid].copy());rot.append(data.xquat[bid][[1,2,3,0]].copy())
            vel.append(jacp@data.qvel);ang.append(jacr@data.qvel)
        def tensor(value): return torch.tensor(np.asarray(value),dtype=torch.float32)[None]
        sim=self.env.simulator
        sim._rigid_body_pos,sim._rigid_body_rot=tensor(pos),tensor(rot)
        sim._rigid_body_vel,sim._rigid_body_ang_vel=tensor(vel),tensor(ang)
        sim.dof_pos,sim.dof_vel=tensor(data.qpos[self.qids]),tensor(data.qvel[self.vids])
        sim.robot_root_states=torch.cat((sim._rigid_body_pos[:,0],sim._rigid_body_rot[:,0],
            sim._rigid_body_vel[:,0],sim._rigid_body_ang_vel[:,0]),-1)
        self.env.base_quat=sim.robot_root_states[:,3:7]
        # Same yaw-normalized grid as Isaac; MuJoCo casts against terrain only.
        from holosoma.utils.rotations import quat_apply,yaw_quat
        q=yaw_quat(self.env.base_quat,w_last=True)
        starts=quat_apply(q[:,None].expand(-1,len(self.ray_starts),-1),self.ray_starts[None],w_last=True)
        starts+=sim.robot_root_states[:,None,:3]
        hits=starts.numpy()[0].copy()
        group=np.array([0,0,1,0,0,0],dtype=np.uint8)
        gid=np.zeros(1,dtype=np.int32)
        for i,p in enumerate(hits):
            distance=mj.mj_ray(model,data,p,np.array([0.,0.,-1.]),group,True,-1,gid)
            hits[i,2]=p[2]-distance if distance>=0 else np.inf
        if not np.isfinite(hits).all(): raise RuntimeError("Native terrain scan has missing rays")
        self.sensor.data.pos_w=sim.robot_root_states[:,:3]
        self.sensor.data.ray_hits_w=tensor(hits)
        from ..environment import PhpTaskTerms
        PhpTaskTerms.relative_targets(self.command)

    def observation(self):
        result=self.terms.observations(self.env)
        if not all(bool(torch.isfinite(v).all()) for v in result.values()):
            raise RuntimeError("Nonfinite native MuJoCo teacher observation")
        return result

    @torch.no_grad()
    def step(self):
        # The motion_ends marker itself is not a commanded frame. Every frame
        # in [start, end), including end-1, still needs a physical control step.
        # The command cursor can already name that last frame before it has
        # executed, so coverage must be measured by actual control steps.
        if self.first_failure_frame is not None or self.steps>=self.end-self.start:
            return False
        action=self.actor.act_inference(self.observation()).detach()
        target=self.terms.action_targets(action,self.default)[0].numpy()
        np,mj=self.np,self.mj
        for _ in range(self.decimation):
            torque=self.kp*(target-self.data.qpos[self.qids])-self.kd*self.data.qvel[self.vids]
            self.data.ctrl[self.actuator_ids]=np.clip(torque,-self.effort,self.effort)
            mj.mj_step(self.model,self.data)
            force=np.zeros((len(self.names),3));local=np.zeros(6)
            for i in range(self.data.ncon):
                contact=self.data.contact[i]
                mj.mj_contactForce(self.model,self.data,i,local)
                world=contact.frame.reshape(3,3).T@local[:3]
                for geom,sign in ((contact.geom1,-1),(contact.geom2,1)):
                    force[self.body_ids==self.model.geom_bodyid[geom]]+=sign*world
            self.forces[:,1:]=self.forces[:,:-1].clone()
            self.forces[:,0]=torch.tensor(force,dtype=torch.float32)
        self.env.action_manager.prev_action=self.action
        self.action=action
        self.env.action_manager.action=action
        self.refresh();self.steps+=1
        command=self.command
        anchor=float((command.robot_ref_pos_w-command.ref_pos_w).norm(dim=-1).max())
        self.maximum_anchor_error=max(self.maximum_anchor_error,anchor)
        self.body_error_sum+=float((command.robot_body_pos_w-command.body_pos_relative_w).norm(dim=-1).mean())
        self.quality.update(command.robot_body_quat_w, command.body_quat_relative_w,
            self.env.simulator.dof_pos, command.joint_pos, action,
            torch.as_tensor(target, dtype=self.default.dtype)[None], self.default)
        # PHP checks termination against the reference used for this control
        # transition, before advancing the command to its next frame.
        if bool(self.tracking_failure(self.env)[0]):
            self.first_failure_frame=int(command.time_steps[0])
            return False
        # Keep the final executed reference for status/quality diagnostics;
        # advancing to the resampling marker would compare against an unused
        # reference and can select the next clip at a boundary.
        if int(command.time_steps[0])<self.end-1:
            command.time_steps+=1
            self.terms.relative_targets(command)
        return True

    def status(self):
        command=self.command
        error=(command.robot_body_pos_w-command.body_pos_relative_w).norm(dim=-1).mean()
        return {"teacher_iteration":self.iteration,"case":self.case,"control_steps":self.steps,
            "reference_frame":int(command.time_steps[0]),"reference_end_marker":self.end,
            "body_tracking_error_m":float(error),
            "mean_control_body_error_m":self.body_error_sum/max(1,self.steps),
            "anchor_position_error_m":float((command.robot_ref_pos_w-command.ref_pos_w).norm()),
            "maximum_control_anchor_error_m":self.maximum_anchor_error,
            "tracking_terminated":self.first_failure_frame is not None,
            "first_failure_frame":self.first_failure_frame,
            "expected_command_steps":self.end-self.start,
            "root_position":self.env.simulator.robot_root_states[0,:3].tolist(),
            "reference_root_position":command.root_pos_w[0].tolist(),
            "action_max_abs":float(self.action.abs().max()),
            "completed_without_tracking_failure":self.steps==self.end-self.start and self.first_failure_frame is None,
            "motion_quality":self.quality.summary(detailed=False),
            "foot_contact_force_n":{name:float(self.forces[:,:,self.names.index(name)].norm(dim=-1).max())
                for name in ("left_ankle_roll_link","right_ankle_roll_link")}}


def run_native_clip(runtime, *, max_steps=0, allow_intermediate=False):
    begin=time.monotonic()
    while runtime.step():
        if max_steps and runtime.steps>=max_steps: break
    report={**runtime.status(),"wall_seconds":time.monotonic()-begin,
        "engineering_only":allow_intermediate or bool(max_steps),
        "complete_clip":runtime.steps==runtime.end-runtime.start,
        "completed_without_tracking_failure":runtime.steps==runtime.end-runtime.start and runtime.first_failure_frame is None}
    report["motion_quality"]=runtime.quality.summary()
    report.update(evaluation_identity(runtime.checkpoint))
    (runtime.output/"mujoco-evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def evaluate_native_corpus(args, first, assets):
    """Every clip/layout, with immutable reference/mesh/policy assets shared."""
    import hashlib
    checkpoint_sha=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    expected=first.case_count
    count=min(expected,args.max_cases) if args.max_cases is not None else expected
    if count<1: raise ValueError("--max-cases must be positive")
    records=[];begin=time.monotonic()
    for case in range(count):
        folder=args.output/f"case-{case:04d}"
        result_path=folder/"mujoco-evaluation.json"
        record=None
        if result_path.exists():
            previous=json.loads(result_path.read_text())
            if previous.get("checkpoint_sha256")==checkpoint_sha and previous.get("evaluate_source_sha256")==source_sha and "evaluation_error" not in previous:
                record=previous
        if record is None:
            try:
                runtime=first if case==0 else MujocoTeacher(args.checkpoint,case,folder,
                    allow_intermediate=args.allow_intermediate,shared_assets=assets)
                record=run_native_clip(runtime,max_steps=args.max_steps,allow_intermediate=args.allow_intermediate)
            except Exception as error:
                import traceback
                folder.mkdir(parents=True,exist_ok=True)
                (folder/"evaluation-error.txt").write_text(traceback.format_exc())
                record={"case":case,"evaluation_error":f"{type(error).__name__}: {error}",
                    "completed_without_tracking_failure":False,"control_steps":0}
                print("MUJOCO_CASE_ERROR",json.dumps(record),flush=True)
            record.update(checkpoint_sha256=checkpoint_sha,evaluate_source_sha256=source_sha)
            folder.mkdir(parents=True,exist_ok=True)
            result_path.write_text(json.dumps(record,indent=2)+"\n")
        records.append(record)
        if case%10==0 or case+1==count:
            progress={"cases_done":len(records),"cases_requested":count,"all_available_cases":expected,
                "completed_without_tracking_failure":sum(r["completed_without_tracking_failure"] for r in records),
                "evaluation_errors":sum("evaluation_error" in r for r in records)}
            (args.output/"progress.json").write_text(json.dumps(progress,indent=2)+"\n")
            print("MUJOCO_CORPUS_PROGRESS",json.dumps(progress),flush=True)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=checkpoint_sha:
        raise RuntimeError("Teacher checkpoint changed during corpus evaluation")
    valid=[r for r in records if "evaluation_error" not in r]
    errors=len(records)-len(valid)
    steps=sum(r["control_steps"] for r in valid)
    report={"checkpoint":str(args.checkpoint.resolve()),"checkpoint_sha256":checkpoint_sha,
        "evaluate_source_sha256":source_sha,"teacher":args.teacher,"teacher_iteration":first.iteration,
        "case_count":len(records),"all_available_cases":expected,"evaluation_errors":errors,
        "full_case_set":len(records)==expected and errors==0 and not args.max_steps,
        "engineering_only":args.allow_intermediate or bool(args.max_steps) or args.max_cases is not None,
        "completion_rate":sum(r["completed_without_tracking_failure"] for r in records)/len(records),
        "tracking_failure_rate":sum(r.get("tracking_terminated",False) for r in records)/len(records),
        "control_steps":steps,"wall_seconds":time.monotonic()-begin,
        "mean_control_body_error_m":sum(r["mean_control_body_error_m"]*r["control_steps"] for r in valid)/max(1,steps),
        "initial_state":"exact reference first frame; nominal parameters; no observation noise",
        "termination":"original PHP bad_tracking class, before command advance",
        "motion_quality":aggregate_motion_quality(valid),
        "physics_hz":1./first.physics_dt,"control_hz":1./first.control_dt,
        "records":records}
    (args.output/"mujoco-corpus.json").write_text(json.dumps(report,indent=2)+"\n")
    print("MUJOCO_CORPUS_COMPLETE",json.dumps({k:v for k,v in report.items() if k!="records"}),flush=True)
    return report


def evaluate_mujoco(args):
    """Headless native clip check or an interactive mjviser session."""
    torch.set_num_threads(1)
    if not args.visualize:
        identity=evaluation_identity(args.checkpoint)
        verify_output_identity(args.output, "mujoco-corpus.json" if args.all_cases else "mujoco-evaluation.json", args.checkpoint, identity=identity)
        if args.all_cases:
            for previous in args.output.glob("case-*/mujoco-evaluation.json"):
                verify_output_identity(previous.parent, previous.name, args.checkpoint, identity=identity)
    assets={}
    folder=args.output/"case-0000" if args.all_cases else args.output
    runtime=MujocoTeacher(args.checkpoint,args.case,folder,allow_intermediate=args.allow_intermediate,shared_assets=assets)
    if not runtime.cfg.training.name.startswith(f"supermimic-{args.teacher}-seed"):
        raise ValueError("Teacher selection does not match the checkpoint task")
    if args.all_cases:
        return evaluate_native_corpus(args,runtime,assets)
    if not args.visualize:
        report=run_native_clip(runtime,max_steps=args.max_steps,allow_intermediate=args.allow_intermediate)
        print("MUJOCO_CLIP_RESULT",json.dumps(report),flush=True)
        return
    import viser
    from mjviser import ViserMujocoScene
    import queue
    server=viser.ViserServer(host=args.host,port=args.port,label=f"SuperMimic teacher: {args.teacher}")
    # Keep the original collidable green geoms in the optional debug group.
    # This is below the headless return and does not affect corpus physics.
    model=runtime.model
    robot_collision=(model.geom_group!=2)&((model.geom_contype!=0)|(model.geom_conaffinity!=0))
    model.geom_group[robot_collision]=3
    scene=ViserMujocoScene(server,runtime.model,num_envs=1)
    scene.camera_tracking_enabled=False
    runtime.model.stat.center[:]=runtime.data.xpos[runtime.body_ids[0]]
    scene.create_visualization_gui(camera_distance=3.)
    commands=queue.Queue()
    start=server.gui.add_button("启动 / 暂停策略")
    reset=server.gui.add_button("重置到参考起点")
    start.on_click(lambda _:commands.put("toggle"))
    reset.on_click(lambda _:commands.put("reset"))
    status=server.gui.add_markdown("已暂停；教师跟随所选参考片段。")
    running=False;deadline=time.monotonic();last_status=0.
    print("MUJOCO_MJVISER_READY",json.dumps({"host":args.host,"port":args.port,**runtime.mapping_report}),flush=True)
    try:
        while True:
            while not commands.empty():
                cmd=commands.get_nowait()
                if cmd=="toggle": running=not running
                elif cmd=="reset": runtime.reset();running=False
            if running and not runtime.step(): running=False
            scene.update_from_mjdata(runtime.data)
            now=time.monotonic()
            if now-last_status>.5:
                result=runtime.status();result["running"]=running
                status.content="片段完成不等于姿态质量合格；动作质量误差单独记录。\n\n```json\n"+json.dumps(result,ensure_ascii=False,indent=2)+"\n```"
                (args.output/"status.json").write_text(json.dumps(result,indent=2)+"\n")
                last_status=now
            deadline+=runtime.control_dt
            time.sleep(max(0.,deadline-time.monotonic()))
            if time.monotonic()-deadline>.2: deadline=time.monotonic()
    finally:
        server.stop()


def main():
    from ..train import read_config
    initial = argparse.ArgumentParser(add_help=False)
    initial.add_argument("--config", type=Path)
    selected, _ = initial.parse_known_args()
    config = read_config(selected.config)
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=selected.config,
        help="Frozen teacher configuration used to construct the Isaac evaluation preset")
    parser.add_argument("--teacher", choices=[item["name"] for item in config["teachers"]], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--layout-seed", type=int, default=401)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--simulator",choices=("isaac","mujoco"),default="isaac")
    parser.add_argument("--case",type=int,default=0)
    parser.add_argument("--all-cases",action="store_true",help="Evaluate every native MuJoCo clip/layout on CPU")
    parser.add_argument("--max-steps",type=int,default=0,help="Engineering-only native MuJoCo limit")
    parser.add_argument("--allow-intermediate",action="store_true",help="Engineering only: permit incomplete teacher weights")
    parser.add_argument("--visualize",action="store_true")
    parser.add_argument("--host",default="0.0.0.0")
    parser.add_argument("--port",type=int,default=8080)
    args = parser.parse_args()
    if args.simulator=="mujoco":
        if args.all_cases and (args.visualize or args.case!=0):
            parser.error("--all-cases requires headless evaluation from case zero")
        if args.max_cases is not None and not args.all_cases:
            parser.error("Native --max-cases requires --all-cases")
        evaluate_mujoco(args)
        return
    if args.visualize or args.allow_intermediate or args.max_steps or args.all_cases:
        parser.error("MuJoCo-specific flags require --simulator mujoco")
    verify_output_identity(args.output, "evaluation.json", args.checkpoint)
    from ..environment import make_config, attach_context
    from holosoma.utils.sim_utils import setup_simulation_environment, close_simulation_app
    from holosoma.agents.ppo.ppo import PPO
    teacher = next(item for item in config["teachers"] if item["name"] == args.teacher)
    cfg, original = make_config(args.teacher, args.num_envs, args.seed, args.output,
        headless=args.headless, layout_seed=args.layout_seed, from_preset=True,
        registry=teacher["registry"], variants=config["training"]["num_variants"],
        model_settings=config["world_model"])
    env, device, app = setup_simulation_environment(cfg)
    try:
        algo = PPO(env, cfg.algo.config, log_dir=str(args.output / "runtime"), device=device)
        algo.setup()
        algo.load(str(args.checkpoint or original))
        attach_context(env,config["training"]["num_variants"],
            reset_sampling=config["reset_sampling"],gamma=cfg.algo.config.gamma,
            model_settings=config["world_model"])
        evaluate_complete_clips(env, algo.get_inference_policy(), args.output, max_cases=args.max_cases, checkpoint=args.checkpoint)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        close_simulation_app(app)


if __name__ == "__main__":
    main()
