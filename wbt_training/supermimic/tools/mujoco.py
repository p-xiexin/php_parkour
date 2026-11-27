"""MuJoCo 控制、PHP 观测与参考动作。"""
import importlib
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as View

import numpy as np
import torch
from holosoma.utils.rotations import quat_apply, quat_inverse, quat_mul, yaw_quat

from ..env.data import reference_motion, reference_scene, scanner_ray_starts
from ..env.environment import action_targets


def resolve(path):
    if callable(path):
        return path
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def observation_specs(env):
    """按 PHP 原始配置的顺序读取观测项。"""
    specs = []
    for name, group in env.observation_manager.cfg.groups.items():
        if group.history_length != 1 or not group.concatenate:
            raise ValueError("Task adapter supports the frozen one-frame flat teacher interface")
        terms = tuple((key, term)
            for key, term in sorted(group.terms.items()))
        specs.append((name, group, terms))
    return tuple(specs)


def relative_targets(command):
    p_ref_w = command.ref_pos_w[:, None, :]
    p_robot_w = command.robot_ref_pos_w[:, None, :]
    quat_align = yaw_quat(quat_mul(command.robot_ref_quat_w,
        quat_inverse(command.ref_quat_w, w_last=True), w_last=True), w_last=True)
    quat_align = quat_align[:, None, :].expand(-1, command.body_pos_w.shape[1], -1)
    command.body_quat_relative_w = quat_mul(quat_align, command.body_quat_w, w_last=True)
    dp_z_w = torch.cat((torch.zeros_like(p_ref_w[..., :2]), p_ref_w[..., 2:]-p_robot_w[..., 2:]), -1)
    command.body_pos_relative_w = p_robot_w+dp_z_w+quat_apply(quat_align, command.body_pos_w-p_ref_w, w_last=True)


def observations(env, observation_specs, bound, noise=False, include_noisy_actor=False):
    if noise and include_noisy_actor:
        raise ValueError("Request either noisy groups or clean groups plus noisy actor")
    result = {}
    for group, cfg, ordered_terms in observation_specs:
        terms = []
        noisy_terms = []
        for name, term in ordered_terms:
            obs_term = resolve(term.func)(env, **term.params)
            obs_term_noisy = obs_term
            if include_noisy_actor and group == "actor_obs" and cfg.enable_noise and term.noise > 0:
                obs_term_noisy = obs_term + (2*torch.rand_like(obs_term)-1)*term.noise
            if noise and cfg.enable_noise and term.noise > 0:
                obs_term = obs_term + (2*torch.rand_like(obs_term)-1)*term.noise
            scale = torch.as_tensor(term.scale, device=obs_term.device)
            obs_term = obs_term*scale
            if include_noisy_actor and group == "actor_obs":
                obs_term_noisy = obs_term_noisy*scale
                if term.clip is not None:
                    obs_term_noisy = obs_term_noisy.clamp(*term.clip)
                noisy_terms.append(obs_term_noisy)
            if term.clip is not None:
                obs_term = obs_term.clamp(*term.clip)
            terms.append(obs_term)
        obs = torch.cat(terms, -1)
        result[group] = obs.clamp(-bound, bound)
        if noisy_terms:
            result["noisy_actor_obs"] = torch.cat(noisy_terms, -1).clamp(-bound, bound)
    return result


def terrain_convex_parts(piece):
    """Exact star-shaped polyhedron decomposition; never fill concave dents."""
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
    def __init__(self, checkpoint, case=0):
        import mujoco

        from holosoma.managers.command.terms.wbt import MotionCommand, FAKE_BODY_NAME_ALIASES
        from holosoma.utils.eval_utils import CheckpointConfig
        from wbt_training.utils.checkpoint import load_saved_experiment_config
        from holosoma.agents.modules.module_utils import setup_ppo_actor_module
        self.np, self.mj = np, mujoco
        self.checkpoint = Path(checkpoint).resolve()
        saved = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.iteration = int(saved["iteration"])
        if saved.get("actor_obs_normalizer_state_dict") is not None:
            raise ValueError("An observation normalizer needs explicit deployment support")
        cfg, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=str(self.checkpoint)))
        self.cfg=cfg
        clock=cfg.simulator.config.sim
        self.physics_dt=1./clock.fps
        self.decimation=clock.control_decimation_steps
        self.control_dt=self.physics_dt*self.decimation
        self.names=list(cfg.robot.body_names)
        aliases=[FAKE_BODY_NAME_ALIASES.get(n,n) for n in self.names]
        command=MotionCommand.__new__(MotionCommand)
        motion_cfg=cfg.command.setup_terms["motion_command"].params["motion_config"]
        command.motion_cfg=View(**motion_cfg) if isinstance(motion_cfg,dict) else motion_cfg
        motion_data, mesh, frame_layout = reference_scene(cfg)
        command.motion = reference_motion(motion_data, aliases, cfg.robot.dof_names)
        # Preserve the fp32 world vertices used by Isaac, then work in fp64.
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32).astype(np.float64)
        components = mesh.split(only_watertight=False)
        self.terrain_mesh, self.frame_layout = mesh, frame_layout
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
        pieces=[p for p in components if np.all(p.bounds[1,:2]>=lower) and np.all(p.bounds[0,:2]<=upper)]
        if not pieces:
            raise ValueError("No original terrain components cover the selected clip")
        # Import each original convex obstacle independently. A single mesh
        # would turn the entire obstacle course into one convex collision hull.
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
        for i,piece in enumerate(pieces):
            parts=terrain_convex_parts(piece)
            for j,part in enumerate(parts):
                vertices=part.vertices-self.offset
                name=f"terrain_{i}_{j}"
                ET.SubElement(asset,"mesh",name=name,vertex=" ".join(map(str,vertices.flatten())),
                    face=" ".join(map(str,part.faces.flatten())))
                ET.SubElement(world,"geom",name="floor" if i==floor_index and j==0 else f"obstacle_{i}_{j}",
                    type="mesh",mesh=name,group="2",contype="1",conaffinity="1",
                    rgba="0.55 0.58 0.62 1",friction="1 0.005 0.0001")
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
        self.action=torch.zeros(1,len(cfg.robot.dof_names))
        ray_starts=scanner_ray_starts()
        self.ray_starts=ray_starts
        self.sensor=View(data=View(pos_w=torch.zeros(1,3),ray_hits_w=torch.zeros(1,len(ray_starts),3)))
        sim=View(body_names=self.names,hard_dof_pos_limits=torch.tensor(
            [cfg.robot.dof_pos_lower_limit_list,cfg.robot.dof_pos_upper_limit_list]).T,
            scene=View(env_origins=-torch.tensor(self.offset)[None],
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
        self.observation_specs = observation_specs(self.env)
        failure_cfg=cfg.termination.terms["bad_tracking"]
        self.tracking_failure=resolve(failure_cfg.func)(failure_cfg,self.env)
        first_obs=self.observation()
        dims={k:v.shape[-1] for k,v in first_obs.items()}
        self.actor = setup_ppo_actor_module(dims, cfg.algo.config.module_dict.actor, len(self.qids),
            cfg.algo.config.init_noise_std, "cpu", {"actor_obs": 1})
        self.actor.load_state_dict(saved["actor_model_state_dict"])
        self.actor.eval()

    def reset(self):
        np,mj=self.np,self.mj
        mj.mj_resetData(self.model,self.data)
        command=self.command
        command.time_steps[:]=self.start
        root=command._root_body_index_in_motion
        motion=command.motion
        quat_wb=motion._body_quat_w[self.start,root].numpy()
        self.data.qpos[:3]=motion._body_pos_w[self.start,root].numpy()-self.offset
        self.data.qpos[3:7]=quat_wb[[3,0,1,2]]
        self.data.qpos[self.qids]=command.joint_pos[0].numpy()
        self.data.qvel[self.vids]=command.joint_vel[0].numpy()
        mj.mj_forward(self.model,self.data)
        omega_w=motion._body_ang_vel_w[self.start,root].numpy()
        R_wb=self.data.xmat[self.body_ids[0]].reshape(3,3)
        com_w=R_wb@self.model.body_ipos[self.body_ids[0]]
        self.data.qvel[:3]=motion._body_lin_vel_w[self.start,root].numpy()-np.cross(omega_w,com_w)
        self.data.qvel[3:6]=R_wb.T@omega_w
        mj.mj_forward(self.model,self.data)
        self.action.zero_();self.steps=0
        self.first_failure_frame=None
        self.env.action_manager.action=self.action
        self.env.action_manager.prev_action=self.action.clone()
        self.refresh()

    def refresh(self):
        np,mj=self.np,self.mj
        model,data=self.model,self.data
        # mj_step integrates qpos after computing body transforms. Refresh
        # kinematics before mixing current joints with body poses/Jacobians.
        mj.mj_forward(model,data)
        pos,quat_wb,v_w,omega_w=[],[],[],[]
        jacp,jacr=np.zeros((3,model.nv)),np.zeros((3,model.nv))
        for bid in self.body_ids:
            mj.mj_jacBodyCom(model,data,jacp,jacr,int(bid))
            pos.append(data.xpos[bid].copy());quat_wb.append(data.xquat[bid][[1,2,3,0]].copy())
            v_w.append(jacp@data.qvel);omega_w.append(jacr@data.qvel)
        def tensor(value): return torch.tensor(np.asarray(value),dtype=torch.float32)[None]
        sim=self.env.simulator
        sim._rigid_body_pos,sim._rigid_body_rot=tensor(pos),tensor(quat_wb)
        sim._rigid_body_vel,sim._rigid_body_ang_vel=tensor(v_w),tensor(omega_w)
        sim.dof_pos,sim.dof_vel=tensor(data.qpos[self.qids]),tensor(data.qvel[self.vids])
        sim.robot_root_states=torch.cat((sim._rigid_body_pos[:,0],sim._rigid_body_rot[:,0],
            sim._rigid_body_vel[:,0],sim._rigid_body_ang_vel[:,0]),-1)
        self.env.base_quat=sim.robot_root_states[:,3:7]
        # Same yaw-normalized grid as Isaac; MuJoCo casts against terrain only.
        quat_wh=yaw_quat(self.env.base_quat,w_last=True)
        starts=quat_apply(quat_wh[:,None].expand(-1,len(self.ray_starts),-1),self.ray_starts[None],w_last=True)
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
        relative_targets(self.command)

    def observation(self):
        result=observations(self.env, self.observation_specs, self.env.observation_manager.cfg.clip_observations)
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
        a=self.actor.act_inference(self.observation()).detach()
        u=action_targets(self.env,a,self.default)[0].numpy()
        np,mj=self.np,self.mj
        for _ in range(self.decimation):
            tau=self.kp*(u-self.data.qpos[self.qids])-self.kd*self.data.qvel[self.vids]
            self.data.ctrl[self.actuator_ids]=np.clip(tau,-self.effort,self.effort)
            mj.mj_step(self.model,self.data)
        self.env.action_manager.prev_action=self.action
        self.action=a
        self.env.action_manager.action=a
        self.refresh();self.steps+=1
        command=self.command
        # PHP checks termination against the reference used for this control
        # transition, before advancing the command to its next frame.
        if bool(self.tracking_failure(self.env)[0]):
            self.first_failure_frame=int(command.time_steps[0])
            return False
        # 保留最后实际执行的参考帧，避免跳入下一个动作片段。
        if int(command.time_steps[0])<self.end-1:
            command.time_steps+=1
            relative_targets(command)
        return True
