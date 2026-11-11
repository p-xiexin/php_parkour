"""Isaac interaction, state capture and PHP task tensor heads."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import random
import numpy as np
import torch
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, runtime_checkable
from .world_model import model_context
import copy
import importlib
import math
from types import SimpleNamespace
from holosoma.managers.command.terms.wbt import MotionCommand



# Contract design: Motphys/Uni-SuperMimic d78a5e2, rl/contracts/supermimic.py.
# PHP retains its flat physical state, actor/critic layout and contact history.
BodyState = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class TaskObservation(NamedTuple):
    actor: torch.Tensor
    critic: torch.Tensor
    actor_noisy: torch.Tensor
    relative_position: torch.Tensor
    relative_orientation: torch.Tensor


class TaskTransition(NamedTuple):
    reward: torch.Tensor
    reward_terms: dict[str, torch.Tensor]


@runtime_checkable
class SuperMimicTaskProtocol(Protocol):
    """Task-owned tensor heads, independent of simulator or facade classes.

    state: [B,71], xyzw. Dynamics predicts physical state only; a learned
    termination head receives the three task-owned tracking errors.
    Real PHP physics keeps its full world-frame force history for evaluation.
    References are task-owned [H+1,B,...] tensors. Only the task interprets
    anchors, observation ordering, noise, rewards and failure thresholds.
    """
    height_slice: slice
    max_episode_steps: int
    device: torch.device | str

    def terrain(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
    def world_terrain(self, state: torch.Tensor, origins: torch.Tensor, frames: torch.Tensor) -> torch.Tensor: ...
    def body_state(self, state: torch.Tensor, com: torch.Tensor) -> BodyState: ...
    def action_targets(self, action: torch.Tensor, default: torch.Tensor) -> torch.Tensor: ...
    def reference_sequence(self, frames: torch.Tensor, origins: torch.Tensor, horizon: int) -> dict[str,torch.Tensor]: ...
    def valid_imagination_start(self, frames: torch.Tensor, horizon: int) -> torch.Tensor: ...
    def observe(self, state: torch.Tensor, action: torch.Tensor,
                default: torch.Tensor, reference: dict[str,torch.Tensor], com: torch.Tensor,
                bodies: BodyState | None = None, noisy: bool = True) -> TaskObservation: ...
    def transition_terms(self, state: torch.Tensor, action: torch.Tensor, previous: torch.Tensor,
                default: torch.Tensor, reference: dict[str,torch.Tensor],
                com: torch.Tensor, relative: tuple[torch.Tensor,torch.Tensor] | None = None,
                bodies: BodyState | None = None) -> TaskTransition: ...
    def tracking_errors(self, state: torch.Tensor, reference: dict[str,torch.Tensor],
                com: torch.Tensor, bodies: BodyState | None = None,
                relative: tuple[torch.Tensor,torch.Tensor] | None = None
                ) -> torch.Tensor: ...


def get_supermimic_mdp(env) -> SuperMimicTaskProtocol:
    task = getattr(env, "supermimic_mdp", None)
    if not isinstance(task, SuperMimicTaskProtocol):
        raise TypeError("Environment does not provide the PHP SuperMimic tensor contract")
    return task


def make_config(skill, num_envs, seed, output, *, headless=True, layout_seed=400,
                registry=None, variants=None, from_preset=True, model_settings=None):
    from holosoma.config_values.logger import disabled
    from wbt_training.utils.checkpoint import apply_preprocess_hook
    from wbt_training.utils.isaacsim_clock import use_php_isaacsim
    if not from_preset:
        raise ValueError("Production construction uses the PHP preset, never a PPO checkpoint")
    if registry is None or variants is None:
        config = json.loads((Path(__file__).parent/"configs/teachers.json").read_text())
        canonical = "low-climb-76" if skill == "climb" else skill
        selected = next(teacher for teacher in config["teachers"] if teacher["name"] == canonical)
        registry = selected["registry"] if registry is None else registry
        variants = config["training"]["num_variants"] if variants is None else variants
    registry = Path.home()/".cache/php-parkour"/registry
    from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale
    # The existing network factory resolves symbolic sizes in place.
    cfg = copy.deepcopy(g1_wbt_terrain_ref_noscale)
    cfg = compact_context_config(cfg)
    # The reference dynamics has no contact prediction branch. Its active
    # SuperMimic reward is state/action based, including on real transitions.
    cfg = dataclasses.replace(cfg,reward=dataclasses.replace(cfg.reward,
        terms={name:term for name,term in cfg.reward.terms.items() if name != "undesired_contacts"}))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    settings = model_settings or json.loads((Path(__file__).parent/"configs/teachers.json").read_text())["world_model"]
    cfg = dataclasses.replace(cfg,
        training=dataclasses.replace(cfg.training, num_envs=num_envs, headless=headless,
            seed=seed, name=f"supermimic-{skill}-seed{seed}", registry_name=registry.as_uri(),
            preprocess_hook="wbt_training.supermimic.environment:prepare_reference_box_terrain",
            preprocess_hook_kwargs=json.dumps({"num_variants": variants,
                "max_boxes": settings["max_boxes"], "output": str(output.resolve())})),
        logger=dataclasses.replace(disabled, base_dir=str(output / "runtime"),
            video=dataclasses.replace(disabled.video, enabled=False)))
    cfg = apply_preprocess_hook(use_php_isaacsim(cfg))
    output.mkdir(parents=True, exist_ok=True)
    cfg.save_config(str(output / "resolved-config.yaml"))
    # Preprocessing uses its own geometry seed. Reset the learning RNG after it.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return cfg, None


def prepare_reference_box_terrain(cfg, *, num_variants, max_boxes, output):
    """Prepare exact paired PHP boxes; never apply the old vertex-noise path."""
    from holosoma.config_types.terrain import MeshType
    from wbt_training.utils.registry import RegistryResolver
    from .geometry import prepare_reference_box_assets
    registries = RegistryResolver().resolve(cfg.training.registry_name)
    if len(registries) != 1:
        raise ValueError("Reference world-model training requires one paired PHP registry")
    assets = prepare_reference_box_assets(registries[0].directory, Path(output),
        variants=num_variants, max_boxes=max_boxes)
    term = cfg.command.setup_terms["motion_command"]
    params = dict(term.params)
    motion = params["motion_config"]
    params["motion_config"] = ({**motion, "motion_file": str(assets["motion_file"]),"motion_dir":"","shard_motions":False}
        if isinstance(motion,dict) else dataclasses.replace(motion,motion_file=str(assets["motion_file"]),motion_dir="",shard_motions=False))
    terms = {**cfg.command.setup_terms,"motion_command":dataclasses.replace(term,params=params)}
    return dataclasses.replace(cfg,
        command=dataclasses.replace(cfg.command,setup_terms=terms),
        terrain=dataclasses.replace(cfg.terrain,terrain_term=dataclasses.replace(cfg.terrain.terrain_term,
            mesh_type=MeshType.LOAD_OBJ,obj_file_path=str(assets["terrain_obj"]),num_rows=1,num_cols=1)),
        scene=dataclasses.replace(cfg.scene,env_spacing=0.0))


def compact_context_config(cfg):
    """Restrict the SM-only physics draws to the reference Table A.3 space.

    Other PHP presets are untouched. A single robot friction, 29 calibration
    offsets and torso COM xyz are exactly the 33 varying physical parameters.
    """
    setup = dict(cfg.randomization.setup_terms)
    material = setup.pop("randomize_robot_rigid_body_material_startup")
    setup["compact_friction_startup"] = dataclasses.replace(material,
        func="wbt_training.supermimic.environment:compact_friction_startup",
        params={"friction_range":[.3,1.2],"enabled":True})
    calibration = setup["setup_dof_pos_bias"]
    setup["setup_dof_pos_bias"] = dataclasses.replace(calibration,
        params={"dof_pos_bias_range":[-.01,.01],"dof_pos_bias_additive_overrides":{},"enabled":True})
    actuator = setup["actuator_randomizer_state"]
    setup["actuator_randomizer_state"] = dataclasses.replace(actuator,
        params={**actuator.params,"enable_pd_gain":False,"enable_rfi_lim":False,
                "kp_range":[1.,1.],"kd_range":[1.,1.],"rfi_lim_range":[1.,1.]})
    delay = setup["setup_action_delay_buffers"]
    setup["setup_action_delay_buffers"] = dataclasses.replace(delay,
        params={"enabled":False,"ctrl_delay_step_range":[0,0]})
    reset = dict(cfg.randomization.reset_terms)
    if "randomize_dof_state" in reset:
        term = reset["randomize_dof_state"]
        reset["randomize_dof_state"] = dataclasses.replace(term,params={**term.params,
            "joint_pos_scale_range":[1.,1.],"joint_pos_bias_range":[0.,0.],
            "joint_vel_range":[0.,0.],"randomize_dof_pos_bias":False})
    allowed = {"compact_friction_startup","randomize_base_com_startup","setup_dof_pos_bias",
               "actuator_randomizer_state","setup_action_delay_buffers","push_randomizer_state"}
    if set(setup)-allowed:
        raise ValueError(f"Unrepresented setup randomization in context33: {sorted(set(setup)-allowed)}")
    return dataclasses.replace(cfg,randomization=dataclasses.replace(cfg.randomization,
        setup_terms=setup,reset_terms=reset))


def compact_friction_startup(env, env_ids=None, *, sampler, friction_range=(.3,1.2), enabled=True, **_):
    """Write one actual static=dynamic coefficient per robot; restitution=0.

    The original per-shape/material term samples independent channels. Merely
    giving it equal ranges would not make those channels one physical scalar.
    """
    if not enabled:
        raise ValueError("context33 requires its scalar friction randomizer")
    view = env.simulator._robot.root_physx_view
    ids = torch.arange(env.num_envs,dtype=torch.long) if env_ids is None else torch.as_tensor(env_ids,dtype=torch.long).cpu()
    if not len(ids):
        return
    material = view.get_material_properties().clone()
    mu = sampler.draw(friction_range,env_ids=ids,device="cpu").to(material.device)
    material[ids,:,0] = mu[:,None]
    material[ids,:,1] = mu[:,None]
    material[ids,:,2] = 0.
    view.set_material_properties(material,ids.to(dtype=torch.int32))


def physical_context33(env, context=None):
    """Read the actual Table A.3 parameters and reject unrepresented draws.

    Full PhysX tensors remain checkpoint-only state. This function is called
    at startup/restore, not in the GPU collection hot loop.
    """
    sim = env.simulator
    if context is None:
        view = sim._robot.root_physx_view
        context = {name:getattr(view,method)().to(env.device) for name,method in
            (("mass","get_masses"),("inertia","get_inertias"),("com","get_coms"),("material","get_material_properties"))}
    def same(actual,expected,label,atol=1e-6):
        if not bool(torch.isfinite(actual).all()) or not torch.allclose(actual,expected.expand_as(actual),atol=atol,rtol=1e-6):
            raise ValueError(f"context33 cannot represent varying {label}")
    material = context["material"]
    mu = material[:,0,0:1]
    same(material[...,:2],mu[:,None,:],"per-shape or static/dynamic friction")
    same(material[...,2],torch.zeros_like(material[:1,:,2]),"restitution")
    if bool(((mu < .3-1e-6)|(mu > 1.2+1e-6)).any()):
        raise ValueError("context33 friction is outside the configured reference range")
    for name in ("mass","inertia"):
        same(context[name],context[name][:1],name)
    nominal_com = sim.default_coms.to(env.device)
    torso = list(sim._robot.body_names).index(env.robot_config.torso_name)
    other = [i for i in range(context["com"].shape[1]) if i != torso]
    same(context["com"][:,other],nominal_com[:,other],"non-torso COM")
    same(context["com"][:,torso,3:],nominal_com[:,torso,3:],"torso inertia orientation")
    offset = context["com"][:,torso,:3]-nominal_com[:,torso,:3]
    if bool((offset.abs() > offset.new_tensor([.025,.05,.05])+1e-6).any()):
        raise ValueError("context33 torso COM offset is outside the reference range")
    nominal_pose = torch.tensor([env.robot_config.init_state.default_joint_angles[name] for name in env.dof_names],
        device=env.device,dtype=env.default_dof_pos.dtype)
    calibration = env.default_dof_pos-nominal_pose
    if bool((calibration.abs() > .01+1e-6).any()):
        raise ValueError("context33 calibration is outside +/-0.01 rad")
    for name in ("joint_stiffness","joint_damping"):
        value = getattr(sim._robot.data,name)
        same(value,value[:1],name)
    randomization = getattr(env,"randomization_manager",None)
    if bool(getattr(env,"_randomize_ctrl_delay",False)):
        raise ValueError("context33 does not represent actuator delay")
    if randomization is not None:
        actuator = randomization.get_state("actuator_randomizer_state")
        for field in ("enable_pd_gain","enable_rfi_lim"):
            if actuator is not None and bool(getattr(actuator,field,False)):
                raise ValueError(f"context33 requires fixed actuators: {field}")
        for _,term in env.action_manager.iter_terms():
            if bool(getattr(term,"_enable_action_delay",False)):
                raise ValueError("context33 does not represent actuator delay")
    result = torch.cat((mu,calibration,offset),-1)
    if result.shape != (env.num_envs,33):
        raise ValueError(f"Expected 33 physical context features, got {tuple(result.shape)}")
    if not bool(torch.isfinite(result).all()):
        raise ValueError("context33 requires finite friction, joint calibration and torso COM offsets")
    return result


def compact_fixed_physics_digest(env, context):
    """Fingerprint shared physics omitted from context33, without task assets.

    DOF values come from PhysX (IsaacLab's simulation-value buffers are a
    fallback for API variants). Ground materials and solver/link properties
    explicitly come from the resolved construction configuration, not a claim
    to have queried every authored USD attribute. Mesh paths, teacher identity,
    environment count, seeds, rendering and logging do not affect this hash.
    """
    import hashlib
    from enum import Enum
    sim = env.simulator
    robot = sim._robot
    view = getattr(robot,"root_physx_view",None)

    def fixed(value,name):
        if not isinstance(value,torch.Tensor) or value.shape[0] != env.num_envs:
            raise ValueError(f"Missing actual fixed physics tensor: {name}")
        value = value.detach().cpu()
        if not bool(torch.isfinite(value).all()) or not torch.allclose(value,value[:1].expand_as(value),atol=1e-6,rtol=1e-6):
            raise ValueError(f"context33 cannot represent varying fixed physics: {name}")
        return value[0]

    def dof(name,method):
        getter = getattr(view,method,None)
        value = getter() if callable(getter) else getattr(robot.data,name,None)
        return fixed(value,name)

    def canonical(value):
        # Avoid repr(), which embeds addresses, and preserve only stable
        # constructor values. Sorting dictionaries makes config key order moot.
        if isinstance(value,Enum):
            return canonical(value.value)
        if dataclasses.is_dataclass(value):
            return {field.name:canonical(getattr(value,field.name)) for field in dataclasses.fields(value)}
        if isinstance(value,(dict,SimpleNamespace)):
            values = vars(value) if isinstance(value,SimpleNamespace) else value
            return {str(key):canonical(item) for key,item in sorted(values.items())}
        if isinstance(value,(tuple,list)):
            return [canonical(item) for item in value]
        if isinstance(value,torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value,(np.ndarray,np.generic)):
            return canonical(value.tolist())
        if isinstance(value,Path):
            return str(value)
        if callable(value):
            return f"{value.__module__}.{value.__qualname__}"
        if value is None or isinstance(value,(str,int,float,bool)):
            return value
        raise ValueError(f"Unsupported fixed physics config type: {type(value).__name__}")

    fields = {"mass":context["mass"][0],"inertia":context["inertia"][0],
              "nominal_com":sim.default_coms[0],
              "joint_stiffness":dof("joint_stiffness","get_dof_stiffnesses"),
              "joint_damping":dof("joint_damping","get_dof_dampings"),
              "joint_armature":dof("joint_armature","get_dof_armatures"),
              "joint_effort_limits":dof("joint_effort_limits","get_dof_max_forces"),
              "joint_vel_limits":dof("joint_vel_limits","get_dof_max_velocities"),
              "joint_pos_limits":dof("joint_pos_limits","get_dof_limits"),
              "nominal_dof_pos":torch.tensor([env.robot_config.init_state.default_joint_angles[name]
                    for name in env.dof_names],dtype=env.default_dof_pos.dtype)}
    friction_getter = getattr(view,"get_dof_friction_properties",None)
    if callable(friction_getter):
        fields["joint_friction_properties"] = fixed(friction_getter(),"joint_friction_properties")
    else:
        friction_getter = getattr(view,"get_dof_friction_coefficients",None)
        fields["joint_friction_properties"] = torch.stack((
            fixed(friction_getter() if callable(friction_getter) else robot.data.joint_friction_coeff,"joint_friction_coeff"),
            fixed(robot.data.joint_dynamic_friction_coeff,"joint_dynamic_friction_coeff"),
            fixed(robot.data.joint_viscous_friction_coeff,"joint_viscous_friction_coeff")),-1)
    resolved = sim.sim.cfg
    spawn = robot.cfg.spawn
    ground = env.terrain_manager.get_state("locomotion_terrain")
    configuration = {
        "source":"resolved simulator/robot spawn config and terrain material parameters",
        "simulation":{"dt":resolved.dt,"gravity":resolved.gravity,"physx":resolved.physx,
                      "default_material":resolved.physics_material},
        "robot_spawn":{name:getattr(spawn,name,None) for name in
                       ("articulation_props","rigid_props","collision_props","mass_props")},
        "robot_link_physics":env.robot_config.asset.link_physics,
        "control_mode":env.robot_config.control.control_mode,
        # Holosoma's ground importer authors multiply/multiply on both plane
        # and mesh materials. Plane restitution is explicitly forced to zero.
        "terrain_material":{"static_friction":ground.static_friction,
            "dynamic_friction":ground.dynamic_friction,
            "restitution":0. if ground.mesh_type == "plane" else ground.restitution,
            "friction_combine_mode":"multiply","restitution_combine_mode":"multiply"},
    }
    digest = hashlib.sha256()
    digest.update(b"php-context33-fixed-physics-v2")
    for name,value in sorted(fields.items()):
        value = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.numpy().tobytes())
    digest.update(json.dumps(canonical(configuration),sort_keys=True,separators=(",",":"),allow_nan=False).encode())
    return digest.hexdigest()


class ReturnQualitySampler:
    """Reference return-based curriculum through PHP's sampler interface.

    Equations follow p-xiexin/supermimic-repro task.ResetSampler (MIT;
    reference/LICENSE-supermimic-repro). Bins never cross motion boundaries.
    Episode statistics are collected before PHP resets/advances its command.
    """
    def __init__(self, env, config, gamma):
        self.env, self.config = env, dict(config)
        self.gamma = float(gamma)
        if not all(math.isfinite(float(value)) for key,value in config.items() if key != "mode"):
            raise ValueError("Return sampling configuration must contain finite numeric values")
        if config["mode"] != "return_quality" or not 0 < self.gamma < 1:
            raise ValueError("Expected return_quality sampling and 0 < gamma < 1")
        fractions = [config[name] for name in ("uniform_fraction", "hard_fraction", "history_fraction")]
        if min(fractions) < 0 or abs(sum(fractions)-1) > 1e-8:
            raise ValueError("Return sampling fractions must be nonnegative and sum to one")
        if config["bin_seconds"] <= 0 or config["hardness"] <= 0 or not all(
            0 < config[name] <= 1 for name in ("return_ema", "history_ema")):
            raise ValueError("Invalid return sampling scale or EMA rate")
        command = env.command_manager.get_state("motion_command")
        # A preprocessed NPZ contains many source clips; file-level start/end
        # indices describe the archive, not its internal motion boundaries.
        self.ends = command.motion.motion_ends.nonzero().flatten()+1
        self.starts = torch.cat((self.ends.new_zeros(1),self.ends[:-1]))
        ends = self.ends
        lengths = ends-self.starts
        width = max(1, round(config["bin_seconds"]/env.dt))
        bins = (lengths-1+width-1)//width
        if bool((bins < 1).any()):
            raise ValueError("Return sampling requires at least two frames per motion")
        self.offsets = torch.cat((bins.new_zeros(1), bins.cumsum(0)[:-1]))
        self.clip = torch.repeat_interleave(torch.arange(len(bins),device=env.device),bins)
        local = (torch.arange(int(bins.sum()),device=env.device)-self.offsets[self.clip])*width
        self.frame = self.starts[self.clip]+local
        self.width = torch.minimum(torch.full_like(local,width),lengths[self.clip]-1-local)
        self.bin_width = width
        self.num_bins = len(self.clip)
        self.motion_time_step_total = int(ends[-1])
        self.returns = torch.zeros(self.num_bins,device=env.device)
        self.history = torch.full_like(self.returns,1/self.num_bins)
        self.maximum_return = sum(max(0.,cfg.weight) for cfg in env.reward_manager._term_cfgs)*env.dt/(1-self.gamma)
        if self.maximum_return <= 0:
            raise ValueError("Return curriculum requires a positive maximum reward")
        self.active = torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
        self.start_bin = torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
        self.previous_frame = torch.full_like(self.start_bin,-1)
        self.previous_step = torch.full_like(self.start_bin,-1)
        self.discounted_return = torch.zeros(env.num_envs,device=env.device)
        self.reward_sum = torch.zeros_like(self.discounted_return)
        self.discount = torch.ones_like(self.discounted_return)
        self.steps = torch.zeros_like(self.start_bin)
        self.metrics = {}

    @property
    def sampling_probabilities(self):
        hard = torch.softmax((self.returns.min()-self.returns)*self.config["hardness"]/self.maximum_return,0)
        return (self.config["uniform_fraction"]/self.num_bins+self.config["hard_fraction"]*hard+
                self.config["history_fraction"]*self.history/self.history.sum())

    @torch.no_grad()
    def sample_global_time_steps(self, count):
        if count < 0:
            raise ValueError("Sample count must be nonnegative")
        if count == 0:
            return torch.empty(0,dtype=torch.long,device=self.returns.device)
        hard = torch.softmax((self.returns.min()-self.returns)*self.config["hardness"]/self.maximum_return,0)
        history = self.history if self.env.is_evaluating else torch.lerp(self.history,hard,self.config["history_ema"])
        probability = (self.config["uniform_fraction"]/self.num_bins+self.config["hard_fraction"]*hard+
                       self.config["history_fraction"]*history/history.sum())
        from .acceleration import require_finite
        require_finite(torch.isfinite(probability).all() & (probability >= 0).all(), "Invalid return sampling statistics")
        self.history.copy_(history)
        index = torch.multinomial(probability,count,replacement=True)
        return self.frame[index]+(torch.rand(count,device=index.device)*self.width[index]).long()

    def update_current_bin_failed_count(self, frames):
        # PHP calls this before sampling; quality updates are recorded at reward.
        pass

    def update_bin_failed_count(self):
        pass

    def get_stats(self):
        probability = self.sampling_probabilities
        self.metrics["sampling_entropy"] = -(probability*(probability+1e-12).log()).sum()/np.log(max(2,self.num_bins))
        self.metrics["sampling_top1_prob"] = probability.max()
        self.metrics["sampling_top1_bin"] = probability.argmax().float()/self.num_bins

    @torch.no_grad()
    def record(self, frame, episode_step, reward, terminated, truncated, clip_end):
        if self.env.is_evaluating:
            return
        from .acceleration import require_finite
        require_finite(torch.isfinite(reward).all(),"Return sampler received non-finite rewards")
        restart = (~self.active | (frame < self.previous_frame) | (frame > self.previous_frame+1) |
                   (episode_step != self.previous_step+1))
        clip = torch.searchsorted(self.ends,frame,right=True)
        bin_index = self.offsets[clip]+(frame-self.starts[clip])//self.bin_width
        bin_index = bin_index.clamp_max(self.num_bins-1)
        self.start_bin = torch.where(restart,bin_index,self.start_bin)
        self.discounted_return = torch.where(restart,0.,self.discounted_return)
        self.reward_sum = torch.where(restart,0.,self.reward_sum)
        self.discount = torch.where(restart,1.,self.discount)
        self.steps = torch.where(restart,0,self.steps)+1
        self.discounted_return.add_(self.discount*reward)
        self.reward_sum.add_(reward)
        self.discount.mul_(self.gamma)
        done = terminated.bool() | truncated.bool() | clip_end.bool()
        bootstrap = torch.where(terminated.bool(),0.,self.discount*self.reward_sum/self.steps.clamp_min(1)/(1-self.gamma))
        value = self.discounted_return+bootstrap
        require_finite(torch.isfinite(value).all(),"Return sampler received non-finite returns")
        totals = torch.zeros_like(self.returns).scatter_add_(0,self.start_bin,torch.where(done,value,0.))
        counts = torch.zeros_like(self.returns).scatter_add_(0,self.start_bin,done.float())
        self.returns.copy_(torch.where(counts>0,torch.lerp(self.returns,totals/counts.clamp_min(1),self.config["return_ema"]),self.returns))
        self.active.copy_(~done)
        self.previous_frame.copy_(frame)
        self.previous_step.copy_(episode_step)


def attach_context(env, variants=None, *, reset_sampling=None, gamma=.99, model_settings=None):
    if variants is None:
        variants = json.loads((Path(__file__).parent/"configs/teachers.json").read_text())["training"]["num_variants"]
    command = env.command_manager.get_state("motion_command")
    ends = command.motion.motion_ends.long()
    global_clip = torch.cumsum(ends, 0)-ends
    if int(ends.sum()) % variants:
        raise RuntimeError("Cannot establish layout-major clip identity")
    source_clips = int(ends.sum())//variants
    env._supermimic_frame_clip = global_clip.remainder(source_clips)
    env._supermimic_frame_layout = global_clip.div(source_clips, rounding_mode="floor")
    view = env.simulator._robot.root_physx_view
    context = {name: getattr(view, method)().to(env.device).clone()
        for name, method in (("mass", "get_masses"), ("inertia", "get_inertias"),
                             ("com", "get_coms"), ("material", "get_material_properties"))}
    env._supermimic_physical_context = context
    if model_settings is None:
        model_settings = json.loads((Path(__file__).parent/"configs/teachers.json").read_text())["world_model"]
    configure_world_model(env,model_settings)
    env._supermimic_static_context = physical_context33(env,context)
    env._supermimic_fixed_physics_digest = compact_fixed_physics_digest(env,context)
    if reset_sampling is None:
        reset_sampling = json.loads((Path(__file__).parent/"configs/teachers.json").read_text())["reset_sampling"]
    command.adaptive_timesteps_sampler = ReturnQualitySampler(env,reset_sampling,gamma)
    return context


def configure_world_model(env, settings):
    """Validate the state-only reference dynamics configuration."""
    if (settings["context_dim"] != 33 or settings.get("terrain_representation") != "heading_local_boxes" or
        not isinstance(settings.get("max_boxes"),int) or isinstance(settings["max_boxes"],bool) or
        settings["max_boxes"] < 1 or
        settings.get("backend") != "yhx1203-supermimic-parkour-f398519-full-world-model"):
        raise ValueError("Reference model settings require context33, exact boxes and the full reference world model")
    if any("contact" in key for key in settings):
        raise ValueError("Reference world model has no custom contact settings")
    env._supermimic_world_settings = dict(settings)


def terrain_grid_contract(ray_starts):
    """Require CNN rows to be heading-y and columns heading-x, without reordering."""
    if ray_starts.shape != (289,3) or not bool(torch.isfinite(ray_starts).all()):
        raise ValueError("Terrain CNN requires 289 finite spatial ray starts")
    grid = ray_starts.reshape(17,17,3)
    dx,dy = grid[0,1:,0]-grid[0,:-1,0],grid[1:,0,1]-grid[:-1,0,1]
    if (not torch.allclose(grid[:,:,0],grid[:1,:,0].expand(17,-1),atol=1e-6,rtol=0) or
        not torch.allclose(grid[:,:,1],grid[:,:1,1].expand(-1,17),atol=1e-6,rtol=0) or
        not torch.allclose(grid[:,:,2],grid[:1,:1,2].expand(17,17),atol=1e-6,rtol=0) or
        not bool((dx>0).all() & (dy>0).all()) or
        not torch.allclose(dx,dx[:1].expand_as(dx),atol=1e-6,rtol=0) or
        not torch.allclose(dy,dy[:1].expand_as(dy),atol=1e-6,rtol=0)):
        raise ValueError("Terrain CNN ray ordering must be a regular 17x17 grid: rows heading-y, columns heading-x")
    return {"axes":["heading_y","heading_x"],"spacing_m":[float(dy[0]),float(dx[0])]}




def kinematic_com(env, task):
    com = task.kinematics.com[None].expand(env.num_envs, -1, -1).clone()
    actual = env.simulator._robot.root_physx_view.get_coms().to(env.device)
    for i, name in enumerate(env.simulator._robot.body_names):
        if name in task.kinematics.names:
            com[:, task.kinematics.names.index(name)] = actual[:, i, :3]
    return com


@dataclass(frozen=True)
class StateSchema:
    joints: int
    bodies: int
    contact_history: int
    quaternion: str = "xyzw"
    velocity_frame: str = "world"
    force_frame: str = "world"
    position_units: str = "m"
    angle_units: str = "rad"
    force_units: str = "N"

    @property
    def dimension(self) -> int:
        return 13 + 2 * self.joints


def physical_state(env: Any) -> torch.Tensor:
    """Root pos/quat/velocities (13), followed by q and qdot."""
    sim = env.simulator
    return torch.cat((sim.robot_root_states[:, :], sim.dof_pos, sim.dof_vel), -1).detach().clone()


def snapshot(env: Any) -> dict[str, torch.Tensor]:
    sim = env.simulator
    cmd = env.command_manager.get_state("motion_command")
    result = {
        "state": physical_state(env),
        "action": env.action_manager.action.detach().clone(),
        "previous_action": env.action_manager.prev_action.detach().clone(),
        "frame": cmd.time_steps.detach().clone(),
        "clip": env._supermimic_frame_clip[cmd.time_steps].detach().clone(),
        "terrain": env._supermimic_frame_layout[cmd.time_steps].detach().clone(),
        "episode": env.dr_episode_count.to(env.device).clone(),
        "episode_step": env.episode_length_buf.detach().clone(),
        "env_origin": sim.scene.env_origins.detach().clone(),
        "default_dof_pos": env.default_dof_pos.detach().clone(),
        "observation_base_quat": env.base_quat.detach().clone(),
        "contact_forces_history": sim.contact_forces_history.detach().clone(),
        "body_pos": cmd.robot_body_pos_w.detach().clone(),
        "body_quat": cmd.robot_body_quat_w.detach().clone(),
        "body_lin_vel": cmd.robot_body_lin_vel_w.detach().clone(),
        "body_ang_vel": cmd.robot_body_ang_vel_w.detach().clone(),
        "relative_body_target_pos": cmd.body_pos_relative_w.detach().clone(),
        "relative_body_target_quat": cmd.body_quat_relative_w.detach().clone(),
        "reference_body_lin_vel": cmd.body_lin_vel_w.detach().clone(),
        "reference_body_ang_vel": cmd.body_ang_vel_w.detach().clone(),
        "reference_anchor_pos": cmd.ref_pos_w.detach().clone(),
        "reference_anchor_quat": cmd.ref_quat_w.detach().clone(),
    }
    if hasattr(env, "_supermimic_static_context"):
        result["context"] = env._supermimic_static_context.detach().clone()
    for field in ("joint_stiffness", "joint_damping", "joint_pos_target"):
        value = getattr(sim._robot.data, field, None)
        if isinstance(value, torch.Tensor):
            result[f"actuator/{field}"] = value.detach().clone()
    # This action term has no action queue; assert the audited controller type.
    terms = env.action_manager.iter_terms()
    for name, term in terms:
        for field in ("action_queue", "_actions_after_delay", "_applied_position_targets"):
            value = getattr(term, field, None)
            if isinstance(value, torch.Tensor):
                result[f"controller/{name}/{field}"] = value.detach().clone()
    sensor = sim.scene.sensors.get("height_scanner")
    if sensor is not None:
        result["scan_pos"] = sensor.data.pos_w.detach().clone()
        result["scan_hits"] = sensor.data.ray_hits_w.detach().clone()
        result["scan_quat"] = sensor.data.quat_w[:, [1, 2, 3, 0]].detach().clone()
    return result


class TransitionCapture:
    """Instance-local hook after real reward, before auto-reset and command step.

    Does not patch Holosoma sources. The original reward function always executes
    first. All envs are copied, including terminal envs, before reset can mutate
    simulator/contact buffers. Call close() to remove the hook.
    """

    def __init__(self, env: Any):
        self.env = env
        self.original = env._compute_reward
        self.terminal: dict[str, torch.Tensor] | None = None
        self.calls = 0

        def after_reward() -> None:
            self.original()
            manager = getattr(env,"command_manager",None)
            command = manager.get_state("motion_command") if manager is not None else None
            sampler = getattr(command,"adaptive_timesteps_sampler",None)
            if isinstance(sampler,ReturnQualitySampler):
                next_frame = (command.time_steps+1).clamp_max(command.motion.time_step_total-1)
                sampler.record(command.time_steps,env.episode_length_buf,env.rew_buf,
                    env.termination_manager.terminated,env.time_out_buf,command.motion.motion_ends[next_frame])
            self.terminal = snapshot(env)
            self.terminal["reward"] = env.rew_buf.detach().clone()
            self.terminal["terminated"] = env.termination_manager.terminated.detach().clone()
            self.terminal["truncated"] = env.time_out_buf.detach().clone()
            manager = env.reward_manager
            for name, cfg in zip(manager._term_names, manager._term_cfgs):
                func = manager._term_instances.get(name, manager._term_funcs.get(name))
                self.terminal[f"reward_term/{name}"] = func(env, **cfg.params).detach().clone()
            self.calls += 1

        env._compute_reward = after_reward

    def close(self) -> None:
        self.env._compute_reward = self.original

    def step(self, action: torch.Tensor):
        current = snapshot(self.env)
        observations = {k: v.detach().clone() for k, v in self.env.obs_buf_dict.items()}
        before = self.calls
        output = self.env.step({"actions": action})
        if self.calls != before + 1 or self.terminal is None:
            raise RuntimeError("Pre-reset reward hook did not run exactly once")
        return current, self.terminal, snapshot(self.env), observations, output


def resolve(path):
    if callable(path):
        return path
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


class PhpTaskTerms:
    def __init__(self, env, kinematics, scanner):
        self.source = env
        from holosoma.managers.observation.terms.wbt import gravity_vector
        # PHP's gravity axis is constant. Hoist its CPU-list -> CUDA conversion
        # out of every imagined step (including compiled calls).
        self.gravity = gravity_vector(env)[:1].clone()
        self.kinematics = kinematics
        self.scanner = scanner
        self.groups = env.observation_manager.cfg.groups
        self.observation_specs = tuple((name, cfg, tuple(sorted(cfg.terms.items())))
            for name, cfg in self.groups.items())
        offset = 0
        self.height_slice = None
        for name, term in sorted(self.groups["actor_obs"].terms.items()):
            width = resolve(term.func)(env, **term.params).shape[-1]
            if name == "height_scan":
                self.height_slice = slice(offset, offset+width)
            offset += width
        if self.height_slice is None:
            raise ValueError("Frozen terrain teacher actor must contain height_scan")

    def action_targets(self, action, default_dof_pos):
        control = self.source.robot_config.control
        if control.clip_actions:
            action = action.clamp(-control.action_clip_value, control.action_clip_value)
        return default_dof_pos+action*self.source.action_scales


    @staticmethod
    def relative_targets(command):
        from holosoma.utils.rotations import yaw_quat, quat_mul, quat_inverse, quat_apply
        ref = command.ref_pos_w[:, None, :]
        robot = command.robot_ref_pos_w[:, None, :]
        delta = yaw_quat(quat_mul(command.robot_ref_quat_w,
            quat_inverse(command.ref_quat_w, w_last=True), w_last=True), w_last=True)
        delta = delta[:, None, :].expand(-1, command.body_pos_w.shape[1], -1)
        command.body_quat_relative_w = quat_mul(delta, command.body_quat_w, w_last=True)
        height = torch.cat((torch.zeros_like(ref[..., :2]), ref[..., 2:]-robot[..., 2:]), -1)
        command.body_pos_relative_w = robot+height+quat_apply(delta, command.body_pos_w-ref, w_last=True)

    def observations(self, env, noise=False, include_noisy_actor=False):
        if noise and include_noisy_actor:
            raise ValueError("Request either noisy groups or clean groups plus noisy actor")
        result = {}
        specs = self.observation_specs if hasattr(self, "observation_specs") else tuple(
            (name, cfg, tuple(sorted(cfg.terms.items()))) for name, cfg in self.groups.items())
        for group, cfg, ordered_terms in specs:
            if cfg.history_length != 1 or not cfg.concatenate:
                raise ValueError("Task adapter supports the frozen one-frame flat teacher interface")
            terms = []
            noisy_terms = []
            for name, term in ordered_terms:
                value = resolve(term.func)(env, **term.params)
                noisy_value = value
                if include_noisy_actor and group == "actor_obs" and cfg.enable_noise and term.noise > 0:
                    noisy_value = value + (2*torch.rand_like(value)-1)*term.noise
                if noise and cfg.enable_noise and term.noise > 0:
                    value = value + (2*torch.rand_like(value)-1)*term.noise
                scale = torch.as_tensor(term.scale, device=value.device)
                value = value*scale
                if include_noisy_actor and group == "actor_obs":
                    noisy_value = noisy_value*scale
                    if term.clip is not None:
                        noisy_value = noisy_value.clamp(*term.clip)
                    noisy_terms.append(noisy_value)
                if term.clip is not None:
                    value = value.clamp(*term.clip)
                terms.append(value)
            obs = torch.cat(terms, -1)
            bound = self.source.observation_manager.cfg.clip_observations
            result[group] = obs.clamp(-bound, bound)
            if noisy_terms:
                result["noisy_actor_obs"] = torch.cat(noisy_terms, -1).clamp(-bound, bound)
        return result


class View:
    def __init__(self, **fields):
        for name, value in fields.items():
            setattr(self, name, value)


class CommandManager:
    def __init__(self, command):
        self.command = command

    def get_state(self, name):
        assert name == "motion_command"
        return self.command


class ReferenceCommand(MotionCommand):
    """Keep PHP robot-state properties; cache read-only reference properties."""
    def __init__(self, template, env, reference):
        self._env = env
        self.motion_cfg = template.motion_cfg
        self.tracked_body_indexes = template.tracked_body_indexes
        self.ref_body_index = template.ref_body_index
        self.reference = reference

    @property
    def joint_pos(self):
        return self.reference["joint_pos"]

    @property
    def joint_vel(self):
        return self.reference["joint_vel"]

    @property
    def body_pos_w(self):
        return self.reference["body_pos_w"]

    @property
    def body_quat_w(self):
        return self.reference["body_quat_w"]

    @property
    def body_lin_vel_w(self):
        return self.reference["body_lin_vel_w"]

    @property
    def body_ang_vel_w(self):
        return self.reference["body_ang_vel_w"]

    @property
    def ref_pos_w(self):
        return self.reference["ref_pos_w"]

    @property
    def ref_quat_w(self):
        return self.reference["ref_quat_w"]


class TensorTask(PhpTaskTerms):
    def __init__(self, env, kinematics, scanner, world_geometry=None):
        super().__init__(env, kinematics, scanner)
        self.world_geometry = world_geometry
        adapter = self
        # Resolve imports and reward dispatch outside the compiled region.
        self.source = adapter.source
        self.gravity = adapter.gravity
        self.kinematics, self.scanner = adapter.kinematics, adapter.scanner
        self.height_slice = adapter.height_slice
        self.command_template = self.source.command_manager.get_state("motion_command")
        self.motion_ends = self.command_template.motion.motion_ends
        self.max_episode_steps = int(self.source.max_episode_length)
        self.device = self.source.device
        tracking = self.source.termination_manager.cfg.terms["bad_tracking"].params
        if list(tracking["body_names_to_track"]) != list(self.command_template.motion_cfg.body_names_to_track):
            raise ValueError("Tracking termination and reference body order must agree")
        self.tracking_ee_indices = [tracking["body_names_to_track"].index(name)
            for name in tracking["bad_motion_body_pos_body_names"]]
        if not self.tracking_ee_indices:
            raise ValueError("Tracking termination requires at least one selected end effector")
        self.termination_thresholds = tuple(float(tracking[name]) for name in
            ("bad_ref_pos_threshold","bad_ref_ori_threshold","bad_motion_body_pos_threshold"))
        if not all(math.isfinite(value) and value > 0 for value in self.termination_thresholds):
            raise ValueError("Tracking termination thresholds must be finite and positive")

        self.groups = {name: View(history_length=group.history_length, concatenate=group.concatenate,
            enable_noise=group.enable_noise, terms={term_name: View(func=resolve(term.func),
                params=term.params, noise=term.noise, scale=term.scale, clip=term.clip)
                for term_name, term in group.terms.items()}) for name, group in adapter.groups.items()}
        self.observation_specs = tuple((name, cfg, tuple(sorted(cfg.terms.items())))
            for name, cfg in self.groups.items())
        manager = self.source.reward_manager
        self.reward_specs = []
        for name, cfg in zip(manager._term_names, manager._term_cfgs):
            instance = manager._term_instances.get(name)
            if name == "undesired_contacts":
                raise ValueError("Reference world-model task must remove undesired_contacts from real and imagined rewards")
            if instance is not None:
                raise TypeError(f"No tensor view for stateful reward {name}")
            self.reward_specs.append((name, cfg, manager._term_funcs[name]))

    @torch.no_grad()
    def reference_sequence(self, frames, origins, horizon):
        shape = (horizon+1, len(frames))
        command = copy.copy(self.command_template)
        command.time_steps = (frames[None]+torch.arange(horizon+1, device=frames.device)[:, None]).flatten()
        command._env = View(simulator=View(scene=View(env_origins=origins.repeat(horizon+1, 1))))
        names = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w",
                 "body_ang_vel_w", "ref_pos_w", "ref_quat_w")
        sequence = {name: value.reshape(*shape, *value.shape[1:]) for name in names
                for value in (getattr(command, name),)}
        sequence["frame"] = command.time_steps.reshape(shape)
        sequence["env_origin"] = origins.unsqueeze(0).expand(horizon+1,-1,-1)
        return sequence

    def _view(self, state, action, previous_action, default, reference,
                   com, relative=None, bodies=None, scan=None):
        if bodies is None:
            bodies = self.kinematics(state, com)
        if scan is None:
            scan = self.scanner(state)
        sim = View(robot_root_states=state, dof_pos=state[:, 13:42], dof_vel=state[:, 42:71],
            hard_dof_pos_limits=self.source.simulator.hard_dof_pos_limits,
            _rigid_body_pos=bodies[0], _rigid_body_rot=bodies[1],
            _rigid_body_vel=bodies[2], _rigid_body_ang_vel=bodies[3],
            scene=View(sensors={"height_scanner": View(data=View(pos_w=scan[0], ray_hits_w=scan[1]))}))
        env = View(num_envs=state.shape[0], device=state.device, simulator=sim, base_quat=state[:, 3:7],
            default_dof_pos=default, action_manager=View(action=action, prev_action=previous_action))
        command = ReferenceCommand(self.command_template, env, reference)
        if relative is None:
            self.relative_targets(command)
        else:
            command.body_pos_relative_w, command.body_quat_relative_w = relative
        env.command_manager = CommandManager(command)
        return env

    def rewards(self, env):
        terms = {}
        total = torch.zeros(env.num_envs, device=env.device)
        for name, cfg, func in self.reward_specs:
            raw = func(env, **cfg.params)
            terms[name] = raw
            total = total+raw*cfg.weight*self.source.dt
        return total, terms

    def observe(self, state, action, default, reference, com, bodies=None, noisy=True):
        env = self._view(state, action, action, default, reference, com, bodies=bodies)
        obs = self.observations(env, include_noisy_actor=noisy)
        command = env.command_manager.command
        return TaskObservation(obs["actor_obs"], obs["critic_obs"], obs.get("noisy_actor_obs", obs["actor_obs"]),
            command.body_pos_relative_w, command.body_quat_relative_w)

    def transition_terms(self, state, action, previous, default, reference, com, relative=None, bodies=None):
        # Rewards and termination have no scan dependency. Reuse a zero-size
        # placeholder instead of issuing another terrain query.
        env = self._view(state, action, previous, default, reference, com, relative, bodies=bodies,
            scan=(state[:, :3], state[:, None, :3]))
        reward, terms = self.rewards(env)
        return TaskTransition(reward, terms)

    def tracking_errors(self, state, reference, com, bodies=None, relative=None):
        """Reference anchor position, vertical-axis tilt, and maximum EE error.

        ``reference`` selects the commanded frame explicitly. By default the
        relative body targets are aligned using this evaluated state, matching
        the reference implementation. For real PHP termination labels, pass
        the cached relative targets captured at that same command frame;
        PHP computes them before advancing the physical simulation.
        """
        from holosoma.utils.rotations import quat_rotate_inverse
        if bodies is None:
            bodies = self.body_state(state,com)
        sim = View(_rigid_body_pos=bodies[0],_rigid_body_rot=bodies[1])
        command = ReferenceCommand(self.command_template,View(simulator=sim),reference)
        if relative is None:
            self.relative_targets(command)
        else:
            command.body_pos_relative_w,command.body_quat_relative_w = relative
        anchor_position = (command.ref_pos_w-command.robot_ref_pos_w).norm(dim=-1)
        gravity = self.gravity.expand(state.shape[0],-1)
        # z of projected -Z gravity is -R[2,2]. Reuse PHP's exact arithmetic
        # so cached-target real labels also agree at the hard threshold.
        reference_gravity = quat_rotate_inverse(command.ref_quat_w,gravity,w_last=True)
        actual_gravity = quat_rotate_inverse(command.robot_ref_quat_w,gravity,w_last=True)
        anchor_tilt = (reference_gravity[:,2]-actual_gravity[:,2]).abs()
        ids = self.tracking_ee_indices
        ee_error = (command.body_pos_relative_w[:,ids]-command.robot_body_pos_w[:,ids]).norm(dim=-1).amax(-1)
        return torch.stack((anchor_position,anchor_tilt,ee_error),-1)


    def terrain(self, state):
        return self.scanner(state)

    def world_terrain(self, state, origins, frames):
        if self.world_geometry is None:
            raise RuntimeError("Reference dynamics requires its matching exact-box geometry asset")
        return self.world_geometry(state,origins,frames)

    def body_state(self, state, com):
        return self.kinematics(state, com)

    def valid_imagination_start(self, frames, horizon):
        allowed = torch.ones_like(frames, dtype=torch.bool)
        for offset in range(horizon+1):
            index = frames+offset
            allowed &= index < len(self.motion_ends)
            allowed &= ~self.motion_ends[index.clamp_max(len(self.motion_ends)-1)]
        return allowed


@torch.no_grad()
def _calibrate_local_kinematics(env, task, com, ids):
    """Check unresolved world-coordinate cases where fp32 can resolve geometry.

    No physics/control tick, command advance, RNG draw or reward is executed.
    Original roots and sensor caches are restored even if calibration fails.
    """
    sim = env.simulator
    original = sim.robot_root_states[:, :].detach().clone()
    sensor = sim.scene.sensors["height_scanner"]
    cache = tuple(value.detach().clone() for value in
        (sensor.data.pos_w,sensor.data.quat_w,sensor.data.ray_hits_w))
    try:
        local = original[ids].clone()
        local[:, :2] = 0.
        sim.robot_root_states[ids] = local
        sim.set_actor_root_state_tensor_robots(ids,sim.robot_root_states)
        sim.sim.forward()
        sim.refresh_sim_tensors()
        state = physical_state(env)[ids]
        predicted = task.body_state(state,com[ids])[0]
        actual = sim._rigid_body_pos[ids]
        error = float((predicted-actual).abs().max())
        local_extent = float(actual[:,:,:2].abs().max())
        if local_extent>10:
            raise RuntimeError("Local-origin FK calibration did not update articulation transforms")
    finally:
        sim.robot_root_states[ids] = original[ids]
        sim.set_actor_root_state_tensor_robots(ids,sim.robot_root_states)
        sim.sim.forward()
        sim.refresh_sim_tensors()
        for target,value in zip((sensor.data.pos_w,sensor.data.quat_w,sensor.data.ray_hits_w),cache):
            target.copy_(value)
    restored = sim.robot_root_states[:, :]
    restore_error = float((restored-original).abs().max())
    if restore_error>1e-6:
        raise RuntimeError(f"FK calibration did not restore original roots exactly: {restore_error}")
    return {"environments":len(ids),"local_position_max_abs_m":error,
        "root_restore_max_abs":restore_error,"physics_ticks_advanced":0,"passed":error<=1e-4}


def build_task(env, output: Path):
    """Construct task-owned heads and run lightweight startup geometry checks.

    Full observation/reward/gradient audits belong in tools.audit; production
    never imports those tools. Startup gates retain 0.1 mm FK / 1 mm heights.
    """
    from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config
    from .geometry import Kinematics, TerrainScanner, BoxTerrain, position_roundoff_bound
    _, urdf = get_urdf_text_from_robot_config(env.robot_config)
    actual_bodies = [env.simulator._robot.body_names[int(i)] for i in env.simulator.body_ids]
    fk = Kinematics(urdf, list(env.dof_names), actual_bodies).to(env.device)
    mesh = env.terrain_manager.get_state("locomotion_terrain").mesh
    sensor = env.simulator.scene.sensors["height_scanner"]
    terrain_layout = terrain_grid_contract(sensor.ray_starts[0])
    scanner = TerrainScanner(torch.as_tensor(mesh.vertices.copy(), dtype=torch.float32, device=env.device),
        torch.as_tensor(mesh.faces.copy(), device=env.device), sensor.ray_starts[0].clone()).to(env.device)
    world_geometry = BoxTerrain.from_metadata(torch.load(output/"world-terrain.pt",map_location="cpu",weights_only=True)).to(env.device)
    if world_geometry.max_boxes != env._supermimic_world_settings["max_boxes"]:
        raise ValueError("Prepared box count differs from the configured world-model interface")
    task = TensorTask(env, fk, scanner, world_geometry)
    env.supermimic_mdp = task
    get_supermimic_mdp(env)
    import hashlib
    env._supermimic_world_interface = {
        "version": 5, "world_model_version": 11,
        "state_dim": 71, "joint_names": list(env.dof_names),
        "body_names": list(env.simulator.body_names), "physical_body_order": list(env.simulator._robot.body_names),
        "physical_joint_order": list(env.simulator._robot.joint_names),
        "quaternion": "xyzw", "velocity_frame": "world", "physical_force_frame": "world",
        "action_semantics": "actual implicit-PD position targets, radians",
        "control_dt": float(env.dt), "physics_dt": float(env.simulator.sim.get_physics_dt()),
        "actor_terrain_layout": terrain_layout,
        "world_terrain": "heading-local exact boxes: center3, rotation6d, full_dimensions3, valid1",
        "max_boxes": world_geometry.max_boxes,
        "world_terrain_dim": world_geometry.max_boxes*13,
        "world_backend": env._supermimic_world_settings["backend"],
        "dynamics_integration": "reference fixed scales; velocity increments plus explicit integration and residuals",
        "termination_errors": ["anchor_position_norm","anchor_vertical_axis_difference","end_effector_max_position_norm"],
        "termination_thresholds": list(task.termination_thresholds),
        "termination_end_effectors": list(env.termination_manager.cfg.terms["bad_tracking"].params["bad_motion_body_pos_body_names"]),
        "termination_head": "learned MLP from normalized errors and their absolute values",
        "termination_label_alignment": "post-control state, same command frame, cached relative body targets",
        "context_fields": ["friction", "joint_calibration_offsets", "torso_com_offset"],
        "context_dim": 33,
        "fixed_physics_sha256": env._supermimic_fixed_physics_digest,
        "urdf_sha256": hashlib.sha256(urdf.encode()).hexdigest(),
        "ray_layout_sha256": hashlib.sha256(sensor.ray_starts[0].detach().cpu().numpy().tobytes()).hexdigest(),
    }
    output.mkdir(parents=True,exist_ok=True)
    state = physical_state(env)
    com = kinematic_com(env, task)
    pos, hits = task.terrain(state)
    sensor_q = sensor.data.quat_w[:, [1,2,3,0]]
    fresh = (sensor.data.pos_w-state[:,:3]).abs().amax(-1)<1e-4
    fresh &= torch.minimum((sensor_q-state[:,3:7]).abs().amax(-1),
        (sensor_q+state[:,3:7]).abs().amax(-1))<1e-5
    if not bool(fresh.any()):
        raise RuntimeError("No fresh startup terrain queries available")
    predicted, actual = hits[fresh,:,2], sensor.data.ray_hits_w[fresh,:,2]
    same_misses = bool((torch.isinf(predicted)==torch.isinf(actual)).all())
    diff = torch.where(torch.isfinite(predicted)&torch.isfinite(actual), (predicted-actual).abs(), 0.)
    height_error = float(diff.max())
    worst_flat = int(diff.argmax())
    worst_env = int(fresh.nonzero().flatten()[worst_flat//diff.shape[1]])
    worst_ray = worst_flat%diff.shape[1]
    height_diagnostic = {"environment":worst_env,"ray":worst_ray,
        "state":state[worst_env,:7].detach().cpu().tolist(),
        "predicted_hit":hits[worst_env,worst_ray].detach().cpu().tolist(),
        "actual_hit":sensor.data.ray_hits_w[worst_env,worst_ray].detach().cpu().tolist(),
        "hit_xy_max_abs_m":float((hits[fresh,:,:2]-sensor.data.ray_hits_w[fresh,:,:2]).abs().max())}
    body_predicted = task.body_state(state,com)[0]
    body_actual = env.simulator._rigid_body_pos
    body_roundoff = position_roundoff_bound(body_predicted,body_actual)
    body_error = float((body_predicted-body_actual).abs().max())
    body_residual = ((body_predicted-body_actual).abs()-body_roundoff).clamp_min(0)
    body_unexplained = float(body_residual.max())
    failing = (body_residual.amax((1,2))>1e-4).nonzero().flatten()
    calibration = _calibrate_local_kinematics(env,task,com,failing) if len(failing) else None
    geometry_passed = body_unexplained<=1e-4 or calibration["passed"]
    report = {"scope":"lightweight startup; full audit is tools.audit", "fresh_queries":int(fresh.sum()),
        "height_max_abs_m":height_error, "height_diagnostic":height_diagnostic, "body_position_max_abs_m":body_error,
        "body_position_fp32_roundoff_bound_m":float(body_roundoff.max()),
        "body_position_unexplained_error_m":body_unexplained,
        "local_origin_calibration":calibration,
        "passed":same_misses and height_error<=.001 and geometry_passed and bool(torch.isfinite(state).all())}
    output.mkdir(parents=True,exist_ok=True)
    (output/"robot.urdf").write_text(urdf)
    mesh.export(output/"terrain.obj")
    torch.save(sensor.ray_starts[0].detach().cpu(),output/"ray-starts.pt")
    (output/"startup-check.json").write_text(json.dumps(report,indent=2)+"\n")
    if not report["passed"]:
        raise RuntimeError(f"Startup task contract checks failed: {report}")
    return task, report
