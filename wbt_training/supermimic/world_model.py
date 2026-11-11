"""Pinned complete reference world model and masked state/termination loss.

StateSpec and the dynamics MLP are adapted from yhx1203/supermimic_parkour,
commit f398519453a25b3f10722626b7356266d8b7f875. Its reproduction core retains
the MIT notices of ETH Zurich / Chong Zhang and Yuxi Liu; its PHP adaptation is
Apache-2.0, Copyright 2026 yhx1203. See reference/ for retained source/licenses.
Changes here: PHP xyzw/world-angular-velocity boundary, actual PD-target input,
local calibration convention and precomputed box features. The complete
dynamics/termination architecture and training objective are retained.
Production code never imports the retained reference implementation.
"""
from __future__ import annotations

import torch
from torch import nn

MODEL_FORMAT_VERSION = 11
CONTEXT_DIM = 33
WORLD_MODEL_BACKEND = "yhx1203-supermimic-parkour-f398519-full-world-model"


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return torch.cat((aw*bv + bw*av + torch.cross(av, bv, dim=-1), aw*bw-(av*bv).sum(-1, keepdim=True)), -1)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    uv = torch.cross(q[..., :3], v, dim=-1)
    return v + 2*(q[..., 3:]*uv + torch.cross(q[..., :3], uv, dim=-1))


def rotation_vector(q: torch.Tensor) -> torch.Tensor:
    q = torch.nn.functional.normalize(q, dim=-1)
    q = torch.where(q[..., 3:] < 0, -q, q)
    norm = q[..., :3].norm(dim=-1, keepdim=True)
    angle = 2*torch.atan2(norm, q[..., 3:])
    # sinc gives the analytic limit at the identity without 0/0 gradients.
    return q[..., :3] * (2 / torch.sinc(angle / (2*torch.pi)))


def vector_quat(v: torch.Tensor) -> torch.Tensor:
    angle = v.norm(dim=-1, keepdim=True)
    return torch.cat((v*(.5*torch.sinc(angle/(2*torch.pi))), torch.cos(angle/2)), -1)


def state_delta(state: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    q_inv = quat_conjugate(state[..., 3:7])
    return torch.cat((
        quat_rotate(q_inv, nxt[..., :3]-state[..., :3]),
        rotation_vector(quat_mul(q_inv, nxt[..., 3:7])),
        quat_rotate(q_inv, nxt[..., 7:10]-state[..., 7:10]),
        quat_rotate(q_inv, nxt[..., 10:13]-state[..., 10:13]),
        nxt[..., 13:]-state[..., 13:],
    ), -1)


def integrate(state: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    q = state[..., 3:7]
    return torch.cat((
        state[..., :3] + quat_rotate(q, delta[..., :3]),
        torch.nn.functional.normalize(quat_mul(q, vector_quat(delta[..., 3:6])), dim=-1),
        state[..., 7:10] + quat_rotate(q, delta[..., 6:9]),
        state[..., 10:13] + quat_rotate(q, delta[..., 9:12]),
        state[..., 13:] + delta[..., 12:],
    ), -1)


def normalize_context(context: torch.Tensor) -> torch.Tensor:
    """Local calibration b equals minus the reference encoder bias xi."""
    if context.shape[-1] != CONTEXT_DIM:
        raise ValueError("Expected context33: friction, local calibration29, torso COM3")
    return torch.cat(((context[..., :1]-.75)/.45, -context[..., 1:30]/.01,
                      context[..., 30:33]/.05), -1)


# The public quaternion helpers above retain PHP's xyzw convention. These
# private helpers implement the reference StateSpec's wxyz boundary explicitly.
def _wxyz_normalize(q):
    return q/q.norm(dim=-1,keepdim=True).clamp_min(1e-8)


def _wxyz_conjugate(q):
    return torch.cat((q[..., :1],-q[..., 1:]),-1)


def _wxyz_mul(a,b):
    return torch.cat((a[..., :1]*b[..., :1]-(a[..., 1:]*b[..., 1:]).sum(-1,keepdim=True),
        a[..., :1]*b[..., 1:]+b[..., :1]*a[..., 1:]+torch.cross(a[..., 1:],b[..., 1:],dim=-1)),-1)


def _wxyz_apply(q,v):
    uv=torch.cross(q[..., 1:],v,dim=-1)
    return v+2*(q[..., :1]*uv+torch.cross(q[..., 1:],uv,dim=-1))


def _wxyz_heading(q):
    w,x,y,z=q.unbind(-1)
    yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    half=yaw*.5
    zero=torch.zeros_like(half)
    return torch.stack((torch.cos(half),zero,zero,torch.sin(half)),-1)


def _wxyz_rot6d(q):
    # Match matrix_from_quat: non-unit roundoff does not alter the rotation.
    w,x,y,z=q.unbind(-1)
    two=2/q.square().sum(-1).clamp_min(1e-16)
    return torch.stack((1-two*(y*y+z*z),two*(x*y-w*z),
        two*(x*y+w*z),1-two*(x*x+z*z),
        two*(x*z-w*y),two*(y*z+w*x)),-1)


def _wxyz_exp(v):
    angle_sq=v.square().sum(-1,keepdim=True)
    angle=torch.sqrt(angle_sq.clamp_min(1e-30));half=.5*angle;small=angle<1e-4
    k=torch.where(small,.5-angle_sq/48,torch.sin(half)/angle)
    w=torch.where(small,1-angle_sq/8,torch.cos(half))
    return torch.cat((w,v*k),-1)


def _wxyz_log(q):
    q=torch.where(q[..., :1]<0,-q,q)
    w,xyz=q[..., :1],q[..., 1:]
    norm=xyz.norm(dim=-1,keepdim=True);angle=2*torch.atan2(norm,w);small=norm<1e-6
    k=torch.where(small,2+angle.square()/12,angle/torch.where(small,torch.ones_like(norm),norm))
    return xyz*k


def to_reference_state(state):
    """PHP [p,xyzw,v_world,w_world,q,qd] -> reference MuJoCo layout."""
    if state.shape[-1] != 71:
        raise ValueError("Expected PHP state71")
    q=_wxyz_normalize(torch.cat((state[...,6:7],state[...,3:6]),-1))
    # The reference matrix -> quaternion adapter chooses the positive cover.
    q=torch.where(q[..., :1]<0,-q,q)
    body_omega=_wxyz_apply(_wxyz_conjugate(q),state[...,10:13])
    return torch.cat((state[...,:3],q,state[...,13:42],state[...,7:10],body_omega,state[...,42:]),-1)


def from_reference_state(state):
    p,q,joints,velocity,omega,joint_velocity=ReferenceStateSpec.split(state)
    q=_wxyz_normalize(q);q=torch.where(q[..., :1]<0,-q,q)
    return torch.cat((p,q[...,1:],q[...,:1],velocity,_wxyz_apply(q,omega),joints,joint_velocity),-1)


class ReferenceStateSpec(nn.Module):
    """Fixed-scale StateSpec, copied algebraically from the pinned reference."""
    def __init__(self,dt=.02):
        super().__init__()
        if not isinstance(dt,(int,float)) or not 0<float(dt)<1:
            raise ValueError("World-model dt must be a positive control interval below one second")
        self.dt=float(dt)
        def repeat(scales,sizes):
            return torch.cat([torch.full((n,),float(scale)) for scale,n in zip(scales,sizes)])
        self.register_buffer("err_scale",repeat((.05,.1,.5,1.,.1,2.),(3,3,3,3,29,29)))
        self.register_buffer("out_scale",repeat((.3,.5,2.,.01,.02,.02),(3,3,29,3,3,29)))
        self.register_buffer("in_scale",repeat((1.,1.,1.,2.,1.,5.),(1,6,3,3,29,29)))
        self.register_buffer("xi_offset",torch.tensor([.75]+[0.]*32))
        self.register_buffer("xi_scale",torch.tensor([.45]+[.01]*29+[.05]*3))

    @staticmethod
    def split(s):
        return s[...,:3],s[...,3:7],s[...,7:36],s[...,36:39],s[...,39:42],s[...,42:]

    def canonical(self,s):
        p,q,joints,velocity,omega,joint_velocity=self.split(s)
        q=_wxyz_normalize(q);heading=_wxyz_heading(q)
        local=_wxyz_mul(_wxyz_conjugate(heading),q)
        local=torch.where(local[...,:1]<0,-local,local)
        return torch.cat((p[...,2:3],_wxyz_rot6d(local),
            _wxyz_apply(_wxyz_conjugate(heading),velocity),omega,joints,joint_velocity),-1)/self.in_scale

    def integrate(self,s,output):
        d=output*self.out_scale
        dv,dw,dqd,dp,dtheta,dq=d[...,:3],d[...,3:6],d[...,6:35],d[...,35:38],d[...,38:41],d[...,41:]
        p,q,joints,velocity,omega,joint_velocity=self.split(s)
        q=_wxyz_normalize(q);heading=_wxyz_heading(q)
        velocity=velocity+_wxyz_apply(heading,dv)
        omega=omega+dw;joint_velocity=joint_velocity+dqd
        p=p+self.dt*velocity+_wxyz_apply(heading,dp)
        q=_wxyz_normalize(_wxyz_mul(q,_wxyz_exp(self.dt*omega+dtheta)))
        joints=joints+self.dt*joint_velocity+dq
        return torch.cat((p,q,joints,velocity,omega,joint_velocity),-1)

    def physical_error(self,predicted,target):
        p1,q1,j1,v1,w1,jv1=self.split(predicted)
        p2,q2,j2,v2,w2,jv2=self.split(target)
        q1,q2=_wxyz_normalize(q1),_wxyz_normalize(q2)
        rotation=_wxyz_log(_wxyz_mul(_wxyz_conjugate(q2),q1))
        return torch.cat((p1-p2,rotation,v1-v2,w1-w2,j1-j2,jv1-jv2),-1)

    def error_vector(self,predicted,target):
        return self.physical_error(predicted,target)/self.err_scale


class MLP(nn.Module):
    """Original SiLU MLP, including its zero-initialized dynamics output."""
    def __init__(self,input_dim,hidden,output_dim,*,zero_last=False):
        super().__init__()
        layers=[]
        for width in hidden:
            layers.extend((nn.Linear(input_dim,width),nn.SiLU()))
            input_dim=width
        layers.append(nn.Linear(input_dim,output_dim))
        if zero_last:
            nn.init.zeros_(layers[-1].weight);nn.init.zeros_(layers[-1].bias)
        self.net=nn.Sequential(*layers)

    def forward(self,x):
        return self.net(x)


class DynamicsMLP(nn.Module):
    def __init__(self,terrain_dim,hidden):
        super().__init__()
        self.mlp=MLP(71+29+33+terrain_dim,hidden,70,zero_last=True)

    def forward(self,features):
        return self.mlp(features)


class WorldModel(nn.Module):
    def __init__(self,state_dim:int,action_dim:int,terrain_dim:int,context_dim:int,
                 hidden=(2048,2048,2048),*,dt=.02,nominal_dof_pos=None,action_scales=1.,
                 backend=WORLD_MODEL_BACKEND,termination_thresholds=(.5,.8,.5)):
        super().__init__()
        if state_dim!=71 or action_dim!=29 or context_dim!=CONTEXT_DIM:
            raise ValueError("Reference world model requires state71/action29/context33")
        if not isinstance(terrain_dim,int) or terrain_dim<0 or terrain_dim%13:
            raise ValueError("World terrain must contain 13 heading-local features per box")
        if backend!=WORLD_MODEL_BACKEND:
            raise ValueError("The complete pinned reference world-model backend is required")
        nominal=torch.zeros(29) if nominal_dof_pos is None else torch.as_tensor(nominal_dof_pos,dtype=torch.float32)
        if nominal.shape!=(29,) or not bool(torch.isfinite(nominal).all()):
            raise ValueError("nominal_dof_pos must contain 29 finite joint positions")
        scales=torch.as_tensor(action_scales,dtype=torch.float32)
        if scales.numel()==1:scales=scales.expand(29).clone()
        if scales.shape!=(29,) or not bool(torch.isfinite(scales).all()) or bool((scales<=0).any()):
            raise ValueError("action_scales must contain 29 positive finite scales")
        thresholds=torch.as_tensor(termination_thresholds,dtype=torch.float32)
        if thresholds.shape!=(3,) or not bool(torch.isfinite(thresholds).all()) or bool((thresholds<=0).any()):
            raise ValueError("termination_thresholds must contain three positive finite values")
        self.terrain_dim=terrain_dim;self.max_boxes=terrain_dim//13
        self.backend=backend;self.delta_dim=70;self.spec=ReferenceStateSpec(dt)
        self.register_buffer("nominal_dof_pos",nominal.clone())
        self.register_buffer("action_scales",scales.clone())
        self.register_buffer("term_scale",1/thresholds)
        self.model_config={"state_dim":state_dim,"action_dim":action_dim,"terrain_dim":terrain_dim,
            "context_dim":context_dim,"hidden":list(hidden),"dt":float(dt),
            "nominal_dof_pos":nominal.tolist(),"action_scales":scales.tolist(),
            "backend":backend,"termination_thresholds":[float(x) for x in termination_thresholds]}
        # Keep the reference parameter layout, not only its layer dimensions.
        self.dynamics=DynamicsMLP(terrain_dim,hidden)
        self.term_head=MLP(6,(64,64),1)
        self.register_buffer("format_version",torch.tensor(MODEL_FORMAT_VERSION))
        self._network_forward=None;self._term_forward=None;self.use_bf16=False

    @property
    def net(self):
        return self.dynamics.mlp.net

    @property
    def network(self):
        """Compatibility name for existing weight diagnostics, not another net."""
        return self.net

    def load_state_dict(self,state_dict,strict=True,assign=False):
        version=state_dict.get("format_version")
        if not isinstance(version,torch.Tensor) or version.numel()!=1 or version.item()!=MODEL_FORMAT_VERSION:
            raise ValueError("World-model format 11 (complete reference dynamics and termination head) required; legacy weights must be retrained")
        return super().load_state_dict(state_dict,strict=strict,assign=assign)

    def features(self,state,applied_targets,terrain,context):
        if applied_targets.shape[-1]!=29 or terrain.shape[-1]!=self.terrain_dim or context.shape[-1]!=33:
            raise ValueError("Expected actual PD targets29, configured heading-local boxes and context33")
        action=(applied_targets-(self.nominal_dof_pos+context[...,1:30]))/self.action_scales
        return torch.cat((self.spec.canonical(to_reference_state(state)),action,normalize_context(context),terrain),-1)

    def inputs(self,state,applied_targets,terrain,context):
        return self.features(state,applied_targets,terrain,context)

    def forward(self,state,action,terrain,context):
        reference_state=to_reference_state(state)
        with torch.autocast(state.device.type,dtype=torch.bfloat16,enabled=self.use_bf16 and state.is_cuda):
            features=self.inputs(state,action,terrain,context)
            output=self.dynamics.mlp(features) if self._network_forward is None else self._network_forward(features)
        return from_reference_state(self.spec.integrate(reference_state,output.float()))

    def step(self,state,action,terrain,context):
        return self(state,action,terrain,context)

    def termination_logits(self,errors):
        """Original head: raw errors[...,3] (or a tuple of three tensors) -> logits."""
        if isinstance(errors,(tuple,list)):
            errors=torch.stack(errors,-1)
        if errors.shape[-1]!=3:
            raise ValueError("Expected anchor position, anchor tilt and max-EE tracking errors")
        x=errors*self.term_scale
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=self.use_bf16 and x.is_cuda):
            values=torch.cat((x,x.abs()),-1)
            logits=self.term_head(values) if self._term_forward is None else self._term_forward(values)
        return logits.float().squeeze(-1)

    def physical_state_error(self,predicted,target):
        return self.spec.physical_error(to_reference_state(predicted),to_reference_state(target))

    def state_error(self,predicted,target):
        """Original normalized reference error [...,70]."""
        return self.spec.error_vector(to_reference_state(predicted),to_reference_state(target))

    def enable_acceleration(self,compile_model=True,bf16=True):
        self.use_bf16=bf16
        if compile_model:
            options={"triton.cudagraphs":False}
            self._network_forward=torch.compile(self.dynamics.mlp.forward,fullgraph=True,dynamic=False,options=options)
            self._term_forward=torch.compile(self.term_head.forward,fullgraph=True,dynamic=False,options=options)

def model_context(current):
    context = current["context"]
    if context.shape[-1] != CONTEXT_DIM:
        raise ValueError("Expected 33D physical context")
    return context


def select_fields(batch,prefix):
    return {name[len(prefix):]:value for name,value in batch.items() if name.startswith(prefix)}


def prepare_world_batch(task,com,batch):
    """Fetch immutable PHP references outside compiled autoregressive fitting.

    PHP computes post-state reward/termination before advancing the command.
    Thus references and cached relative targets use the recorded current frame,
    matching its next/terminated label, rather than mechanically adding one.
    """
    if com is None:
        raise ValueError("World fitting requires the physical per-environment COM table")
    frames=batch["current/frame"]
    origins=batch["current/env_origin"]
    if frames.ndim!=2 or origins.shape!=(*frames.shape,3):
        raise ValueError("Expected world windows [batch,time] and origins [batch,time,3]")
    references=task.reference_sequence(frames.flatten(),origins.reshape(-1,3),0)
    batch["references"]={name:value[0].reshape(*frames.shape,*value.shape[2:])
        for name,value in references.items()}
    batch["com_offsets"]=com[batch["env_id"].long()]
    return batch


@torch.no_grad()
def validate_world(model,task,replay,horizon=8,batch_size=128,com=None):
    batch=replay.sample(batch_size,horizon,partition="validation",device=next(model.parameters()).device)
    prepare_world_batch(task,com,batch)
    current,following=select_fields(batch,"current/"),select_fields(batch,"next/")
    initial=current["state"][:,0];prediction=initial
    bces=[];probabilities=[];labels=[]
    for step in range(horizon):
        terrain=task.world_terrain(prediction,current["env_origin"][:,step],current["frame"][:,step])
        prediction=model(prediction,following["controller/joint_control/_applied_position_targets"][:,step],
            terrain,current["context"][:,step])
        reference={name:value[:,step] for name,value in batch["references"].items()}
        relative=(current["relative_body_target_pos"][:,step],current["relative_body_target_quat"][:,step])
        errors=task.tracking_errors(prediction,reference,batch["com_offsets"],relative=relative)
        logits=model.termination_logits(errors)
        label=following["terminated"][:,step].float()
        bces.append(torch.nn.functional.binary_cross_entropy_with_logits(logits,label,reduction="none"))
        probabilities.append(torch.sigmoid(logits));labels.append(label)
    target=following["state"][:,-1]
    error=model.state_error(prediction,target).square().mean()
    baseline=model.state_error(initial,target).square().mean()
    return {"normalized_error":float(error),"zero_delta_error":float(baseline),
        "improvement":float(1-error/baseline.clamp_min(1e-8)),
        "root_rmse_m":float((prediction[:,:3]-target[:,:3]).square().mean().sqrt()),
        "termination_bce":float(torch.stack(bces).mean()),
        "predicted_failure_probability_mean":float(torch.stack(probabilities).mean()),
        "true_failure_rate":float(torch.stack(labels).mean()),
        "root_rotation_error_rad":float(model.physical_state_error(prediction,target)[:,3:6].norm(dim=-1).mean())}


WORLD_KEYS={"current/state","current/context","current/frame","current/env_origin",
    "current/relative_body_target_pos","current/relative_body_target_quat",
    "next/state","next/terminated","next/frame",
    "next/controller/joint_control/_applied_position_targets"}


def masked_world_loss(model,task,batch):
    """Original sum70 state error + learned failure BCE, averaged over validity.

    The PHP task adapter supplies errors at its actual reward-time reference.
    No detach separates predicted tracking errors from the dynamics: the BCE
    gradient trains the complete reference world model just as upstream does.
    """
    current,following=select_fields(batch,"current/"),select_fields(batch,"next/")
    actions=following["controller/joint_control/_applied_position_targets"]
    predicted=current["state"][:,0]
    last_action,last_context=actions[:,0],current["context"][:,0]
    last_origin,last_frame=current["env_origin"][:,0],current["frame"][:,0]
    losses=[]
    for step in range(actions.shape[1]):
        live=batch["mask"][:,step].bool()
        action=torch.where(live[:,None],actions[:,step],last_action)
        context=torch.where(live[:,None],current["context"][:,step],last_context)
        origin=torch.where(live[:,None],current["env_origin"][:,step],last_origin)
        frame=torch.where(live,current["frame"][:,step],last_frame)
        terrain=task.world_terrain(predicted,origin,frame)
        prediction=model(predicted,action,terrain,context)
        reference={name:value[:,step] for name,value in batch["references"].items()}
        relative=(current["relative_body_target_pos"][:,step],current["relative_body_target_quat"][:,step])
        errors=task.tracking_errors(prediction,reference,batch["com_offsets"],relative=relative)
        logits=model.termination_logits(errors)
        state_error=model.state_error(prediction,following["state"][:,step]).square().sum(-1)
        bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,following["terminated"][:,step].float(),reduction="none")
        losses.append(torch.where(live,state_error+bce,0.))
        predicted=torch.where(live[:,None],prediction,predicted.detach())
        last_action,last_context=action,context
        last_origin,last_frame=origin,frame
    return torch.stack(losses).sum()/batch["mask"].sum().clamp_min(1)
