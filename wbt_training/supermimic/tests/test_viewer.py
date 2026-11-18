"""PPO/WM ghosts are predictions in isolated state and visual-only meshes."""
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from wbt_training.supermimic.tools import viewer
from wbt_training.supermimic.checkpoint import world_model_config
from wbt_training.supermimic.world_model import WorldModel


def test_world_prediction_loads_current_checkpoint_and_reads_nominal_com_from_robot(monkeypatch, tmp_path):
    model = WorldModel(hidden=(16,))
    checkpoint = tmp_path / "last.pt"
    torch.save({"world_model": model.state_dict(), "model_config": world_model_config(model),
                "counters": {"iteration": 32000},
                "training_config": {"data": {"heightmap_resolution": .05, "heightmap_margin": 2.}}}, checkpoint)
    robot = NS(torso_name="torso_link", dof_names=[f"joint_{i}" for i in range(29)],
               init_state=NS(default_joint_angles={f"joint_{i}": .1 for i in range(29)}))
    real = NS(cfg=NS(robot=robot), control_dt=model.dt, default=torch.full((1, 29), .15),
        terrain_mesh=object(), frame_layout=torch.zeros(1, dtype=torch.long),
        command=NS(motion=NS(_body_pos_w=torch.zeros(1, 1, 3)), _root_body_index_in_motion=0),
        model=NS(geom_bodyid=np.array([0, 1]), geom_contype=np.ones(2),
                 geom_conaffinity=np.ones(2), geom_friction=np.array([[1., 0., 0.], [.75, 0., 0.]]),
                 body_ipos=np.array([[0., 0., 0.], [.002, .003, .18]])),
        mj=NS(mj_name2id=lambda *args: 1, mjtObj=NS(mjOBJ_BODY=1)),
        env=NS(simulator=NS(scene=NS(env_origins=torch.zeros(1, 3)))))
    monkeypatch.setattr(viewer, "prediction_copy", lambda selected: object())
    monkeypatch.setattr(viewer, "prepare_heightmap", lambda *args, **kwargs:
        (torch.zeros(1, 41, 41), torch.ones(1, 41, 41, dtype=torch.bool), torch.full((1, 2), -1.)))
    monkeypatch.setattr(viewer, "get_urdf_text_from_robot_config", lambda selected: ("robot.urdf",
        '<robot><link name="torso_link"><inertial><origin xyz=".001 .002 .15"/></inertial></link></robot>'))
    prediction = viewer.WorldPrediction(real, checkpoint)
    assert prediction.iteration == 32000
    torch.testing.assert_close(prediction.context[0, :1], torch.tensor([.75]))
    torch.testing.assert_close(prediction.context[0, 1:30], torch.full((29,), .05))
    torch.testing.assert_close(prediction.context[0, 30:], torch.tensor([.001, .001, .03]))
    for key, expected in model.state_dict().items():
        torch.testing.assert_close(prediction.model.state_dict()[key], expected, atol=0, rtol=0)


def data():
    return NS(qpos=np.zeros(36),qvel=np.zeros(35),ctrl=np.zeros(29),time=0.,
              xpos=np.zeros((3,3)),xquat=np.tile([1.,0.,0.,0.],(3,1)))


def test_prediction_copy_isolates_every_writable_preview_surface(monkeypatch):
    action=torch.full((1,29),.1)
    sensor=NS(data=NS(pos_w=torch.zeros(1,3),ray_hits_w=torch.zeros(1,2,3)))
    env=NS(simulator=NS(scene=NS(env_origins=torch.zeros(1,3),
        sensors={"height_scanner":sensor})),action_manager=NS(action=action,prev_action=action.clone()))
    command=NS(time_steps=torch.tensor([7]),_env=env)
    actor=object()
    real=NS(data=data(),model=object(),mj=NS(MjData=lambda model:data()),action=action,
        env=env,sensor=sensor,command=command,actor=actor)
    preview=viewer.prediction_copy(real)
    preview.data.qpos[:]=2.
    preview.data.qvel[:]=3.
    preview.action.add_(1.)
    preview.command.time_steps.add_(10)
    preview.sensor.data.pos_w.add_(4.)
    preview.sensor.data.ray_hits_w.add_(5.)
    preview.env.action_manager.prev_action.add_(6.)
    assert not real.data.qpos.any() and not real.data.qvel.any()
    torch.testing.assert_close(real.action,torch.full((1,29),.1))
    assert real.command.time_steps.item()==7
    assert not real.sensor.data.pos_w.any() and not real.sensor.data.ray_hits_w.any()
    torch.testing.assert_close(real.env.action_manager.prev_action,torch.full((1,29),.1))
    assert preview.command._env is preview.env and preview.env is not real.env
    assert preview.actor is actor and preview.model is real.model


@pytest.mark.parametrize("available_steps",[32,11])
def test_forecast_uses_closed_loop_wm_and_never_integrates_live_physics(monkeypatch,available_steps):
    state=torch.zeros(1,71);state[:,2]=.8;state[:,6]=1.
    sim=NS(robot_root_states=state[:,:13].clone(),dof_pos=state[:,13:42].clone(),
        dof_vel=state[:,42:71].clone())
    live=data()
    real=NS(data=live,env=NS(simulator=sim),action=torch.zeros(1,29),
        command=NS(time_steps=torch.tensor([3])),end=3+available_steps,model=object())
    preview=NS(data=data(),qids=np.arange(7,36),default=torch.zeros(1,29))
    preview.observation=lambda:{"actor_obs":preview.current_state[:,:1]}
    preview.env=NS(robot_config=NS(control=NS(clip_actions=False)),action_scales=1.)
    real.actor=NS(act_inference=lambda obs:(obs["actor_obs"]*.1+.1).expand(1,29))
    prediction=viewer.WorldPrediction.__new__(viewer.WorldPrediction)
    prediction.preview=preview
    prediction.context=torch.zeros(1,33)
    prediction.origin=torch.zeros(1,3)
    targets=[];frames=[]

    def wm(current,target,terrain,context):
        targets.append(target.clone())
        following=current.clone();following[:,0]+=1.
        following[:,13]+=target[:,0]*.01
        return following

    def geometry(current,origin,frame):
        frames.append(int(frame[0]))
        return torch.zeros(1,2,15,23)

    def set_state(selected,current,frame,previous):
        assert selected is preview
        selected.current_state=current.clone()

    def kinematics(model,selected):
        assert model is real.model and selected is preview.data and selected is not live
        selected.xpos[1]=selected.qpos[:3]
        selected.xquat[1]=selected.qpos[3:7]

    def forbidden_step(*args):
        raise AssertionError("Ghost forecasting must never call mj_step")

    real.mj=NS(mj_kinematics=kinematics,mj_step=forbidden_step)
    prediction.model=wm;prediction.geometry=geometry
    monkeypatch.setattr(viewer,"set_prediction_state",set_state)
    before={"qpos":live.qpos.copy(),"qvel":live.qvel.copy(),"ctrl":live.ctrl.copy(),
        "frame":real.command.time_steps.clone(),"action":real.action.clone(),
        "state":sim.robot_root_states.clone()}
    poses=prediction.forecast(real)
    expected=tuple(k for k in (4,8,12,16,20,24,28,32) if k<=available_steps)
    assert tuple(viewer.GHOST_STEPS)==(4,8,12,16,20,24,28,32)
    assert tuple(poses)==expected
    assert frames==list(range(3,3+available_steps))
    for k in expected:
        assert poses[k][0][1,0]==pytest.approx(k)
        np.testing.assert_array_equal(poses[k][1][1],[1.,0.,0.,0.])
    # The policy sees the previous prediction rather than repeated initial or
    # reference observations; its controls therefore change each future step.
    torch.testing.assert_close(torch.stack(targets)[:,0,0],torch.arange(1,available_steps+1)*.1)
    for name in ("qpos","qvel","ctrl"):
        np.testing.assert_array_equal(getattr(live,name),before[name])
    torch.testing.assert_close(real.command.time_steps,before["frame"])
    torch.testing.assert_close(real.action,before["action"])
    torch.testing.assert_close(sim.robot_root_states,before["state"])
    assert live.time==0.


def test_eight_ghosts_are_visual_only_and_keep_step_order(monkeypatch):
    conversions=types.ModuleType("mjviser.conversions")
    conversions.merge_geoms=lambda model,gids:NS(vertices=np.zeros((3,3)),faces=np.array([[0,1,2]]))
    package=types.ModuleType("mjviser");package.__path__=[]
    package.conversions=conversions
    monkeypatch.setitem(sys.modules,"mjviser",package)
    monkeypatch.setitem(sys.modules,"mjviser.conversions",conversions)
    model=NS(nbody=3,geom_bodyid=np.array([1,1,2,0]),geom_group=np.array([1,3,1,2]),
        geom_rgba=np.ones((4,4)),geom_contype=np.array([0,1,0,1]),geom_conaffinity=np.array([0,1,0,1]))
    before=(model.geom_contype.copy(),model.geom_conaffinity.copy(),model.geom_group.copy())
    handles=[]

    def add_mesh(path,vertices,faces,**kwargs):
        handle=NS(**kwargs);handles.append(handle)
        assert handle.batched_positions.shape==(8,3)
        assert handle.batched_wxyzs.shape==(8,4)
        assert np.asarray(handle.batched_opacities).shape==(8,)
        return handle

    server=NS(scene=NS(add_batched_meshes_simple=add_mesh))
    ghosts=viewer.Ghosts(server,model)
    poses={}
    for k in viewer.GHOST_STEPS:
        positions=np.zeros((3,3));positions[:,0]=k
        poses[k]=(positions,np.tile([1.,0.,0.,0.],(3,1)))
    ghosts.update(poses)
    assert len(handles)==2
    for handle in handles:
        np.testing.assert_array_equal(handle.batched_positions[:,0],viewer.GHOST_STEPS)
    ghosts.update({4:poses[4]})
    for handle in handles:
        assert np.all(handle.batched_positions[1:,2]<-10.)
    for name,expected in zip(("geom_contype","geom_conaffinity","geom_group"),before):
        np.testing.assert_array_equal(getattr(model,name),expected)


def reference_real(base,end):
    """A nonzero case with translated world coordinates and reordered joints."""
    positions=torch.full((80,2,3),-500.)
    quaternions=torch.zeros(80,2,4);quaternions[...,3]=1.
    joints=torch.arange(80)[:,None]*.1+torch.arange(29)[None]*.001
    for frame in range(80):
        positions[frame,1]=torch.tensor([100.+frame*.1,-30.+frame*.03,.8+frame*.002])
        theta=frame*.01
        quaternions[frame,1]=torch.tensor([0.,0.,np.sin(theta),np.cos(theta)])
    requested=[];kinematics=[]

    def joint_pos(frames):
        indices=torch.as_tensor(frames).long()
        requested.extend(indices.flatten().tolist())
        return joints[indices]

    live=data();live.qpos[:]=np.arange(36)*.01;live.qvel[:]=.2;live.ctrl[:]=.3;live.time=7.2
    real=NS(data=live,model=object(),qids=np.arange(7,36)[::-1],offset=np.array([100.,-30.,0.]),
        start=10,end=end,action=torch.ones(1,29),command=NS(time_steps=torch.tensor([base]),
            _root_body_index_in_motion=1,motion=NS(_body_pos_w=positions,
                _body_quat_w=quaternions,get_joint_pos=joint_pos)))

    def forward_kinematics(model,selected):
        assert model is real.model and selected is not live
        kinematics.append((selected,selected.qpos.copy()))
        selected.xpos[1]=selected.qpos[:3]
        selected.xquat[1]=selected.qpos[3:7]

    def forbidden_step(*args):raise AssertionError("Reference ghosts cannot integrate physical dynamics")

    real.mj=NS(MjData=lambda model:data(),mj_kinematics=forward_kinematics,mj_step=forbidden_step)
    return real,requested,kinematics,joints


@pytest.mark.parametrize("base,end",[(14,60),(36,44),(40,44),(41,44)])
def test_reference_ghosts_use_tracking_aligned_frames_offsets_and_joint_mapping_without_live_mutation(base,end):
    real,requested,kinematics,joints=reference_real(base,end)
    before={name:getattr(real.data,name).copy() for name in ("qpos","qvel","ctrl","xpos","xquat")}
    command_frame=real.command.time_steps.clone();action=real.action.clone()
    reference=viewer.ReferenceMotion(real)
    poses=reference.poses(real)
    # PHP uses frame f to judge the post-state reached by its action at f.
    # Thus a k-step WM state aligns with f+k-1, including the last valid frame.
    expected={k:base+k-1 for k in viewer.GHOST_STEPS if base+k-1<end}
    assert tuple(poses)==tuple(expected)
    assert requested==list(expected.values())
    assert len(kinematics)==len(expected)
    for (k,frame),(_,qpos) in zip(expected.items(),kinematics):
        source=real.command.motion
        position=source._body_pos_w[frame,1].numpy()-real.offset
        quaternion=source._body_quat_w[frame,1].numpy()[[3,0,1,2]]
        np.testing.assert_allclose(qpos[:3],position,atol=1e-7)
        np.testing.assert_allclose(qpos[3:7],quaternion,atol=1e-7)
        np.testing.assert_allclose(qpos[real.qids],joints[frame].numpy(),atol=1e-7)
        np.testing.assert_allclose(poses[k][0][1],position,atol=1e-7)
        np.testing.assert_allclose(poses[k][1][1],quaternion,atol=1e-7)
    if kinematics:
        assert len({id(selected) for selected,_ in kinematics})==1
    for name,expected_value in before.items():
        np.testing.assert_array_equal(getattr(real.data,name),expected_value)
    assert real.data.time==7.2
    torch.testing.assert_close(real.command.time_steps,command_frame)
    torch.testing.assert_close(real.action,action)


def test_reference_and_world_ghost_meshes_have_independent_paths_and_colors(monkeypatch):
    conversions=types.ModuleType("mjviser.conversions")
    conversions.merge_geoms=lambda model,gids:NS(vertices=np.zeros((3,3)),faces=np.array([[0,1,2]]))
    package=types.ModuleType("mjviser");package.__path__=[];package.conversions=conversions
    monkeypatch.setitem(sys.modules,"mjviser",package)
    monkeypatch.setitem(sys.modules,"mjviser.conversions",conversions)
    model=NS(nbody=2,geom_bodyid=np.array([1]),geom_group=np.array([1]),geom_rgba=np.ones((1,4)))
    created=[]

    def add_mesh(path,vertices,faces,**kwargs):
        created.append((path,kwargs))
        return NS(**kwargs)

    server=NS(scene=NS(add_batched_meshes_simple=add_mesh))
    viewer.Ghosts(server,model)
    viewer.Ghosts(server,model,path="/reference_motion",color=(55,140,255))
    assert len(created)==2 and created[0][0]!=created[1][0]
    assert created[0][0].startswith("/world_prediction/")
    assert created[1][0].startswith("/reference_motion/")
    assert tuple(created[0][1]["batched_colors"])==(255,145,45)
    assert tuple(created[1][1]["batched_colors"])==(55,140,255)


def test_policy_switch_preserves_both_snapshots_and_updates_shared_preview_actor():
    actor=torch.nn.Linear(3,2)
    with torch.no_grad():actor.weight.fill_(.4);actor.bias.fill_(.1)
    sm={name:value.clone() for name,value in actor.state_dict().items()}
    ppo={name:torch.full_like(value,-.3) for name,value in sm.items()}
    expected_ppo={name:value.clone() for name,value in ppo.items()}
    resets=[]
    real=NS(actor=actor,reset=lambda:resets.append(True))
    preview=NS(actor=actor)
    switcher=viewer.PolicySwitcher(real,ppo)
    assert switcher.name=="SuperMimic" and not resets
    # Caller-owned checkpoint tensors can be reused without changing the
    # switcher's saved policy. Loading PPO must also preserve the SM snapshot.
    for value in ppo.values():value.add_(100.)
    assert switcher.select("SuperMimic") is False and not resets
    assert switcher.select("PPO") is True and len(resets)==1
    for name,value in actor.state_dict().items():
        torch.testing.assert_close(value,expected_ppo[name],atol=0,rtol=0)
    x=torch.ones(4,3)
    torch.testing.assert_close(preview.actor(x),real.actor(x))
    assert switcher.select("SuperMimic") is True and len(resets)==2
    for name,value in actor.state_dict().items():
        torch.testing.assert_close(value,sm[name],atol=0,rtol=0)
    torch.testing.assert_close(preview.actor(x),real.actor(x))
    assert preview.actor is real.actor and switcher.name=="SuperMimic"
    assert switcher.select("SuperMimic") is False and len(resets)==2


@pytest.mark.parametrize("invalid",["unknown","",None])
def test_invalid_policy_selection_cannot_mutate_actor_or_reset_live_state(invalid):
    actor=torch.nn.Linear(3,2)
    before={name:value.clone() for name,value in actor.state_dict().items()}
    resets=[]
    real=NS(actor=actor,reset=lambda:resets.append(True))
    switcher=viewer.PolicySwitcher(real,{name:-value for name,value in before.items()})
    with pytest.raises(ValueError):switcher.select(invalid)
    assert switcher.name=="SuperMimic" and not resets
    for name,value in actor.state_dict().items():
        torch.testing.assert_close(value,before[name],atol=0,rtol=0)


@pytest.mark.parametrize("switch_requested,forecast_error",[(False,False),(True,False),(True,True)])
def test_viewer_defaults_to_sm_pauses_and_queues_policy_changes(monkeypatch,tmp_path,switch_requested,forecast_error):
    class StopViewer(Exception):pass
    labels=[];calls={}
    live=data()
    model=NS(geom_group=np.array([1,2]),geom_contype=np.array([0,1]),
        geom_conaffinity=np.array([0,1]),stat=NS(center=np.zeros(3)))
    sim=NS(robot_root_states=torch.zeros(1,13),dof_pos=torch.zeros(1,29),dof_vel=torch.zeros(1,29))
    real=NS(data=live,model=model,body_ids=[1],env=NS(simulator=sim),steps=0,control_dt=.02,
        action=torch.zeros(1,29),command=NS(time_steps=torch.tensor([7])),mapping_report={})
    real.actor=torch.nn.Linear(1,29)
    sm={name:value.clone() for name,value in real.actor.state_dict().items()}
    ppo={name:torch.full_like(value,.8) for name,value in sm.items()}
    real.step=lambda:pytest.fail("The initial viewer must not advance live physics")
    real.reset=lambda:calls.update(resets=calls.get("resets",0)+1)
    poses={k:(live.xpos.copy(),live.xquat.copy()) for k in viewer.GHOST_STEPS}
    forecasts=[]
    failure=RuntimeError("forecast execution failed")

    def forecast(selected):
        forecasts.append({name:value.clone() for name,value in real.actor.state_dict().items()})
        if forecast_error and len(forecasts)>1:
            raise failure
        return poses

    prediction=NS(iteration=16000, forecast=forecast)

    class GUI:
        def add_dropdown(self,label,*,options,initial_value):
            assert label=="控制教师" and tuple(options)==("SuperMimic","PPO")
            assert initial_value=="SuperMimic"
            handle=NS(value=initial_value)
            handle.on_update=lambda callback:setattr(handle,"callback",callback)
            calls["dropdown"]=handle
            return handle
        def add_button(self,label):
            labels.append(label)
            return NS(on_click=lambda callback:None)

    class Server:
        def __init__(self,**kwargs):self.gui=GUI()
        def stop(self):calls["stopped"]=True

    class Scene:
        def __init__(self,*args,**kwargs):
            self.camera_tracking_enabled=True;calls["scene"]=self
        def create_visualization_gui(self,**kwargs):pass
        def update_from_mjdata(self,selected):assert selected is live

    viser=types.ModuleType("viser");viser.ViserServer=Server
    mjviser=types.ModuleType("mjviser");mjviser.ViserMujocoScene=Scene
    monkeypatch.setitem(sys.modules,"viser",viser)
    monkeypatch.setitem(sys.modules,"mjviser",mjviser)
    monkeypatch.setattr(viewer,"MujocoTeacher",lambda *args,**kwargs:real)
    monkeypatch.setattr(viewer,"WorldPrediction",lambda *args,**kwargs:prediction)
    monkeypatch.setattr(viewer,"ReferenceMotion",lambda *args:NS(poses=lambda selected:poses))
    layers={}

    def ghost_layer(*args,**kwargs):
        updates=[]
        layers[kwargs.get("path","/world_prediction")]=updates
        return NS(update=lambda selected:updates.append(tuple(selected)))

    monkeypatch.setattr(viewer,"Ghosts",ghost_layer)
    monkeypatch.setattr(viewer.torch,"load",lambda *args,**kwargs:{"actor_model_state_dict":ppo})

    def next_frame(duration):
        calls["frames"]=calls.get("frames",0)+1
        if switch_requested and calls["frames"]==1:
            handle=calls["dropdown"]
            handle.value="PPO"
            handle.callback(NS(target=handle))
            # The UI callback only enqueues. Actor mutation/reset/forecasting
            # must wait for the main simulation loop to consume that event.
            assert not calls.get("resets") and len(forecasts)==1
            for name,value in real.actor.state_dict().items():
                torch.testing.assert_close(value,sm[name],atol=0,rtol=0)
            return
        raise StopViewer()

    monkeypatch.setattr(viewer.time,"sleep",next_frame)
    monkeypatch.setattr(sys,"argv",["viewer","--run",str(tmp_path),"--ppo-checkpoint",str(tmp_path/"ppo.pt")])
    with pytest.raises(RuntimeError if forecast_error else StopViewer) as raised:
        viewer.main()
    if forecast_error:
        assert raised.value is failure and calls["stopped"]
        assert calls["frames"]==1 and len(forecasts)==2
        return
    assert labels==["启动 / 暂停策略","重置到参考起点"]
    assert calls["dropdown"].value==("PPO" if switch_requested else "SuperMimic")
    assert len(forecasts)==(2 if switch_requested else 1)
    for name,value in forecasts[-1].items():
        torch.testing.assert_close(value,(ppo if switch_requested else sm)[name],atol=0,rtol=0)
    assert calls.get("resets",0)==int(switch_requested)
    assert set(layers)=={"/world_prediction","/reference_motion"}
    assert len(layers["/world_prediction"])==len(layers["/reference_motion"])==len(forecasts)
    assert not list(tmp_path.iterdir())  # Opening the viewer does not archive reports or predictions.
    assert calls["scene"].camera_tracking_enabled is False and calls["stopped"]
    assert real.command.time_steps.item()==7 and not real.action.any() and live.time==0.
