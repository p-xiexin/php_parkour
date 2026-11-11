from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
import torch

from wbt_training.supermimic.environment import (
    compact_context_config,compact_fixed_physics_digest,compact_friction_startup,physical_context33,
)


def context_fixture():
    n=3
    names=[f"joint_{i}" for i in reversed(range(29))]
    pose={name:(i-14)*.02 for i,name in enumerate(names)}
    nominal=torch.tensor([pose[name] for name in names])
    calibration=torch.stack((torch.linspace(-.01,.01,29),torch.zeros(29),torch.linspace(.01,-.01,29)))
    mu=torch.tensor([[.3],[.75],[1.2]])
    material=torch.zeros(n,4,3);material[...,:2]=mu[:,None]
    base=torch.zeros(n,3,7);base[...,6]=1.;base[:,1,0]=.012
    actual=base.clone();offset=torch.tensor([[.02,-.04,.03],[0.,0.,0.],[-.02,.04,-.03]])
    actual[:,1,:3]+=offset
    data=NS(joint_stiffness=torch.arange(29.)[None].expand(n,-1)+1,
            joint_damping=torch.arange(29.)[None].expand(n,-1)*.1+.1,
            joint_armature=torch.full((n,29),.01),
            joint_effort_limits=torch.full((n,29),88.),joint_vel_limits=torch.full((n,29),32.),
            joint_pos_limits=torch.tensor([-2.,2.])[None,None].expand(n,29,2).clone(),
            joint_friction_coeff=torch.full((n,29),.01),
            joint_dynamic_friction_coeff=torch.full((n,29),.02),
            joint_viscous_friction_coeff=torch.full((n,29),.03))
    view=NS(**{method:(lambda field=field:getattr(data,field)) for field,method in (
        ('joint_stiffness','get_dof_stiffnesses'),('joint_damping','get_dof_dampings'),
        ('joint_armature','get_dof_armatures'),('joint_effort_limits','get_dof_max_forces'),
        ('joint_vel_limits','get_dof_max_velocities'),('joint_pos_limits','get_dof_limits'))})
    view.get_dof_friction_properties=lambda:torch.stack((data.joint_friction_coeff,
        data.joint_dynamic_friction_coeff,data.joint_viscous_friction_coeff),-1)
    spawn=NS(articulation_props={'enabled_self_collisions':True,'solver_position_iteration_count':8},
             rigid_props={'linear_damping':0.,'angular_damping':0.},collision_props=None,mass_props=None)
    resolved=NS(dt=.002,gravity=(0.,0.,-9.81),
        physx={'solver_type':1,'max_position_iteration_count':8,'max_velocity_iteration_count':4},
        physics_material={'static_friction':1.,'dynamic_friction':1.,'restitution':0.})
    sim=NS(default_coms=base,_robot=NS(body_names=['pelvis','torso_link','foot'],data=data,
        root_physx_view=view,cfg=NS(spawn=spawn)),sim=NS(cfg=resolved))
    ground=NS(static_friction=1.,dynamic_friction=1.,restitution=0.,mesh_type='load_obj',obj_file_path='flat.obj')
    env=NS(num_envs=n,device='cpu',simulator=sim,dof_names=names,default_dof_pos=nominal[None]+calibration,
           terrain_manager=NS(get_state=lambda _:ground),
           robot_config=NS(torso_name='torso_link',init_state=NS(default_joint_angles=pose),
               asset=NS(link_physics=None),control=NS(control_mode='implicit_position_target')))
    physical={'mass':torch.tensor([[1.,2.,3.]]).expand(n,-1).clone(),
              'inertia':torch.eye(3).flatten()[None,None].expand(n,3,-1).clone(),
              'com':actual,'material':material}
    return env,physical,mu,calibration,offset


def test_context_order_is_mu_then_config_joint_offsets_then_actual_torso_delta():
    env,physical,mu,calibration,offset=context_fixture()
    actual=physical_context33(env,physical)
    assert actual.shape==(3,33)
    torch.testing.assert_close(actual[:,:1],mu)
    torch.testing.assert_close(actual[:,1:30],calibration)
    torch.testing.assert_close(actual[:,30:],offset)


@pytest.mark.parametrize('fault',['static_dynamic','per_shape','restitution','mass','inertia','non_torso_com',
                                 'torso_orientation','calibration','com_range','stiffness','damping','delay'])
def test_unrepresented_or_out_of_reference_physics_fails_loudly(fault):
    env,p,*_=context_fixture()
    if fault=='static_dynamic':p['material'][0,0,1]+=.1
    elif fault=='per_shape':p['material'][0,1,:2]+=.1
    elif fault=='restitution':p['material'][0,0,2]=.2
    elif fault=='mass':p['mass'][1,0]+=.1
    elif fault=='inertia':p['inertia'][1,0,0]+=.1
    elif fault=='non_torso_com':p['com'][1,0,0]+=.01
    elif fault=='torso_orientation':p['com'][1,1,3]+=.01
    elif fault=='calibration':env.default_dof_pos[1,3]+=.05
    elif fault=='com_range':p['com'][1,1,1]+=.1
    elif fault=='stiffness':env.simulator._robot.data.joint_stiffness=env.simulator._robot.data.joint_stiffness.clone();env.simulator._robot.data.joint_stiffness[1,0]+=.1
    elif fault=='damping':env.simulator._robot.data.joint_damping=env.simulator._robot.data.joint_damping.clone();env.simulator._robot.data.joint_damping[1,0]+=.1
    elif fault=='delay':env._randomize_ctrl_delay=True
    with pytest.raises(ValueError,match='context33'):physical_context33(env,p)


@pytest.mark.parametrize('field',['calibration','torso_com'])
def test_nonfinite_calibration_or_torso_com_cannot_bypass_range_checks(field):
    env,p,*_=context_fixture()
    if field=='calibration':env.default_dof_pos[0,0]=float('nan')
    else:p['com'][0,1,0]=float('nan')
    with pytest.raises(ValueError,match='context33 requires finite'):physical_context33(env,p)


def test_fixed_physics_digest_ignores_encoded_draws_but_detects_fixed_mass_change():
    env,p,*_=context_fixture();before=compact_fixed_physics_digest(env,p)
    p['material'][...,:2]=.5;p['com'][:,1,:3]+=.001;env.default_dof_pos+=.001
    assert compact_fixed_physics_digest(env,p)==before
    p['mass'][0,0]+=.01
    assert compact_fixed_physics_digest(env,p)!=before


@pytest.mark.parametrize('field',['joint_armature','joint_effort_limits','joint_vel_limits','joint_pos_limits',
                                  'joint_friction_coeff','joint_dynamic_friction_coeff','joint_viscous_friction_coeff'])
def test_fixed_physics_digest_detects_actual_dof_parameters_and_rejects_per_env_variation(field):
    env,p,*_=context_fixture();before=compact_fixed_physics_digest(env,p)
    values=getattr(env.simulator._robot.data,field)
    values.add_(.001)
    assert compact_fixed_physics_digest(env,p)!=before
    values[1,0]+=.001
    with pytest.raises(ValueError,match='varying fixed physics'):compact_fixed_physics_digest(env,p)


def test_fixed_physics_digest_uses_physx_values_over_stale_articulation_buffers():
    env,p,*_=context_fixture();before=compact_fixed_physics_digest(env,p)
    actual=env.simulator._robot.data.joint_armature+.01
    env.simulator._robot.root_physx_view.get_dof_armatures=lambda:actual
    assert compact_fixed_physics_digest(env,p)!=before


def test_fixed_physics_digest_isaaclab_buffer_fallback_matches_actual_physx_values():
    env,p,*_=context_fixture();before=compact_fixed_physics_digest(env,p)
    # ISAAC 4 exposes one static-friction getter; newer versions expose a
    # three-channel properties getter. IsaacLab supplies the remaining buffers.
    view=env.simulator._robot.root_physx_view
    view.get_dof_friction_coefficients=lambda:env.simulator._robot.data.joint_friction_coeff
    del view.get_dof_friction_properties
    assert compact_fixed_physics_digest(env,p)==before
    for method in ['get_dof_stiffnesses','get_dof_dampings','get_dof_armatures',
                   'get_dof_max_forces','get_dof_max_velocities','get_dof_limits']:
        delattr(view,method)
    assert compact_fixed_physics_digest(env,p)==before


@pytest.mark.parametrize('field',['static_friction','dynamic_friction','restitution'])
def test_fixed_physics_digest_detects_ground_material_changes(field):
    env,p,*_=context_fixture();before=compact_fixed_physics_digest(env,p)
    ground=env.terrain_manager.get_state('locomotion_terrain')
    setattr(ground,field,getattr(ground,field)+.1)
    assert compact_fixed_physics_digest(env,p)!=before


@pytest.mark.parametrize('change',['gravity','solver','link_rigid','link_collision','articulation','robot_material'])
def test_fixed_physics_digest_detects_resolved_solver_and_link_configuration(change):
    env,p,*_=context_fixture();before=compact_fixed_physics_digest(env,p)
    sim=env.simulator
    if change=='gravity':sim.sim.cfg.gravity=(0.,0.,-5.)
    elif change=='solver':sim.sim.cfg.physx['max_position_iteration_count']=12
    elif change=='link_rigid':sim._robot.cfg.spawn.rigid_props['angular_damping']=.1
    elif change=='link_collision':sim._robot.cfg.spawn.collision_props={'contact_offset':.01}
    elif change=='articulation':sim._robot.cfg.spawn.articulation_props['enabled_self_collisions']=False
    elif change=='robot_material':env.robot_config.asset.link_physics={'isaacsim':{'friction_combine_mode':'average'}}
    assert compact_fixed_physics_digest(env,p)!=before


def test_fixed_physics_digest_is_stable_across_teachers_layouts_seed_and_rendering():
    env,p,*_=context_fixture();before=compact_fixed_physics_digest(env,p)
    # These vary in a five-teacher course, but none changes the shared dynamics
    # conditioned on the current state, scan and context33.
    env.training_config=NS(seed=17,name='supermimic-low-step',registry_name='different-motion',num_envs=4096)
    env.simulator.sim.cfg.device='cuda:1'
    env.simulator.sim.cfg.render_interval=10
    env.simulator.sim.cfg.enable_scene_query_support=True
    env.terrain_manager.get_state('locomotion_terrain').obj_file_path='step.obj'
    env.simulator._robot.cfg.spawn.usd_path='per-process-generated-cache/robot.usd'
    env.simulator.sim.cfg.physx=dict(reversed(list(env.simulator.sim.cfg.physx.items())))
    assert compact_fixed_physics_digest(env,p)==before
    # Changing the actual number of simulator instances also preserves the
    # hash: all unrepresented physical values remain shared across instances.
    for field,value in vars(env.simulator._robot.data).items():
        setattr(env.simulator._robot.data,field,value.repeat_interleave(2,dim=0))
    env.simulator.default_coms=env.simulator.default_coms.repeat_interleave(2,dim=0)
    env.default_dof_pos=env.default_dof_pos.repeat_interleave(2,dim=0)
    env.num_envs*=2
    p={field:value.repeat_interleave(2,dim=0) for field,value in p.items()}
    assert compact_fixed_physics_digest(env,p)==before


def test_scalar_friction_writer_sets_all_shapes_and_both_channels_once():
    values=torch.zeros(3,4,3);values[...,2]=.7;written=[]
    view=NS(get_material_properties=lambda:values,
            set_material_properties=lambda array,ids:written.append((array,ids)))
    env=NS(num_envs=3,simulator=NS(_robot=NS(root_physx_view=view)))
    sampler=NS(draw=lambda spec,env_ids,device:torch.tensor([.3,.75,1.2])[env_ids])
    compact_friction_startup(env,sampler=sampler)
    array,ids=written[0]
    assert ids.dtype==torch.int32
    torch.testing.assert_close(array[:,:,0],torch.tensor([.3,.75,1.2])[:,None].expand(-1,4))
    torch.testing.assert_close(array[:,:,1],array[:,:,0])
    assert torch.count_nonzero(array[:,:,2])==0
    torch.testing.assert_close(values[:,:,2],torch.full((3,4),.7))


@dataclass
class Term:
    func:str
    params:dict


@dataclass
class Randomization:
    setup_terms:dict
    reset_terms:dict


@dataclass
class Config:
    randomization:Randomization


def test_compact_randomization_is_a_config_copy_and_has_no_ankle_or_shape_draws():
    names=['randomize_robot_rigid_body_material_startup','setup_dof_pos_bias','actuator_randomizer_state',
           'setup_action_delay_buffers','randomize_base_com_startup','push_randomizer_state']
    setup={name:Term('original:'+name,{'enabled':True}) for name in names}
    setup['setup_dof_pos_bias'].params['dof_pos_bias_additive_overrides']={'ankle':[-.05,.05]}
    original=Config(Randomization(setup,{'randomize_dof_state':Term('reset',{})}))
    old=deepcopy(original)
    updated=compact_context_config(original)
    assert original==old
    assert 'randomize_robot_rigid_body_material_startup' not in updated.randomization.setup_terms
    material=updated.randomization.setup_terms['compact_friction_startup']
    assert material.func.endswith(':compact_friction_startup') and material.params['friction_range']==[.3,1.2]
    assert updated.randomization.setup_terms['setup_dof_pos_bias'].params['dof_pos_bias_additive_overrides']=={}
    assert updated.randomization.setup_terms['actuator_randomizer_state'].params['enable_pd_gain'] is False
    assert updated.randomization.setup_terms['setup_action_delay_buffers'].params['enabled'] is False


def test_unknown_setup_draw_is_not_silently_excluded_from_the_context():
    names=['randomize_robot_rigid_body_material_startup','setup_dof_pos_bias','actuator_randomizer_state',
           'setup_action_delay_buffers','randomize_base_com_startup','push_randomizer_state','randomize_mass']
    cfg=Config(Randomization({name:Term(name,{}) for name in names},{}))
    with pytest.raises(ValueError,match='Unrepresented'):compact_context_config(cfg)


def test_real_php_preset_keeps_other_tasks_unchanged_and_replaces_material_draw():
    from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale
    before=deepcopy(g1_wbt_terrain_ref_noscale.randomization)
    updated=compact_context_config(deepcopy(g1_wbt_terrain_ref_noscale))
    assert g1_wbt_terrain_ref_noscale.randomization==before
    assert updated.randomization.setup_terms['compact_friction_startup'].params['friction_range']==[.3,1.2]
    assert updated.randomization.setup_terms['setup_dof_pos_bias'].params['dof_pos_bias_additive_overrides']=={}
