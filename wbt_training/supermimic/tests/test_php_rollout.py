"""真实 G1 FK、世界模型与 PHP 观测合并后的双分支编译和梯度。"""
from wbt_training.supermimic.tests.helpers import configure_task
from wbt_training.supermimic.env.reward import transition_terms, tracking_errors, termination_probability, velocity_feedback
import torch
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.config_values.robot import g1_29dof_w_object
from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config

from wbt_training.config_values.terrain import g1_29dof_wbt_terrain_reward
from wbt_training.supermimic.env.data import prepare_kinematics
from wbt_training.supermimic.env.geometry import Kinematics, vector_quat
from wbt_training.supermimic.training.imagination import ImaginedRollout
from wbt_training.supermimic.env.task import TensorTask
from wbt_training.supermimic.training.learner import frozen_parameters
from wbt_training.supermimic.policy.model import Policy
from wbt_training.supermimic.env.observations import PolicyObservations, observation_groups
from wbt_training.supermimic.world_model.model import WorldModel
from wbt_training.supermimic.tests.test_dual_learning import reward_config


def test_php_observations_preserve_both_compiled_rollout_gradients(reward_config):
    torch.manual_seed(67)
    robot = g1_29dof_w_object
    names = list(robot.body_names)
    _, urdf = get_urdf_text_from_robot_config(robot)
    fk = Kinematics(**prepare_kinematics(urdf, robot.dof_names, names))
    task = TensorTask.__new__(TensorTask)
    task.kinematics, task.device, task.dt = fk, "cpu", .02
    task.anchor_id, task.body_ids = names.index("torso_link"), list(range(len(names)))
    task.tracking_ee_indices = [names.index(n) for n in (
        "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")]
    task.termination_thresholds = (.5, .8, .4)
    task.gravity = torch.tensor([[0., 0., -1.]])
    task.action_clip, task.action_scales = 10., torch.full((1, 29), .25)
    task.joint_limits = torch.tensor(list(zip(robot.dof_pos_lower_limit_list, robot.dof_pos_upper_limit_list)))
    task.reward_cfg = {key: value for key, value in g1_29dof_wbt_terrain_reward.terms.items()
                       if key != "undesired_contacts"}
    task.max_step_reward = sum(value.weight for value in task.reward_cfg.values() if value.weight > 0) * task.dt

    def flat_heightmap(state, origins, frames):
        height = (origins[:, 2] - state[:, 2])[:, None, None, None].expand(-1, 1, 15, 23)
        return torch.cat((height, torch.ones_like(height)), 1)

    task.world_geometry = flat_heightmap
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    model = WorldModel(hidden=(24, 16), depth_dim=32, depth_hidden=(16,)).eval()
    obs = PolicyObservations(ObservationManagerCfg(groups=observation_groups()))
    nominal = torch.tensor([[robot.init_state.default_joint_angles[n] for n in robot.dof_names]])
    rollout = ImaginedRollout(actor, model, configure_task(task, None, reward_config, robot.dof_names, nominal), observations=obs)
    state = torch.randn(2, 71) * .03
    state[:, 2] += .78
    state[:, 3:7] = vector_quat(torch.tensor([[.03, .12, -.1], [-.03, -.08, .2]]))
    state[:, 13:42] += nominal
    state.requires_grad_()
    previous = torch.randn(2, 29) * .03
    default = nominal.expand(2, -1)
    context = torch.zeros(2, 33)
    context[:, 0] = .75
    com = fk.com[None].expand(2, -1, -1)
    bodies = fk(state.detach(), com)
    reference = {
        "joint_pos": state[:, 13:42].detach() + .02,
        "joint_vel": state[:, 42:71].detach() + .02,
        "ref_pos_w": bodies[0][:, task.anchor_id] + torch.tensor([.03, -.02, .01]),
        "ref_quat_w": bodies[1][:, task.anchor_id],
        "body_pos_w": bodies[0] + torch.tensor([.03, -.02, .01]),
        "body_quat_w": bodies[1], "body_lin_vel_w": bodies[2] + .02,
        "body_ang_vel_w": bodies[3] + .02,
        "env_origin": torch.zeros(2, 3), "frame": torch.zeros(2, dtype=torch.long),
    }
    history = torch.randn(2, 2, 93, requires_grad=True)
    depth = torch.randn(2, 32, requires_grad=True)
    command = torch.tensor([[.5, 0., .1], [0., 0., 0.]])
    ref_step = ImaginedRollout.reference_step.__wrapped__.__get__(rollout)
    cmd_step = ImaginedRollout.command_step.__wrapped__.__get__(rollout)
    compiled = [torch.compile(method, fullgraph=True, backend="aot_eager", dynamic=False)
                for method in (ref_step, cmd_step)]
    ref_args = (state, previous, history, default, context, com, reference, None)
    reference_mode = torch.tensor([True, False])
    cmd_args = (state, previous, history, depth, default, context, com, command,
                reference["env_origin"], reference["frame"], reference, reference_mode, None)

    # 两个编译方法交替写同一个观测对象，不能串用上一分支的缓存。
    for branch in (0, 1, 0):
        method, args = (cmd_step, cmd_args) if branch else (ref_step, ref_args)
        frozen = (model, actor.decoder, actor.reference_encoder) if branch else (model,)
        with frozen_parameters(*frozen):
            params = tuple(actor.command_encoder.parameters()) if branch else tuple([p for module in actor.training_modules(0) for p in module.parameters()])
            inputs = (state, history, *params)
            torch.manual_seed(123)
            expected = method(*args)
            torch.manual_seed(123)
            actual = compiled[branch](*args)
            for value, target in zip(actual, expected):
                torch.testing.assert_close(value, target, atol=2e-6, rtol=2e-5)
            if branch:
                next_bodies = task.kinematics(actual[0], com)
                relative = task.aligned_reference(reference, bodies)
                r_ref, _ = transition_terms(task, actual[0], actual[1], previous, default, reference, com, relative, next_bodies)
                p_ref = termination_probability(task, tracking_errors(task, actual[0], reference, com, next_bodies, relative))
                r_vel, p_vel, _ = velocity_feedback(rollout.task, actual[0], actual[1], previous, command, reference['env_origin'], reference['frame'], com)
                torch.testing.assert_close(actual[4], torch.where(reference_mode, r_ref, r_vel))
                torch.testing.assert_close(actual[5], torch.where(reference_mode, p_ref, p_vel))
                assert actual[3].shape[-1] == 204

            def objective(output):
                loss = output[4].sum() + .01 * output[0].square().sum() + .001 * output[2].square().sum()
                return loss

            if branch:
                grad_depth = torch.autograd.grad(objective(actual), depth, retain_graph=True,
                                                allow_unused=True)[0]
                # AOT 的多输出 backward 可把未使用的视觉输出物化为零梯度。
                assert grad_depth is None or not grad_depth.count_nonzero()
            expected_grad = torch.autograd.grad(objective(expected), inputs)
            actual_grad = torch.autograd.grad(objective(actual), inputs)
            for value, target in zip(actual_grad, expected_grad):
                assert torch.isfinite(value).all() and torch.isfinite(target).all()
                torch.testing.assert_close(value, target, atol=3e-6, rtol=5e-5)
            assert actual_grad[0].abs().sum() > 0 and actual_grad[1].abs().sum() > 0
            assert sum(grad.abs().sum() for grad in actual_grad[-len(params):]) > 0
