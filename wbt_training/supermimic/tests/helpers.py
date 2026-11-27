"""测试几何/任务配置与旧参数分组的独立对照。"""
import torch
from torch import nn


def configure_task(task, commands, reward, joint_names, default_joint_pos, min_height=.25, max_tilt=1.5):
    task.reference_commands = commands
    task.reward, task.min_height, task.max_tilt = dict(reward), min_height, max_tilt
    task.default_joint_pos = torch.as_tensor(default_joint_pos, dtype=torch.float32, device=task.device)
    task.upper_body_indices = [i for i, name in enumerate(joint_names)
        if any(part in name for part in ('waist', 'shoulder', 'elbow', 'wrist'))]
    names = [task.kinematics.names[int(i)] for i in task.kinematics.output_link_ids.cpu()]
    task.torso_index = names.index('torso_link')
    task.foot_indices = [names.index(name) for name in ('left_ankle_roll_link','right_ankle_roll_link')]
    task.value_max = (task.max_step_reward,
        max(task.max_step_reward, (reward['tracking_linear']+reward['tracking_yaw'])*task.dt))
    return task


def reference_parameter_groups(modules):
    muon = [linear.weight for module in modules for seq in module.modules()
            if isinstance(seq, nn.Sequential)
            for linear in [layer for layer in seq if isinstance(layer, nn.Linear)][1:-1]]
    ids = {id(p) for p in muon}
    return [p for module in modules for p in module.parameters() if id(p) not in ids], muon


def world_step(model, state, applied_targets, terrain, context):
    """测试调用完整物理预测路径。"""
    s_wm, _, z = model.encode_inputs(state, applied_targets, terrain, context)
    return model(s_wm, z)
