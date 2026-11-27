# Imagination

Imagination 组合 Policy 和 World Model，消费 Trainer 已准备好的张量批次。

- `rollout.py` 编译参考目标和单步递推，返回完整轨迹。只有末帧价值观测参与 Actor 的 bootstrap 反传。
- `reward.py` 编译执行后状态的批量奖励和软终止计算。
- `learner.py` 接好分支更新所需的模型和优化器。Actor 通过想象回报反传，Critic 拟合脱离计算图的 λ-return。启用 CUDA Graph 时一次捕获两条分支的顺序更新。

Mimic 读取参考序列，做全身跟踪。Command 读取起点真实深度、`scene_id[B]` 和 `command_seq[H+1, B, 3]`。第 `t` 步的速度指令与第 `t+1` 帧的实际速度比较。参考速度可以作为指令，参考姿态可以监督潜变量对齐。

依赖方向为 `imagination → policy` 和 `imagination → world_model`。
