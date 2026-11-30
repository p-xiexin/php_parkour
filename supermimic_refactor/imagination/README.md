# Imagination

Imagination 组合 Policy 和 World Model，消费 Trainer 已准备好的张量批次。

- `rollout.py` 编译参考目标和单步递推，返回完整轨迹。只有末帧价值观测参与 Actor 的 bootstrap 反传。
- `reward.py` 编译执行后状态的批量奖励和软终止计算。
- `learner.py` 用想象回报更新 Actor，并用脱离计算图的 λ-return 更新 Critic。可用 CUDA Graph 捕获单次策略更新。

展开从 Replay 起点和完整的 `H+1` 帧参考序列开始。同一个参考目标用于生成第 `t` 步动作，并对执行后状态打分。最后一帧参考目标用于计算末端价值。

依赖方向为 `imagination → policy` 和 `imagination → world_model`。
