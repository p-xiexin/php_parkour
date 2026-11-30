# Policy

Policy 只定义策略网络、价值网络及其学习目标，不理解环境 manager、世界模型或仿真生命周期。

- `model.py`：Mimic Actor 根据本体历史和参考目标输出关节动作，Critic 根据价值观测预测状态价值。
- `loss.py`：策略和价值学习使用的纯损失函数。

`imagination/` 依赖 Policy 和 World Model，把二者组合成可微轨迹并计算想象反馈。Policy 本身不反向依赖这两个模块，也不持有 Replay、优化器或训练统计。
