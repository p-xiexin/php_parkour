# SuperMimic

G1 全数据联合训练：Mimic 与深度速度指令分支共用控制器，世界模型提供可微想象轨迹。网络、奖励与超参数见 [IMPLEMENTATION.md](IMPLEMENTATION.md)，命名见 [SYMBOLS.md](SYMBOLS.md)，职责与验收状态见 [REFACTOR_PLAN.md](REFACTOR_PLAN.md)。

## 代码结构

| 目录 | 职责 |
| --- | --- |
| `policy/` | 双分支策略、价值网络、策略/价值损失、潜变量对齐 |
| `world_model/` | 动力学、状态积分、视觉特征预测及序列损失 |
| `env/` | PHP 接入、任务、观测、奖励、深度、数据准备和几何计算 |
| `training/` | Trainer、Learner、想象展开、回放和采集调度 |
| `utils/` | checkpoint、日志、优化器、CUDA Graph、RNG 和计时 |
| `configs/` | 按代码模块组织，`train.yaml` 为唯一组合入口 |
| `tools/` | MuJoCo 双分支可视化、PPO 对照及动作预览 |
| `tests/` | 接口、数值、梯度、编译与上游对照测试 |
| `work/` | 训练结果与缓存，不纳入版本控制 |

`train.py` 管理 Hydra 与 Isaac 生命周期；`Trainer.__init__` 构造模块，`train` 管理循环，`train_step` 执行单轮更新。网络负责参数分组，任务负责指令和参考帧，回放负责存储和边界。`utils` 不构造业务网络。

配置按职责收敛为五份：`policy.yaml`、`world_model.yaml`、`env.yaml`、`training.yaml`、`utils.yaml`，由 `train.yaml` 使用 Hydra defaults 组合。不再按类或小功能拆文件；运行时参数路径保持不变，例如 `model.policy.depth_dim`、`train.iterations` 和 `log.wandb.mode`。

## 训练

在仓库根目录运行；`run.sh` 使用已有 embodied / Isaac 环境及 `supermimic/.venv`。

```bash
bash wbt_training/supermimic/run.sh \
  output=/absolute/path/to/new-experiment
```

默认配置：4096 个环境、32000 轮、500 轮世界模型预热、32 步想象、每环境 1000 步回放。数据注册表统一由 `data.registries` 指定；不再通过教师顺序脚本或多层配置覆盖选择训练路线。

```bash
# 数据与日志覆盖示例
bash wbt_training/supermimic/run.sh \
  output=/absolute/path/to/new-experiment \
  'data.registries=[motions-low-step]' \
  log.wandb.mode=offline
```

当前格式续训：

```bash
bash wbt_training/supermimic/run.sh \
  output=/absolute/path/to/new-experiment \
  checkpoint.resume=/absolute/path/to/checkpoint/last.pt
```

每 1000 轮及训练结束保存 `last.pt` 和 `command.pt`。`last.pt` 包含策略、Critic、世界模型、优化器、归一化统计、采样器、调度、计数器和随机状态；`command.pt` 包含部署策略及所需配置。回放不落盘，续训重新采集预填数据。机器人与场景复用 PHP 配置及数据集，不归档资产副本。

本次重构不提供旧单分支 checkpoint 或完整回放的迁移入口。已有实验文件保持原样，重构前源码保存在本地备份中。

## 可视化

指令与 Mimic 分支使用同一个页面，保留深度预览、参考动作和可调箱体场景：

```bash
bash wbt_training/supermimic/run.sh command_viewer \
  --checkpoint /absolute/path/to/command.pt \
  --host 0.0.0.0 --port 8080
```

PPO 与世界模型预测对照使用独立入口。`--run` 指向包含当前 `last.pt` 的实验目录，`--ppo-checkpoint` 指向已有 PHP PPO 教师权重；保留蓝色参考与橙色预测虚影：

```bash
bash wbt_training/supermimic/run.sh viewer \
  --run /absolute/path/to/experiment \
  --ppo-checkpoint /absolute/path/to/ppo-teacher.pt \
  --host 0.0.0.0 --port 8080
```

可视化使用 `.venv-mjviser`，不启动训练环境。

## 数据与更新约定

- 相机直接由 PHP ObservationManager 管理，全环境曝光；采集器只读取指令环境的深度。加噪、延迟和回合重置沿用 PHP；本体历史按整帧堆叠，重置时重复首帧。
- 采集保留重置前物理状态及实际 PD 目标。场景帧与目标帧分别保存；失败、截断和序列中断不合并。
- 世界模型物理训练抽取完整窗口；视觉训练使用具备真实后继图像的有效前缀。采样模式显式指定，输出字段不决定采样规则。
- Mimic 回报更新参考编码器与控制器；Command 回报更新指令编码器；真实潜变量对齐更新深度 CNN 与指令编码器。
- W&B 沿用 PHP 聚合口径及现有 43 条曲线；SDK 管理网络重试，日志名称不随本次目录重构改变。

## 验收状态

2026-11-24：完成源码结构调整与静态核查。尚未运行数值、梯度、CUDA Graph、Isaac 或 MuJoCo 验证；不将静态结果作为运行正确性的证明。运行验收项维护在 [REFACTOR_PLAN.md](REFACTOR_PLAN.md)。
