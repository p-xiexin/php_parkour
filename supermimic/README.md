# SuperMimic · G1 全身动作跟踪

五组 PHP 原始动作和配对地形联合训练一个 Mimic 教师。真实采集由 Holosoma WBT 执行，LoNG SuperMimic 负责世界模型预测、想象展开、回报计算和梯度更新。

```text
PHP 参考动作与地形 → Holosoma WBT → 真实转移 → ReplayBuffer
                           ↑                   ├─ 连续窗口 → 世界模型更新
                           └── Actor ←─────────└─ 合法起点 → 想象 → Actor / Critic 更新
```

| 文件 | 职责 |
| --- | --- |
| [train.py](train.py) · [configs/g1.yaml](configs/g1.yaml) | Hydra 参数、输出目录、IsaacSim 启停 |
| [trainer.py](trainer.py) | 持有 Replay 和训练进度，调度采集、预热、联合更新和保存 |
| [g1/scene.py](g1/scene.py) · [g1/env.py](g1/env.py) | 组合场景和任务名称，接入 PHP 预设，读取真实转移与物理参数，统计任务和回合指标 |
| [g1/reset.py](g1/reset.py) | 按真实回报学习重置分布，同一动作的地形变体共享统计 |
| [g1/sampler.py](g1/sampler.py) | 定义回放字段、筛选想象起点，按需组装训练批次 |
| [model](model/) · [geom](geom/) | 神经网络、积分、正向运动学、可微高程查询 |
| [g1/model.py](g1/model.py) | 组装 G1 的 observe、act、transition 和归一化统计 |
| [g1/observation.py](g1/observation.py) · [g1/reward.py](g1/reward.py) · [g1/loss.py](g1/loss.py) | 想象观测、跟踪奖励、软终止和世界模型损失 |
| [optimizer.py](optimizer.py) | 对 MLP 中间层矩阵用 Muon，其余参数用 Adam |
| [utils](utils/) | 读写学习状态、教师权重、JSONL 和 SwanLab |
| [thirdparty/supermimic](../thirdparty/supermimic/) | 通用 ReplayBuffer、训练算法和 CUDA Graph |

## 运行

在 PHP 的 IsaacSim / Holosoma 训练环境中，从仓库根目录安装。默认读取 `~/.cache/php-parkour/` 下的 Locomotion、Low Step、High Step、Low Climb 和 High Climb 数据。`holosoma.registry` 指定数据目录，`holosoma.num_variants=8` 只加载原始变体 0～7，留出变体 8、9 供评测。

```bash
python -m pip install -e '.[supermimic]'

# SwanLab 0.10.7 requires a newer wrapt than IsaacSim 5.1 allows. Use pip >= 25.1.
SWANLAB_ENV="$(python -c 'import sys; print(sys.prefix)')/share/supermimic/swanlab"
python -m venv --without-pip "$SWANLAB_ENV"
python -m pip --python "$SWANLAB_ENV/bin/python" install --group swanlab
```

小规模检查可用两轮覆盖世界模型预热和联合更新，关闭编译和上传。

```bash
python -m supermimic.train holosoma.num_envs=16 holosoma.num_variants=1 \
  train.iterations=2 train.wm_only_iterations=1 train.prefill_steps=16 train.replay_capacity=32 \
  train.world_updates_per_iteration=1 train.world_model.batch_size=8 train.policy.batch_size=8 \
  train.policy.horizon=4 train.compile=false log.online=false
```

正式单卡训练默认上报到 SwanLab 的 `php-supermimic` 项目。训练入口自动启动独立环境中的 SDK，首次运行前用 `"$SWANLAB_ENV/bin/swanlab" login` 登录，或设置 `SWANLAB_API_KEY`。默认 4096 个环境，预填 64 个并行步，前 500 轮只更新世界模型，总计 32000 轮。每轮抽取 10 批连续物理窗口，联合阶段再更新一次策略。

```bash
python -m supermimic.train log.online=true
```

- `train.utd=0.4` 对应每轮交替采集 2 和 3 个并行步。真实采集保留 PHP 观测噪声，直接执行 Actor 输出。
- `train.policy.action_delay_prob=0.5` 让每条训练用的想象轨迹独立地以 50% 概率将动作延迟一拍（20 ms）。整条轨迹的延迟固定，首步从 Replay 取上一动作。延迟只影响想象中的 PD 目标，动作历史和动作变化惩罚使用本拍输出。世界模型仍用真实执行的 PD 目标训练。
- Actor 的 Adam 和 Muon 共享学习率。前 `train.policy.lr_decay_steps=25000` 次策略更新从 `train.lr=0.0002` 余弦衰减到 `train.policy.lr_min=0.00005`，之后保持下限。预热和跳过的更新不计数，续训沿用断点的 `policy_updates`。Critic 和世界模型保持固定学习率。
- `holosoma.reward_sigmas` 统一设置真实和想象奖励的身体相对位置尺度（0.06 m）和世界系身体线速度尺度（0.5 m/s）。
- `holosoma.standing` 控制真实和想象中的站姿奖励。参考骨盆和双踝的线速度均低于 0.01 m/s、角速度均低于 0.05 rad/s，且 12 个腿部关节的参考速率均低于 0.05 rad/s 时，按权重 −1.0 计入双腿与参考姿态的关节角误差平方和。设 `holosoma.standing.weight=0` 可关闭。
- `train.reset_sampling` 控制 WBT 的重置采样。默认以 0.2 秒为单位划分全局动作时间轴，每 20 个真实并行步更新一次折扣回报，沿用策略的折扣率。`memory=256`、`steepness=25`。50% 均匀抽时间桶，40% 偏向当前低回报片段，10% 复习历史困难片段。桶内抽有效帧后独立均匀抽地形变体。Replay 保持均匀采样。
- `train.compile=true` 编译短窗口自回归预测和单步想象。`train.cuda_graph=true` 额外启用 LoNG 的更新捕获，两个更新共享 CUDA 流和内存池，默认关闭。
- `model.bf16=false` 使用 FP32 世界模型并关闭 TF32。
- CUDA 上的 FP32 正向运动学和局部高程扫描自动使用 Warp。世界模型取 `15×23` 高程和有效掩码，Actor 与 Critic 共用 `17×17` 扫描。Warp 只在查询位置或位姿需要梯度时计算并保存斜率。CPU 和双精度输入沿用 PyTorch 计算。
- `holosoma.push_interval_s` 控制推扰间隔，默认在 1～2 秒之间均匀采样。沿用 Holosoma 原生推扰和 PHP 的幅度配置，区间上下界须为递增的正整数秒。
- 真实观测使用 PHP 的 `actor_obs`。重置和换片时只刷新相关环境的基座姿态和高程扫描。想象时按同一组观测项为 Actor 加噪，Critic 使用干净观测。
- 在 `FRAME_END` 读取重置前的物理状态和实际 PD 目标。采集端用终止、超时、换片和推扰切断物理窗口。跟踪失败与超时同时发生时按失败处理。外部重置或中断采集前调用 `replay.truncate()`。
- CPU 回放默认保留 1000 个并行步。世界模型每批抽取 2048 个 8 步窗口。策略每批抽取 4096 个起点，推扰后的第一帧也可采样。联合训练要求至少一条参考片段容纳完整的 `H+1` 帧（默认 33 帧），末帧用于估值，须早于换片和回合超时。

## 产物与恢复

每次运行默认写入 `work/supermimic/<run_name>/`。配置保存在 `config.yaml`，指标追加到 `metrics.jsonl`。SwanLab 进程独立读取本次运行写入的记录，横轴 `step` 等于已完成轮数 `iteration`。上传进程退出时会报告错误，训练继续写入 JSONL 和断点。续训新建实验，轮次从断点继续。`log.online=false` 时可用 `"$SWANLAB_ENV/bin/swanlab" watch <输出目录>/swanlog` 查看本地曲线。

每个日志区间按任务累计真实采集步数、失败终止数和实际抽取的想象起点数，例如 `Env/low_step_samples`、`Env/low_step_failures`、`Imagine/low_step_starts`。首个区间包含 Replay 预填。超时、推扰和片段自然结束不计为失败，想象起点按抽样次数计数。

每隔 `train.save_every` 轮和最后一轮更新以下文件。

| 文件 | 用途 |
| --- | --- |
| `last.pt` | 训练断点，含原始网络、Actor EMA、归一化、优化器、重置采样统计（`value`、`count`、`effort`）、随机状态和进度 |
| `teacher.pt` | 供推理读取的 Actor EMA 权重 `policy`、轮次和配置 |

采集和想象使用原始 Actor。每次策略更新后，按 `train.policy.ema_decay`（默认 0.995）更新一次 EMA。`train.resume` 要求断点包含 EMA。`train.init_from` 用加载的原始 Actor 权重初始化 EMA。

```bash
python -m supermimic.train train.resume=/absolute/path/to/last.pt train.iterations=32000 log.online=true
```

`train.iterations` 是总目标轮次。`train.resume` 要求 `holosoma.registry` 的条目和顺序、`holosoma.num_variants` 与 `train.reset_sampling.bin_seconds` 和断点一致。采样器从统计量重建重置概率，丢弃未完成的回报窗口，随后重置仿真并预填 Replay。世界模型和 Critic 使用本次配置的 `train.lr`，Actor 从已完成的策略更新次数继续调度。

使用 `train.init_from=/absolute/path/to/last.pt` 可只加载 Actor、世界模型和归一化统计，重新初始化 Critic、优化器、采样器与进度。两种方式互斥。

[来源与许可](NOTICE)
