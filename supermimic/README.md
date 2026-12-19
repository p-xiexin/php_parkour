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
| [g1/scene.py](g1/scene.py) · [g1/env.py](g1/env.py) | 组合原始场景，接入 PHP 预设，读取随机物理参数和真实转移 |
| [g1/reset.py](g1/reset.py) | 根据真实回报更新 WBT 的参考帧重置概率 |
| [g1/sampler.py](g1/sampler.py) | 定义回放字段、筛选想象起点，按需组装训练批次 |
| [model](model/) · [geom](geom/) | 神经网络、积分、正向运动学、可微高程查询 |
| [g1/model.py](g1/model.py) | 组装 G1 的 observe、act、transition 和归一化统计 |
| [g1/observation.py](g1/observation.py) · [g1/reward.py](g1/reward.py) · [g1/loss.py](g1/loss.py) | 想象观测、跟踪奖励、软终止和世界模型损失 |
| [optimizer.py](optimizer.py) | 对 MLP 中间层矩阵用 Muon，其余参数用 Adam |
| [utils](utils/) | 读写学习状态、教师权重、JSONL 和 SwanLab |
| [thirdparty/supermimic](../thirdparty/supermimic/) | 通用 ReplayBuffer、训练算法和 CUDA Graph |

## 运行

在 PHP 的 IsaacSim / Holosoma 训练环境中，从仓库根目录安装。默认读取 `~/.cache/php-parkour/` 下的 Locomotion、Low Step、High Step、Low Climb 和 High Climb 数据。具体目录和地形变体数量由 `holosoma.registry` 和 `holosoma.num_variants` 指定。

```bash
pip install -e '.[supermimic]'
```

小规模检查可用两轮覆盖世界模型预热和联合更新，关闭编译和上传。

```bash
python -m supermimic.train holosoma.num_envs=16 holosoma.num_variants=1 \
  train.iterations=2 train.wm_only_iterations=1 train.prefill_steps=16 train.replay_capacity=32 \
  train.world_updates_per_iteration=1 train.world_model.batch_size=8 train.policy.batch_size=8 \
  train.policy.horizon=4 train.compile=false log.online=false
```

正式单卡训练默认上报到 SwanLab 的 `php-supermimic` 项目。首次运行前用 `swanlab login` 登录，或设置 `SWANLAB_API_KEY`。缺少凭据时会提示并切换到本地模式。默认 4096 个环境，预填 64 个并行步，前 500 轮只更新世界模型，总计 32000 轮。每轮抽取 10 批连续物理窗口，联合阶段再更新一次策略。

```bash
python -m supermimic.train log.online=true
```

- `train.utd=0.4` 对应每轮交替采集 2 和 3 个并行步。`train.collection_action_std` 只作用于真实采集。
- `train.compile=true` 编译短窗口自回归预测和单步想象。`train.cuda_graph=true` 额外启用 LoNG 的更新捕获，两个更新共享 CUDA 流和内存池，默认关闭。
- `model.bf16=false` 使用 FP32 世界模型并关闭 TF32。
- CUDA 上的 FP32 正向运动学和局部高程扫描自动使用 Warp。世界模型取 `15×23` 高程和有效掩码，Actor 与 Critic 共用 `17×17` 扫描。CPU 和双精度输入沿用 PyTorch 计算。
- 原始观测使用 PHP 的 `actor_obs`。真实状态和实际 PD 目标在 `FRAME_END` 读取，终止、超时、换片和推扰会切断物理窗口。推扰后的同步观测即可作为下一次想象的起点。
- CPU 回放默认保留 1000 个并行步。世界模型每批抽取 2048 个 8 步窗口。策略每批抽取 4096 个起点，从 WBT MotionLoader 读取 33 帧，末帧用于估值。

## 产物与恢复

每次运行默认写入 `work/supermimic/<run_name>/`。配置保存在 `config.yaml`，指标始终追加到 `metrics.jsonl`。SwanLab 使用同一行指标，横轴 `step` 等于已完成轮数 `iteration`。续训新建实验，轮次从断点继续。`log.online=false` 时可用 `swanlab watch <输出目录>/swanlog` 查看本地曲线。

每隔 `train.save_every` 轮和最后一轮更新以下文件。

| 文件 | 用途 |
| --- | --- |
| `last.pt` | 本工作区训练断点，含网络、归一化、优化器、重置采样分布、随机状态和进度 |
| `teacher.pt` | 供推理读取的 Actor 权重 `policy`、轮次和配置 |

```bash
python -m supermimic.train train.resume=/absolute/path/to/last.pt train.iterations=32000 log.online=true
```

`train.iterations` 是总目标轮次。续训时沿用原场景顺序和变体数，恢复学习状态后重新重置仿真、预填 Replay。仿真现场和 Replay 不随断点保存。使用 `train.init_from=/absolute/path/to/last.pt` 可只加载 Actor、世界模型和归一化统计，重新初始化 Critic、优化器与进度。两种方式互斥。

[来源与许可](NOTICE)
