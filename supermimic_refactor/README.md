# SuperMimic

SuperMimic 与 `wbt_training` 平行。Hydra 组装训练配置，Holosoma WBT 管理仿真、参考动作、传感器和重置。SuperMimic 持有 Replay、学习状态和模型更新。

```text
Holosoma → 真实转移 → Replay → 物理窗口 + 同窗深度 → World Model
                           └→ 共享起点 → Mimic / Command 想象 → Actor / Critic
```

- `train.py` 准备 PHP 的动作与地形，并调用 Holosoma 的启动入口。参考动作由 `MotionLoader` 持有。
- `trainer.py` 构造并持有 Replay，管理采集、更新和续训。真实本体观测由 Holosoma 拼接。物理监督使用原始状态和实际 PD 目标，断点统一标记为 `segment_start`。
- `replay.py` 在 CPU 上存一条时间轴。视觉使用同一物理窗口内有效的 `H+1` 张实拍深度，两个策略共用一次起点采样。
- `world_model/` 定义网络、损失和几何。 `policy/` 定义 Actor、Critic 和损失。 `imagination/` 组合模型和策略，计算想象反馈及策略更新。数学符号见 [SYMBOLS.md](SYMBOLS.md)。

## 训练与续训

在仓库根目录运行。默认配置读取 `~/.cache/php-parkour` 下的五组 PHP 动作数据，使用 4096 个环境。采集 64 步预填充 Replay，完成 500 轮 World Model 预训练后开启双分支策略更新。

`train.yaml` 按 `holosoma`、`world_model`、`policy` 和 `train` 组织。`train.replay_capacity` 控制回放容量，`holosoma.depth_camera` 控制相机，`world_model.depth.batch_size` 控制视觉监督的采样上限。

```bash
source .local/embodied-env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=6
python -m supermimic_refactor.train output=work/supermimic-run
```

`metrics.jsonl` 记录每轮采集和更新。 `last.pt` 每 1000 轮及最后一轮原子写入。续训恢复模型、优化器、统计量、迭代和随机状态，并从新环境重新填充 Replay。

W&B 上传默认关闭。正式训练附加 `log.wandb.enabled=true` 即可记录旧 SuperMimic 面板指标，横轴为 `iteration`。共有的 PPO 指标保留原来的字段名和单位，可以手动选来叠图。默认项目为 `php-supermimic`，可用 `log.wandb.project` 覆盖。

```bash
python -m supermimic_refactor.train output=work/supermimic-run \
    train.resume=work/supermimic-run/last.pt
```

`--config-name smoke` 保留四个环境、零预填充的物理回归。策略 CUDA Graph 可以通过 `policy.update.cuda_graph=true` 启用，Mimic 和 Command 按顺序共用一次捕获。批次缺失分支或开启对齐时缺少有效标签，该轮直接执行更新。

## 策略可视化

用 MuJoCo 加载训练的 `last.pt`。页面可切换 Mimic 和 Command，查看参考动作与深度输入。

```bash
.venv-mjviser/bin/python -m supermimic_refactor.utils.viewer \
    --checkpoint /absolute/path/to/last.pt --branch mimic --task low-step \
    --host 127.0.0.1 --port 8081
```
