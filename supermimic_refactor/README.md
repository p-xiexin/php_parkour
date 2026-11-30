# SuperMimic 教师

一个 Mimic 教师覆盖平地行走、低速和高速台阶、低速和高速攀爬。Holosoma WBT 持有参考动作和环境状态，SuperMimic 管理 Replay 与可微分的模型和策略更新。

```text
Holosoma → 真实转移 → Replay → 连续物理窗口 → World Model
                           └→ 状态与本体历史 → Mimic 想象 → Actor / Critic
```

- `train.py` 用 Hydra 配置标准 WBT，准备 PHP 的动作与地形配对。参考动作由 Holosoma `MotionLoader` 持有。
- `trainer.py` 管理采集、模型更新、策略更新和保存。Replay 记录实际 PD 目标及重置前的后继状态，采样时根据断点组装窗口和本体历史。
- `world_model/` 负责物理预测与损失，`policy/` 定义教师 Actor、Critic 和损失，`imagination/` 用它们展开和更新策略。数学符号见 [SYMBOLS.md](SYMBOLS.md)。

## 训练与续训

在仓库根目录运行。默认读取 `~/.cache/php-parkour` 下的五组数据，使用 4096 个环境，共训练 32,000 轮。预填充 Replay 64 步后，先训练 500 轮 World Model，再更新教师策略。

```bash
source .local/embodied-env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=6
python -m supermimic_refactor.train output=work/supermimic-teacher
```

`metrics.jsonl` 记录每轮指标。每 1000 轮和最后一轮保存 `last.pt` 与 `teacher.pt`。`last.pt` 用于恢复模型、优化器、统计量、迭代和随机状态。恢复后从新环境重新填充 Replay。`teacher.pt` 用于教师推理与可视化。

```bash
python -m supermimic_refactor.train output=work/supermimic-teacher \
    train.resume=work/supermimic-teacher/last.pt
```

`log.wandb.enabled=true` 开启 W&B 上传，横轴为 `iteration`。`policy.update.cuda_graph=true` 开启教师更新的 CUDA Graph。`--config-name smoke` 使用四个环境做物理回归。

## 学生蒸馏

学生用 PHP 的 DAgger+PPO，在真实仿真观测上训练深度策略。蒸馏读取一个冻结的 `teacher.pt`，沿用教师的动作与地形布局。数据需要包含 PHP 原始的 15 维 `vel_cmd`。

```bash
python -m supermimic_refactor.distill teacher=work/supermimic-teacher/teacher.pt \
    output=work/supermimic-student
```

## 策略可视化

用 MuJoCo 加载 `teacher.pt`，在原始配对场地查看策略和参考动作。

```bash
.venv-mjviser/bin/python -m supermimic_refactor.utils.viewer \
    --checkpoint /absolute/path/to/teacher.pt --task low-step \
    --host 0.0.0.0 --port 8081
```
