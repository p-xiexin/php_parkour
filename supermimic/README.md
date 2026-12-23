# SuperMimic / SuperVisualMimic · G1 全身动作跟踪

## 目录结构

```text
supermimic/
├── configs/
│   ├── common.yaml          # 公共训练配置
│   ├── g1.yaml              # 普通版
│   └── g1_visual.yaml       # 视觉版
├── g1/                      # G1 仿真任务
│   ├── body.py              # 运动学树、碰撞几何
│   ├── env.py               # WBT 环境、真实采集
│   ├── php5.py              # PHP5 特有任务逻辑
│   ├── scene.py             # 动作与地形配对
│   ├── reset.py             # 重置采样
│   └── sampler.py           # 回放写入与参考查询
├── geom/
│   ├── kinematics.py        # 状态积分与正向运动学
│   ├── rotations.py         # 旋转与坐标变换
│   ├── raycast.py           # 高程扫描与深度渲染
│   └── probes.py            # 可微距离查询
├── models/
│   ├── mimic/               # 单帧教师
│   │   ├── model.py
│   │   ├── networks.py
│   │   ├── observation.py
│   │   ├── reward.py
│   │   └── data_sampler.py
│   ├── visual/              # 参考跟踪与深度视觉双分支
│   │   ├── model.py
│   │   ├── networks.py
│   │   ├── observation.py
│   │   ├── reward.py
│   │   ├── data_sampler.py
│   │   └── loss.py          # 策略损失与潜变量监督
│   ├── loss.py              # 共用世界模型损失
│   ├── norm.py              # 归一化
│   └── tracking.py          # 跟踪状态变换
├── trainers/
│   ├── base.py              # 训练循环与回放管理
│   ├── mimic.py             # 普通版采集与更新调度
│   └── visual.py            # 视觉版采集与更新调度
├── utils/                   # 断点与日志
├── tests/                   # 回归测试
├── optimizer.py             # Adam、Muon 与学习率调度
├── train.py                 # 统一训练入口
└── evaluate.py              # 两版共用的独立评测入口
```

### 与 Pi3X 的结构对照

**新增算法时，把变化留在新算法目录，尽量保持已有模型、数据读取和训练入口不变。**

- **[Glob3R](https://github.com/p-xiexin/Pi3/blob/glob3r/pi3/models/glob3r/glob3r_training.py)** 组合已有主干，[Glob3RTrainer](https://github.com/p-xiexin/Pi3/blob/glob3r/trainers/glob3r_trainer.py) 继承 `Pi3Trainer`，只改模型组装、前向和损失。
- **[ABot-Recon](https://github.com/p-xiexin/Pi3/blob/glob3r/pi3/models/abot_recon/model.py)** 将模型和损失放在独立目录。[序列采样器](https://github.com/p-xiexin/Pi3/blob/glob3r/pi3/models/abot_recon/data_sampler.py)负责选帧与组装序列，原数据集继续读取图像、深度和相机参数。
- **SuperMimic** 由 `g1/` 提供真实转移、参考和地形，`models/<method>/` 决定如何使用这些数据。例如[视觉采样器](models/visual/data_sampler.py)直接从 [MotionCommand](g1/php5.py) 读取片段末帧，无需访问视觉模型。

```text
新增算法
├── configs/g1_<method>.yaml     # Hydra 选择模型与 Trainer
├── models/<method>/             # 模型、观测、奖励与损失
│   └── data_sampler.py          # 仅在采样规则变化时新增
└── trainers/<method>.py         # 继承 BaseTrainer，按需调整模型组装、采集与更新

共用     g1/ · geom/ · ReplayBuffer · BaseTrainer · train.py · utils/
```

## 训练框架

```text
                 Hydra Config
                      ↓
                   train.py
                      ↓
            G1 Environment + Scene
                      ↓
                 BaseTrainer
           ┌──────────┴──────────┐
           ↓                     ↓
      MimicTrainer       VisualMimicTrainer
           ↓                     ↓
      models/mimic          models/visual
           └──────────┬──────────┘
                      ↓
            thirdparty/supermimic
```

### 视觉版 · [g1_visual.yaml](configs/g1_visual.yaml) · [VisualMimicTrainer](trainers/visual.py)

```text
     真实环境每轮采集 1 步（50 Hz，4096 个环境各推进 20 ms）
                                ↓
                   Replay（至少 8 帧连续记录）
                                ↓
                  每 5 个控制步共触发 2 组更新
                                ↓
                       每组依次执行 ① 和 ②
             ┌──────────────────┴──────────────────┐
             ↓                                     ↓
  ① 世界模型训练                        ② 策略训练
  每批 2048 条连续序列                  4096 个想象起点
  8 帧 → 自回归预测 7 步（140 ms）      可微展开 32 步（640 ms）
  优化 10 次，每次一批                  Actor 更新 1 次
                                        Critic 更新 20 次（5 × 4）
```

### 单帧教师 · [g1.yaml](configs/g1.yaml) · [MimicTrainer](trainers/mimic.py)

```text
       真实环境预填 Replay 64 步（50 Hz，4096 个环境）
                              ↓
           每轮采集 2 或 3 步（交替）→ 写入 Replay
                              ↓
          世界模型更新 10 次，每批 2048 条连续序列
          每条 8 次转移 → 自回归预测 8 步（160 ms）
                              ↓
      前 500 轮只训练世界模型，第 501 轮起加入策略训练
                              ↓
         4096 个想象起点 → 可微展开 32 步（640 ms）
                              ↓
Actor 更新 1 次 → Critic 更新 20 次（5 × 4）→ 更新 Actor EMA
```
