# SuperVisualMimic · PHP5

## 公式与实现索引

| 论文位置 | 代码位置 | 核对内容 |
| --- | --- | --- |
| §3.2 式 (1) | `supermimic/models/visual/networks.py:VisualWorldModel.forward`，`supermimic/models/visual/model.py:G1VisualModel.transition`，`supermimic/geom/kinematics.py:integrate_state` | 当前 68 维状态、29 维目标、33 维物理参数和 192 维地形预测 35 维速度增量，按物理子步积分 |
| §3.2 式 (2) | `supermimic/models/visual/model.py:G1VisualModel._geometry`，`supermimic/geom/probes.py:signed_distance` | 48 个球心到最近表面的带符号距离减半径，按 0.25 m 截断归一化。法向转到机体系，随净空衰减 |
| §3.2 式 (3) | `thirdparty/supermimic/algorithm.py:SuperMimic.predict`，`supermimic/models/loss.py:world_model_loss` | 用真实控制自回归，按根位置、旋转矩阵、关节角和角速度共 70 个通道取均值 |
| §3.3 式 (4) | `supermimic/models/visual/networks.py:VisualActor._joint`，`supermimic/models/visual/observation.py:VisualInputs.act` | 两个编码器分别产生 32 维潜变量，拼 10 帧本体历史交给共享解码器 |
| §3.3 式 (5) | `supermimic/models/visual/observation.py:VisualInputs.act`，`supermimic/geom/raycast.py:DepthCamera.__call__` | 相机延迟 3 或 4 帧，渲染位姿截断梯度，方向指令用当前帧 |
| §3.3 式 (6) | `thirdparty/supermimic/algorithm.py:SuperMimic.returns`，`supermimic/models/visual/reward.py:reward_and_termination` | 以存活概率折扣未来回报，末端状态对 Actor 保留梯度。Critic 用分离的 λ-return 训练 |
| §3.3 式 (7) | `supermimic/models/visual/networks.py:VisualActor._joint`，`supermimic/models/visual/loss.py:visual_policy_loss` | 同一状态的跟踪潜变量停止梯度，仅视觉编码器接收对齐监督。逐步累加后乘 0.1 |
| 附录 A.3 算法 1、A.4 表 4 | `supermimic/trainers/base.py:BaseTrainer.train`，`supermimic/trainers/visual.py:VisualMimicTrainer.collect`，`supermimic/trainers/visual.py:update_groups`，`supermimic/trainers/visual.py:VisualMimicTrainer.learn`，`supermimic/configs/common.yaml`，`supermimic/configs/g1_visual.yaml` | 一个并行环境步为一轮，按 replay ratio 触发 10 次模型更新和 1 次策略更新。每批 Critic 进行 5 轮、每轮 4 个小批次 |

## 实现依据

| 论文位置 | 代码位置 | 未披露的细节及本地实现 | 开源依据 |
| --- | --- | --- | --- |
| §3.2 | `supermimic/g1/body.py:TERRAIN_PROBES`，`supermimic/geom/probes.py:signed_distance` | 同一刚体内合并间距小于 3 cm 的探针。最近箱体的索引不求导，距离与法向求导 | [探针](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/terrain/features.py) · [距离](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/terrain/boxes.py) |
| §3.3 | `supermimic/g1/php5.py:PHP5MotionCommand.setup`，`supermimic/models/visual/observation.py:tracker_targets`，`supermimic/models/visual/observation.py:tracker_goal` | 从当前帧起每 5 帧取一个参考目标，片尾保持末帧 | [参考输入](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/representations.py) |
| §3.3 | `supermimic/models/visual/reward.py:reward_and_termination`，`supermimic/g1/php5.py:tracking_error` | 使用动作后的骨盆位置和朝向重新对齐当拍参考。高度、倾斜和全局位置误差分别除以 0.25、0.8、1.0 后取最大值，软终止宽度 0.05 | [奖励](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/utils/tracking_reward.py) · [想象环境](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/envs/world_model_env.py) |
| §3.3 | `supermimic/models/visual/data_sampler.py:sample_windows`，`supermimic/models/visual/data_sampler.py:sample_starts`，`thirdparty/supermimic/replay_buffer.py:ReplayBuffer.sample_starts` | 先均匀抽有合法窗口的环境，再均匀抽窗口。想象从所有已存帧均匀抽样，跨重置的历史复制最早有效帧。没有过去帧时，`supermimic/models/visual/observation.py:VisualInputs.act` 用同一次带噪当前观测填满历史 | [Replay](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/replay_buffer.py) |
| 附录 A.3 | `supermimic/g1/reset.py:PHP5ReturnSampler._reset_bins`，`supermimic/g1/reset.py:ReturnSampler._update`，`supermimic/g1/reset.py:ReturnSampler._refresh_probabilities` | 0.2 s 时间桶，20 步更新，记忆 256，温度系数 25。均匀、近期、历史三项比例为 50%、40%、10%，所有变体共享统计 | [重置](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/runners/reset_sampling.py) · [时间桶](https://github.com/HybridRobotics/mjlab_research/blob/dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd/src/mjlab/tasks/tracking/mdp/commands.py) |
| 附录 A.3 | `supermimic/optimizer.py:build_optimizers`，`thirdparty/supermimic/algorithm.py:SuperMimic._update_critic` | MLP 中间层矩阵用 Muon，其余参数用 Adam。固定学习率，Critic 在 5 轮中复用一次随机排列 | [优化器](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/learners/learner_utils.py) · [策略更新](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/learners/policy_learner.py) |
| §4.1、§4.2 | `supermimic/g1/scene.py:resolve_split`，`supermimic/evaluate.py:evaluation_weights`，`supermimic/models/visual/model.py:depth_policy`，`supermimic/evaluate.py:evaluate`，`supermimic/evaluate.py:summarize` | PHP5 各组首次按文件名排序后留出下标模 10 为 4 的动作，后续沿用已保存清单。视觉策略按时钟和路径跟随两种模式统计末尾四个固定快照。官方脚本默认变体 8 对应 final_v8，论文 PHP5 的 40 次试验对应变体 8、9 合计的 final | [划分](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/scripts/split_clips.py) · [变体](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/scripts/evaluate.py#L124-L126) · [评分](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/scripts/score.py) |
| §4.2 | `supermimic/g1/php5.py:randomize_foot_friction`，`supermimic/g1/php5.py:PHP5MotionCommand.set_reference` | 评测足部静、动摩擦均固定为 1.0，按 Clock 或 Commander 选定的参考帧刷新相对目标，关闭 WBT 自动推进 | [评测设置](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/1ca8cf03aa6639be8a322f21e154ce7a111e4019/src/supervisualmimic/scripts/evaluate.py#L323-L329) |

## 实现差异

| 论文位置 | 论文原始设计 | 现有实现 | 差异原因 |
| --- | --- | --- | --- |
| 表 4 | 8 步自回归预测 | `supermimic/models/visual/data_sampler.py:sample_windows` 从 8 帧计算 7 次状态转移 | 优先遵循[官方训练入口](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/learners/wm_learner.py#L116-L191)的切片 |
| §3.3 式 (7) | 每条视觉轨迹按潜变量维度取均值 | `supermimic/models/visual/networks.py:VisualActor._joint` 只对视觉行计算，除以双分支总批量 | 按[官方 Actor](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/models.py)对每行的辅助损失取全批均值 |
| §4.1、附录 A.3 | mjlab 与 MuJoCo 执行 G1 物理仿真 | `supermimic/g1/php5.py:PHP5MotionCommand.root_link_velocity` 将速度换算到刚体原点，`supermimic/g1/php5.py:build_experiment` 使用 Holosoma 与 IsaacSim 的碰撞体及接触求解器 | 按项目要求保留仿真后端，实际接触转移不保证相同 |
| 附录 A.3 | 官方运行环境采用带原生 Muon 的 PyTorch | `supermimic/optimizer.py:Muon.step` 按 [PyTorch Muon](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/optim/_muon.py) 做 BF16 Newton–Schulz，`supermimic/trainers/base.py:BaseTrainer.__init__` 初始化 CPU 回放 | Isaac 的 PyTorch 2.7 运行时与单卡显存限制 |
| §4.2 | PHP5 用方向指令驱动视觉策略 | `supermimic/models/mimic/model.py:teacher_policy` 额外支持用相同轨迹评测普通版 EMA 教师。Commander 仅选择参考帧，教师使用全身参考和高程 | 项目内对照。普通版训练见过评测动作，两版均留出地形变体 8、9 |
