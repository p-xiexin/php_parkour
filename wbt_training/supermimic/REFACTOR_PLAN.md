# SuperMimic 重构方案

更新：2026-11-24 · 状态：源码重构完成，静态检查通过；运行验收待执行

目标：维护一套双分支、深度输入、参考引导的正式实现。沿用现有正式名称，重构职责、状态和数据流；算法、超参数、采样分布及有效更新次序保持不变。

范围限定在 `supermimic`，保留数据与实验文件。实施不干扰运行中的训练，不自动提交。方法说明维护在 `IMPLEMENTATION.md`，命名遵循 `SYMBOLS.md`。

## 1. 目录

```text
supermimic/
├── train.py                    # Hydra 与 Isaac 生命周期
├── run.sh
├── policy/
│   ├── model.py                # Policy、价值网络
│   └── loss.py                 # 策略/价值目标、潜变量对齐
├── world_model/
│   ├── model.py                # WorldModel
│   └── wm_loss.py              # WorldModelLoss
├── env/
│   ├── environment.py          # PHP 接入、TransitionCapture
│   ├── task.py                 # TensorTask：参考与指令
│   ├── observations.py         # PHP 观测项选择、想象张量接入
│   ├── reward.py               # 新增任务奖励、可微任务反馈
│   ├── data.py                 # 数据配对、场景与 PHP 临时输入
│   ├── geometry.py             # 旋转、可微 FK 与高程缓存查询
│   └── reset_sampler.py        # ReturnQualitySampler
├── training/
│   ├── trainer.py              # Trainer
│   ├── learner.py              # ImaginedLearner
│   ├── imagination.py          # ImaginedRollout：策略与世界模型的闭环展开
│   ├── replay.py               # ReplayBuffer
│   └── schedule.py             # TrainingSchedule
├── utils/
│   ├── checkpoint.py
│   ├── logger.py
│   ├── optimizer.py
│   ├── cuda_graph.py
│   ├── rng.py
│   └── timer.py
├── configs/                    # 与代码模块对应，train.yaml 组合入口
├── tools/                      # MuJoCo 与可视化
├── tests/
└── work/                       # 结果与缓存
```

目录之外保留 README、IMPLEMENTATION、SYMBOLS、本文及 NOTICE。适配完全由 PHP 原模块承担后，对应空文件直接删除。

## 2. 职责与状态归属

| 模块 | 职责与持有状态 |
| --- | --- |
| Policy / 价值网络 | 网络定义、前向与参数分组 |
| WorldModel | 动力学、积分、视觉特征预测及模型归一化统计 |
| WorldModelLoss | 物理序列与视觉特征监督；使用显式几何依赖和深度编码器 |
| ImaginedRollout | 在预测状态上执行策略、计算任务反馈；轨迹状态只存在于当次计算 |
| TensorTask | 参考数据、指令、任务类型、目标帧和任务边界；生成目标与有效性标记 |
| TransitionCapture | PHP 真实交互、重置前转移、在线本体历史与回合标记 |
| PHP 深度项 | 曝光、预处理、延迟与图像缓存 |
| ReplayBuffer | 转移、静态参数组、历史索引与序列边界 |
| ReturnQualitySampler | 窗口回报及重置课程统计 |
| ImaginedLearner | microbatch、冻结、反传、裁剪与优化器更新 |
| Trainer | 构造、优化器、训练计数、采集/更新调度与状态恢复 |
| Logger / Checkpoint | 日志输出、状态读写和导出；调用时机由 Trainer 决定 |

`training/imagination.py` 接收 Policy、WorldModel 和任务计算，组织“策略动作 → 状态预测 → 奖励/终止”的闭环展开。WorldModel 本身只负责预测，不持有 Policy。

网络与任务分别提供计算，训练模块负责组合。utils 不反向导入项目业务模块；env 不依赖策略或预测网络实现。可视化使用网络、环境适配和 checkpoint，不依赖 Trainer/Learner。

各包按需导入，保留 Isaac/Warp 生命周期要求的懒加载。不引入基类、注册器、万能 Context、转发类或 `build_*` 工厂。

## 3. 接口约定

- 构造完成即具备运行依赖。参考数据和指令表先准备；Capture 与 Rollout 独立使用任务，不互相持有或补字段。
- 网络接收张量。Learner 显式接收网络、Rollout 和优化器；WorldModelLoss 只接收需要的编码器；CUDA Graph 接收更新函数、模块和优化器。
- WorldModel 的 `encode_inputs(state, targets, terrain, context)` 返回积分状态、未归一化状态表示及模型输入；`forward(reference_state, inputs)` 与 `predict_depth(inputs, latent)` 复用当步输入，不持有跨步缓存。
- Policy 统一提供前向与参数分组。Muon/Adam 的分组由网络显式给出，优化器不再遍历容器猜测分组。
- Replay 的完整窗口与有效前缀采用显式采样选项；`fields` 只决定读取内容。任务给出合法起点，Replay 处理索引和边界。
- 策略输入与想象轨迹使用具名元组；真实转移和采样批次使用固定字段的张量字典，不再携带 PHP 完整观测字典。字段选择只投影输出，不改变采样语义。
- TensorTask 的真实步进/重置与批次计算分开。计算回放或想象数据时，不读取会随真实环境变化的当前指令、帧号或缓存。
- 保留场景帧/目标帧、上一动作/本步动作/PD 目标、失败/截断、状态有效/序列连续、重置前状态/重置后观测的区别。

采集遵循 PHP 实际调用时序：动作前输入 → 策略动作 → 实际 PD 控制及重置前转移 → PHP 重置/随机化/观测刷新 → 下一步输入。必要钩子集中在 environment.py 显式安装和释放。

### 梯度职责

| 目标 | 更新参数 |
| --- | --- |
| Mimic 想象回报 | 参考编码器、共享控制器 |
| Command 想象回报 | 指令编码器 |
| 真实潜变量对齐 | 深度 CNN、指令编码器；参考侧停止梯度 |
| 物理预测 | 动力学及相关地形编码器 |
| 未来视觉特征预测 | 视觉预测模块与地形编码器；图像编码目标和物理展开停止梯度 |
| 价值回归 | 对应 Critic |

保持冻结控制器后的输入梯度、无有效对齐样本时 CNN 不受优化器动量推动，以及当前 microbatch 归一化、终止处理和价值上限。

## 4. PHP 复用与必要适配

| 内容 | 处理 |
| --- | --- |
| 深度 | 直接注册 PHP 的 `wbt_distill_depth_obs`，由 ObservationManager 创建 `WarpDepthImageObsTerm` 并负责曝光、增强、延迟及回合重置；采集器只读取指令环境切片。沿用 3–4 步延迟与 6 帧缓存。 |
| 真实观测 | 仅注册 dual_proprio、dual_goal、depth_camera；继续使用 PHP ObservationManager 和原观测项，保留噪声、尺度、裁剪及排列。 |
| 想象观测 | 保留预测状态到观测项的可微张量接入，继续复用 PHP manager 与旋转函数。 |
| 部署深度 | 优先复用 `DepthShmPlugin._resize_clip_normalize` 的确定性处理，避免引入共享内存或发布系统依赖。 |
| 深度 CNN | 继续使用 `DepthOnlyFCBackbone58x87Small`。 |
| 真实 Mimic 奖励、日志统计、随机化与控制 | 复用 PHP；仅保留当前新增任务、物理上下文和想象计算的必要差异。 |
| 本体历史 | 保持整帧堆叠与重置时重复首帧。PHP 默认按观测项展开及补零，不能直接替换。 |
| 重置采样 | 保留窗口回报算法；PHP 的失败计数算法不是等价替代。 |
| FK 与高程查询 | `geometry.py` 保留可微 Kinematics 和 HeightMap；删除无正式调用的 TerrainScanner。 |
| 真实身体状态 | 直接读取 PHP 的 `_rigid_body_pos/rot/vel/ang_vel`；身体顺序沿用配置，位姿为连杆原点及 xyzw，速度为世界坐标质心速度。FK 仅用于想象和回放状态。 |
| 高程缓存准备 | `env/data.py` 使用 IsaacLab 官方 `raycast_mesh()` 批量投射向下射线；保留栅格范围、分辨率、投影退化面过滤与有效性规则。 |
| 旋转工具 | 约定、数值、梯度和编译一致的部分复用 PHP；保留必要的特殊稳定实现。 |
| Replay / Muon | 保留当前序列边界及优化算法要求，不替换为 PPO storage 或纯 Adam。 |

源码依据（相对仓库根目录）：

- 深度与观测：`thirdparty/holosoma/src/holosoma/holosoma/managers/observation/`。
- 深度配置：`wbt_training/config_values/depth_distillation.py`。
- 部署预处理：`thirdparty/holosoma/src/holosoma/holosoma/simulator/plugins/depth_shm_plugin.py`。
- 奖励与采样：PHP `managers/reward/terms/wbt.py`、`managers/command/terms/wbt.py`。

想象窗口只预测视觉特征，不渲染深度。训练不保留自定义 `DepthCamera` 或 `env/depth.py`：PHP 按全部环境曝光，Mimic 图像不送入策略与回放。观测查询 `modify_history=False` 复用 PHP 缓存，环境重置由原 manager 显式处理，固定参考帧不需要伪造相机计数器。

数据准备将物理地形的同一 OBJ 转为 PHP 相机要求的临时 npz，放在现有进程临时目录；不写入实验资产目录，不更改地形。MuJoCo 的确定性深度预处理放在 `tools/command_viewer.py`，继续复用 PHP 插件中的处理公式。

高程缓存只在初始化时通过 [IsaacLab 官方接口](https://isaac-sim.github.io/IsaacLab/v2.2.1/source/api/lab/isaaclab.utils.html#isaaclab.utils.warp.raycast_mesh) 生成，使用参考状态所在设备，分批限制临时显存；输出仍为 CPU 缓存张量，由调用方移至训练设备。未命中及场景补齐区域均标为无效、高度置零。想象轨迹继续查询缓存并递推视觉特征，不写回 Isaac 渲染。

TerrainScanner 的五个旧测试已删除。旧 CPU 栅格算法仅在 `tests/test_geometry.py` 中作为数值基准；新增箱体边缘、无命中、场景补齐、斜面与 CUDA 编译/梯度用例。官方射线使用 FP32，边缘等价性待运行核对，不能以静态检查代替。

真实采集不再读取 height_scanner，也不以其位姿筛选回放。保留根姿态缓存与当前物理状态的符号无关四元数比较；该标记不保证全部观测时序，也不要求有意延迟的深度与当前状态同帧。PHP 后端仍会为网格地形创建扫描器，本轮不修改其创建逻辑。

### 正式训练热路径整理

本批完成前三项；网络结构、奖励公式、采样和训练参数不变，仅删除废弃的 `data.max_boxes` 容量配置。

| 内容 | 当前实现 |
| --- | --- |
| 同步预测 | 动力学和未来视觉预测共用一次坐标转换、状态/控制归一化、地形编码与输入拼接；视觉损失的物理推进仍在 `no_grad` 内。 |
| Critic 精度 | Critic 的地形编码始终为 FP32。FP32 模型可复用编码；BF16 模型另算 FP32 编码，保留原精度。值函数观测的停止梯度位置不变，终点只构造价值输入。 |
| 场景构造 | 实际箱体直接拼成 mesh；删除固定容量、补齐表、地下占位箱及无消费者的箱体返回值。保持场景顺序、平移、float32 箱体坐标与 OBJ 精度。 |
| 真实反馈 | 仅 Command 切片构造推进目标、对齐身体目标及计算新增奖励/终止；Mimic 使用 PHP 原反馈。PHP 自身管理器未修改。 |

相关测试已适配，并补充共享计算的独立前向/梯度对照、FP32/BF16 编码次数、fullgraph 路径、Command 子集反馈及超过原容量的场景。以上测试尚未执行。

继续检查确认的后续项（本批未修改）：

| 位置 | 问题 | 后续整理 |
| --- | --- | --- |
| `training/replay.py` | Trainer 只登记一次参数，但仍支持动态追加，每个转移携带 `parameter_id` | 参数按环境保存，采样直接按环境索引；序列边界和采样分布不变。 |
| `Trainer.train` | 保存前抽取诊断批次、执行验证并写 JSON；失败会阻止保存，抽样消耗训练 RNG | 保存独立执行；诊断使用独立随机流并单独安排。 |
| `WorldModelLoss.fit_metrics` | `world_state_loss` 与 `world_step_loss` 保存同一个值 | 只保留一个内部指标，同步清理消费链。 |
| `utils/logger.py` | `OptionalWandbRun` 转发 SDK 调用；`create_training_run` 拼装的第二个返回值被入口丢弃 | 直接使用 SDK Run，去掉无消费者的配置组装；保持已有 PHP 统计及曲线名称。 |
| `utils/timer.py` / Trainer | PHP 常规耗时与常驻 CPU/GPU 分项计时并存 | 常规耗时沿用 PHP，分项计时移至性能测试；GPU 分项本身并非等价重复项。 |

## 5. Trainer、配置与保存

构造分为 PHP 环境及观测管理器、环境重置、网络、任务数据与采集器、优化器/回放/损失/调度、恢复状态。相机随 PHP 环境创建，Trainer 不再创建或调用相机；确定性任务准备不依赖 Rollout 或 Capture 后补字段。

| 方法 | 内容 |
| --- | --- |
| `__init__` | 模块构造与状态恢复 |
| `train` | 预填回放、训练循环、日志与保存时机 |
| `collect` | 读取采集输入、计算动作、执行采集、写入回放 |
| `train_step` | 世界模型与策略更新的固定顺序 |
| `state_dict/load_state_dict` | 网络、优化器、计数器、采样器、调度与 RNG |

Hydra 是唯一配置来源：model 管结构，env 管观测/任务/奖励，loss/learner 管目标与更新，train 管轮数和 batch。模块只接收自身需要的配置。

```text
configs/
├── train.yaml                  # defaults、实验标识、输出目录和 Hydra 设置
├── policy.yaml                 # Policy 与 ValueNetwork
├── world_model.yaml            # 动力学、视觉预测与模型损失
├── env.yaml                    # 环境、任务、奖励、数据与重置采样
├── training.yaml               # 训练预算、Learner、想象、回放与调度
└── utils.yaml                  # 优化器、日志与保存
```

每个职责模块只保留一份配置，不再按类或小功能细拆。`train.yaml` 用 Hydra defaults 组合五份模块配置，不在 Python 中重新拼装。模块文件以 `_global_` package 保留现有 `model.policy.*`、`train.*`、`log.wandb.*` 等参数和命令行覆盖路径；没有历史配置继承链或重复默认值。

Checkpoint 读写当前格式，网络通过正常构造路径创建。Trainer 保存完整学习状态至 `last.pt`，导出策略至 `command.pt`；不单独导出教师传递用的 `world_model.pt`，不保存回放。部署包保存推理所需网络和配置，机器人与场景复用已有数据。

## 6. 代码清理清单

- 删除旧单分支学习、展开、初始化和价值归一化路径；当前实现使用 `ImaginedLearner`、`ImaginedRollout`、`TransitionCapture`。
- 删除 `self.dual` 等新旧路线开关、Dual 类别名和导入转发。
- 删除教师顺序训练及逐教师世界模型传递入口；统一训练入口与当前 Hydra 配置，移除 `teachers → all → all_depth` 覆盖链。
- 删除 legacy 观测、早期融合回退、废弃重建头清理及旧权重格式转换。
- 删除 replay_snapshot、旧完整回放恢复和无当前消费者的导出字段。
- 删除重复启动脚本、无调用分支及仅服务这些分支的测试；保留当前算法与上游数值对照。
- 删除模拟已废弃代码的随机数空耗；单独记录造成的 RNG 序列变化，使用固定输入、权重和随机状态做等价验证。

## 7. 已落实的数据接口

| 接口 | 字段、形状与时序 |
| --- | --- |
| `PolicyInput` | `history: [N,10,93]`；Mimic 子集的 `goal: [N_ref,67]`；Command 子集的 `command: [N_cmd,3]`、`depth: [N_cmd,1,58,87]`。均为动作前输入。 |
| 转移 | `state/next_state: [N,71]`、上一动作 `action: [N,29]`、实际 PD 目标 `target_q: [N,29]`；参考相对位姿、本体观测、任务指令与边界标记。 |
| 参数组 | `env_origin`、`default_dof_pos`、33 维 `context`、`com_offsets` 独立保存；转移记录 `parameter_id`。 |
| 任务元数据 | `frame` 选择场景，`goal_frame/goal_end` 指定参考目标；`branch/command_from_reference/reference_active` 区分任务与目标有效期。 |
| 序列边界 | `terminated/truncated/continuous/observation_valid/history_reset` 分别表示失败、截断、跨步连续、根姿态缓存同步和历史重置。物理目标均来自重置前采集，不另存恒真有效标记。 |
| `sample_sequences` | `mode="complete"` 保持完整物理窗口采样；`mode="prefix"` 保持真实视觉后继窗口与前缀 mask；批次为 `[B,T,...]`。 |
| `sample_starts` | 接收任务给出的合法起点 mask；按历史重置标记重建本体历史，返回 `[B,...]`。 |
| `ImaginedTrajectory` | `observations: [H+1,B,D]`、`rewards: [H,B]`、`termination_probability: [H,B]`；在 Learner 中直接解包。 |

PHP 状态四元数使用 xyzw，根速度在世界系；指令为 heading 系平面速度与世界 Z 轴角速度。长度、角度、时间分别用米、弧度、秒。具体内部符号见 SYMBOLS。

物理序列保留终止步的状态监督，序列 mask 屏蔽其后跨回合或跳变的部分。视觉序列仍要求真实后继图像，因此终止步及其后缀的图像监督被屏蔽；当前终止步的动作前观测仍可用于潜变量对齐。移除恒真字段不改变这些边界和采样顺序。

Critic 输入由世界模型 canonical/context/terrain 维度与分支目标维度求和；深度预测维度引用 Policy 配置。奖励上限由 TensorTask 的当前奖励定义给出，不重复写入配置。

真实任务接口为 `reset_commands/step_commands`；回放计算接口为 `reference_sequence/start_mask/alignment_targets`。后者只使用显式批次和静态数据，不读取当前在线指令或目标帧。

## 8. 实施与验收

| 源码状态 | 批次 | 已完成内容 |
| --- | --- | --- |
| 完成 | A | 本地基线备份；唯一双分支实现；配置按模块组织，由 `configs/train.yaml` 组合。 |
| 完成 | B | PHP 深度/观测复用；任务与采集解耦；历史归 Capture、指令归 Task。 |
| 完成 | C | Replay 显式采样模式；loss 与更新调度分离；网络拥有参数分组。 |
| 完成 | D | Trainer 拥有学习状态；checkpoint 只读写；CUDA Graph 显式接收依赖。 |
| 完成 | E | 工具、测试、文档同步；移除旧入口与兼容路线。 |

本地备份：`/home/intern/Desktop/php_parkour-backups/before-refactor-20261124-152636`。归档源码工作区（含未提交文件及 holosoma 源码）、Git 元数据和哈希清单；已忽略的数据、训练结果、环境与缓存仍保留在原位置，未重复复制。

静态检查结果：

- Python 文件解析、名称和内部导入核查通过；上游对照文件保留原样。
- 可静态确定的直接调用、12 个 Hydra 构造目标、生产依赖方向与循环导入检查通过；动态分派仍需运行验收。
- `bash -n run.sh`、`git diff --check` 通过。
- 29 项保留代码/配置对照一致：旋转/FK/HeightMap、重置采样、调度、Muon、策略目标、物理积分与误差、任务奖励和终止函数、有效配置值及现有日志映射。配置比较排除已删除的箱体容量项；高程缓存、共享模型输入及 Command 子集采集属于修改项，不以源码对照代替数值验证。日志仍为 41 条映射加 2 条 GPU 指标，共 43 条。
- 对照备份，`supermimic` 外 1,442 个源码文件哈希未变；未操作训练结果和 Git 暂存区。
- 配置拆分后仅调用 Hydra compose 解析配置，完整结果与拆分前相同；5 项参数覆盖/插值检查及 12 个构造目标的 AST 核对通过。未导入训练模块或实例化模型、环境。

以上均为静态证据，不替代数值、梯度或编译一致性验证。

删除了为旧 PPO 初始化保留的无效随机数消耗，以及旧 actor_obs/critic_obs 观测组；相机改由 PHP 提前初始化，并从指令子集扩大到全部环境曝光，因此随机数调用顺序与渲染开销会改变。同一 seed 不承诺与旧运行逐位一致。网络定义、损失及优化顺序不变；运行验收须从相同权重、输入及随机状态开始比较，并另测相机吞吐。

文件随对应职责同步迁移，Hydra 路径和调用方同步更新。验证覆盖：

- 观测与噪声、任务目标、奖励、终止及真实控制时序。
- PHP 真实身体张量与 FK 的身体顺序、xyzw、连杆原点位姿及质心速度一致性；本体缓存不同步仍须拒绝样本。
- PHP 全环境曝光、指令切片、坐标、延迟、显式重置、缓存查询与部署预处理。
- 官方高程缓存与旧栅格结果对照（箱体边缘、无命中、补齐与斜面），以及局部查询梯度和正式 fullgraph 编译。
- 回放采样分布、历史重建和边界掩码。
- 前向、损失、梯度、冻结参数、Muon/Adam 分组及一次优化器更新。
- 当前格式保存恢复、MuJoCo 动作一致性、fullgraph 与 CUDA Graph。

还须验证修改范围：网络内部结构调整限于模型/配置；损失公式调整限于 loss；已有状态量上的奖励调整限于 reward/配置。若仍需同步改写回放、保存或训练调度，则相关边界未通过验收。

本轮按要求只做静态检查：不导入训练模块，不执行 pytest、数值/梯度测试、CUDA 编译、Isaac、MuJoCo 或训练。上述运行验收留待重构后的独立阶段；测试代码已随接口更新，但尚未执行。短程运行只验证接口与时序，策略质量由完整训练评估。
