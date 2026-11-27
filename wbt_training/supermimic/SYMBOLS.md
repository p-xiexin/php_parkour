# SuperMimic 符号与命名约定

本约定适用于函数内部计算变量；函数参数和对象属性采用清晰、稳定的全称。

目标：让函数内部的计算接近公式，缩短局部变量名，同时看得出物理量、坐标系和时间关系。
接口与状态归属遵循 [REFACTOR_PLAN.md](REFACTOR_PLAN.md)。

## 1. 基本风格

- 函数内部的计算变量采用数学符号的 ASCII 写法：`s`、`q`、`v_w`、`xi`、`gamma`。
- 用下划线表示下标：`s_next`、`a_prev`、`p_ref_w`。不使用 Unicode 标识符。
- 一个符号固定一种含义。关节角用 `q`，四元数用 `quat`；不再让 `q` 同时表示两者。
- 归一化量统一以 `_norm` 结尾，例如 `xi_norm`、`e_norm`、`delta_norm`。不再用 `_n`。
- 保留必要的短词：`env`、`cfg`、`batch`、`mask`、`path`、`actor`、`critic`。文件路径、配置对象不强行换成单字母。
- 不为缩短名称增加别名属性、包装函数或抽象层；公共接口命名表达职责。
- 不机械地把每个参数复制成短变量。优先缩短中间结果、状态拆包结果和公式中反复使用的量；简单函数可以继续直接使用全称参数。
- 参数说明写成简短的形状、单位和坐标约定，例如 `state: [..., 71], PHP state`，沿用实际参数名。

## 2. 状态、动作和物理量

下表约定函数内部的短名；函数形参与对象属性继续使用全称。

| 含义 | 统一名称 | 当前名称示例 |
| --- | --- | --- |
| PHP 物理状态 | `s` | `state` |
| 世界模型内部状态 | `s_wm` | `reference_state` |
| 下一步真实状态 | `s_next` | 下一时刻的 `state` |
| 预测状态 | `s_hat`、`s_wm_hat` | `predicted`、`prediction`、`next_reference_state` |
| 监督目标状态 | `s_tgt`、`s_wm_tgt` | `target`、`target_states` 的局部变量 |
| 世界坐标位置 | `p_w` | `position` |
| 身体到世界的四元数 | `quat_wb` | `orientation` |
| 关节角、关节速度 | `q`、`qd` | `joints`、`joint_velocity` |
| 世界坐标线速度 | `v_w` | `velocity` |
| 身体坐标角速度 | `omega_b` | `angular_velocity`，模型内部 |
| 世界坐标角速度 | `omega_w` | PHP 状态中的角速度 |
| 旋转向量 | `phi` | 内部计算得到的旋转向量 |
| 策略输出的无量纲动作 | `a` | `action` |
| 上一步动作 | `a_prev` | `previous_action`、`previous` |
| 实际送入 PD 的关节目标 | `u` | `applied_targets`、`position_target` |
| 标称关节姿态 | `q_nom` | 机器人配置给出的默认关节姿态 |
| 含标定偏移的默认姿态 | `q_def` | `default_dof_pos`、`default` |
| 动作缩放 | `scale_a` | `action_scales` 的局部量 |
| 关节标定偏移 | `b_q` | `context[..., 1:30]` |
| 33 维物理上下文 | `xi` | `context` |
| 归一化物理上下文 | `xi_norm` | `normalize_context(...)` 的结果 |
| 2×15×23 局部高程图 | `h_terrain` | 世界模型输入中的 `terrain`，相对高度和有效性两通道 |
| 32 维高程图编码 | `z_terrain` | 世界模型 `terrain_encoder` 的输出 |
| 58×87 归一化相机深度 | `d_norm` | 指令策略输入中的 `depth` |
| 后继归一化深度 | `d_next_norm` | 下一采集槽中的实际带噪延迟图像 |
| 缓存深度码值 | `d_u8` | 每图按最小值和跨度仿射量化的 uint8；采样还原 FP32 |
| 32 维深度编码 | `z_depth` | PHP CNN 后接无仿射 LayerNorm 与 Tanh，范围 [-1,1]；不与高程编码共享权重 |
| 策略使用的视觉特征 | `z_depth_clip` | 将真实／预测视觉特征裁至 [-1,1] 后输入指令特征网络；不改变 WM 递推值 |
| 预测／目标视觉特征 | `z_depth_hat`、`z_depth_tgt` | 自回归预测／当前编码器对真实图像的停止梯度编码 |
| 归一化视觉特征／增量 | `z_depth_norm`、`dz_depth_norm` | EMA 均值和尺度归一化；输出增量按真实编码差的 RMS 还原 |
| 本体与视觉融合特征 | `h_cmd` | 256 维有界特征；末层为无仿射 LayerNorm 与 Tanh，之后拼接原始三维速度指令 |
| 32 维参考／指令目标编码 | `z_ref`、`z_cmd` | 两个目标编码器的输出 |
| 对齐目标潜变量 | `z_tgt` | 当前参考编码器输出，停止梯度 |
| 指令任务标志 | `paired` | `command_from_reference`；回合内固定，1 为 PHP 跟踪，0 为随机速度任务 |
| 速度指令 | `c_cmd` | heading 线速度 `vx, vy` 和世界 Z 轴角速度 |
| 单帧本体观测／本体历史 | `o`、`h_prop` | 93 维观测／10×93 维历史 |
| 高程扫描观测 | `h_scan` | 观测中的高度扫描张量 |
| 网络输入、归一化状态编码 | `z`、`z_s_norm` | `features`、`canonical(...)` 的结果 |
| 网络输出的 35 维物理速度增量 | `delta` | `dynamics(...)` 的输出 |
| 根线速度／角速度／关节速度增量 | `dv_b`、`domega_b`、`dqd` | `delta` 的 3／3／29 维分块 |
| 物理误差、归一化误差 | `e_phys`、`e_norm` | `physical_error`、`state_error` 的局部结果 |
| 位置／倾角／末端跟踪误差 | `e_track` | `tracking_errors` |
| 按终止阈值缩放后的跟踪误差 | `e_track_norm` | `scaled_errors` |
| 环境原点 | `p_origin_w` | `origin`、`origins` 的局部张量 |
| 身体局部质心偏移 | `com_b` | `com_offsets` 的局部张量 |

状态布局保持原样：

```text
s = [p_w, quat_wb(xyzw), v_w, omega_w, q, qd]     # PHP，71 维
s_wm = [p_w, quat_wb(wxyz), q, v_w, omega_b, qd]     # 模型内部，71 维
```

`s_wm` 是同一物理状态的内部排列，不是参考动作。参考动作数据用 `ref`。
`delta = [dv_b, domega_b, dqd]` 是 35 维物理速度增量，不含独立位姿残差；位置、旋转和关节角通过积分得到。
`state_error` 的 70 维是损失通道数，与模型输出维度不同；只有损失误差按尺度归一化为 `e_norm`，模型输出不乘固定尺度。
`qd` 是关节速度，`dqd` 是关节速度增量；关节加速度若出现则用 `qdd`。

`z` 是拼接后的网络输入，其中地形等分量不一定做了归一化，因此不统一加 `_norm`。
只有确实经过相应缩放或标准化的量才使用这个后缀。

动作关系保持不变：

```text
q_def = q_nom + b_q
u = q_def + scale_a * a_exec
```

策略有裁剪时用 `a_clip` 表示裁剪结果；不能把 `a` 和实际执行的 `a_exec` 混为一谈。

## 3. 坐标系与后缀

| 标记 | 含义 | 示例 |
| --- | --- | --- |
| `_w` | 世界坐标 | `p_w`、`v_w` |
| `_b` | 身体局部坐标 | `omega_b`、`com_b` |
| `_h` | heading 坐标 | `dv_h`、`dp_h` |
| `wb` | 从身体坐标转到世界坐标 | `quat_wb`、`R_wb` |
| `wh` | 从 heading 坐标转到世界坐标 | `quat_wh` |
| `hb` | 从身体坐标转到 heading 坐标 | `quat_hb` |
| `_ref` | 参考动作 | `q_ref`、`p_ref_w`、`quat_ref_wb` |
| `_tgt` | 优化或监督目标 | `s_tgt`、`V_tgt` |
| `_hat` | 模型预测 | `s_hat` |
| `_prev`、`_next` | 前一步、后一步 | `a_prev`、`s_next` |
| `_seq` | 整段序列 | `ref_seq`、`r_seq` |
| `_norm` | 归一化后的量 | `xi_norm` |
| `_l2` | L2 范数，标量大小 | `grad_l2`、`quat_l2` |

变换名称按“目标坐标系、源坐标系”排列。例如 `R_wb @ v_b` 得到 `v_w`。
`wb` 不表示四元数分量顺序；`xyzw/wxyz` 仍由上述状态布局及转换函数明确约定。
归一化后缀放在名称最后，例如 `quat_ref_wb_norm`。单位化四元数若另存局部变量，也用 `quat_wb_norm`。
范数大小与归一化结果分开：`grad_l2` 是梯度的长度，`grad_norm` 若出现则表示归一化后的梯度张量。

`b` 对根状态表示机器人基座坐标；批量身体状态中的 `b` 表示各身体自己的局部坐标，身体索引由张量维度区分。
heading 坐标 `h` 只保留机器人朝向，不包含俯仰和侧倾。

低层四元数函数的形参也保持现状；新整理的局部量用 `quat`、`quat_a`、`quat_b`、`vec`，避免与关节角 `q`、动作 `a` 冲突。

## 4. 强化学习与损失

| 含义 | 统一名称 | 当前名称示例 |
| --- | --- | --- |
| 策略／价值观测 | `obs_pi`、`obs_v` | `actor_obs`、`critic_obs` 的局部张量 |
| 带噪策略观测 | `obs_pi_noisy` | `actor_noisy` 的局部张量 |
| 奖励 | `r`、`r_seq` | `reward`、`rewards` |
| 真实失败终止标记 | `terminated` | 保持现有含义 |
| 超时截断标记 | `truncated` | 保持现有含义 |
| 动作片段结束标记 | `clip_end` | 保持现有含义 |
| 解析平滑终止概率 | `prob_done` | 由预测状态和任务阈值计算，无终止预测头 |
| 累积存活概率 | `surv` | `alive` |
| 状态价值／序列末端价值 | `V`、`V_end` | `values`、`terminal_value` |
| 归一化价值／归一化价值目标 | `V_norm`、`V_tgt_norm` | 价值归一化计算中的局部结果 |
| 回报／lambda 回报 | `G`、`G_lam` | `target`、`targets`，回报递推内 |
| 策略优化目标 | `J_pi` | `total`，想象目标内 |
| 策略／价值／世界模型损失 | `loss_pi`、`loss_v`、`loss_wm` | `loss`、`value_loss` |
| 状态回归损失 | `loss_s` | 状态目标的归一化均方误差；当前无终止 BCE |
| 视觉预测损失 | `loss_z` | 目标方差归一化 latent MSE，仅更新模型侧参数 |
| 真实状态潜变量对齐损失 | `loss_align` | 有效真实状态上 `z_cmd` 与停止梯度 `z_ref` 的 MSE；更新 CNN 和指令编码器，权重 0.1 |
| 参考目标有效掩码 | `valid` | `reference_valid`：匹配参考指令、参考仍有效且跟踪误差未超阈值 |
| 折扣、lambda 系数 | `gamma`、`lam` | 保持现有名称 |
| 学习率 | `lr`、`lr_pi`、`lr_v` | `learning_rate`、`actor_lr`、`critic_lr` 的局部量 |
| 探索标准差 | `sigma_a` | `exploration_std` 的局部量 |
| 梯度范数 | `grad_l2`、`grad_l2_pi`、`grad_l2_v` | `norm`、`critic_norm` |
| 序列有效掩码 | `mask` | 保持现有名称 |
| 当前步有效标记 | `live` | 保持现有名称 |

终止、截断、片段结束保留三个不同名字，不合成含义模糊的 `d`。
线速度始终带坐标后缀 `v_w/v_h`，价值函数用大写 `V`。
网络对象仍叫 `actor`、`critic`、`model`，损失和观测中用 `pi/v/wm` 标记所属部分。
位置用 `p_...`，概率用 `prob_...`；`p_w` 与 `prob_done` 不共用同一种缩写。
`grad_l2` 对应当前梯度裁剪所计算的 L2 范数，日志里原有的 `actor_grad_norm` 等字段不改。

## 5. 维度、索引及训练参数

| 含义 | 局部名称 |
| --- | --- |
| 环境数量 | `N` |
| 当前批量大小 | `B` |
| 世界模型／策略批量大小 | `B_wm`、`B_pi` |
| 想象长度，当前默认 32 | `H_pi` |
| 世界模型监督长度，当前默认 8 | `H_wm` |
| 视觉窗口批量／长度 | `B_vis`、`H_vis` |
| 真实状态对齐批量，当前默认 4096 | `B_align` |
| 当前序列长度 | `T` |
| 场景构建的最大箱体数，当前默认 15 | `K` |
| 关节数／身体数 | `n_q`、`n_body` |
| 状态／动作／地形／上下文维度 | `d_s`、`d_a`、`d_terrain`、`d_xi` |
| 训练迭代编号 | `it` |
| 序列内时间索引 | `t` |
| 参考动作帧号 | `f` |
| 样本或环境索引／关节或身体索引 | `i`、`j` |
| 索引集合 | `ids`、`env_ids`、`body_ids` |
| 世界模型更新次数／critic 更新轮数 | `n_wm`、`n_v_epochs` |
| critic 小批次数 | `n_v_batches` |
| EMA 系数 | `alpha_v`、`alpha_ret`、`alpha_hist` |

单步张量通常是 `[B, D]`；回放窗口是 `[B, H_wm, D]`；想象展开通常是 `[H_pi, B, D]`。
名称不改变张量布局，函数入口标明布局即可。

视觉回放仅保存指令环境的实际已处理 `depth`：一份 uint8 图像及 FP32 最小值／跨度；`next_depth` 从后继槽读取并解码为 FP32。8 位缓存参考 Robot Parkour Learning，逐图范围为保留 PHP 噪声尾部的本地适配，见 [IMPLEMENTATION.md](IMPLEMENTATION.md)。想象不恢复相机历史、不渲染未来图像。$z_{\rm depth}$ 递推参考 [InstinctMJ Latent](https://github.com/project-instinct/InstinctMJ/blob/03563ee02665f327425106372264070315673748/src/instinct_mj/rl/supermimic/runner.py#L541)；物理状态布局与 35 维速度增量保持不变。

`depth_mean`、`depth_std`、`depth_delta_std` 是视觉统计 EMA，不是目标编码器参数。真实状态潜变量对齐保留 CNN 梯度；想象策略在视觉输入处停止梯度。`loss_z` 的起点与目标编码也停止梯度，不更新 CNN。视觉批量 256、窗口 8、权重 1、EMA 0.01 见 [IMPLEMENTATION.md](IMPLEMENTATION.md)；256 为本机预算，非上游 2048 的复现设置。
`z_depth` 是有界图像编码，`z_depth_norm` 是模型内部按 EMA 标准化的量，`z_depth_clip` 是策略输入范围截断后的量，三者不混用。默认指令路径为 `[h_prop,z_depth_clip] → h_cmd`，再由 `[h_cmd,c_cmd] → z_cmd`；共享控制器仍读取 `[h_prop,z_cmd]`。新网络的条件融合与有界表示依据见 [IMPLEMENTATION.md](IMPLEMENTATION.md) 中 DeepMimic／SONIC 引文；末级指令注入为本实现设计。
视觉 `mask` 表示至多 8 步的有效前缀，首次失效后不再恢复。物理终止步可监督状态；视觉终止步因缺少重置前后继图像而屏蔽。没有任何有效视觉边时不构造批次。

`f` 与 `t` 分开：`goal_frame` 为实际推进的参考目标帧，PHP 的 `frame` 可因场景固定而不推进。`reference_active` 记录相位是否仍处于参考片段内；它不等同于跟踪阈值判定后的 `reference_valid`。对齐目标由当前参考编码器根据真实状态和 `goal_frame` 计算，不缓存动作或目标潜变量。对齐样本要求当前观测有效，不要求未来状态有效或完整想象窗口。

`paired` 决定奖励及终止，不由 `reference_valid` 改写。参考指令使用 PHP 跟踪奖励与跟踪终止，片尾为 `truncated`；随机指令使用速度奖励及最低高度／倾角失败。指令 critic 的 `obs_v` 为 `[x, xi, z_terrain, c_cmd, paired, masked_goal]`（204 维），`masked_goal` 在随机任务置零；这些额外目标不进入 Actor。

指令 BPTT 批量按 `paired` 分层各半，层内均匀采样；某层无合法起点时使用另一层。重置时 0.5 的任务概率不代表回放帧数各半。该分层仅作用于想象起点，对齐池与物理回放保持原采样。

## 6. 按模块落地

| 模块 | 命名重点 |
| --- | --- |
| `world_model.py` | 内部量使用 `s/s_wm/u/z_terrain/xi`；积分中的状态拆包结果改为 `p_w/quat_wb/q/v_w/omega_b/qd` |
| `learner.py` | 使用 `a/obs_pi/obs_v/r/prob_done/V/G`；区分 `loss_pi/loss_v/loss_align` |
| `policy/model.py` | 区分 `h_prop/z_ref/z_cmd/z_depth`，控制器共享，编码器按目标更新 |
| `policy/reward.py` | 速度、姿态与支撑面几何量采用坐标后缀；奖励分项使用 `r_*` |
| `environment.py` | 张量计算沿用同一符号；仿真对象保留 `env/sim/cmd/cfg/task`；参考数据用 `ref/ref_seq` |
| `geometry.py` | 统一 `p/quat/R/q/qd` 及坐标后缀；网格用 `verts/faces/tri`，索引用 `ids` |
| `replay.py` | 数据解包后使用短符号；回放对象、批次继续叫 `replay/batch`；局部容量与指针用 `cap/ptr` |
| `train.py` | 调度用 `it/lr/N/B_wm/B_pi/H_pi/H_wm`；文件、配置、优化器保留 `path/cfg/opt_wm` 等短词 |
| `checkpoint.py` | 继续用 `payload/state_dict/cfg/path`；不把保存逻辑写成公式符号 |
| `timer.py` | 使用 `t0/t1/event/marks`；不为改名改变计时实现 |
| `tools/`、本地测试 | 计算部分跟随上述约定；报告、路径和检查说明保持可读 |

课程采样中的分箱回报、采样概率和历史概率分别用 `G_bin`、`prob_bin`、`prob_hist`。
同一个短名不跨用途复用，例如不再用 `target` 同时表示 PD 目标、参考动作和价值回归目标。

容易混淆的缩写采用以下替代：

| 不采用 | 采用 | 原因 |
| --- | --- | --- |
| `xi_n` | `xi_norm` | 明确表示归一化，而不是数量或索引 |
| `x` 表示内部状态 | `s_wm` | 一眼看出仍是状态，不与输入特征混淆 |
| `w_w`、`w_b` | `omega_w`、`omega_b` | 明确角速度，避免重复字母或权重含义 |
| `g` 表示地形 | `z_terrain` | 避免误认为重力或梯度 |
| `k_a` 表示动作缩放 | `scale_a` | 避免与 PD 增益混淆 |
| `p_done` 表示概率 | `prob_done` | 与位置 `p_w` 区分 |
| `grad_norm` 表示范数 | `grad_l2` | 为归一化后的量保留 `_norm` 后缀 |
| `H`、`L` 表示两种长度 | `H_pi`、`H_wm` | 明确策略想象与世界模型监督的用途 |

`u` 专指关节位置目标，单位是弧度，不表示力矩；力矩若出现用 `tau`。
`ref` 是参考动作数据，`_tgt` 是监督目标，`_hat` 是预测结果，三者分别保留。

## 7. 与现有文件格式的边界

此次仅统一函数内部计算变量，所有函数参数、对象属性及以下字段名保持不变：

- 变量命名整理不改变日志和 checkpoint 字段。配置由 `configs/` 中的 Hydra 配置及覆盖项统一驱动；checkpoint 保存解析后的训练配置。
- 包括 `WorldModel` 在内的所有构造参数及普通方法参数保持不变，例如 `dt`、`state`、`applied_targets`；函数正文按需使用短名。
- 变量命名整理不改变权重键名。当前网络键为 `dynamics.*`，输入统计为 `state_normalizer.*`、`action_normalizer.*`。
- 回放字典键、Holosoma 属性名和协议记录字段保持不变，解包到算法变量时采用短名。
- `tests/upstream/` 原始对照源码不改名。

例如下面是普通数据解包，不增加适配类或兼容分支：

```python
s = batch["state"]
a_prev = batch["previous_action"]
q_def = batch["default_dof_pos"]
xi = batch["context"]
```

只有进入公式计算的量才取短名，不为了形式统一给每个配置字段额外建一个别名。
命名调整本身不改变权重。2026-11-15 的算法调整将输出从 70 维改为 35 维，旧权重不能用于新模型。

## 8. 改名前后示例

函数签名不改，只缩短内部计算结果：

```python
def forward(self, state, applied_targets, terrain, context):
    s_wm = to_reference_state(state)
    with torch.autocast(state.device.type, dtype=torch.bfloat16,
                        enabled=self.use_bf16 and state.is_cuda):
        z = self.encode_inputs(s_wm, applied_targets, terrain, context)
        delta = self.dynamics(z)
    s_wm_hat = self.integrate(s_wm, delta.float())
    return from_reference_state(s_wm_hat)
```

速度增量不再乘固定输出尺度；积分中的局部量采用以下命名：

```python
dv_b, domega_b, dqd = increments[..., :3], increments[..., 3:6], increments[..., 6:]
c = (self.decimation + 1) / (2 * self.decimation)
q_next = q + self.dt * (qd + c * dqd)
```
