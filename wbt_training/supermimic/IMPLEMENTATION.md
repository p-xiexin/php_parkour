# 附录：双分支深度控制的实现细节

本附录给出双分支控制策略的观测定义、网络结构、优化目标及实验设置。两分支共享动力学模型和控制网络 [1]，观测、噪声、随机化及深度预处理采用 PHP [2]。指令分支按回合使用参考跟踪或速度目标，并通过参考潜变量对齐学习视觉编码；视觉递推采用 InstinctMJ Latent 的缓存与残差预测 [5]。

## A. 策略与感知

### A.1 观测与动作

机器人为 29 自由度 G1。$w,b,h,A$ 分别表示世界、根部、航向和躯干锚点坐标系；$R_{wb}$ 将根部坐标映射至世界坐标，$R_{bw}=R_{wb}^{\mathsf T}$。物理状态 $s=[p_w,Q_{wb},v_w,\omega_w,q,\dot q]\in\mathbb R^{71}$，四元数按 $(x,y,z,w)$ 排列。$\bar s,\hat s$ 分别表示参考与预测状态，$\operatorname{sg}$ 表示停止梯度。

本体观测 $o_t\in\mathbb R^{93}$ 与十帧历史 $h_{{\rm prop},t}\in\mathbb R^{930}$：

$$
\begin{aligned}
o_t&=[a_{t-1},\ \omega_{b,t},\ q_t-q_{\rm def},\ \dot q_t,\ R_{wA,t}^{\mathsf T}g_w],\\
h_{{\rm prop},t}&=[\tilde o_{t-9},\ldots,\tilde o_t],\qquad q_{\rm def}=q_{\rm nom}+b_q .
\end{aligned}
\tag{1}
$$

$g_w=(0,0,-1)$，$\omega_b=R_{bw}\omega_w$，$q_{\rm nom}$ 为标称姿态，$b_q$ 为标定偏移。含噪输入 $\tilde o_t$ 按表 1 构造，回合初始化时，历史观测的各时间位置均取首帧含噪观测。参考目标 $g_t\in\mathbb R^{67}$：

$$
g_t=\left[
\bar q_{f_t},\ \dot{\bar q}_{f_t},\
\operatorname{vec}_{\rm row}\!\left((R_{wA,t}^{\mathsf T}\bar R_{wA,f_t})_{:,1:2}\right),\
R_{wA,t}^{\mathsf T}(\bar p_{A,f_t}-p_{A,t})
\right].
\tag{2}
$$

$f_t$ 为参考帧；$\operatorname{vec}_{\rm row}$ 按行展开前两列。

**表 1　观测分量及均匀噪声半幅 [2]。各输入按表中顺序拼接。**

| 输入 | 分量 | 维度 | 单位 | 噪声半幅 |
| --- | --- | ---: | --- | ---: |
| $o_t$ | 上一步动作 $a_{t-1}$ | 29 | — | 0 |
| $o_t$ | 根部角速度 $\omega_b$ | 3 | rad/s | 0.2 |
| $o_t$ | 关节偏移 $q-q_{\rm def}$ | 29 | rad | 0.01 |
| $o_t$ | 关节速度 $\dot q$ | 29 | rad/s | 0.5 |
| $o_t$ | 躯干投影重力 $R_{wA}^{\mathsf T}g_w$ | 3 | — | 0.05 |
| $g_t$ | 参考关节位置／速度 $[\bar q,\dot{\bar q}]$ | 58 | rad／rad/s | 0 |
| $g_t$ | 相对姿态前两列 | 6 | — | 0.05 |
| $g_t$ | 相对锚点位置 | 3 | m | 0.25 |

各观测分量加入表 1 所列均匀扰动后拼接，并截断至 $[-100,100]$；缩放系数均为 1。真实采集与想象展开均在每个新观测帧采样扰动，历史帧不重复加噪。物理动力学监督、价值网络及潜变量对齐目标使用无附加观测噪声的参考量；指令编码器使用已采集的带噪本体历史。评估时关闭观测扰动。

真实环境仅计算本体、参考目标及深度三个观测组，处理均沿用 PHP。真实身体位姿与速度直接读取仿真器；位姿定义于连杆原点，线速度定义于质心。回放与想象状态由可微 FK 恢复相同物理量。

两个目标编码器输出 32 维潜变量，并与本体历史共同输入控制器 $\mathcal D$。指令分支先编码本体历史与有界视觉特征，再注入速度指令：

$$
\begin{aligned}
z_{{\rm ref},t}&=E_r(\tilde g_t),&
z_{{\rm depth},t}&=E_D(D_{{\rm norm},t}),\\
h_{c,t}&=E_c^{\rm feat}([h_{{\rm prop},t},\operatorname{clip}(z_{{\rm depth},t},-1,1)]),\\
z_{{\rm cmd},t}&=\tanh\!\left(W_c[h_{c,t},c_t]+b_c\right),&
a_t^k&=\mathcal D([h_{{\rm prop},t},z_{k,t}]),\quad k\in\{{\rm ref},{\rm cmd}\}.
\end{aligned}
\tag{3}
$$

$c_t=(v_x^h,v_y^h,\omega_z^w)$。真实采集 $\epsilon_t\sim\mathcal N(0,0.1^2I)$，想象与部署 $\epsilon_t=0$；PD 目标为

$$
a_{{\rm exec},t}=\operatorname{clip}(a_t+\epsilon_t,-100,100),\qquad
u_t=q_{\rm def}+a_{{\rm exec},t}.
\tag{4}
$$

想象历史及动作变化项使用未裁剪动作 $a_t$；动力学使用位置目标 $u_t$。
真实采集、潜变量对齐与部署采用 $z_{{\rm depth},t}=E_D(D_{{\rm norm},t})$；想象仅编码起点缓存图像，后继视觉特征按 B.3 递推。潜变量对齐保留对 $E_D$ 的梯度；想象策略在视觉输入处停止梯度。

### A.2 网络结构

**表 2　网络结构与维度。除特别标明外，MLP 隐层为 Linear–LayerNorm–GELU；CNN 及其投影层使用 ELU。**

| 模块 | 输入→隐层→输出 | 输出处理 |
| --- | --- | --- |
| 参考编码器 $E_r$ | $67\to256\to256\to32$ | Tanh |
| 指令特征 $E_c^{\rm feat}$ | $962\to256\to256$ | 末层 Linear–$\mathrm{LN}_0$–Tanh |
| 指令输出头 | $[h_c,c]\in\mathbb R^{259}\to32$ | Linear–Tanh |
| 共享控制器 $\mathcal D$ | $962\to512\to256\to128\to29$ | 线性 |
| 深度编码器 $E_D$ | PHP CNN：Conv $1\to16\to32\to64$；全局平均池化；$64\to32$ | CNN 输出后接 $\mathrm{LN}_0$–Tanh；卷积核 5/3/3，stride 2，padding 2/1/1 |
| 高程编码器 $E_M$ | Conv $2\to8\to16$；Flatten；$384\to64\to32$ | ELU；卷积核 3，stride 2，padding 1 |
| 动力学网络 $F_\theta$ | $162\to2048\to2048\to2048\to35$ | 线性 |
| 视觉预测 $F_\psi$ | $194\to256\to256\to32$ | 归一化视觉增量；输出层零初始化 |
| 参考价值函数 $V_r$ | $200\to256\to128\to1$ | 线性 |
| 指令价值函数 $V_c$ | $204\to256\to128\to1$ | 线性 |

$\mathrm{LN}_0$ 为无可学习仿射参数的 LayerNorm，$\epsilon=10^{-5}$。记原 PHP CNN 为 $C_D$，则 $E_D(D)=\tanh(\mathrm{LN}_0(C_D(D)))$；$z_{\rm depth}\in[-1,1]^{32}$，$h_c\in[-1,1]^{256}$。$E_c(h,c,z)$ 表示表 2 中指令特征与输出头的组合。原始三维指令仅在末级线性层与 $h_c$ 拼接，不经过联合输入归一化；共享控制器仍只读取本体历史与目标潜变量。

条件输入组织参考 DeepMimic [7]，受限幅值潜变量参考 SONIC 的 FSQ 表示 [8]。视觉 $\mathrm{LN}_0$–Tanh 与末级指令注入为本实现设计；不采用 FSQ、运动规划器或运动重建头。

控制器输出层的初始权重缩放为 0.01 倍，偏置初始化为零。两个价值网络具有独立参数，其输入为

$$
y_t^r=[x_t,\xi_t,E_M(M_t),g_t],\qquad
y_t^c=[x_t,\xi_t,E_M(M_t),c_t,\eta,\eta g_t].
\tag{5}
$$

$x=[p_z,R_{bw}g_w,R_{bw}v_w,\omega_b,q,\dot q]\in\mathbb R^{68}$，
$\xi=[\mu_f,b_q,\Delta p_{\rm COM}]\in\mathbb R^{33}$，其中 $\mu_f,\Delta p_{\rm COM}$ 为摩擦与躯干质心偏移。$\eta\in\{0,1\}$ 表示指令回合是否使用参考跟踪任务；随机任务的 $g_t$ 通道置零。任务标志与无噪声参考目标仅供 critic 使用，Actor 输入保持式 (3)。价值网络使用未归一化的 $x,\xi$。$E_M$ 为物理与视觉预测共享的高程编码器；$E_D$ 仅由 C.1 的真实状态潜变量对齐训练。

### A.3 地形与深度观测

高程 $M\in\mathbb R^{2\times15\times23}$ 包含相对高度 $z_{\rm terrain}-p_z$ 和有效性。网格与航向坐标系对齐，间距 0.05 m，范围 $\pm0.55\times\pm0.35$ m；每步双线性查询，无效高度置零。

场景网格由数据集实际箱体及地板组成，不使用固定容量或占位箱体。静态高程缓存在场景初始化时由 [IsaacLab `raycast_mesh`](https://isaac-sim.github.io/IsaacLab/v2.2.1/source/api/lab/isaaclab.utils.html#isaaclab.utils.warp.raycast_mesh) 批量生成。各场景取参考根轨迹的平面包围盒，向外扩展 2 m 后按 0.05 m 栅格取整；从网格最高点上方沿负 $z$ 方向取首次命中。无命中与场景补齐区域均无效。想象阶段仅对缓存插值，不调用射线或深度渲染。

**表 3　光轴深度输入。**

| 参数 | 设置 |
| --- | --- |
| 安装位置／水平视场角 | 躯干／89.5° |
| 局部位置／Euler 角 | (0.01,0.01,0.44) m／(1,27,1)° |
| 数据坐标旋转 | 局部旋转后接 Euler (−90,0,−90)° |
| 图像 | $60\times106$；裁上 2 行、左右各 4 列；双三次抗锯齿缩放至 $58\times87$ |
| 深度归一化 | 原始值裁至 [0.3,3.0] m；重采样后上限为 3 m，低于 0.15 m 的值赋为最大量程；$D_{\rm norm}=(D-0.3)/2.7-0.5$ |
| 控制／曝光／延迟 | 50 Hz／50 Hz；每环境每步抽取 $\ell_t\sim\mathcal U\{3,4\}$，即 60／80 ms；缓冲长度 6 |
| 时间缓冲初始化 | 首个带噪图像重复 6 次，沿用 PHP 的回合重置处理 |
| 边缘错位 | Sobel 幅值 >1，概率 0.9，掩码膨胀 3×3，随机取 3×3 邻域值 |
| 边缘置空 | Sobel 幅值 >0.6 且邻域最大深度 >2.5 m，概率 0.7 置为 3 m；两种边缘增强均排除图像边界各 3 像素 |
| 孔洞 | 归一化 Perlin <0.2 且深度处于 (0.2,2.0) m 时置为 3 m |
| 深度噪声 | 像素 $\epsilon_{i,t}\sim\mathcal N(0,0.03^2)$ m；环境固定偏置 $b_i^D\sim\mathcal N(0,0.03^2)$ m |
| 安装随机化 | 平移各轴 ±0.025 m，Euler ±(2.5,3,2.5)° |
| 自遮挡 | 机器人肢体，不含躯干与头部 |
| 渲染管理 | PHP ObservationManager 在真实观测刷新时为全部环境曝光；策略与回放仅取指令环境图像，想象轨迹不渲染 |
| 视觉输入梯度 | 真实状态潜变量对齐更新 $E_D$；想象回报与模型损失不更新 $E_D$ |

深度增强采用 PHP 的传感器模型 [2]。图像扰动与米制噪声先于归一化，归一化后不截断。外参与深度偏置在传感器初始化时采样，并在后续回合中固定。记 $D_{{\rm norm},t}$ 为 PHP 输出的已延迟、带噪归一化图像。策略与回放均取此输出，不另建图像目标或传感器处理流程。回合重置通过 PHP 观测管理器显式重置相机缓存；终止观测查询使用缓存，不推进曝光与延迟历史。

## B. 可微动力学

### B.1 速度增量与积分

$x,u$ 的经验统计量由真实转移更新，$p_z$ 为世界高度。动力学输入与 35 维输出：

$$
\begin{aligned}
x_{\rm norm}&=(x-\mu_x)/(\sigma_x+10^{-2}),&
u_{\rm norm}&=(u-\mu_u)/(\sigma_u+10^{-2}),\\
\xi_{\rm norm}&=[(\mu_f-0.75)/0.45,\ -b_q/0.01,\ \Delta p_{\rm COM}/0.05],\\
[\Delta v_b,\Delta\omega_b,\Delta\dot q]
&=F_\theta([x_{\rm norm},u_{\rm norm},\xi_{\rm norm},E_M(M)]).
\end{aligned}
\tag{6}
$$

控制步长 $\Delta t=0.02$ s，物理子步数 $n_{\rm sub}=4$，$\kappa=(n_{\rm sub}+1)/(2n_{\rm sub})=5/8$。状态转移 $\mathcal F$ 采用

$$
\begin{aligned}
\Delta v_w&=R_{wb}\Delta v_b,&
p'_w&=p_w+\Delta t(v_w+\kappa\Delta v_w),\\
Q'_{wb}&=\operatorname{normalize}\!\left(Q_{wb}\otimes
 \operatorname{Exp}[\Delta t(\omega_b+\kappa\Delta\omega_b)]\right),&
q'&=q+\Delta t(\dot q+\kappa\Delta\dot q),\\
v'_w&=v_w+\Delta v_w,&
\omega'_w&=R_{wb}(\omega_b+\Delta\omega_b),\\
\omega'_b&=R_{bw}'\omega'_w,&
\dot q'&=\dot q+\Delta\dot q.
\end{aligned}
\tag{7}
$$

$\operatorname{Exp}$ 为旋转向量到四元数的映射；根部速度增量在当前身体坐标系表达，积分后重新表达角速度。

### B.2 动力学损失

使用记录的 $u_{0:H_{\rm wm}-1}$ 从真实起点自回归展开 $H_{\rm wm}=8$ 步。采样完整连续窗口，终止仅允许出现在末步；监督目标取重置和推扰前状态。

$$
e_{\rm norm}=
\left[
\frac{\hat p-p}{0.01\ {\rm m}},
\frac{\operatorname{vec}(\hat R-R)}{\sqrt2\,0.02},
\frac{\hat q-q}{0.1\ {\rm rad}},
\frac{\hat{\dot q}-\dot q}{3.14\ {\rm rad/s}}
\right]\in\mathbb R^{70},\qquad
\mathcal L_{\rm wm}=
\frac{1}{70BH_{\rm wm}}\sum_{n=1}^{B}\sum_{t=1}^{H_{\rm wm}}
\lVert e_{{\rm norm},nt}\rVert_2^2 .
\tag{8}
$$

### B.3 视觉潜状态

令 $z_t=E_D(D_{{\rm norm},t})\in\mathbb R^{32}$。视觉预测保留 B.1 的物理转移，另以当前状态、实际 PD 目标、高程与视觉特征预测残差：

$$
\begin{aligned}
z_{t,{\rm norm}}&=(z_t-\mu_z)\oslash\sigma_z,\\
\hat z_{t+1}&=\hat z_t+\sigma_{\Delta z}\odot
F_\psi([x_{\rm norm},u_{\rm norm},\xi_{\rm norm},E_M(M),\hat z_{t,{\rm norm}}]).
\end{aligned}
\tag{8a}
$$

式 (6) 与式 (8a) 共用当前步的状态、控制、上下文及高程编码。模型采用 BF16 时，价值输入的高程编码仍独立以 FP32 计算；模型采用 FP32 时共用该编码。共享计算不跨越视觉监督中的物理停止梯度边界。

$\mu_z,\sigma_z,\sigma_{\Delta z}$ 分别为真实图像编码的均值、标准差及相邻编码增量的 RMS；以系数 0.01 更新 EMA，尺度下限为 $10^{-3}$。该 EMA 仅更新统计量，不维护目标编码器。

真实监督编码采用 A.2 的有界 $E_D$。式 (8a) 的预测器、递推及损失保留未截断的 $\hat z_t$；策略消费预测时使用 $\operatorname{clip}(\hat z_t,-1,1)$，与式 (3) 的视觉输入范围一致。

起点 $\hat z_0=\operatorname{sg}(E_D(D_{{\rm norm},0}))$，监督目标 $z_t^\star=\operatorname{sg}(E_D(D_{{\rm norm},t}))$；按记录动作最多递推 $H_{\rm vis}=8$ 步。令 $m_{nt}^{\rm vis}$ 为有效前缀掩码，$N_{\rm vis}=\sum_{n,t}m_{nt}^{\rm vis}$：

$$
\begin{aligned}
v_z&=\max\!\left(10^{-6},\frac{1}{32N_{\rm vis}}
\sum_{n,t}m_{nt}^{\rm vis}\lVert z_{nt}^\star-\bar z^\star\rVert_2^2\right),\\
\mathcal L_z&=\frac{1}{32N_{\rm vis}v_z}
\sum_{n,t}m_{nt}^{\rm vis}\lVert\hat z_{nt}-z_{nt}^\star\rVert_2^2,\\
\mathcal L_{\rm model}&=\mathcal L_{\rm wm}+\mathcal L_z .
\end{aligned}
\tag{8b}
$$

$\bar z^\star=\sum_{n,t}m_{nt}^{\rm vis}z_{nt}^\star/N_{\rm vis}$。掩码在首次失效后恒为零；均值、方差与损失仅计有效转移。终止步的后继图像来自重置后的采集槽，该视觉步也被屏蔽；物理状态监督仍保留终止步。视觉展开中的物理转移停止梯度，$\mathcal L_z$ 仅更新 $F_\psi,E_M$；$F_\theta$ 仍由式 (8) 监督。起点与目标编码均在 `no_grad` 下计算，模型优化器不持有 $E_D$。

缓存、残差预测与方差归一化误差参考 [5]。保留 PHP 的 $58\times87$ 输入及延迟；独立视觉预测网络、视觉批量及真实状态对齐训练 $E_D$ 为本实现设置。

## C. 策略优化

### C.1 BPTT

任务 $k\in\{r,c\}$ 使用 $H_\pi=32$ 步想象。令 $d_{t+1}$ 为解析终止概率，$S_0=1$，$S_{t+1}=S_t(1-d_{t+1})$：

$$
J_k=\sum_{t=0}^{H_\pi-1}\gamma^tS_t r^k_{t+1}
+\gamma^{H_\pi}S_{H_\pi}
\min\!\left(V_k(y_{H_\pi}^k),V_{\max}^k\right),\qquad
\mathcal L_r=-\mathbb E[J_r].
\tag{9}
$$

令 $f=f_0$。参考跟踪任务在 $\hat s_{t+1}$ 上按 $\bar s_{f+t}$ 计算奖励，终点价值使用 $\bar s_{f+H_\pi}$；其起点要求 $f+H_\pi\le f_{\rm end}$。随机任务不受参考片尾限制。指令想象的起点视觉编码与各步预测特征在进入 Actor 前停止梯度；物理状态、动作与奖励间的 BPTT 路径保留。

**真实状态上的潜变量对齐。** 从指令回放读取 $(s,h_{\rm prop},c,D_{\rm norm},f)$，其中 $f$ 为采集时的 `goal_frame`：

$$
\begin{aligned}
z^\star&=\operatorname{sg}\!\left(E_r(g(s,\bar s_f))\right),\\
z^c&=E_c(h_{\rm prop},c,E_D(D_{\rm norm})).
\end{aligned}
\tag{10a}
$$

$g$ 由真实状态及推进后的参考帧重算，不读取指令环境中固定场景用的 PHP 帧号。目标 $z^\star$ 每次由当前参考编码器计算，不写入回放。

令 $I_{\rm ref}$ 表示指令源于匹配参考，$I_{\rm obs}$ 表示本体根姿态缓存与当前状态一致，$I_{\rm active}$ 表示未超过最后有效参考帧。$I_{\rm obs}$ 使用四元数符号无关的最大分量误差，阈值为 $10^{-5}$，不依赖高程扫描位姿。沿用 PHP 的锚点位置、投影重力 Z 分量及末端位置误差 $e_p,e_g,e_{\rm ee}$，有效掩码为

$$
m=I_{\rm ref}I_{\rm obs}I_{\rm active}
\,\mathbf 1[e_p\le0.5\ {\rm m}]
\,\mathbf 1[e_g\le0.8]
\,\mathbf 1[e_{\rm ee}\le0.5\ {\rm m}] .
\tag{10b}
$$

误差定义及阈值来自 PHP；$e_{\rm ee}$ 对双手、双脚取最大位置误差。掩码仅控制对齐监督，不切换回合任务。参考跟踪超阈值时终止；随机任务不使用参考对齐。掩码针对动作前状态，其后发生终止不额外屏蔽此状态。

$$
\mathcal L_{\rm align}=
\frac{\sum_{i=1}^{B_{\rm align}}m_i\lVert z_i^c-z_i^\star\rVert_2^2}
{32\max(1,\sum_i m_i)},\qquad
\mathcal L_c=-\mathbb E[J_c]+\lambda_{\rm align}\mathcal L_{\rm align},\quad \lambda_{\rm align}=0.1 .
\tag{10c}
$$

$\mathcal L_{\rm align}$ 仅更新 $E_D,E_c$，不经过控制器。参考目标停止梯度，$E_r,\mathcal D$ 由同轮 $\mathcal L_r$ 更新。对齐与指令想象梯度累积后执行一次指令优化器更新；无有效样本时不产生 CNN 梯度。

潜变量 MSE、参考目标停止梯度及权重 0.1 采用 SuperMimic [1, G.1]。本实现将监督施加于缓存真实深度状态，并按回合混合参考跟踪与速度目标。参考仅提供训练目标的设计参照 GfR [9]；不采用其外力辅助或任务混合课程。该组合为本实现适配，不包含教师动作蒸馏或运动重建损失。

### C.2 价值学习

价值目标采用 $\lambda$ 回报，$B$ 为分支批量：

$$
\begin{aligned}
G_{H_\pi}&=V_k(y_{H_\pi}^k),\\
G_t&=r_{t+1}+\gamma(1-d_{t+1})
\left[(1-\lambda)V_k(y_{t+1}^k)+\lambda G_{t+1}\right],\\
y_t^{\rm target}&=\operatorname{sg}\!\left(\min(G_t,V_{\max}^k)\right),\\
\mathcal L_{V_k}&=\frac{1}{BH_\pi}\sum_{n,t}
\left(V_k(\operatorname{sg}(y_{nt}^k))-y_{nt}^{\rm target}\right)^2 .
\end{aligned}
\tag{11}
$$

$V_{\max}^r=V_{\max}^c=12$，指令上界取两种任务的最大单步正奖励。递推结果按价值上界截断，各时间步采用等权均方误差。

**表 4　梯度分工。固定参数模块保留输入导数。**

| 目标 | 更新参数 | 梯度路径中的固定模块 |
| --- | --- | --- |
| $\mathcal L_{\rm wm}$ | $F_\theta,E_M$ | — |
| $\mathcal L_z$ | $F_\psi,E_M$ | 物理展开、起点与目标编码停止梯度 |
| $\mathcal L_{\rm align}$ | $E_D,E_c$ | 参考潜变量目标停止梯度 |
| $\mathcal L_r$ | $E_r,\mathcal D$ | $\mathcal F,V_r$ |
| $\mathcal L_{V_r}$ | $V_r$ | 轨迹与目标停止梯度 |
| $-\mathbb E[J_c]$ | $E_c$ | $\mathcal F,\mathcal D,V_c$；视觉特征停止梯度 |
| $\mathcal L_{V_c}$ | $V_c$ | 轨迹与目标停止梯度 |

## D. 任务目标

$r^k=\Delta t\sum_iw_i^kf_i^k$。指令任务由回合内固定标志 $\eta$ 选择：

$$
r^c=\eta r^{\rm PHP}+(1-\eta)r^{\rm vel},\qquad
d_c=\eta d_r+(1-\eta)d_{\rm vel}.
\tag{11a}
$$

参考指令使用 D.1 的全部 PHP 跟踪项，不叠加 D.2 的速度或默认站姿惩罚。随机指令仅使用 D.2。参考运动的高度目标由锚点及身体位置跟踪给出，不另设固定根高度。

记 $\sigma(x)=(1+e^{-x})^{-1}$，
$\theta(R,\bar R)=\arccos((\operatorname{tr}(R^{\mathsf T}\bar R)-1)/2)$。软关节限位：

$$
P_\alpha(q)=\sum_j[(q_j^{\rm lo}(\alpha)-q_j)_+
+(q_j-q_j^{\rm hi}(\alpha))_+],\quad
q^{\rm lo/hi}(\alpha)=q^{\rm mid}\mp\frac{\alpha}{2}(q^{\max}-q^{\min}),
\quad (x)_+=\max(x,0).
\tag{12}
$$

### D.1 参考跟踪

跟踪集合 $\mathcal B$ 为 pelvis、torso 及双侧 hip-roll、knee、ankle-roll、shoulder-roll、elbow、wrist-yaw；末端集合 $\mathcal E$ 为双侧 ankle-roll、wrist-yaw。身体目标按动作前锚点对齐：

$$
\begin{aligned}
R_\Delta&=\operatorname{Yaw}(R_{wA,t}\bar R_{wA,f+t}^{\mathsf T}),\\
\tilde p_j&=p_{A,t}+e_z(\bar p_{A,z}-p_{A,z})
+R_\Delta(\bar p_j-\bar p_A),\qquad
\tilde R_j=R_\Delta\bar R_j .
\end{aligned}
\tag{13}
$$

$e_z=(0,0,1)$；$\operatorname{Yaw}$ 提取相对旋转的 yaw。参考分支首步沿用采集时对齐目标；指令分支按实际状态和推进后的参考帧重算。锚点及速度目标使用世界坐标。

**表 5　参考奖励 [2]。位置、姿态、线速度、角速度尺度单位依次为 m、rad、m/s、rad/s。**

| 项 | $f_i^r$ | $w_i^r$ |
| --- | --- | ---: |
| 锚点位置 | $\exp(-\lVert p_A-\bar p_A\rVert_2^2/0.3^2)$ | 1 |
| 锚点姿态 | $\exp(-\theta(R_A,\bar R_A)^2/0.4^2)$ | 1 |
| 身体位置 | $\exp(-\operatorname{mean}_{j\in\mathcal B}\lVert p_j-\tilde p_j\rVert_2^2/0.3^2)$ | 1 |
| 身体姿态 | $\exp(-\operatorname{mean}_{j\in\mathcal B}\theta(R_j,\tilde R_j)^2/0.4^2)$ | 1 |
| 身体线速度 | $\exp(-\operatorname{mean}_{j\in\mathcal B}\lVert v_j^w-\bar v_j^w\rVert_2^2/1^2)$ | 1 |
| 身体角速度 | $\exp(-\operatorname{mean}_{j\in\mathcal B}\lVert\omega_j^w-\bar\omega_j^w\rVert_2^2/3.14^2)$ | 1 |
| 动作变化 | $\lVert a_t-a_{t-1}\rVert_2^2$ | −0.1 |
| 关节限位 | $P_{0.90}(q)$ | −10 |

终止概率为

$$
e_{\rm track}=\left[
\lVert p_A-\bar p_A\rVert_2,\
\left|(R_A^{\mathsf T}g_w)_z-(\bar R_A^{\mathsf T}g_w)_z\right|,\
\max_{j\in\mathcal E}\lVert p_j-\tilde p_j\rVert_2
\right],\quad
d_r=\sigma\!\left(\frac{\max(e_{\rm track}/[0.5,0.8,0.5])-1}{0.05}\right).
\tag{14}
$$

真实失败为任一分量超阈值；三阈值单位分别为 m、无量纲、m。片段结束及 10 s 超时截断。

### D.2 随机速度任务

$v_h=R_{wh}^{\mathsf T}v_w$，$u_T^h=R_{wh}^{\mathsf T}R_{wT}e_z$，
$\omega_T^h=R_{wh}^{\mathsf T}\omega_T^w$；$T$ 表示 torso，$U$ 为腰、肩、肘、腕 17 个关节。站立门控及近地权重：

$$
I_0=\mathbf1[\lVert c_{xy}\rVert_2<0.1\ \land\ |c_z|<0.1],\qquad
h_{\rm root}=p_z-z_{\rm ground},\quad
h_f=p_{f,z}-z_{\rm ground},\quad
\rho_f=\sigma((0.05-h_f)/0.02).
\tag{15}
$$

$z_{\rm ground}$ 取有效高程最低面，无有效点时取环境原点高度；仅用于最低高度终止及近地脚滑估计，不作为站姿高度目标。足部位置取 ankle-roll 原点，速度取刚体质心速度。

**表 6　随机速度任务奖励。† 表示基于所引方法调整。**

| 项 | $f_i^c$ | $w_i^c$ | 来源 |
| --- | --- | ---: | --- |
| 平面速度 | $\exp(-\lVert v^h_{xy}-c_{xy}\rVert_2^2/0.25)$ | 2 | [1, A.6][sm-reward] |
| 偏航速度 | $\exp(-(\omega_z^w-c_z)^2/0.5)$ | 2 | [1, A.6][sm-reward] |
| 动作变化 | $\lVert a_t-a_{t-1}\rVert_2^2$ | −0.3 | [1, A.6][sm-reward] |
| 关节限位 | $P_{0.95}(q)$ | −2 | [1, A.6][sm-reward]；$\alpha=0.95$（本研究） |
| 躯干摆动 | $\lVert\omega^h_{T,xy}\rVert_2^2$ | −0.05 | [1, A.6][sm-reward] |
| 躯干直立 | $\lVert u^h_{T,xy}\rVert_2^2$ | −4 | [3][ul-upright]、[4][il-upright]† |
| 站立姿态 | $I_0\lVert q-q_{\rm nom}\rVert_2^2$ | −0.5 | [3, 奖励库][ul-standing]† |
| 运动时上体姿态 | $(1-I_0)\lVert q_U-q_{{\rm nom},U}\rVert_2^2$ | −0.1 | [3][ul-pose]† |
| 站立关节速度 | $I_0\lVert\dot q\rVert_2^2$ | −0.01 | [3][ul-joint-velocity]† |
| 近地脚滑 | $\sum_{f\in\{L,R\}}\rho_f\lVert v^w_{f,xy}\rVert_2^2$ | −0.2 | [3][ul-slip]、[4][il-slip]† |

† 直立项作用于躯干，系数 −4 取自 [1]；脚滑项采用高度 sigmoid 与速度平方的乘积，系数 −0.2 取自 [3]。姿态平方惩罚、站走门控、相应权重及 0.05/0.02 m 近地尺度为本研究设置。站姿项参考 [3] 的奖励库，而非其 G1 默认奖励配置。

根部向上轴 $u_{\rm root}^w=R_{wb}e_z$；失败边界为 $h_{\rm root}<0.25$ m 或 $1-u_{{\rm root},z}^w>1.5$，平滑终止为

$$
d_{\rm vel}=\sigma\!\left[
\frac{1}{0.05}\max\left(
\frac{0.25-h_{\rm root}}{0.25},\
\frac{1-u_{{\rm root},z}^w-1.5}{1.5}
\right)\right].
\tag{16}
$$

随机指令回合按上述失败条件或 10 s 上限结束。参考指令回合使用 D.1 的跟踪终止，参考结束按截断处理。

## E. 采样与训练流程

### E.1 数据与指令

两分支使用 `data.registries` 指定的 locomotion、low/high-step、low/high-climb，保留动作与场景配对及每段 10 个变体。当前统一集合为 296 条原动作与 32 条新增动作，共 328 条；已排除三个肩关节异常片段。使用该集合时由启动命令传入对应注册表。两分支的真实转移共同用于世界模型训练。

**表 7　指令分布。**

| 参数 | 分布 |
| --- | --- |
| 指令分支初态 | 在五类数据合并后的完整帧轴上均匀采样 |
| 任务来源 | 每次重置选择参考／随机，概率 0.5／0.5；回合内固定 |
| 数值重采样 | 随机任务在重置及每 250 个控制步（5 s）采样 |
| 参考指令 | 片段内居中 25 帧速度均值，逐分量裁至下列范围；随参考帧推进 |
| 随机指令 | 三个分量在各自区间独立均匀采样，随后以 0.1 概率将整个向量置零 |
| 前后 | $[-1.5,2.0]$ m/s |
| 横移 | $[-1.32,1.32]$ m/s |
| 转向 | $[-3.35,3.35]$ rad/s |

0.1 为随机来源的条件置零概率。指令回合的场景索引固定为重置帧，奖励与对齐使用的 `goal_frame` 随时间推进；参考任务在片尾截断，不切换为随机任务。一次想象展开中任务来源保持不变，随机指令保持固定，参考指令随相位推进。参考速度的 25 帧平滑采用 [1, G.1]；回合内固定任务为本实现设置。参考分支按 E.2 的回报课程采样初态；指令回报不参与该课程更新。

回合来源各占 0.5 不保证转移帧数等量。指令 BPTT 起点按任务分层，参考与随机任务各占一半；每层内均匀抽取合法起点。若某层暂无法提供合法起点，则仅抽取另一层。该分层不改变真实采集、物理模型回放或对齐样本池，不引入额外课程参数。

### E.2 课程与回放

参考序列按约 1 s 划分时间区间，每 20 步估计回报。自举值在失败终止时取零，在序列结束时取全局分箱价值均值，其余情况取下一帧所在分箱的价值。样本按环境、回合和分箱聚合；历史样本计数截断至 256 后，与新增样本加权合并。$N_{\rm bins},V_i^{\rm bin},e_i^{\rm hist}$ 分别为箱数、分箱价值和历史关注累计量：

$$
p_i^{\rm focus}=\operatorname{softmax}_i(-25V_i^{\rm bin}/12),\quad
e_i^{\rm hist}\leftarrow e_i^{\rm hist}+(p_i^{\rm focus})^2,\quad
p_i=\frac{0.5}{N_{\rm bins}}+0.4p_i^{\rm focus}
+0.1\frac{e_i^{\rm hist}}{\sum_j e_j^{\rm hist}} .
\tag{17}
$$

**表 8　回放分布。**

| 用途 | 起点分布 | 约束 |
| --- | --- | --- |
| 动力学 | 均匀选有合法窗口的环境，再均匀选窗口 | 连续 8 步，末步可终止 |
| 视觉预测 | 均匀选有有效视觉边的指令环境，再均匀选起点 | 最多 8 步，至少 1 条有效边；首次重置、终止、推扰、参考切换或观测失效起屏蔽后缀 |
| 参考策略 | 分支内合法时间步与环境索引对的均匀分布 | 完整未来参考窗口；观测历史限制在同一回合 |
| 指令策略 | 按参考／随机任务各半分层，层内均匀抽取合法时间步与环境索引对 | 单层为空时使用另一层；起点读取缓存深度，参考任务需完整未来参考窗口 |
| 潜变量对齐 | 指令环境中观测有效的时间步与环境索引对均匀采样 | 采用式 (10b) 掩码；不要求未来想象窗口或后继图像 |

视觉序列的后继图像必须已写入回放；不足 8 步的尾部以已写入槽填充并置零掩码。完全没有有效视觉边时跳过该轮视觉损失，继续物理模型更新，视觉损失日志记为缺失值。

物理转移统一记录重置前的后继状态，终止步保留动力学监督；跨回合与状态跳变由连续性标记及序列掩码处理，不另存物理目标有效字段。

仅指令环境保存实际输入 $D_{{\rm norm},t}$；后继图像由下一时间槽读取，不另存副本或六帧历史。参考目标按保存的状态和 `goal_frame` 在更新时重算，回放不缓存目标潜变量。8 位图像缓存参考 [6]。为保留 PHP 高斯噪声的尾部，每幅图像独立保存 FP32 最小值 $m$ 与跨度 $\rho$，采用

$$
m=\min_{ij}D_{ij},\qquad \rho=\max_{ij}D_{ij}-m,\qquad
b_{ij}=\operatorname{round}\!\left(255\,\frac{D_{ij}-m}{\rho}\right),\qquad
\tilde D_{ij}=m+\rho\,b_{ij}/255 .
\tag{17a}
$$

$b$ 以 uint8 存储；$\rho=0$ 时取 $b=0$，恒图精确恢复。忽略 FP32 舍入时，$\lvert\tilde D-D\rvert\le\rho/510$；不施加固定区间截断。逐图仿射范围为本地适配，非 [6] 的固定范围压缩。真实策略仍接收原 PHP 浮点图像，回放训练与想象起点使用解码值。

在 $1000\times2048\times58\times87$ 配置下，图像占 9.62 GiB，范围参数占 0.015 GiB。双分支回放不保存未使用的 PHP actor/critic 观测；包括物理转移及参考有效标记在内约 15.87 GiB，参数表及运行张量另计。非双分支回放保持原字段。

**算法 1　双分支联合优化。**

```text
初始化网络、优化器及 4096 环境；采集 64 步填充回放。
for i = 1 ... 32000:
    采集 2 或 3 个真实控制步（交替）；保存状态、观测历史、深度及参考相位。
    更新动力学输入统计量与参考课程。
    执行 10 次模型更新：
        物理窗口 batch 2048，展开 8 步，计算 Lwm。
        视觉窗口 batch 256，编码真实图像并更新视觉统计 EMA。
        有视觉起点时，起点与目标编码停止梯度，最多递推 8 步，按有效前缀计算 Lz。
        更新物理模型、高程编码器及视觉预测器。
    if i > 500:
        依次采样参考、指令起点，各 2048 个。
        展开参考轨迹 32 步，更新 Er、D，再拟合 Vr。
        从缓存深度编码指令起点；递推物理状态和视觉特征 32 步，不渲染。
        按回合任务选择 PHP 跟踪或速度奖励与对应终止；固定 D、ED 与模型，累积 Ec 梯度。
        独立采样 4096 个真实指令状态，重算参考潜变量及有效掩码。
        累积 Lalign 对 ED、Ec 的梯度；执行一次指令优化器更新。
        拟合 Vc。
```

## F. 实现与评估设置

### F.1 训练超参数

**表 9　训练参数。**

| 参数 | 值 |
| --- | --- |
| 预算／种子 | 32,000 轮（含预热）／42 |
| 环境数／分配 | 4,096／参考与指令各半 |
| 控制／物理步长 | 0.02／0.005 s |
| 回放／预填充／预热 | 每环境 1,000 步（CPU）／64 步／500 轮 |
| WM batch／horizon／更新次数 | 2,048／8／10 |
| 视觉 batch／horizon | 256／8；每次模型更新独立抽样 |
| 潜变量对齐 batch／microbatch | 4,096／512；`train.alignment_batch=${train.policy_batch}` |
| 潜变量对齐权重／归一化 | $\lambda_{\rm align}=0.1$／有效样本数与 32 个潜变量分量平均 |
| 视觉预测权重 | 1 |
| 视觉统计 EMA／尺度下限 | 0.01／$10^{-3}$ |
| 视觉损失方差下限 | $10^{-6}$ |
| 策略 batch／horizon／microbatch | 每分支 2,048／32／512 |
| 采集比 UTD | 0.4 外层迭代／每环境控制步 |
| $\gamma,\lambda$ | 0.99，0.95 |
| critic | 5 epochs × 4 minibatches；原始价值尺度 |
| 学习率 | 固定 $2\times10^{-4}$ |
| Adam | actor $\beta=(0.9,0.95)$；WM/critic $(0.9,0.999)$；$\epsilon=10^{-8}$，无衰减 |
| Muon | momentum 0.95，Nesterov，NS 5 步，weight decay 0.1，`match_rms_adamw` |
| NS 系数／$\epsilon$ | (3.4445,−4.7750,2.0315)／$10^{-7}$ |
| 梯度裁剪 | 全局范数 1；actor 再逐元素裁至 ±0.1 |
| 数值 | WM 网络 BF16，积分 FP32；单步 `fullgraph`、32 步完整 BPTT；双分支策略更新使用 CUDA Graph |
| 编译选项 | PyTorch 2.7 的指令单步禁用 `inplace_buffers`，规避混合反馈反传的调度错误；保留 `fullgraph` |

Muon 更新各 MLP 的中间 Linear 权重，其余参数使用 Adam。梯度按每块 512 个样本累积；填充样本不参与损失计算。

策略更新在同一 CUDA 流中预执行并捕获，重放包含两分支展开、反向传播及优化器更新；整体捕获方式参考 [1 的开源实现][sm-capture]。捕获准备后恢复参数、优化状态与随机数状态，不计入训练轮数。有效对齐样本为空时使用独立图，保持深度编码器的梯度为空及优化器跳过语义。世界模型更新与真实采集在图外执行，通过流依赖保证读写顺序；学习率保持表 9 的固定值。

视觉 batch 256 是本机预算；InstinctMJ [5] 的原始视觉监督窗口数为 2048，本设置不构成其完整超参数复现。预热 500 轮仅更新世界模型，之后每轮联合更新参考回报、指令回报与潜变量对齐。

双分支日志共 43 条：Train 2、Reward 8、Tracking 10、Loss 6、WorldModel 12、Runtime 5。潜变量对齐记录 `Loss/command_latent_alignment_loss` 和 `Loss/reference_valid_fraction`，未来视觉预测记录 `WorldModel/depth_latent_loss`。`last.pt` 共同保存策略、世界模型、视觉预测器、编码器统计量及优化状态；`command.pt` 保存部署策略及输入配置。恢复时加载同一检查点中的编码器与预测器。

### F.2 域随机化

**表 10　物理随机化、初态扰动与动作探索。区间按均匀分布采样。**

| 参数 | 范围 |
| --- | --- |
| 摩擦 | [0.3,1.2] |
| 关节标定 | ±0.01 rad |
| 躯干 COM | x ±0.025 m，y/z ±0.05 m |
| 重置关节位置 | 参考位置 ±0.1 rad，随后裁至关节限位 |
| 重置根位置／RPY | ±[0.05,0.05,0.01] m／±[0.1,0.1,0.2] rad |
| 重置根线／角速度 | ±[0.1,0.1,0.05] m/s／±[0.1,0.1,0.1] rad/s |
| 推扰间隔 | [0.5,1.0] s |
| 线／角速度推扰 | ±[0.1,0.1,0.05] m/s／±[0.1,0.1,0.1] rad/s |
| 真实动作噪声 | $\mathcal N(0,0.1^2I)$ |
| 固定项 | 质量、惯量和 PD 增益固定；无动作延迟和额外关节状态扰动 |

物理上下文由共享摩擦系数、29 维关节标定偏移及 3 维躯干质心偏移组成。各接触面使用相同摩擦系数，踝部采用与其他关节相同的标定分布。初态扰动与推扰采用 PHP 的定义 [2]。表 10 的初态扰动作用于参考状态；旋转扰动左乘参考四元数，关节速度取参考值。相机随机化见表 3。

### F.3 低层控制

**表 11　执行器参数 [2]。单位：$K_p$ 为 N·m/rad，$K_d$ 为 N·m·s/rad，$\tau_{\max}$ 为 N·m。**

| 关节组 | $K_p$ | $K_d$ | $\tau_{\max}$ |
| --- | ---: | ---: | ---: |
| hip pitch/yaw、waist yaw | 40.179238471 | 2.557889765 | 88 |
| hip roll、knee | 99.098427777 | 6.308801854 | 139 |
| ankle pitch/roll、waist pitch/roll | 28.501246196 | 1.814445687 | 50 |
| shoulder pitch/roll/yaw、elbow、wrist roll | 14.250623098 | 0.907222843 | 25 |
| wrist pitch/yaw | 16.778327481 | 1.068141502 | 5 |

非零标称关节角（rad）：双侧 hip pitch −0.312、knee 0.669、ankle pitch −0.363、shoulder pitch 0.2、elbow 0.6；shoulder roll 左 0.2、右 −0.2。Isaac 使用隐式位置执行器，MuJoCo 使用 `implicitfast` 与 200 Hz PD：
$\tau=\operatorname{clip}(K_p(u-q)-K_d\dot q,-\tau_{\max},\tau_{\max})$。

### F.4 评估协议

**表 12　平地评估协议。$c=(v_x,0,0)$，$v_x$ 单位 m/s；两种初态各运行三例。**

| 案例 | 总时长 | 指令时间轴 |
| --- | ---: | --- |
| Stand | 15 s | [0,15) s：0 |
| Walk | 15 s | [0,15) s：0.5 |
| StartStop | 25 s | [0,5) s：0；[5,15) s：0.5；[15,25) s：0 |

初态为标称姿态（根高 0.76 m、零速度）及 `cfg0006_stand_2.0s_run_forward_1.4s_stand_2.0s_motion.npz` 首帧。MuJoCo 使用固定摩擦、标称相机安装及确定性动作输出；观测顺序、尺度及裁剪边界与训练相同，深度保持 50 Hz 与随机 3–4 步延迟。评估时关闭观测与图像扰动，统计末 2 s 的速度、躯干姿态和脚滑。站立与停止判据为平面速度 <0.05 m/s、平均绝对俯仰 <10°；行走判据为 $\lvert\bar v_x-0.5\rvert<0.1$ m/s。所有测试均要求无跌倒。

### F.5 验证范围

验证覆盖奖励与终止路由、参考片尾截断、潜变量对齐的梯度归属、编译一致性及图像回放时序。新方法尚未启动完整训练；这些检查不构成动作质量或越障性能证据。后续权重须完成原深度、遮挡深度及打乱时序深度的闭环对照。Actor 结构未变，旧策略仍可评估；204 维指令 critic 与旧 136 维训练状态不直接兼容。

## G. 参考文献

1. [SuperMimic, arXiv:2610.28480v3][sm-paper]：动力学、BPTT、共享控制器与双入口；速度奖励见表 A.6，指令设计见[附录 G][sm-command]。
2. PHP：[论文](https://arxiv.org/html/2602.15827v1)、[参考有效性 `which_motion`](../config_values/motion_command.py)、[观测与任务奖励](../config_values/terrain.py)、[本体及深度配置](../config_values/depth_distillation.py)、[深度处理](../../thirdparty/holosoma/src/holosoma/holosoma/managers/observation/terms/depth.py)、[相机参数](../../thirdparty/holosoma/src/holosoma/holosoma/sensors/warp/camera_config/d435i_depth_config.py)、[参考重置](../../thirdparty/holosoma/src/holosoma/holosoma/config_values/wbt/g1/command.py)、[G1 配置](../config_values/robot_config.py)。
3. [Unitree RL Lab, `4960b847`][ul-config]：G1 运动奖励与站立奖励库。
4. IsaacLab v2.3.0, `3c6e67bb`：[直立][il-upright]、[脚滑][il-slip]定义。
5. InstinctMJ SuperMimic, `03563ee02665f327425106372264070315673748`：[Latent 方法][im-method]、[图像回放][im-buffer]、[视觉损失与想象][im-runner]、[原始参数][im-config]。缓存、视觉残差、方差归一化误差及想象中的视觉停止梯度参考此实现。
6. Robot Parkour Learning, `5e1f4136f7fec9dac2741add63ca58d32090666f`：[深度缓存配置][rp-collect]、[uint8 压缩][rp-compress]。本实现使用逐图仿射范围以保留 PHP 归一化后未截断的噪声。
7. DeepMimic：[论文 §5.2、图 2][dm-paper]、[条件输入拼接][dm-network]。状态、目标与地形编码共同输入控制网络。
8. SONIC：[论文 §3.2][sonic-paper]、[FSQ 配置][sonic-fsq]、[共享控制器输入][sonic-decoder]。模态编码经 FSQ 后与本体状态拼接；[FSQ 的限幅与量化][fsq-paper]。本文仅参考受限幅值表示原则。
9. GfR：[论文 §II、附录 C][gfr-paper]。部署可用观测上的参考奖励与任务奖励联合学习；本实现改为共享控制器的深度指令分支，不复现其外力辅助或任务混合课程。

配置入口：[train.yaml](configs/train.yaml)，通过 Hydra defaults 组合 `policy.yaml`、`world_model.yaml`、`env.yaml`、`training.yaml` 与 `utils.yaml`；符号约定：[SYMBOLS.md](SYMBOLS.md)。本体与参考观测分别对应 PHP 的 `wbt_distill_actor_obs` 和 `wbt_terrain_actor_obs`，深度处理采用 `WarpDepthImageObsTerm`。

[sm-paper]: https://arxiv.org/pdf/2610.28480v3
[sm-reward]: https://arxiv.org/pdf/2610.28480v3#page=16
[sm-command]: https://arxiv.org/pdf/2610.28480v3#page=18
[sm-capture]: https://github.com/HybridRobotics/supermimic/blob/abc124c1bd5976341034668af3d12c087f2f1f55/src/supermimic/learners/learner_utils.py#L86
[gfr-paper]: https://arxiv.org/html/2602.20375v1
[im-method]: https://github.com/project-instinct/InstinctMJ/blob/03563ee02665f327425106372264070315673748/src/instinct_mj/rl/supermimic/README.md#L7
[im-buffer]: https://github.com/project-instinct/InstinctMJ/blob/03563ee02665f327425106372264070315673748/src/instinct_mj/rl/supermimic/buffer.py#L45
[im-runner]: https://github.com/project-instinct/InstinctMJ/blob/03563ee02665f327425106372264070315673748/src/instinct_mj/rl/supermimic/runner.py#L370
[im-config]: https://github.com/project-instinct/InstinctMJ/blob/03563ee02665f327425106372264070315673748/src/instinct_mj/rl/supermimic/config.py#L53
[rp-collect]: https://github.com/ZiwenZhuang/parkour/blob/5e1f4136f7fec9dac2741add63ca58d32090666f/legged_gym/legged_gym/scripts/collect.py#L94
[rp-compress]: https://github.com/ZiwenZhuang/parkour/blob/5e1f4136f7fec9dac2741add63ca58d32090666f/rsl_rl/rsl_rl/utils/data_compresser.py#L3
[dm-paper]: https://xbpeng.github.io/projects/DeepMimic/DeepMimic_2018.pdf
[dm-network]: https://github.com/xbpeng/DeepMimic/blob/1f915c52fcd4b95b5f5f15b759ae91bd81e9a801/learning/nets/fc_2layers_1024units.py#L6-L12
[sonic-paper]: https://arxiv.org/html/2511.07820v4#S3.SS2
[sonic-fsq]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/universal_token/all_mlp_v1.yaml#L35-L41
[sonic-decoder]: https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/config/actor_critic/decoders/g1_dyn_mlp.yaml#L1-L4
[fsq-paper]: https://arxiv.org/html/2309.15505v2#S3.SS1
[ul-config]: https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py
[ul-upright]: https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py#L295
[ul-standing]: https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/rewards.py#L31-L38
[ul-pose]: https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py#L262-L292
[ul-joint-velocity]: https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py#L256
[ul-slip]: https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py#L310-L318
[il-upright]: https://github.com/isaac-sim/IsaacLab/blob/3c6e67bb5c7ada942a6d1884ab69338f57596f77/source/isaaclab/isaaclab/envs/mdp/rewards.py#L90-L97
[il-slip]: https://github.com/isaac-sim/IsaacLab/blob/3c6e67bb5c7ada942a6d1884ab69338f57596f77/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py#L70-L84
