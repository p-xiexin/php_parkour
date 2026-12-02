# T2 部署

首次准备第三方依赖：

```bash
git submodule update --init --recursive
git -C thirdparty/booster_deploy apply ../booster-deploy.patch
git -C thirdparty/holosoma apply ../holosoma-inference.patch
```

启动脚本读取 `.local/deploy.env` 并激活 `DEPLOY_ENV`。`BRIDGE_BUILD` 指向 sim 和 Web 使用的 SDK 扩展构建目录。
默认模型目录为 `.local/models/t2-student-31dof-booster-pd`，对应解锁腕部的 31 轴、50 Hz 策略。可用 `--bundle` 指定其他目录。
infer 默认加载 `deploy/config/inference.yaml`，可用 `--config` 指定其他文件。命令行优先于 YAML，相对路径以仓库根目录为基准。
顶层 `sim: true` 选择仿真并使用 checkpoint 的 PD。`sim: false` 选择真机，要求顶层 `pd` 为全部 31 个关节提供 `kp` 和 `kd`，缺失时启动报错。
`run_real.sh infer` 通过 `--source robot` 选择真机模式，覆盖 YAML 的 `sim`。
`depth_shm: auto` 按运行模式选择深度共享内存，`ps5_device: auto` 自动查找手柄，`robot_ip: auto` 在真机模式下使用 DDS XML。
infer 在 SDK 发包前，按 Booster T2 模型的各轴上下限裁剪解码后的绝对目标角。仿真和真机使用同一份限位。
Viser Web 可独立于 infer 启停。主视图显示 T2 姿态，侧栏显示实时深度图、数据流状态和关节反馈。

本地 PS5 经 evdev 读取，接管前可等待手柄接入。多个手柄时用 `--ps5-device` 指定。
下文按 infer 默认键位说明。换键只需修改 [inputs.py](inference/inputs.py) 中的 `BINDINGS`，下次启动 infer 时终端提示会同步更新。
启动时 infer 等待关节状态、深度和手柄就绪，用实测状态预热一次，再进入「待接管」。预热期间的按键会被丢弃。
在「待接管」且输入就绪时，长按 **L2+R2 1 秒**接管，再次长按锁定。两次长按之间需松开扳机。
按站姿键平滑进入双臂下垂站姿，看到「站姿保持」后按 Policy 键启动。各模式的按键以终端提示为准。
按 Ctrl+C 或控制循环发生异常时，infer 结束本次运行。持有 Custom 控制权时先发送半秒阻尼，再释放控制权。
异常退出时终端显示原因和日志路径，排除问题后重新启动 infer。运行期间终端显示最近 6 次按键。

两种模式均由 infer 完成策略深度预处理：原始深度限制至 0.3～3 m → 上裁 2、左右各裁 4 →
抗混叠双三次缩放至 58×87 → 限制最大值 3 m，将小于 0.15 m 的插值结果设为 3 m →
`(depth-0.3)/2.7-0.5`。部署不添加训练噪声、空洞或人为帧延迟。Web 展示共享内存中的米制深度图。

## Sim

```bash
# 先启动仿真
bash deploy/scripts/run_sim.sh --output .local/runs/t2-sim
# 看到 SIM_READY 后，在独立终端启动 infer；按需启动 Web
bash deploy/scripts/run_inference.sh
bash deploy/scripts/run_web.sh --source sim
```

仿真 Web 默认监听 `0.0.0.0:8080`，在本机浏览器打开 `http://127.0.0.1:8080`。

有桌面会话时，在本机桌面终端给仿真加 `--viewer`，即可打开默认跟随 T2 的 MuJoCo 窗口，省去 Web。
窗口默认收起两侧面板，关闭阴影、反射、天空盒和雾效，保留基础照明。
infer 启动命令相同。关闭窗口会结束仿真并保存结果。

仿真使用 checkpoint 的关节侧增益。25 轴模型的固定腕部使用 Booster 默认增益。

```bash
bash deploy/scripts/run_sim.sh --output .local/runs/t2-sim --viewer
```

仿真使用回环 DDS 73。sim 直接在 MuJoCo 采集 `60×106 float32` 米制深度，写入 `/dev/shm/php_t2_depth`。
深度相机裁剪距离固定为 0.02～100 m。自定义 `--depth-shm` 时，sim、infer 和 Web 使用同一个名称。
自定义 `--world-endpoint` 时也需要保持三者一致，infer 通过该端点感知仿真重置。

sim 直接读取本地 DualSense，单独启动即可使用方向键和 `□`。`↑` / `↓` 升降 5 cm，
`←` / `→` 分别降低 / 升高 1 cm，按 `□` 重置仿真。多个手柄时可用 `--ps5-device` 指定同一个手柄。

默认使用 PHP 官方 `terrain-load-step`：12 个旋转箱体，间隔 5 m，高度 0.38/0.38/0.76/0.76 m 重复。
地形取自固定 Holosoma 版本的 `holosoma/data/terrains/terrain.obj`，转换成碰撞盒；sim 与 Web 可用相同 `--terrain` 替换。
sim 与仿真 Web 共用 PHP 半球末端、足部网格及每脚 5 个半径 5 mm 的碰撞球；保留官方 31 个关节，不添加腕部锁定约束。

仿真吊架仅施加向上的竖直力，Web 也可以调整高度和重置仿真。重置会锁定仿真并拒收旧指令。
若 infer 正在运行，它会直接回到「待接管」，输入就绪后需重新长按 `L2 + R2`。仿真重置和待接管期间的手柄重连均复用启动时已预热的模型。吊架辅助不代表自由行走效果。

## Real

默认 `pd` 使用 [Booster Deploy T2 BeyondMimic 配置](https://github.com/BoosterRobotics/booster_deploy/blob/main/tasks/beyond_mimic/robots/t2/__init__.py) 的 31 轴增益。腰和踝的俯仰、横滚采用电机侧 `Kd`，站姿保持与策略运行共用所选增益。

本机参数放在 `.local/t2-real.env`。`T2_SSH_HOST` 是机载 SSH 地址，`T2_DDS_PROFILE` 指向
Fast DDS XML，`T2_DDS_BIND_IFACE` 是与 T2 直连的 USB 网卡名。可选的 `T2_SSH_CONTROL` 指向已认证的 SSH 控制套接字。

```bash
# 分别在独立终端运行，等相机 bridge 打印 CAMERA_READY
bash deploy/scripts/run_real.sh camera
bash deploy/scripts/run_real.sh web --port 8001
```

真机 Web 默认仅监听本机回环地址。按上面的命令启动后，在 deepcybo 浏览器打开 `http://127.0.0.1:8001`。

相机 bridge 从机载 ROS 读取 `/boostercamera/head/depth` 和同名 `camera_info`，按相机内参重采样为
训练视场的 `60×106 float32` 米制深度，写入 `/dev/shm/php_t2_robot_depth`。Web 和 infer 共用该共享内存，
自定义 `--depth-shm` 时三个进程使用相同名称。相机安装位姿需要与训练姿态核对。

Web 和 infer 使用本机官方 Booster SDK、Domain 0 以及 `Init(0, "")` 加单播发现 XML。
启动脚本仅将 SDK 进程的 UDPv4 套接字绑定到指定网卡。

准备接管时，在独立终端运行 `bash deploy/scripts/run_real.sh infer`。
推理终端进入「待接管」后使用上方手柄操作。Web 仅订阅状态。

真机接管后，按 **□** 直接从 Custom 请求官方 Walk。看到「官方 Walk」表示 SDK 已回读确认，
关节由原厂控制，PS5 继续响应。左杆控制前后和横移（各轴满杆 0.3 m/s），右杆控制转向
（满杆 0.5 rad/s），松杆发送零速度。进入 Walk 途中和 Walk 中均可按阻尼键请求官方阻尼。
显示「官方阻尼」后按站姿键接回 Custom，等到「站姿保持」后按 Policy 键启动。
Policy 中按 **□** 可切到官方 Walk。长按 **L2+R2 1 秒** 可锁定。
