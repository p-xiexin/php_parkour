# T2 部署

首次准备第三方依赖：

```bash
git submodule update --init --recursive
git -C thirdparty/booster_deploy apply ../booster-deploy.patch
git -C thirdparty/holosoma apply ../holosoma-inference.patch
```

入口自动读取 `.local/deploy.env`，激活 `DEPLOY_ENV`；SDK 仿真桥目录使用 `BRIDGE_BUILD`。

```bash
# 分别在独立终端启动；模型目录包含 student.onnx 和 depth_backbone.onnx
bash deploy/scripts/run_sim.sh --bundle /path/to/model --output /path/to/results
bash deploy/scripts/run_camera.sh
bash deploy/scripts/run_inference.sh --bundle /path/to/model
bash deploy/scripts/run_web.sh --source sim
```

本地 PS5 经 evdev 读取，支持缺席等待和热插拔；多个手柄时用 `--ps5-device` 指定。
长按 **L2+R2 1 秒**接管，再次长按锁定；需松开后才能再次触发。
**△** 平滑进入双臂下垂站姿，完成后 **×** 启动 Policy，**○** 阻尼。
Ctrl+C：接管前直接退出，接管后先阻尼再退出。终端显示最近 6 次按键。

真机 infer 使用 `--robot-ip 本机DDS网卡IP --domain-id 0`，保留 Booster SDK 原厂控制权释放与模式确认。
真机 Web 使用 `--source robot --interface 本机DDS网卡IP --domain-id 0`，仅订阅，不提供仿真控制。
真实深度驱动需提供 camera bridge 的原始输入协议：float64 时间戳 + 60×106 float32 米制深度。

Web 默认 `0.0.0.0:8080`，无端口转发；infer 不依赖 Web。
仿真使用回环 DDS 73，原始/处理后深度为 `/tmp/php-t2-camera.sock`、`/tmp/php-t2-depth.sock`。
默认使用 PHP 官方 `terrain-load-step`：12 个旋转箱体，间隔 5 m，高度 0.38/0.38/0.76/0.76 m 重复。
地形取自固定 Holosoma 版本的 `holosoma/data/terrains/terrain.obj`，转换成碰撞盒；sim 与 Web 可用相同 `--terrain` 替换。

仿真吊架仅施加向上的竖直力，可在 Web 调整高度。Web 重置只操作 sim 并拒收旧指令；
infer 不接收重置请求，重置后先锁定再重新接管。吊架辅助不代表自由行走效果。

深度相机裁剪距离固定为 0.02～100 m，不随场景尺寸变化。
预处理：原始深度限制至 0.3～3 m → 上裁 2、左右各裁 4 → 抗混叠双三次缩放至 58×87 →
限制最大值 3 m，将小于 0.15 m 的插值结果设为 3 m → `(depth-0.3)/2.7-0.5`。
部署不添加训练噪声、空洞或人为帧延迟。

推理可使用 `bash deploy/scripts/run_inference.sh --config deploy/config/inference.yaml --bundle /path/to/model`。
YAML 配置启动参数，命令行优先；相对路径以仓库根目录为基准。PD 仅从 checkpoint 读取，缺失或非法时报错。
仿真与 Web 共用 PHP 半球末端、足部网格及每脚 5 个半径 5 mm 的碰撞球；保留官方 31 个关节，不添加腕部锁定约束。
