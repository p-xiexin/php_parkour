# World Model

World Model 是框架无关的张量模块，不读取 Dataset、Replay 或 Environment。

```text
本体周围高程图 → 地形 CNN → 地形特征 z
                              ├──→ 运动预测网络 → state_dot
状态 / PD 目标 / 物理上下文 ──┤
当前深度特征 ─────────────────└──→ 视觉预测网络 → 深度特征增量
```

- `model.py`：网络定义、前向和已经确认的状态积分。
- `loss.py`：只根据 `pred_seq`、`ref_seq` 和可选 `mask` 计算损失。
- `geometry.py`：世界模型需要的纯张量 FK 与 HeightMap 查询。

归一化、优化器、采样和训练调度不属于模型定义。数学符号以根目录 `SYMBOLS.md` 为准。

物理监督由 Trainer 编译短窗口自回归预测。从 Replay 窗口第一帧出发，沿已记录的 PD 目标逐步推进，整段预测与对应的真实后继状态计算损失。
