# SuperMimic

本目录同步自 LoNG 的 `thirdparty/supermimic`。上游算法来自 [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic/tree/278681ec185fe031a30c63b17cd6ca0eb9102f1b)，沿用 [Apache 2.0 许可](LICENSE)。

[SuperMimic](algorithm.py) 负责训练算法。[MimicModel](model.py) 约定任务如何使用 Actor、Critic 和世界模型。采集、采样、更新频率和保存由调用方管理。

| 调用 | 输入 | 行为 |
| --- | --- | --- |
| `update_world_model(batch)` | `WorldModelBatch` 的起点、实际控制量、监督目标和已知条件 | 按时间顺序递推 `[K,B,...]` 真实窗口，更新世界模型 |
| `update_policy(batch)` | `PolicyBatch` 的起点、策略记忆和 H+1 帧已知条件 | 想象 H 步并更新 Actor，再用同一批固定 λ-return 拟合 Critic |

[接入模板](template/train.py) 和 [Hydra 配置](template/configs/train.yaml) 供项目实现任务接口时参考。模板中的 `my_project` 代表调用方的包。

## 本地扩展

- `optimizers` 按 `world_model`、`actor`、`critic` 传入。每项可传一个优化器或多个参数互不重叠的优化器。同一网络只反传一次，所有参数一起裁剪，再分别更新。
- 损失函数可返回标量或 `(total, terms)`。只有 `total` 参与反传。分项为标量张量，键使用互不冲突的完整指标名。Critic 的损失和分项按每个小批次的样本数加权。
- [CapturedUpdate](capture.py) 支持用 `stream` 和 `pool` 让串行执行的 CUDA Graph 共享资源。下一次重放前应消费或复制需要保留的指标。
