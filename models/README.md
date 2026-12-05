# 策略权重

| 文件 | 用途 | SHA-256 |
| --- | --- | --- |
| `model_30049.onnx` | G1-040 双档仿真演示基线 | `a3597865e9147d0a1f16111ffaa650135c70fa47c4609f99026df685b42ff6a0` |
| `model_36545.onnx` | 双档续训候选，已评估仿真延迟和部署回放 | `2e7d63797a2f18cbc1dbf6f9b34100e738dc7801f6632e4c85d454b36f535ccf` |
| `model_26050.pt` | G1-040 双档 PPO 原始续训起点，含优化器状态 | `1d31bf3196a2464ce209bdd68af3bf3634b7a35fb347d6c5b37235024ec2c7e0` |
| `model_36545.pt` | `36545` 候选的训练 checkpoint，可复核 ONNX 导出 | `b41f4fd0e755ac39be93dd307bfe9c986a8b8f7d392063e03cf65de00b775ecd` |

ONNX 权重和 PPO checkpoint 由仓库维护者确认授权后作为 Release 附件分发。克隆仓库后按上述名称放入本目录。运行 `sha256sum models/model_30049.onnx` 等命令与表中值比对。训练权重只从可信来源取得。
