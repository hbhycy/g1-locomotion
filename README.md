# Unitree G1 强化学习运动控制

本项目在宇树 Unitree RL Mjlab 框架上训练 G1 的 PPO 行走策略，并通过 ONNX 和独立 MuJoCo 控制器做 Sim2Sim 验证。G1-040 双档策略覆盖平地快慢速前进、后退、原地踏步、左右转向、停车与再起步。当前证据覆盖训练仿真与部署仿真。Sim2Real 已完成低速候选筛选与本机回环准备，真机验收待开展。

## 最终仿真策略演示

G1-040 `36545` 在独立 Unitree MuJoCo 部署仿真中的 61 秒连续回放。慢档目标速度为 ±0.30 m/s，快档为 ±1.00 m/s。画面显示各段的速度指令、实测前向速度和转向指令。

https://github.com/user-attachments/assets/270edbc3-9a04-4271-8804-ab84f63608eb

[查看 MP4 原片](evidence/G1-040-36545-demo.mp4)

| 视频时间 | 动作 |
| --- | --- |
| 00:00 | 站立 |
| 00:03 / 00:07 | 慢档 / 快档前进 |
| 00:14 / 00:18 | 慢档 / 快档后退 |
| 00:25 | 原地踏步 |
| 00:29 / 00:33 | 原地左转 / 右转 |
| 00:42 / 00:46 | 行进中左转 / 转向回中并继续前进 |
| 00:50 / 00:54 | 停车 / 再次起步 |

[双档策略并排对照](evidence/G1-040-30049-vs-36545.mp4) · [实验结果](docs/results.md) · [复跑命令](docs/reproduction.md)

| 路径 | 用途 |
| --- | --- |
| `g1_train_exploration.py`、`g1_commands.py`、`g1_rewards.py` | PPO 训练入口、指令采样、步态与速度奖励 |
| `g1_joint_eval.py`、`g1_joint_protocols.py`、`g1_joint_export.py` | 固定指令评估及 ONNX 导出 |
| `g1_joint_mujoco_probe.py` | 单进程原生 MuJoCo 固定指令测试，可生成指标或打开回放窗口 |
| `patches/`、`configs/dds/`、`run_dds_sim.sh` | 基于固定上游版本构建 C++ 控制器和独立模拟器，运行键盘、手柄或无窗口 DDS 回放 |
| `models/README.md` | 策略角色、模型路径与校验值 |

## 快速验证

在 Linux 的 Python 3.11 环境中，从仓库根目录执行以下命令。把有权使用的 `model_30049.onnx` 放入 `models/`，并按[模型说明](models/README.md)核对校验值。

```bash
bash setup_upstream.sh
python3.11 -m venv .venv-mujoco
.venv-mujoco/bin/python -m pip install -r requirements-mujoco.txt
.venv-mujoco/bin/python g1_joint_mujoco_probe.py --gear-tests \
  --policy models/model_30049.onnx --output-dir runs/native-30049
```

复跑输出是逐协议 JSON。DDS 回放、键盘与手柄映射、GPU 训练环境和阶段权重要求见[复跑说明](docs/reproduction.md)。

## 上游与版本

项目基于 [Unitree RL Mjlab 固定提交](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15f73bd4095f0df53709d7c389c3eb9e790)。`patches/g1-dds.patch` 包含本项目对宇树模拟器和控制器的修改。上游许可见 [LICENSE.upstream](LICENSE.upstream)。项目新增文件的发布许可待仓库所有者确定。模型文件的分发范围见[模型说明](models/README.md)。

建议首次发布用 `v0.1.0-sim` 记录当前仿真结果，实机测试后的变更通过后续提交和新版本发布。每项实机结论随设备范围、策略版本、测试条件和获准公开的证据一并更新。
