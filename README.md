# Unitree G1 强化学习运动控制

本项目在宇树 Unitree RL Mjlab 框架上训练 G1 的 PPO 行走策略，并通过 ONNX 和独立 MuJoCo 控制器做 Sim2Sim 验证。G1-040 双档策略覆盖平地快慢速前进、后退、原地踏步、左右转向、停车与再起步。当前证据覆盖训练仿真与部署仿真。Sim2Real 已完成低速候选筛选与本机回环准备，真机验收待开展。

[最终策略演示](#最终仿真策略演示) · [训练成长时间线](#训练成长时间线)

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

## 训练成长时间线

这段 **86 秒**的时间线取自历次训练与部署仿真录像。从早期的跌倒、站住却走不动，到交替迈步、跟随速度，再到 G1-040 的双档连续操控。并排画面沿用各阶段的评估条件，字幕注明指令或对照组。

https://github.com/user-attachments/assets/e833a2f1-c453-4a1a-b84b-dd6d264cca1e

[查看训练时间线 MP4](evidence/G1-training-timeline.mp4)

| 视频时间 | 日期与实验 | 看点 |
| --- | --- | --- |
| 00:00 | 11 月 14 日 · G1-011 / G1-013 | 早期本机策略分别尝试较小与官方动作幅度，两段回放都出现失稳。 |
| 00:06 | 11 月 14–15 日 · G1-014 → G1-018 | 减小探索噪声、再固定前进指令训练。部分回合能站满 5 秒，速度仍跟不上。 |
| 00:12 | 11 月 16 日 · G1-021 → G1-022 | 加入承重转移奖励后，从双脚同步跳变为交替支撑，步态通过 0/10 → 9/10。 |
| 00:20 / 00:28 | 11 月 17 日 · G1-025 / G1-026 | 先抑制直行扭转，再让固定 0.50 m/s 的步态和速度指标同时通过。 |
| 00:35 | 11 月 19–20 日 · G1-033 | 低速和高速同画面对比。三档速度跟踪通过 10/10、7/10、1/10。 |
| 00:42 / 00:49 | 11 月 20 日 · G1-035 / G1-036 | 手臂摆动减小，同一策略先站稳再起步，首步外摆平均 11.3 → 8.6 cm。 |
| 00:56 | 11 月 20 日 · G1-SIM2SIM-001 | 同一 G1-026 权重在 MjLab 与独立部署仿真都能走满 20 秒，也都出现约 3.8–3.9 m 的末端右偏。 |
| 01:05 / 01:15 | 11 月 28 日–12 月 11 日 · G1-040 | 双档基线与续训候选同协议对照，最后看 `36545` 的回中、停车和再起步。 |

11 月 21–27 日的训练记录补上了控制能力的过渡。G1-038 在五种子协议里通过 20/20 个停车段，G1-039 学会后退，G1-040A 再把前进后停车的平均双踝间距从 48.3 cm 降到 24.3 cm。这几项结果来自该阶段的评估记录。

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
