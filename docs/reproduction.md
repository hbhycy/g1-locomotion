# 复跑指南

以下命令从仓库根目录执行。基础场景与宇树控制器来自 `setup_upstream.sh` 拉取的固定提交。策略文件按[文件和校验值](../models/README.md)准备。

## 原生 MuJoCo

运行 [README 中的 36 个双档协议](../README.md#快速验证)，或打开其中一个命名协议的窗口。每个协议从固定初始姿态与零初速开始，策略以 50 Hz 推理。输出包括实际前向速度、机体系速度误差、横偏、航向和摔倒状态。

```bash
.venv-mujoco/bin/python g1_joint_mujoco_probe.py --gear-tests \
  --policy models/model_36545.onnx --view switch_forward_left
```

这个入口直接在 Python 中控制 MuJoCo。下节通过独立模拟器和 DDS 使用 C++ 控制器。

## 独立 MuJoCo 与 DDS 部署仿真

准备 CMake、C++17 编译器、Unitree SDK2、Cyclone DDS C/C++、GLFW、Boost program_options、yaml-cpp、Eigen、fmt、spdlog 和 zlib。安装 SDK 和系统依赖时参考[固定提交的宇树部署说明](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/README_zh.md)。如果 SDK 安装在自定义前缀，把对应路径加入 `CMAKE_PREFIX_PATH`。本机验证使用 `/usr/local` 的 SDK 与 DDS 库。

```bash
bash build_dds.sh
bash run_dds_sim.sh 30049 batch runs/comparison/g1-040-two-gears-1
bash run_dds_sim.sh 36545 batch runs/comparison/g1-040-36545-1
.venv-mujoco/bin/python analyze_dds.py runs/comparison --reps 1
```

构建脚本在 `runs/dds-source/` 应用补丁。仿真和控制器通过本地 `lo` 通信，默认域为 92，可用 `G1_SIM_DOMAIN` 指定其他空闲域。批处理默认发送同一组 45 秒指令，保存状态与策略 CSV。原始轨迹、策略输入和动作保存在各自运行目录。界面模式用 `bash run_dds_sim.sh 30049 keyboard` 或 `bash run_dds_sim.sh 30049 gamepad` 启动。

| 按键 | 指令 |
| --- | --- |
| `1` / `2`、`3` / `4` | 前进和后退的慢档 / 快档，对应 0.30 / 1.00 m/s |
| `q`、`d` / `a` | 原地踏步、原地左转 / 右转 |
| `x` / `z`、`v` / `c` | 慢速和快速前进时左转 / 右转 |
| `f` / `r`、`g` / `t` | 慢速和快速后退时左转 / 右转 |
| `Space`、`Esc` | 停车、退出 |

手柄模式下左摇杆控制前后速度，右摇杆控制转向。进入窗口后先将两根摇杆回中并等待 Ready。原地踏步与速度切换的定量对照使用上面的批处理入口。

## MjLab 训练与评估

GPU 训练使用独立 Python 3.11 环境和 CUDA 12.8 版 PyTorch。Linux 驱动需与所选 CUDA 运行时兼容。

```bash
bash setup_upstream.sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --torch-backend cu128 -r requirements-gpu.txt
uv pip install --python .venv/bin/python --no-deps -e unitree_rl_mjlab
```

双档训练是从 `26050` 继续的阶段实验。下面用 16 个环境和 2 次 PPO 更新验证小规模训练入口。正式 G1-040 基线的训练参数是 8192 个环境、每环境 48 步、8 个 mini-batch、4000 次更新、种子 42。完整训练需要相应的 GPU 资源。

```bash
source_run=unitree_rl_mjlab/logs/rsl_rl/g1_velocity/source-26050
mkdir -p "$source_run"
cp models/model_26050.pt "$source_run/"
NUM_ENVS=16 STEPS_PER_ENV=24 MINI_BATCHES=4 PPO_UPDATES=2 \
  TWO_GEARS=1 YAW_COMMAND_SCALE=25 ENTROPY_COEF=0.003 \
  bash g1_run_040.sh joint
```

训练会打印实际运行目录。评估与导出可以传入该目录下保存的文件。下面的变量取本次运行输出里的确切路径和检查点编号。

```bash
export PYTHONPATH="$PWD/unitree_rl_mjlab${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python g1_joint_eval.py --diagnostic-run "$RUN_DIR" --indices "$ITERATION" \
  --gear-tests --seed 71 --output runs/gear-eval-71.json
.venv/bin/python g1_joint_export.py "$RUN_DIR/model_$ITERATION.pt" runs/export
```
