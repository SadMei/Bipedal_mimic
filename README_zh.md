# SuperMimic Mjlab

最新模型（2026-12-14）：[按训练条件分别保存的 ONNX／PT 与下载说明](checkpoints/README.md)。权重使用 Git LFS；各条件只发布最新保存点，历史 G1 与 BSRL 结果分别标注。


[English](README.md) | 简体中文

## 内容目录

- [运行环境](#运行环境)
- [代码结构](#代码结构)
- [准备动作数据](#准备动作数据)
- [在线训练](#在线训练)
  - [消融结果与发布模型](#消融结果与发布模型)
  - [断点恢复](#断点恢复)
- [Play OOD 动作](#play-ood-动作)
- [Sim2Real](#sim2real)
- [训练日志与 W&B](#训练日志与-wb)
- [详细文档](#详细文档)

<p align="center">
  <img src="doc/assets/demo_v0.gif" alt="SuperMimic demo">
</p>

面向 Unitree G1 多动作跟踪的 [SuperMimic](doc/supermimic.pdf) 复现。当前策略采集
真实仿真转移，世界模型用 8 步自回归窗口学习动力学，再通过 32 步可微想象训练
Actor 和 Critic。

当前数据集包含 40 段 G1 重定向 LAFAN 动作，约 2.45 小时，控制频率为 50 Hz。

新增 93 维观测的速度控制接口，支持速度 encoder 预热、motion/velocity 联合训练以及
不依赖参考动作的独立播放。训练方法与短跑验证结果见[速度控制说明](doc/velocity_controller_zh.md)。

完整规模训练使用单张 **NVIDIA RTX A6000（48 GB 显存）**，在 4096 环境、FP32
配置下训练 **15000 轮约需 4 小时**。显存较小的 GPU 可通过减少环境数和 batch size
缩小训练规模，具体配置见[训练操作指南](doc/training_and_playback_zh.md#缩小训练规模)，性能未经验证。

<p align="center">
  <img src="doc/assets/evaluation.png" alt="Evaluation result">
</p>

最佳模型在全部 40 段 LAFAN 动作的固定起点、完整动作标准评估中取得 **40/40
成功动作（100%）**、**100% 平均完成率**和 **0.8528 归一化回报**。
配置对比与权重使用方法见[消融结果与发布模型](#消融结果与发布模型)。

机器人使用本地复制的 [RoboJuDo-Plus G1 资源](src/assets/robots/g1/README.md)，
加载 `g1_29dof_rev_1_0.xml`，碰撞体包含网格、肩部圆柱体及每脚 4 个半径 5 mm 的
球体。训练沿用 mjlab 的 PD 控制配置，关闭自碰撞。

## 运行环境

在仓库根目录安装并激活环境：

```bash
uv sync
source .venv/bin/activate
```

依赖和 GPU 检查见[安装说明](doc/setup_zh.md)。

服务器迁移说明（2026-12-06）：本机 NVIDIA 驱动为 570.124.04，PyPI 默认的
PyTorch 2.14.1 CUDA 13 构建无法使用 GPU。`pyproject.toml` 和 `uv.lock` 已为
Linux x86_64 指定官方 CUDA 12.6 构建，保留 PyTorch 2.14.1、MuJoCo 3.16.0、
mujoco-warp 3.8.1、Warp 1.12.0 和 mjlab 1.2.0。已有环境需要按锁文件恢复时，
先 `source ./env.sh`，再运行 `uv sync --locked --inexact --extra comparison`；
`--inexact` 保留本机额外安装的数据处理工具。正常训练直接使用 `run_lafan.sh`，
不需要重新安装或重新生成 LAFAN 数据。

## 代码结构

按职责划分配置、数据、任务函数、模型与训练代码：

```text
src/tasks/supermimic/
├── config/
│   ├── task_cfg.py           # G1 状态维度、动作库路径和环境运行参数
│   └── rl_cfg.py             # OnlineConfig：训练规模、网络宽度与优化参数
├── data/
│   ├── motion_library.py     # NPZ 动作库、参考帧与未来窗口
│   ├── replay_buffer.py      # 带 episode 边界的回放与历史重建
│   └── world_model_data.py   # 离线数据划分、去重与 ReplayCorpus
├── mdp/
│   ├── state.py              # 状态布局、四元数运算、观测与传感器噪声
│   ├── rewards.py            # 可微跟踪奖励
│   ├── terminations.py       # 物理失败判定
│   └── reset_sampler.py      # 按回报分配重置起点
├── models/
│   ├── kinematics.py         # 可微 G1 运动学与机器人元数据
│   ├── world_model.py        # 动力学及任务预测头
│   └── policy.py             # MotionActor、MotionCritic 与参考特征
├── rl/
│   ├── imagination.py        # BPTT、软生存权重、GAE 与 Critic 损失
│   ├── online_training.py    # 采集、世界模型拟合、Actor–Critic 更新
│   ├── training_logger.py    # 终端表格和 W&B 日志
│   ├── checkpoints.py        # 完整断点与轻量策略导出
│   ├── world_model_training.py # 独立世界模型训练与验证
│   └── evaluation.py         # 固定起点完整动作评估
├── env.py                    # SuperMimicEnv：真实仿真接口
└── env_cfg.py                # mjlab 场景、PD 动作与域随机化
```

各子包的 `__init__.py` 保持轻量，回归测试位于 `tests/`。脚本按使用频率和用途组织：

```text
scripts/
├── train_supermimic.py            # 在线联合训练
├── evaluate_supermimic.py         # checkpoint 策略评估
├── play_supermimic.py             # MuJoCo 实时策略／参考对照
├── export_supermimic_policy.py    # 从完整断点提取策略或世界模型
├── data/
│   └── convert_lafan_to_npz.py     # LAFAN CSV 转 NPZ
└── offline/
    ├── collect_supermimic.py      # 采集快照或运动学回放校验
    └── train_world_model.py       # 独立世界模型训练与验证
```

日常在线训练、评估和播放使用根目录脚本。`offline/` 用于诊断和离线实验，
在线训练不需要先运行这些脚本。

## 准备动作数据

G1 29DoF 和 23DoF 使用相同流程，通过 `--robot` 选择机器人（默认 `g1_29dof`），
并准备与之匹配的 retarget 动作数据。下面以
`src/assets/motions/LAFAN1_Retargeting_Dataset/` 中的 CSV 为例；其他 retarget 数据集
用 `--input-dir` 指定：

```bash
python scripts/data/convert_lafan_to_npz.py --robot g1_29dof \
  --input-dir src/assets/motions/LAFAN1_Retargeting_Dataset \
  --output-dir src/assets/motions/g1/lafan1_npz \
  --input-fps 30 --output-fps 50
```

输出为每段动作的 NPZ 和 `manifest.json`，已有转换结果时可跳过。
字段和坐标约定见 [LAFAN 转换说明](doc/lafan_conversion_zh.md)。

23DoF 使用 `--robot g1_23dof`，并将 `--output-dir` 改为
`src/assets/motions/g1/lafan1_npz_23dof`，两个机器人的转换数据分开存放。
训练会选择对应的默认 manifest；评估／播放通过 `--motion` 或 `--motion-dir`
指定匹配的 NPZ 数据。

BSRL 12DoF 使用同一组 40 段 LAFAN1 动作，但必须先通过 GMR 重新定向，不能直接
读取 G1 关节角。下列命令以 G1 manifest 作为片段清单，将结果转成 50 Hz NPZ：

```bash
python scripts/data/retarget_lafan_to_bsrl.py --overwrite \
  --gmr-dir /root/mjw/GMR \
  --source-dir /root/mjw/GMR/motion_data/LAFAN1_source/lafan1
```

输出默认写入 `src/assets/motions/bsrl/lafan1_npz/`，GMR 中间缓存保存在相邻的
`lafan1_gmr_cache/`，中断后可复用。BSRL 训练使用 200 Hz 物理／PD、50 Hz policy，
并复用 Bipedal_AMP BSRL 的质量、惯量、质心、PD、armature、关节摩擦、地面摩擦、
执行器延迟和周期推扰随机化。MuJoCo 没有 PhysX 静／动摩擦及 restitution 的直接
一一对应，因此材料事件对齐的是 0.5–1.5 的 sliding friction。

## 在线训练

已安装仓库 `.venv` 后，可以使用 `source env.sh` 激活环境并使用直连网络；
`./run_lafan.sh train bsrl --iterations 30000 --output outputs/bsrl_run`
提供常用启动参数，也支持 `g1`、`evaluate` 和 `play` 子命令。
动作数据仍按上述步骤转换到对应机器人的 `lafan1_npz` 目录。

可选 GRU 世界模型实验：在训练命令中增加
`--world-model-type gru --world-history-length 32 --world-gru-hidden-size 256 --world-gru-layers 2 --world-dims 128 --no-compile`，
并使用新的输出目录。GRU 读取 31 步历史状态、动作和环境参数，加上当前步输入；
`--world-dims` 此时指定 GRU 后预测头的宽度。世界模型仍做 8 步自回归监督训练，
Actor 仍通过 32 步想象 rollout 求梯度。冻结世界模型参数时，预测状态和动作不会 detach。
回合起点按掩码补零，已被环形缓存覆盖的历史不会参与采样。
该确定性历史模型仅借鉴 RWM 的思路，效果有待实际评估；默认 MLP 和旧检查点加载方式保留。

同轮次 GRU/MLP 对比录制可使用 `scripts/compare_supermimic_onnx.py`。
额外安装 `python -m pip install -e '.[comparison]'`，系统需有 FFmpeg 和 DejaVu 字体。
以下命令导出并校验两套 ONNX Actor，再将实际仿真、参考动作与透明橙色世界模型预测录为左右对比视频：

```bash
MUJOCO_GL=egl python scripts/compare_supermimic_onnx.py \
  --left-run outputs/gru_run --right-run outputs/mlp_run \
  --iteration 1000 --clip walk1_subject1 --seconds 40 \
  --output videos/bsrl_gru_vs_mlp_1000
```

左侧必须为 GRU，右侧为 MLP；两个目录需有对应轮次的 policy 和 world_model 权重。
每侧首次跌倒后冻结最后一帧并标注失败时间。视频、ONNX、误差报告直接放在同一个实验目录。

三种机器人使用相同训练命令，通过 `--robot g1_29dof`、`--robot g1_23dof` 或
`--robot bsrl_12dof` 选择。
默认使用紧凑参考；全身参考在 29DoF 下使用 `--reference-dim 2680`，23DoF 下使用
`--reference-dim 2560`，BSRL 下使用 `--reference-dim 1290`（紧凑参考为 390）。
恢复、评估和播放从 checkpoint 自动读取机器人类型，权重和
动作数据需与机器人匹配。下文发布的权重及消融结果均为 29DoF。速度训练和离线训练
也使用相同的 `--robot` 选择方式。

`motion_anchor_ori_b` 是可选消融变量，默认关闭，可在训练命令中添加
`--motion-anchor-ori-b` 开启。

### 消融结果与发布模型

消融实验统一使用 `full_body_268` 参考特征、FP32 网络、4096 个环境，并在全部 40
段 LAFAN 动作上进行完整确定性评估。下表是各配置已完成重跑在第 15000 轮的均值：

| 配置 | 成功动作 | 归一化回报 |
| --- | ---: | ---: |
| Actor／Critic 输入归一化 | 38-40/40 | 0.6016 |
| + torso 坐标系动作朝向 anchor | 38–40/40 | 0.8130 |
| + 世界模型归一化 | 40/40 | 0.8504 |
| + 修正后的 15000 轮余弦学习率 | **40/40** | **0.8526** |

朝向 anchor 带来了最大的策略性能提升，世界模型归一化则是保证其稳定训练的关键；
收益主要集中在 walk 动作，部分 get-up、jump 和 run 动作仍有取舍。

| 文件 | 内容 |
| --- | --- |
| `checkpoints/best/policy_best.pt` | 第 15000 轮最佳 Actor 权重，用于真实物理播放 |
| `checkpoints/best/world_model_best.pt` | 同轮配套世界模型，用于叠加预测姿态 |

选中策略在完整标准评估中取得 **40/40 成功动作**、**1.0 平均完成率**和
**0.8528 归一化回报**。

训练硬件为单张 **NVIDIA RTX A6000（48 GB 显存）**。使用下述 4096 环境、FP32
配置，完成 **15000 轮训练约需 4 小时**。

在仓库根目录运行以下配置可复现所选训练设置：

```bash
python scripts/train_supermimic.py \
  --robot g1_29dof \
  --device cuda:0 \
  --reference-dim 2680 \
  --world-prediction state_delta \
  --actor-input-normalization --critic-input-normalization \
  --world-model-normalization --motion-anchor-ori-b \
  --amp none --no-compile \
  --seed 0 \
  --num-envs 4096 --capacity 1000 \
  --warmup-steps 32 --wm-only-iters 0 \
  --collect-steps 5 --updates-per-collect 2 \
  --wm-batches 10 --wm-batch-size 2048 \
  --policy-batch-size 4096 --horizon 32 \
  --critic-epochs 5 --critic-minibatches 4 \
  --learning-rate 2e-4 \
  --world-dims 2048 2048 2048 \
  --actor-dims 2048 1024 512 256 \
  --critic-dims 256 128 \
  --iterations 15000 \
  --eval-interval 1000 --checkpoint-interval 1000 \
  --output outputs/supermimic/run
```

训练器按照成功动作数优先、归一化回报次优的规则，配套输出 `policy_best.pt` 和
`world_model_best.pt`。

在真实物理中播放指定动作：

```bash
python scripts/play_supermimic.py \
  --device cuda:0 --checkpoint checkpoints/best/policy_best.pt \
  --clips walk1_subject1 run1_subject2 --loop \
  --motion-dir src/assets/motions/g1/lafan1_npz
```

同时预览世界模型内策略在未来 32 个控制步（0.64 秒）后的预测：

```bash
python scripts/play_supermimic.py \
  --device cuda:0 --checkpoint checkpoints/best/policy_best.pt \
  --world-model checkpoints/best/world_model_best.pt \
  --world-model-mode future --world-model-horizon 32 \
  --clips walk1_subject1 run1_subject2 --loop \
  --motion-dir src/assets/motions/g1/lafan1_npz
```

不指定 `--clips` 时播放全部 40 段动作。播放默认允许鼠标外力，并在超过高度／倾斜
阈值后继续执行；加 `--no-perturbations --termination` 可关闭交互外力并恢复失败重置。
全部动作的标准无窗口评估命令：

```bash
python scripts/evaluate_supermimic.py \
  --device cuda:0 --checkpoint checkpoints/best/policy_best.pt \
  --output outputs/supermimic/evaluation_best.json \
  --motion-dir src/assets/motions/g1/lafan1_npz
```

训练默认启用域随机化、观测噪声和按回报采样的重置；不指定 `--clips` 时使用全部
动作，调试可指定 `--clips walk1_subject1 run1_subject2`。

评估／播放必须显式选择一个动作来源：`--motion /path/to/clip.npz`、
`--motion-dir /path/to/motions` 或 `--manifest /path/to/manifest.json`，三者互斥。
文件和目录模式无需 manifest；目录按相对路径排序并递归加载 NPZ。不指定 `--clips`
时使用该来源的全部动作，包括训练中未出现的动作。
模型和数据 SHA 仅作为可选溯源信息，不再阻止加载；仍检查网络维度、机器人关节／刚体
顺序及拓扑、动作格式和仿真配置。在线续训为恢复 replay 和采样器状态，仍保留原 clip 顺序。


机器人关闭自碰撞，保留全身触地。训练重置扰动参考位姿、根速度和关节位置；摩擦与
躯干质心在启动时采样，编码器偏差逐 episode 重采样。评估关闭重置噪声和域随机化。
范围见[环境配置](doc/supermimic_foundation_zh.md)。训练变体、可选 RunningNorm、
checkpoint 格式和查看器操作见[操作指南](doc/training_and_playback_zh.md)。

### 断点恢复

网络和 batch 设置从完整 checkpoint 恢复；`--iterations` 为包含已完成轮数的总轮数：

```bash
python scripts/train_supermimic.py \
  --robot g1_29dof \
  --device cuda:0 --resume outputs/supermimic/run/last.pt \
  --iterations 32000
```

## Play OOD 动作

<p align="center">
  <img src="src/assets/motions/examples/C5_-_walk_to_run_stageii.gif" alt="分布外动作播放：行走转跑步" width="48%" />
  <img src="src/assets/motions/examples/dance_video.gif" alt="分布外动作播放：视频舞蹈" width="48%" />
</p>

<p align="center">左：ACCAD 数据集中的动作示例。右：从视频转换为动作数据的示例。</p>

也可以使用 [video2motion](https://github.com/Breezewrf/video2motion)，从视频、Kimodo、
GMR 动作或 ACCAD 数据集导出 SuperMimic 可用的动作数据。转换方法参考该仓库，
导出的 NPZ 可直接搭配对应机器人的 checkpoint 播放：

```bash
python scripts/play_supermimic.py \
  --checkpoint checkpoints/best/policy_best.pt \
  --motion src/assets/motions/examples/C5_-_walk_to_run_stageii.npz \
  --loop
```

## Sim2Real

SuperMimic 已完成 sim2real 迁移，并在
[RoboJuDo-Plus 的 `supermimic` 分支](https://github.com/chifongip/RoboJuDo-Plus/tree/supermimic)
中完成部署。动作跟踪、速度控制、loco/mimic 切换、权重与动作配置及真机操作步骤见
[SuperMimic 部署指南](https://github.com/chifongip/RoboJuDo-Plus/blob/supermimic/docs/supermimic.md)。
该指南包含 23DoF 真机配置，支持 SuperMimic 速度控制与动作跟踪切换，以及
Maniloco 与 SuperMimic 切换。

**安全注意事项：**

1. 不同真机的实际状态和表现存在差异，我们无法保证该策略一定能在你的设备上稳定运行。
2. 我们的真机部署使用 **G1 23DoF，而非 29DoF**。
3. 初次 sim2real 建议使用幅度较小的 mimic 动作，配合稳定的 locomotion 策略。
   **当前 SuperMimic velocity tracking 仍不够稳定。**
4. RoboJuDo-Plus 支持通过 Unitree 手柄方便地切换模式。遇到紧急情况时，可按 **Y**
   让机器人恢复默认姿态，按 **B** 进入阻尼模式，或按 **A** 进入零力矩（被动）模式。
   请熟悉这些按键，以帮助保护机器人和测试人员的安全。

## 训练日志与 W&B

终端按 Reward、Error、Loss、Objective、Failure 和 Performance 分区，误差显示物理单位。
JSONL/W&B 提供 `reward/`、`error/`、`loss/`、`objective/` 分类，并保留旧字段兼容。
日志按输出区间统计平均值；失败百分比为每条采集转移对应的物理失败事件频率，
`Steps/s` 包含采集和优化时间，`GPU` 为 PyTorch 分配器记录的显存峰值（GiB）。
仿真初始化、kernel 和 seed 信息写入 `simulator.log`，异常回溯保留在 stderr。

`--log-interval 50` 可降低输出频率，`--verbose-sim` 显示仿真详情，
`--log-format json` 切换 JSON 输出。`metrics.jsonl` 始终逐轮保存原始指标；
安装 `rich` 时使用格式化表格，否则使用普通文本。

安装可选依赖并登录一次：

```bash
uv sync --extra logging
wandb login
```

为新训练启用 W&B：

```bash
python scripts/train_supermimic.py \
  --robot g1_29dof \
  --device cuda:0 --iterations 1000 \
  --wandb --wandb-project supermimic --wandb-name g1-lafan \
  --output outputs/supermimic/online_wandb
```

续训时再次传入 `--wandb`。离线日志和 run 延续规则见
[操作指南](doc/training_and_playback_zh.md#训练日志与-wb)。

## 详细文档

- [安装说明](doc/setup_zh.md)
- [训练变体、checkpoint 格式、评估、查看器操作与测试](doc/training_and_playback_zh.md)（[English](doc/training_and_playback_en.md)）
- [LAFAN 数据转换](doc/lafan_conversion_zh.md)
- [动作库、采集环境与 Replay Buffer](doc/supermimic_foundation_zh.md)
- [独立世界模型训练与验证](doc/supermimic_world_model_zh.md)
- [在线训练与评估协议](doc/supermimic_online_zh.md)

独立采集和模型训练入口用于诊断及离线实验，在线训练可以直接从头开始。

## 可选 EnLNN-GRU 实验

新增独立的 `--world-model-type enlnn_gru`，用于 BSRL 的能量结构与 GRU 混合世界模型
实验；默认 MLP 和已有 GRU 路径不变。结构边界、等参数配置、预测基准和恢复方式见
[实验说明](doc/enlnn_experiment_zh.md)。

## BSRL：AMP 9 月 28 日 R2 环境配置

`--physics-profile amp_r2` 为独立可选配置，只支持 `bsrl_12dof`。
旧 checkpoint 未记录该字段时按 `legacy` 加载；原 MLP/GRU/EnLNN 实验的环境默认值不变。
R2 配置采用髋 yaw/roll `200/2`、髋 pitch/膝 `300/2`、踝 pitch `120/0`、
踝 roll `40/0` 的 PD，动作缩放 `0.1`，解析并联踝电机侧耦合限幅。
传动比例 `0.97–1.03`、强度 `0.9–1.0`、响应时间 `0–5 ms` 在启动时随机化；
推扰每 `2.5–5 s`，XY `±0.3 m/s`、yaw `±0.2 rad/s`。
控制周期为 20 ms，物理周期为 5 ms；大电机、hip yaw 和并联踝分别采样 0–4 物理步延迟。
目标零偏只改变控制/观测偏置，保持 CAD 机械零位；该偏置写入世界模型 context，
使仿真观测和可微观测解码一致。踝关节不再叠加独立的 112 N·m 电机峰值限幅。

普通 MLP（2048×3）、LAFAN 40 段、30,000 轮启动示例：

```bash
tmux new-session -d -s mimic-bsrl-r2-mlp-30000 \
  'bash scripts/train_r2_bsrl_mlp.sh lafan_bsrl_r2_mlp_30000_UNIQUE'
```

运行名必须唯一。日志位于 `../.setup/logs/`，代码快照及文件哈希位于
`../.setup/run_sources/<运行名>/`，checkpoint 位于 `outputs/<运行名>/`。
每 1000 轮保存和评估，结束后自动导出 best/last Actor ONNX 及物理参数 JSON。
可另运行 `scripts/monitor_training.py --run-dir outputs/<运行名>
--exit-file ../.setup/logs/<运行名>.exit_code` 写入 TensorBoard 和 `monitor_status.json`。
`scripts/validate_r2_physics.py --output <报告.json>` 检查实际 MuJoCo/Warp 的传动、
限幅、延迟、偏置、随机化和部分复位；`tests/test_r2_physics.py` 包含 AMP 源码数值对照。

这次对齐使用 R2 代码中可核查的控制与传动参数，保留 Mimic 跟踪任务、参考帧复位和 LAFAN 数据。
原 R2 冻结 YAML/权重及 ACCAD34 数据在本机缺失，且 Isaac 与 MuJoCo 的接触求解不同，
因此不宣称完整复现历史 AMP。11 月电机辨识方案 C 的惯量/摩擦尚未应用到该配置：
现有力矩已按 N·m 建模，不能再次整体乘 √2；112/216 N·m 峰值包络和 0.01 kg·m² armature
保留为历史基线。后续应用标定应另设物理版本，不能直接把电机组件惯量/摩擦填入并联踝 pitch/roll。

## BSRL：R2 + 方案 C 电机辨识（2026-12-11）

独立配置 `--physics-profile amp_r2_calibrated` 对齐 AMP 的
`scheme_c_dr_localreset_20261208`。`legacy` 和 `amp_r2` 保留原行为。
Z90 用于 hip pitch、hip roll、knee pitch；Z70 用于 hip yaw 和四个并联踝电机。

| 电机 | 输出端惯量 kg·m² | 库仑摩擦 N·m | 黏性摩擦 N·m·s/rad |
| --- | ---: | ---: | ---: |
| Z70 | 0.00846365 | 0.492394 | 0.01677001 |
| Z90 | 0.02844967 | 0.891132 | 0.11444466 |

三个参数分别在启动时按电机、环境独立采样辨识值的 0.8–1.2 倍，复位时保持。
这些输出端数值已含 √2，不再乘减速比。摩擦为
`-c*tanh(output_velocity/0.1)-b*output_velocity`，位于驱动力矩限幅之后；
MuJoCo 原生关节 frictionloss/damping 清零，避免重复。
并联踝摩擦用当前真实雅可比反投影；电机惯量先随机化，再取
`J_ref.T diag(Jout) J_ref` 的对角线，参考 pitch=-0.2、roll=0，包含传动比例随机化。
这是与 AMP 一致的参考姿态近似，未包含惯量非对角项、姿态变化或真实闭链动力学。
R2 PD、0.1 动作缩放、传动误差、延迟、推扰和电机峰值包络继续使用。

有限的踝不可达/奇异异常会锁存首次物理输入，在剩余控制子步关闭该环境双踝力矩，
以真实终止标志结束并重置对应 episode，其余环境继续。NaN/Inf 或电机限幅不变量
被破坏则停止训练。首次证据写入运行目录 `ankle_diagnostics/`；评估证据单独保存。
实际采样范围和原生惯量回读验证写入 `calibration_audit.json`，物理版本写入 checkpoint。

```bash
tmux new-session -d -s mimic-bsrl-r2-calibrated-mlp-30000 \
  'bash scripts/train_r2_calibrated_bsrl_mlp.sh lafan_bsrl_r2_calibrated_mlp_30000_UNIQUE'
```

该入口为从头训练的普通 MLP（2048×3），128 并行环境、同一套 LAFAN 40 段、seed=0，
训练 30,000 轮，每 1000 轮评估并保留 Actor/WM 权重，保留可续训 `last.pt`。
监控入口同上，另记录累计踝故障次数和剩余磁盘空间。
运行 `scripts/validate_r2_physics.py --physics-profile amp_r2_calibrated --output <报告.json>`
检查真实 GPU 物理、随机化、部分复位及故障注入；纯物理测试使用
`python -m unittest tests.test_calibrated_physics tests.test_r2_physics`。
复制的 AMP 纯 Torch 核心及适配范围见 `src/tasks/supermimic/models/calibration_provenance.json`。
