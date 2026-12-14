# EnLNN-GRU 独立世界模型实验

入口是 `--world-model-type enlnn_gru`，默认仍为 `mlp`。原 `models/world_model.py`
保持不变；工厂仅在明确选择新类型时加载 `models/enlnn.py`。旧 MLP/GRU 权重和训练
目录不迁移、不覆盖。当前仅支持串联踝 BSRL（`bsrl_12dof`）。

## 实现范围

参考 Wu 等人的 *Energy-constrained Lagrangian neural networks for data-driven
modeling of robotic systems: Method and prosthetic applications*，DOI
10.1016/j.ijnonlinmec.2025.105283。这是受论文启发的混合模型，不是原文两自由度
FNN/CouplingNet 的完整复现，也不是完整浮动基座刚体动力学求解器。

- 保守分支：固定总质量、可学习正定惯量、三角函数耦合关节质量矩阵与周期势能。
  `M_ij(q) = diag(d)_ij + (U U^T)_ij cos(q_i-q_j)`，始终正定。
  基座旋转采用自由刚体 Euler 方程；基座与关节的惯性耦合、姿态对关节重力的影响等
  尚未显式建模，由 GRU 补偿。初始惯量及重力力矩从现有 MuJoCo 模型提取。
- 非保守分支：GRU 从 32 帧历史预测 18 维加速度贡献，包含驱动、接触、摩擦、延迟
  及模型误差。位置动作经过平滑名义 PD 力矩映射后进入 GRU；它不是实际电机力矩，
  速度/功率饱和与随机延迟仍由历史分支辨识。
- 合成方式：两分支加速度相加，经二阶位置更新/一阶速度更新及四元数更新输出状态。
  不再独立输出位置增量。保留现有奖励、终止和 Actor 的 32 步可微想象接口。
- 能量损失只施加于关闭 GRU 分支的虚拟保守一步，不限制真实行走的电机做功和耗散。
  在此结构中连续时间保守性已由公式保证，因此该损失主要约束离散积分漂移；它的作用
  不等同于论文中对任意 CouplingNet 的辨识约束。固定质量与惯量锚定项避免能量尺度退化。
- 不包含状态估计；输入仍使用仿真器完整物理状态。所有运行时动力学均为 PyTorch
  张量运算，MuJoCo 只在初始化提取常数，未进入反向传播。

## 30000 轮对照配置

```bash
./run_lafan.sh train bsrl --iterations 30000 --seed 0 \
  --reference-dim 1290 --world-prediction state_delta \
  --actor-input-normalization --critic-input-normalization \
  --world-model-normalization --motion-anchor-ori-b \
  --world-model-type enlnn_gru --world-history-length 32 \
  --world-gru-hidden-size 960 --world-gru-layers 2 --world-dims 84 403 \
  --enlnn-energy-weight 0.2 --enlnn-residual-weight 0.0001 \
  --enlnn-anchor-weight 0.0001 \
  --eval-interval 1000 --eval-num-envs 40 --checkpoint-interval 1000 \
  --full-checkpoint-interval 0 --output outputs/NEW_UNIQUE_RUN
```

世界模型参数：GRU 8,484,480 + 加速度头 123,225 + 保守分支 75 + 终止头 4,417
= **8,612,197**，与已有等参数 MLP/GRU 相同。归一化统计和名义物理常数为 buffer。
Actor/Critic、数据集、seed、128 环境、8 步 WM 监督、32 步 Actor BPTT、优化器和
学习率计划沿用前一轮配置。加入物理先验、改变输出参数化和输入动作表达会改变归纳偏置，
因此这是系统方案对照，不能把收益单独归因于能量损失。

训练从零开始，不载入旧模型；20 轮冒烟测试及恢复到 22 轮使用独立临时目录，
不作为正式训练的初始化。正式训练没有 `--evaluation-limit`。

## 固定预测基准与监控

`scripts/evaluate_prediction_benchmark.py --build-from BASE_MLP/last.pt
BASE_GRU/last.pt --output benchmark.pt` 从两个已完成基线各抽取 32 条不跨 episode
的 100 步轨迹及 31 帧前缀。所有模型使用完全相同的初始状态、历史、context 和后续
真实记录动作，检查 1/8/32/64/100 步，即 0.02/0.16/0.64/1.28/2 秒的端点误差。
坐标不对齐、不重置预测中间状态；身体 MPJPE 在世界坐标中计算。根位置/旋转与关节
误差报告逐分量 RMSE，旋转采用 rotation vector。任何非有限预测都使该批整体指标
标为不可用，不通过丢弃失败窗口美化结果。

这些轨迹不参与新实验的训练，但来自基线自身训练 replay；**不是未见动作类型的
泛化测试，也不是基线的独立测试集**。它更偏向基线。需进一步用新采样轨迹验证结论。
参数规模相同仍需比较耗时、显存以及 RL 的全 40 个动作评估。最终应比较同为 30000
轮的模型，前期模型与最终基线的差距只能作为参考。

`scripts/monitor_prediction_experiment.py` 负责导出 TensorBoard、状态和每份历史权重的
固定预测基准（CPU 执行）。它不会修改训练权重、调整超参数或自动重启。
日志包括三个原始正则项 `wm_enlnn_energy/residual/anchor`；权重存于 config。
恢复训练仍使用 `scripts/train_supermimic.py --resume RUN/last.pt --iterations 30000`。

## 验证

```bash
source env.sh
python -m unittest tests.test_enlnn_world_model tests.test_supermimic_gru \
  tests.test_supermimic_checkpoints tests.test_world_model_checkpoints -v
```

覆盖解析 Euler–Lagrange 与自动微分的一致性、保守能量瞬时变化率、真实外力允许做功、
质量矩阵正定、8 步训练梯度、CPU/CUDA 上 32 步末状态对首动作的梯度、检查点无损
加载、旧模型同 seed 初始化逐位一致、严格参数量及 episode 掩码。
