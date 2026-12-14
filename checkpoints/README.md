# 各训练条件的最新模型

发布日期：2026-12-14。每个训练条件仅收录现存最新保存点的 ONNX／PT；不同模型结构、物理版本和训练配置分别保留。
视频、轨迹、数据集、环境安装冒烟实验和同一条件的中间迭代不加入本次发布。旧本地实验文件保留，未重写 Git 历史。

所有 ONNX／PT 由 Git LFS 管理。首次下载执行：

```bash
git lfs install
git lfs pull
```

可用 `git lfs pull --include="checkpoints/latest/<条件名>/*"` 只下载某个新发布条件；历史文件的精确路径见下表。
完整来源、文件大小、SHA-256、输入输出约定、训练状态及验证结果见 [catalog.json](catalog.json)。

| 训练条件 | 保存迭代 | 模型 | 状态 |
| --- | ---: | --- | --- |
| `bsrl_legacy_mlp` | 30000 | [ONNX](../checkpoints/latest/bsrl_legacy_mlp/policy.onnx) / [Actor PT](../checkpoints/latest/bsrl_legacy_mlp/policy.pt) / [WM PT](../checkpoints/latest/bsrl_legacy_mlp/world_model.pt) / [续训 PT](../checkpoints/latest/bsrl_legacy_mlp/training.pt) | 完成 30000 轮 |
| `bsrl_legacy_gru256` | 30000 | [ONNX](../checkpoints/latest/bsrl_legacy_gru256/policy.onnx) / [Actor PT](../checkpoints/latest/bsrl_legacy_gru256/policy.pt) / [WM PT](../checkpoints/latest/bsrl_legacy_gru256/world_model.pt) / [续训 PT](../checkpoints/latest/bsrl_legacy_gru256/training.pt) | 完成 30000 轮 |
| `bsrl_legacy_gru960_equalparam` | 30000 | [ONNX](../checkpoints/latest/bsrl_legacy_gru960_equalparam/policy.onnx) / [Actor PT](../checkpoints/latest/bsrl_legacy_gru960_equalparam/policy.pt) / [WM PT](../checkpoints/latest/bsrl_legacy_gru960_equalparam/world_model.pt) / [续训 PT](../checkpoints/latest/bsrl_legacy_gru960_equalparam/training.pt) | 完成 30000 轮 |
| `bsrl_legacy_enlnn_gru_equalparam` | 30000 | [ONNX](../checkpoints/latest/bsrl_legacy_enlnn_gru_equalparam/policy.onnx) / [Actor PT](../checkpoints/latest/bsrl_legacy_enlnn_gru_equalparam/policy.pt) / [WM PT](../checkpoints/latest/bsrl_legacy_enlnn_gru_equalparam/world_model.pt) / [续训 PT](../checkpoints/latest/bsrl_legacy_enlnn_gru_equalparam/training.pt) | 完成 30000 轮 |
| `bsrl_r2_mlp` | 30000 | [ONNX](../checkpoints/latest/bsrl_r2_mlp/policy.onnx) / [Actor PT](../checkpoints/latest/bsrl_r2_mlp/policy.pt) / [WM PT](../checkpoints/latest/bsrl_r2_mlp/world_model.pt) / [续训 PT](../checkpoints/latest/bsrl_r2_mlp/training.pt) | 完成 30000 轮 |
| `bsrl_r2_scheme_c_mlp` | 30000 | [ONNX](../checkpoints/latest/bsrl_r2_scheme_c_mlp/policy.onnx) / [Actor PT](../checkpoints/latest/bsrl_r2_scheme_c_mlp/policy.pt) / [WM PT](../checkpoints/latest/bsrl_r2_scheme_c_mlp/world_model.pt) / [续训 PT](../checkpoints/latest/bsrl_r2_scheme_c_mlp/training.pt) | 完成 30000 轮 |
| `g1_normalized_anchor_mlp` | 15000 | [ONNX](../checkpoints/latest/g1_normalized_anchor_mlp/policy.onnx) / [Actor PT](../checkpoints/best/policy_best.pt) / [WM PT](../checkpoints/best/world_model_best.pt) | 该条件现存最新 |
| `g1_preview_unnormalized_mlp` | 10000 | [ONNX](../checkpoints/latest/g1_preview_unnormalized_mlp/policy.onnx) / [Actor PT](../checkpoints/preview/policy_10000.pt) / [WM PT](../checkpoints/preview/world_model_10000.pt) | 该条件现存最新 |

## 使用约定

`policy.pt` 为 Actor 权重，`world_model.pt` 为同轮世界模型；`training.pt` 含训练状态，用于续训。六个 BSRL 正式条件的三者已核对迭代与 Actor/WM 张量完全一致。
G1 两组配置的原权重路径保持不变，分别为归一化+朝向 anchor 的 15000 轮模型和旧预览配置的 10000 轮模型；它们不是同一训练条件，没有本机完整续训 checkpoint。
`policy.json` 保存 ONNX 的输入输出、关节顺序、默认姿态和物理配置。ONNX 只导出 Actor；GRU/EnLNN 是世界模型类型，不代表 Actor ONNX 含 GRU 状态。
新发布的 ONNX 均通过 64 个输入样本的 PyTorch 对照。BSRL 为 12 维动作，G1 为 29 维动作，参考特征和观测维数也不同。
普通 MLP、GRU256、等参数 GRU960、EnLNN-GRU 使用 legacy 物理；R2 和 R2+方案 C 为独立物理条件。数据集需另外准备。

例如播放最新辨识参数 MLP：

```bash
source ./env.sh
python scripts/play_supermimic.py --device cuda:0 \
  --checkpoint checkpoints/latest/bsrl_r2_scheme_c_mlp/policy.pt \
  --world-model checkpoints/latest/bsrl_r2_scheme_c_mlp/world_model.pt \
  --motion-dir src/assets/motions/bsrl/lafan1_npz --clips walk1_subject1 --loop
```
