# Tabletop J2 1024

[模型配方](../../../config/models/loop/Tabletop_J2_1024.json) · [权重迁移](../../../DexGrasp/models/keypoint_flow/tabletop.py) · [初始化入口](../../../scripts/2026-12-12/initialize_tabletop.py)

本次以已经训练过方向和参考 H₃₂ 掩码的 Floating S12 J2 270K 为起点。保留 A1 Middle Pair 三帧 FM 与 64,988,713 个原参数。新增 7,365,408 个参数，合计 72,354,121 个。Tabletop 训练步数从 0 开始。

## 输入

用 `DexGrasp.models.checkpoint.load_model(path, 'cpu')` 加载，向 `DexGrasp.inference.predict.predict` 传入以米为单位的原始坐标。物体和环境均以物体点云均值为原点，尺度为 0.2 m。

| 输入 | 形状 | 含义 |
| --- | --- | --- |
| object_points | B × 1024 × 3 | 必需，目标物体 |
| scene_points | B × 1024 × 3 | 可省略，仅包含环境 |
| grasp_direction_cmd | B × 3 | 可省略，手腕方向 |
| h32 | B × 1 | 可省略，参考 H₃₂，单位为米 |

环境按批次开关。省略 scene_points 时只编码物体并跳过场景残差，模拟缺失环境时不能填入全零坐标。方向和参考 H₃₂ 还可通过模型 encode 的 grasp_condition_mode 逐样本选择。原始输入不需要 scene_mask。读取旧三帧 HDF5 时，训练器通过 environment_only 选取原顺序前 1024 个 scene_mask 为 0 的点。旧版 Final Tabletop 配方仍使用原有 2048 点和掩码。不同点云布局须分别构建几何缓存。

## 迁移和验证

目标和环境分别使用 1 和 0 作为输入特征，联合做 5 mm 体素化。共享 MinkUNet14 后分别取 128 个 FPS token。物体注意力执行 12 次。B2、B4、B6、B8 加入场景注意力，B4 执行三次。上述四块原 FFN 的 LayerNorm 和 AdaLN 从槽 2 移至槽 3。场景分支独立复制对应物体分支的参数，并将输出投影权重和偏置置零。即使输出投影为零，联合体素化仍会改变物体特征。

在内层仓库根目录执行以下命令可以重建初始化文件。已有文件受覆盖保护。

```bash
CUDA_VISIBLE_DEVICES='' scripts/tools/python.sh scripts/2026-12-12/initialize_tabletop.py \
  ../checkpoints/2026-12-10/floating_s12_masked_J2_100k/step_070000.pt \
  ../checkpoints/2026-12-12/tabletop_j2_270k_init/step_000000.pt
```

训练时配合本页模型配方，用 `initialization=pretrained_weights` 与 `initial_checkpoint` 加载。文件仅保留权重、模型配置、手型和来源信息。data_identity 记录来源 Floating 的数据身份，目标训练数据单独审计。没有可恢复的优化器、采样游标或调度器。
