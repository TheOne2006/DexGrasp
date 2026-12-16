# Floating evaluator

同一物体的候选可以在物理回放前按预测的连续 S 排序。两套模型使用同一个 F5 骨干架构和不同的权重。

| 用途 | 输入 | 预测目标 | 权重 |
| --- | --- | --- | --- |
| production | 原始 IK 后、精修前的 grasp 单帧 FK 和实际腕部 +Z | 该候选精修并回放后的 S | step 31019，65c0891a |
| direct | 原始 IK 后的 pregrasp、grasp、squeeze 三帧 FK 和采样时的方向命令 | 直接回放原始三帧控制的 S | A step 1474，142acb77 |

两者的分数范围均为 0–16，较大优先。S 是候选排序所用的连续载荷指标。真实成功标签来自物理回放。

## 准备新物体

1. 使用新网格的实际尺度创建 Floating 场景，每个物体与尺度保存一份 1,024 点的目标点云。用生成模型得到三帧关键点，再完成 Sharpa 三帧 IK。保存候选原始行号、生成方向和有效性，便于折回原控制执行。
2. 用同一手标定和原生关节顺序对 IK 控制做 FK。点云与 FK 点都用已缩放物体局部坐标系，单位为米。腕部 +Z 指官方手腕轴。若物体旋转矩阵把物体系变到世界系，以行向量表示的世界点要先减物体世界平移，再右乘该矩阵。世界腕部 +Z 同样右乘矩阵，方向不用平移。
3. 每份 NPZ 含一个物体的点云与该物体的 N 条候选。保留原始米制输入，脚本以点云的 float64 均值转 float32 为中心，共同中心化点云与 FK，再除以 F5 的 0.2 米尺度。方向仅单位化。

| NPZ 字段 | 形状 | 使用方式 |
| --- | --- | --- |
| `object_points` | `[1024,3]` | 两套模型共用 |
| `grasp_keypoints`、`wrist_direction` | `[N,21,3]`、`[N,3]` | production 的中帧 FK 和实际腕向 |
| `keypoints`、`command_direction` | `[N,3,21,3]`、`[N,3]` | direct 的三帧 FK 和原方向命令 |
| `valid` | `[N]`、布尔 | 可选，未通过上游准入的行填 false |
| `direction_group` | `[N]`、整数 | 可选，填写生成时的方向组 ID |

## 打分与选取

安装与运行 PyTorch 匹配的 MinkowskiEngine。F5 与两套 evaluator 使用受信任的团队权重文件。F5 提供完整骨干配置，evaluator 权重严格加载。权重可根据 SHA256 核对。 [环境说明](environments.md)

| 文件 | SHA256 |
| --- | --- |
| F5 step 30000 | `d441e50748210ed06ffa3f6f577574d2b864a24b91568ec99c97440a0225bf85` |
| 生产 evaluator | `65c0891a21bcdc0f7f6ef19924d785867923c156fb8ac2f98f4798271031180b` |
| 直出 evaluator A | `142acb778a6a33c21e465cfd134e0635f723eaad1e966f2a48f06cde5e4b3201` |

```bash
python -m DexGrasp.evaluation.floating_evaluator --kind direct \
  --backbone "$F5" --checkpoint "$DIRECT_EVAL" \
  --input new-object.npz --output direct-scores.npz --top-k 10
python -m DexGrasp.evaluation.floating_evaluator --kind production \
  --backbone "$F5" --checkpoint "$PRODUCTION_EVAL" \
  --input new-object.npz --output production-scores.npz --top-k 10
```

输出的 `scores` 与输入行对齐，缺分为 NaN。`selected_rows` 是从零起算的输入行号，按方向组首次出现顺序输出，组内按分数降序，平分保留原行顺序。指定 `--top-k 10` 时每组最多 10 条，少于 10 条有效候选则按实数输出。省略方向组时整份输入为一组。

默认 CPU FP32。历史 J2 的直出筛选使用 `--device cuda:0 --precision encoder-bf16 --batch-size 160` 对应的精度边界。这条 CUDA 直出路径采用 Triton FPS 和切片前取 token，点云编码一次，编码张量转回 FP32，再对候选打分。CPU 与 GPU 的稀疏算子和采样实现可以产生数值差异。跨策略比较时要固定同一设备、精度、候选池及每组预算。

## 新物体的真实 GSR

按 `selected_rows` 找回原始三帧控制。测试 direct 时直接回放所选控制，测试 production 时先走现有精修入口，再回放精修控制。两条线使用预先固定的 Floating 物理协议与相同的方向预算，保存逐候选六向结果、精修失败和工程未测。 [物理请求与回放](evaluation.md#对新预测执行-floating-或-tabletop-回放)

报告成立条件与分母。预算口径的 GSR 为通过固定六向判据的抓取数除以预先分配的回放名额。另报已实际测量数、条件 GSR（通过数除以有明确物理结果数）和未测数。比较新物体时还可报至少一个成功抓取的物体数及其分母。只有实际执行六向连续加力时，才按载荷记录汇总实测 S。建议留同一冻结候选池的无筛选或随机对照，分开报告原池和筛选后的结果。

## 训练接口

两套运行都冻结点云编码器及其批归一化统计，使用标量真实 S 的 Smooth L1 损失（beta=1）。`evaluator_loss(predictions, physical_scores)` 可用于独立训练循环。数据若保存的是六方向真实载荷值，可先显式调用 `score_from_loads`，六个方向均有观测才构建标签，达到上限的方向使用协议的删失值。生产标签取精修后物理 S，输入仍为精修前单帧。直出标签取原控制的物理 S，输入是三帧。训练直出 A 如需复现实验初始化，需另外取得旧 Direct-S 权重。
