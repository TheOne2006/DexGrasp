# 抓姿多样性

`dexgrasp-diversity` 对一组原生 Sharpa 抓姿计算数据集级指标。API 2.0.0 默认使用 V1-D。设第 `i` 条抓姿的加权特征为 `z_i`，所有 `i < j` 的组合数为 `U=N(N−1)/2`。分数为

```text
Q = 1 − sum(i < j, exp(−||z_i − z_j||²)) / U
```

跨物体、跨尺度的组合均参与。不同候选恰好具有同一姿态时，它们仍是两条样本。固定特征与权重后，越分散的抓姿对应越高的 Q。少于两条时 `dataset_diversity=null`，状态为 `no_nonself_pairs`。[指标实现](../DexGrasp/evaluation/diversity/)

## 特征与标定

| `--metric` | 特征块，按文件中的顺序 |
| --- | --- |
| `D` / `diversityV1-D`，76 维 | 掌心到物体表面质心的单位方向 3、物体系掌旋转 9、掌局部 21 点 63、米制 h32 1。冻结的 Dexonomy 2000N 标定给四项的平均指数贡献分配 10%、15%、50%、25%。[系数与标定来源](../DexGrasp/evaluation/diversity/resources/diversity_v1d.json) |
| `A` / `diversityV1-A`，75 维 | 掌根相对物体质心的位置除以 0.5 倍缩放后网格 RMS 半径，配合物体系掌旋转与掌局部 21 点。使用冻结的 hand50 权重。[A 标定](../DexGrasp/evaluation/diversity/resources/hand50.json) |
| `diversity-V1C`、`diversity-V1.1-C`，各 76 维 | 两种历史指标都使用掌根位置、掌旋转、局部手型和 h32。前者按物体半径归一化位置，后者使用米制位置。复算任一版本的加权缓存时显式给出原版全名。[V1-C](../DexGrasp/evaluation/diversity/resources/diversity_v1c.json) · [V1.1-C](../DexGrasp/evaluation/diversity/resources/diversity_v11c.json) |

V1-D 的掌心是 h32 掌面区域中心，在官方手系中为 `a=(0.026, 0, 0.050) m`。设掌根相对缩放网格面积质心的位置为 `t`，掌到物体的旋转为 `R`，方向为 `−(t+Ra)/||t+Ra||`。h32 是 grasp 阶段 32 个掌面点至目标三角面的平均最近距离。跨物体比较沿用各物体原生坐标轴。转算旧 A 特征为 D 还需逐行匹配的原物体 RMS 半径与米制 h32。[冻结的 21 点定义](../DexGrasp/evaluation/diversity/resources/sharpa21_v1.json) · [历史公式与标定推导](https://github.com/TheOne2006/DexGrasp/blob/8db17f8124e48468efbf8caa8d32032c1b401f2c/DexGrasp/simulation/docs/diversity.md)

## 从原生抓姿或已加权特征计算

原生入口接受可信本地字典 `.npy`、抓姿目录或含 `success/` 的 run。每条须有 `hand_name=sharpa_v2`、`scene_path` 和 `grasp_qpos[29]`（或 `[1,29]`）。关节前七项为米制平移及 wxyz 四元数，其后为 22 个弧度关节角。`ASSETS` 指向能解析场景、网格和 `hand/sharpa_v2/right_kp.xml` 的资产根。原生 V1-D 表面查询需要 `rtree`。[环境依赖](environments.md)

```bash
scripts/tools/python.sh -m DexGrasp.evaluation.diversity "$NATIVE_RUN" \
  --asset-root "$ASSETS" --mode sample --pairs-per-grasp 100 --seed 0 --output "$OUT"

scripts/tools/python.sh -m DexGrasp.evaluation.diversity --features "$WEIGHTED_A" \
  --metric A --mode exact --output "$OUT_A"
```

默认选取成功抓姿。Floating 使用 `stability_metrics.passes`，Tabletop 使用 `tabletop_metrics.joint_success`。目录中有 `success/` 时只遍历该子树。要分析失败样本，传入失败文件或目录并加 `--selection all`。多个输入路径合并成一个全集，所以对照组要分别运行。同一 candidate identity 重复会报错。查看报告 `counts` 核对实际入选数。

精确模式遍历全部 U 对。采样模式使用 NumPy PCG64 有放回地均匀抽取不同记录组成的 pair，默认预算 `100×N`，也可指定 `--num-pairs`。标准误与 95% 区间描述固定输入集上这次 pair 抽样的误差。CPU 为默认后端，`--device cuda` 使用 Torch FP64。可用 `--save-features` 保存已施加权重的数组，复算时使用相同版本的 `--features`。报告比较应列出指标版本、筛选、样本数、精确／抽样模式、预算和种子。
