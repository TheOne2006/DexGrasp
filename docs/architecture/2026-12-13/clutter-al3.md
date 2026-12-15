# Clutter AL3

[训练配方](../../../config/train/formal/Clutter_AL3_8gpu_100k.json) · [三帧模型](../2026-12-12/tabletop-j2.md) · [训练记录](../experiments.md)

采用 A1 Middle Pair 三帧 Flow Matching。先将 Floating S12 AL3 的 200K 完整条件加 100K 随机掩码权重迁移到可选环境的共享点云模型。用物体分支复制四个场景分支，输出投影置零。优化器与微调步数重新开始。新分支 7,365,408 个参数，继承 64,988,713 个参数。两组均训练，峰值学习率分别是 1.2×10⁻⁴ 和 2×10⁻⁵。前 1,000 步从各峰值的 10% 线性升温，此后余弦衰减至各峰值的 10%。

## 用 100K 权重造数

从仓库根目录加载 `../checkpoints/2026-12-13/clutter_al3_8gpu_100k/weights/step_100000.pt`。目标点和纯环境点使用同一坐标系，单位为米，形状各为 `[B, 1024, 3]`。环境点不含目标，无需传入 `scene_mask`。省略 `scene_points` 可关闭环境。推理接口负责中心化和缩放。

```python
from DexGrasp.models.checkpoint import load_model
from DexGrasp.inference.predict import predict

model, state = load_model("../checkpoints/2026-12-13/clutter_al3_8gpu_100k/weights/step_100000.pt", "cpu")
assert state["step"] == 100000
raw = {"object_points": object_points, "scene_points": scene_points}
keypoints = predict(model, raw, candidates=12, steps=20)
```

输出为 `[B, 12, 3, 21, 3]`，三帧依次是预抓、抓取和收紧。候选仍需 IK 和物理验证。训练配方中的 `initial_checkpoint` 是第 0 步迁移权重。

正式训练的原始快照和校验清单在工作区 `outputs/2026-12-13/clutter_al3_8gpu_100k/` 下的 `source_formal/` 和 `formal_source_hashes.json`。严格恢复会检查所有脚本的哈希，应使用原始快照。仓库将四个造数脚本中的机器配置移到本地，模型推理不依赖这些配置。

运行历史造数脚本时可用 `CLUTTER_MESH_ROOT` 指向网格根目录。GPU 启动脚本读取仓库下的 `.local/experiments/clutter_al3_20261213/hosts.json`，其中 `train` 和 `dev` 各包含 `hostname` 和 `tailscale_ip`，`dev.gpu_uuids` 按设备序号列出获分配的 UUID。Train 设备沿用 `receipts/train.csv` 核对。

## 数据与条件

[缓存构建](../../../scripts/2026-12-13/al3/cache.py)逐个核对 Clutter 5M 的训练分片与索引。保持原顺序，独立存储抓姿与共享观测。仅使用已发布的 5,140,229 条训练正样本。所有目标点、环境点和关键点统一减目标中心后除以 0.2 m。腕轴方向和参考 H₃₂ 保持原量纲。每个全局 epoch 以 seed 42 加 epoch 序号重排。每卡每个微批固定随机选约 20% 的样本关闭环境，选择取决于数据流位置。每个样本再独立均匀抽取不带附加条件、只有方向、只有参考 H₃₂、两者均有四种模式。日志 scene_mode_counts 的前四项为环境关闭，后四项为环境开启。

[几何处理](../../../scripts/2026-12-13/al3/geometry.py)分别生成仅目标与目标加环境的 FPS、体素、首层卷积输入和 token 映射。目标和环境各 1,024 点，每组 128 个 token。联合体素特征是体素内目标点的比例，缓存保留非整数比例。关闭环境的行从独立的仅目标几何取数，环境注意力残差乘零。这样同一批也能使用固定形状的编译图。标准推理通过省略 scene_points 关闭环境。

## 训练与检查

八卡 DDP 由 scripts/tools/train_hpc.sh 加载 AL3 执行配置。首层使用适配场景的体素特征。为避免场景预训练权重在解码时出现 FP16 溢出，原版 AL3 的 scale16_bn 扩展至四个解码残差中的两个卷积。前激活缩小 16 倍，相应调整归一化 epsilon，并用原始量纲累计统计。标准模型推理不依赖此训练后端。

[训练输入](../../../DexGrasp/data/clutter_cache.py)使用同一份经 SHA-256 校验的只读内存。每 10 步核对每卡实际优化器计数和裁剪前梯度峰值，每 5,000 步验证日志与各卡参数、BN 摘要后发布独立恢复权重。检查恢复时需延续采样位置、各卡 RNG、两组 AdamW 状态和原学习率进度。

[采样](../../../scripts/2026-12-13/al3/propose.py)和[物理回放](../../../scripts/2026-12-13/al3/physical.py)沿用 Clutter J2 的 384 个内部留出目标与 12 次预算。采用 20 步 FM，不输入方向与参考掌距。逆解未通过也占一次预算。每条合格控制均在 MuJoCo 4.1.0 中实际取出并做六向加载。另行评估官方目标的新布局，只用于本批场景任务。
