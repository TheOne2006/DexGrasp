# 抓取数据集 diversity

直接读取 DexGrasp 数据生成的原生 Sharpa 抓姿，输出一个数据集级别的 `Q`。
当前默认使用 **V1-D、全局非自身 pair、团队统一标注的掌局部 21 点和冻结的 Dexonomy 2000N 标定系数**。
`Q` 在 `[0,1]` 内，越大表示在这一固定特征与尺度下，抓姿越分散。

## 选择 A 或 D

从 diversity API 2.0.0 起，CLI、evaluate_dataset 和 evaluate_pair_features 的默认指标为 V1-D。协作实验通过 --metric A 或 --metric D 选择版本，报告的 metric_name 会记录完整名称。

| 版本 | 特征组成 | 维度 | 标定 |
| --- | --- | --- | --- |
| A，完整名 diversityV1-A | 半径归一化的掌根位置、物体坐标系中的手掌旋转、掌局部 21 点手型 | 75 | 冻结 hand50 参数 |
| D，完整名 diversityV1-D，默认 | 掌心到物体中心的单位向量、物体坐标系中的手掌旋转、掌局部 21 点手型、h32 | 76 | Dexonomy 2000N，平均指数贡献 10% / 15% / 50% / 25% |

V1-D 以 h32 掌面采样区域的中心为掌心，比较手位于物体哪个方位。手掌旋转保留整手朝向，21 个关键点专门描述局部手型，h32 描述掌面到物体表面的平均距离。单位方向舍弃径向距离，旋转项继续区分绕接近方向的整手转动。正式特征定义及系数见本文后面的 V1-D 一节。

旧调用如果需要复现 V1-A，应显式加 --metric A，Python 接口使用 metric="A"。A 的 75 维缓存可通过同样的选择直接重算。重新评估为 D 需要原生抓取和目标 mesh，或标准 hand50 V1-A 特征加上逐行对应的 h32、物体半径。历史 C / V1.1-C 加权缓存复算时继续显式指定原完整指标名。

## 使用

在 DexGrasp 仓库根目录安装仿真依赖，V1-D 使用 rtree 查询物体表面。镜像环境见 [安装说明](../README.md)。

```bash
python -m pip install -e '.[simulation]'

# 默认 V1-D，全部成功输出的精确值，计算所有 N*(N-1)/2 个 pair
dexgrasp-diversity /path/to/run/checkpoint \
  --asset-root /path/to/assets --mode exact \
  --output .local/experiments/diversity/results/exact.json

# 同一全集，均匀、有放回采样 B=1,000,000 个非自身 pair
dexgrasp-diversity /path/to/run/checkpoint \
  --asset-root /path/to/assets --mode sample --num-pairs 1000000 --seed 0 \
  --output .local/experiments/diversity/results/sample.json

# 对同一批原生抓取选择 V1-A
dexgrasp-diversity /path/to/run/checkpoint --metric A \
  --asset-root /path/to/assets --mode sample --pairs-per-grasp 100 --seed 0 \
  --output .local/experiments/diversity/results/a.json

# 显式选择 V1-D
dexgrasp-diversity /path/to/run/checkpoint --metric D \
  --asset-root /path/to/assets --mode sample --pairs-per-grasp 100 --seed 0 \
  --output .local/experiments/diversity/results/d.json
```

`python -m DexGrasp.Evaluation.diversity` 与 `dexgrasp-diversity` 等价。默认用 CPU，此路径不加载
Torch/Warp、不启动物理仿真；显式 `--device cuda` 使用 FP64 Torch GPU 计算。
NumPy、MuJoCo、trimesh、Torch 已包含在 simulation 环境中。
包括读取与 FK 的计算量：精确模式为 `O(N²)`，采样模式为 `O(N+B)`；内存为 `O(dN + batch_size*d)`，D 的 d=76，A 的 d=75，
不创建 `N×N` 矩阵。大数据集可先用采样模式。

- 不给 `--num-pairs` 时，sample 使用 `B = --pairs-per-grasp × N`（默认 `100×N`）。
  exact 忽略采样预算；采样次数允许超过不同 pair 的数量。
- 多个输入路径会合成一个全集。**比较不同模板数时分别运行命令**，每次输入该版本全部输出。
- `--save-features .local/experiments/diversity/results/features.npy` 保存已加权特征，默认 D 为 `N×76`，A 为 `N×75`；
  `--batch-size` 控制 pair 批量，`--feature-batch-size` 控制 FK 批量。
- 输出文件、特征文件须使用新路径，避免覆盖历史结果；本地实验内容统一放在被忽略的
  `.local/experiments/<experiment_id>/` 下。

Python 接口也默认使用 D。

```python
from DexGrasp.Evaluation.diversity import evaluate_dataset, evaluate_pair_features

report = evaluate_dataset(
    ["/path/to/run/checkpoint"], asset_root="/path/to/assets",
    mode="sample", num_pairs=1_000_000, seed=0,
)
print(report["dataset_diversity"])

# 已保存的加权特征也可直接计算；不要再次施加权重
# report = evaluate_pair_features(z_d, mode="exact")  # 默认 D
# report_a = evaluate_pair_features(z_a, metric="A", mode="exact")
# report_a = evaluate_dataset(["/path/to/run/checkpoint"], asset_root="/path/to/assets", metric="A")
```

## GPU 批处理和 CPU 预取

CPU 与 CUDA 共用同一全局 pair 定义、NumPy PCG64 随机序列、固定权重和误差公式。
CUDA 按批计算四个特征块，并用 float64 的均值/中心二阶矩归约；不启用混合精度或
自动编译。sample 模式默认用一个 CPU 线程提前准备最多两批索引，与 GPU 计算重叠。
默认 batch 为 CPU `16384`、CUDA `262144`，可用 `--batch-size` 覆盖；
`--no-prefetch` 可关闭预取。显式请求 CUDA 而设备不可用时会报错，不静默退回 CPU。
全集少于两条时不启动 GPU，保持 `no_nonself_pairs` 语义。

GPU 运行遵守项目的 guard、兼容锁、PID 归属和资源余量规则。现有 guard 配置中使用
项目内的通用 worker，并提供正式 CLI 参数，例如：

```json
{
  "worker": "diversity_worker.py",
  "diversity_args": [
    "--features", "/path/to/weighted_features_d.npy", "--metric", "D",
    "--mode", "sample", "--pairs-per-grasp", "100", "--seed", "0"
  ]
}
```

这只是附加到现有 guard 配置的片段；其余 GPU UUID、CPU 配额、三把兼容锁、Python、
source、output_root 和期限仍按既有配置提供。运行入口为
`python -m DexGrasp.simulation.production.run`。worker 使用 guard 暴露的 `cuda:0`，
将报告写到该次运行的 `runs/<name>/data/diversity.json`。`diversity_args` 也可以使用原生
抓姿路径加 `--asset-root`。参考 [生成和评估运行约束](generation-evaluation.md)。

在已由 guard 管理的 Python 进程内，也可以直接调用：

```python
import numpy as np
from DexGrasp.Evaluation.diversity import evaluate_pair_features

z = np.load("/path/to/weighted_features_d.npy", mmap_mode="r", allow_pickle=False)
report = evaluate_pair_features(z, mode="sample", pairs_per_grasp=100,
                                seed=0, device="cuda:0")
```

正式 CLI 同样支持 `--features /path/to/weighted_features.npy --device cuda`。
特征缓存必须已经加权，不能再次施加尺度或权重；该模式不需要 `--asset-root`，与原生输入
路径互斥，记录输入 SHA256 和形状，但不会根据一个裸特征文件猜测其手模型或校准来源。
本地任务配置、特征缓存及结果统一放在 `.local/experiments/<experiment_id>/`，由根
`.gitignore` 整体忽略；已有仓库外历史缓存可在此目录建立访问链接。

时间字段区分如下：

- `execution.pair_seconds`：数据已就绪后的 pair 生成、传输、GPU/CPU 核计算与归约墙钟时间，
  包含流水线等待；GPU 结果回传同步后才结束计时。
- `execution.feature_upload_seconds`：CUDA 设备准备及特征上传时间；CPU 为零。
- `execution.metric_total_seconds`：特征指标 API 整体耗时，包括验证、后端导入/初始化与上传。
- `feature_loading_seconds`：原生输入读取/FK，或缓存输入打开与哈希校验的时间。
- `elapsed_seconds`：数据入口整体耗时，不包含启动 Python 解释器和导入模块之前的时间，
  也不包含最终 JSON 写盘。

性能与 pair 采样误差应在固定特征、pair 预算和多随机种子下测量；比较计算耗时时
使用 `execution.pair_seconds`，比较端到端耗时时另行记录进程启动至结束的墙钟时间。
本地实验配置、日志和测量结果放在被忽略的 `.local/experiments/<experiment_id>/`。

## 输入与筛选

接受原生单条抓姿 `.npy`、抓姿目录，或包含 `success/` 子树的 checkpoint/run 目录。
发现 `success/` 时只读取该子树，避免重复读取 raw/refine、轨迹及反馈副本。
NPY 内含 Python 字典，只读取可信生成结果；stage ledger、训练 HDF5 和预测 JSONL
不能直接作为此入口输入。

每条数据需包含 `hand_name=sharpa_v2`、`grasp_qpos` 和 `scene_path`。
`grasp_qpos` 为 `(29,)` 或 `(1,29)`，按 `xyz[3], quaternion_wxyz[4], q[22]` 排列，
长度为米、关节角为弧度，关节顺序与生成器一致。读取实际 grasp，不能用 pregrasp、
squeeze 或末端控制目标替换。`obj_pose`/`obj_scale` 如提供，须与初始 scene 一致。

`--asset-root` 下需要 `hand/sharpa_v2/right_kp.xml` 及其引用文件，并能解析
`scene_path` 和目标物体 mesh；支持资产目录迁移后的路径解析。21 点定义已随包提供，
无需另行提供整份 `sharpa_21point_v1`。当前支持单个 rigid object 目标的
Floating/Tabletop 输出，`--protocol auto` 自动识别。

默认 `--selection success` 读取成功判定：Floating 的 `stability_metrics.passes`、
Tabletop 的 `tabletop_metrics.joint_success`；无判定时只接受 `success/` 下的记录。
显式失败会被排除。若要分析失败抓姿，须显式输入失败文件/目录并用 `--selection all`；
该选项不改变上述目录发现规则。

同一路径只读一次；不同文件重复完整 candidate identity 会报错，防止同一次生成被
重复计数。不同 candidate 的相同姿态保留，作为分布中的重复样本。错误格式、缺失
资产和不一致姿态会报错；应检查结果中的 `counts` 确认实际参与计算的数量。

## 共同配对定义与 V1-A 特征

对所有入选记录建立统一特征 `z`，令 `U=N(N-1)/2`：

```text
mu = (1/U) * sum_{i<j} exp(-||z_i-z_j||²)
Q  = 1 - mu
```

这里 `exp(-distance²)` 是原始 Gaussian kernel 的平方。所有跨物体、跨尺度 pair
均参与，仅排除同一个记录与自身配对；物体/条件标签只用于来源统计，**不先分组算分再平均**。
采样时用实际抽取的 `B` 替代分母 `U`，估计同一个全集的平均值。

V1-A 的 `z` 共 75 维：位置 3 + 朝向矩阵 9 + 手型 `21×3`。物体坐标系下的掌位置以
缩放后 mesh 的表面积加权质心居中，用 `0.5 × mesh RMS 半径` 归一化；
朝向使用物体坐标系下的掌旋转矩阵，尺度为 `sqrt(2) × π/6`；
手型用掌局部坐标系 `right_hand_C_MC` 下的关键点，尺度 `0.02 m`，21 点等权 `1/21`。
每个特征块再乘其权重的平方根：

| 位置 `w_t` | 朝向 `w_R` | 手型 `w_h` |
| --- | --- | --- |
| 0.0026744040293024793 | 0.022772101424186664 | 0.23440514780267566 |

关键点依次为 wrist，以及 thumb/index/middle/ring/pinky 各 4 点，指尖由 URDF 固定链
映射到 MJCF；5 个刚性锚点仍计入等权定义。资源、关节顺序及来源 SHA256 见
[`sharpa21_v1.json`](../../Evaluation/diversity/resources/sharpa21_v1.json)。

**hand50 表示原 20 点参考集上的距离贡献目标为 25%/25%/50%**，不是对每个数据集
强制手型贡献 50%。本版保留这些数值，未按全局 pair 或 21 点重新拟合。冻结配置和
原校准文件 SHA256 见 [`hand50.json`](../../Evaluation/diversity/resources/hand50.json)，
评估时不读取外部实验路径，也不根据输入数据重新调参。

## 结果与比较边界

JSON 的主要字段：

| 字段 | 含义 |
| --- | --- |
| `dataset_diversity` / `dataset_collision_mean` | 主结果 `Q` / `mu` |
| `total_N` / `total_U` / `total_B` | 记录数 / 全集不同无序 pair 数 / 实际计算 pair 数 |
| `scores.joint` | 联合特征的分数与 pair 采样误差 |
| `scores.direction/rotation/hand/h32` | D 的四项单独诊断分数，联合 Q 由四项共同进入指数核计算 |
| `scores.translation/rotation/hand` | A 的三项单独诊断分数 |
| `hand` / `kernel_profile` / `feature_config` | 点定义、固定配置及来源指纹 |
| `counts` / `pair_population` | 筛选计数与全局 pair 构成 |
| `execution` | 实际执行后端、设备、float64 精度、预取状态与分阶段耗时 |

全集不足 2 条时分数为 `null`，状态为 `no_nonself_pairs`。
采样的 `Q_mc_95_interval` 使用 Hoeffding 界，`pair_mc_standard_error` 为均值标准误；
它们只描述**固定全集下抽 pair** 的误差，不包含抓姿生成或子集选择的不确定性。

比较时固定同一关键点定义、尺度、权重和筛选规则。均匀随机子集的精确 pair 均值
对全集均值无偏，但仍有子集波动；不同样本量本身不再通过 `1/N` 对角项影响评分。
改变物体占比、重复次数或生成分布仍会改变 `Q`，记录多的物体自然占据更多 pair。
跨物体直接比较原生 mesh 坐标轴，没有自动语义对齐。高 `Q` 不代表抓稳率或物理质量高。

旧 20 点结果与本版 21 点结果不可直接混比。此前三个固定 1,000 条子集改为 21 点后，
联合 `Q` 下降约 `0.0391–0.0393`；这一差异来自表示变化，并未通过重拟合参数消除。

## 软件验证

在仓库根目录运行：

```bash
CUDA_VISIBLE_DEVICES='' \
  python -m unittest discover -s tests/simulation/diversity -p 'test_diversity*.py' -v
```

基础测试使用临时原生数据和独立 pair 公式；设置 `DEXGRASP_ASSET_ROOT=/path/to/assets`
可额外运行真实 Sharpa FK/原生入口检查。CI 不依赖私有数据或模型资产。

## diversity-V1C

`--metric diversity-V1C` 使用掌根位置、掌旋转矩阵、掌局部 21 点和掌面距离 h32。前三块的坐标和物理标度与 V1-A 一致，h32 使用网络评估的 grasp 帧定义。将官方掌面 4×8 网格的 32 个点变换到缩放后的目标物体坐标系，分别计算到三角形表面的无符号欧氏距离，再对 32 个距离取平均，单位为米。

每个抓取对使用下面的平方距离，数据集分数取 `1 - mean(exp(-D²))`。

```text
D² = w_t ||t_i / (0.5 r_i) - t_j / (0.5 r_j)||²
   + w_R ||R_i - R_j||²_F / (2 (π/6)²)
   + w_h mean_k ||k_i - k_j||² / (0.02 m)²
   + w_h32 (h32_i - h32_j)²
```

其中 `t` 以缩放后物体表面的面积质心为原点。前三个系数无量纲，`w_h32` 的单位为 m⁻²。四个系数依据 5,387,071 条 Dexonomy 抓取标定，参考预算为 2000N，共 10,774,142,000 次非自身配对的有放回抽样。在每个物体内等权平均有至少两条记录的条件，再等权平均物体，让参考抓取对的四项平均平方距离贡献占 10%、15%、50%、25%。这是指数核内的距离占比，具体数据集上的贡献取决于抓取分布。[系数和标定来源](../../Evaluation/diversity/resources/diversity_v1c.json)

```bash
python -m DexGrasp.Evaluation.diversity --metric diversity-V1C --asset-root /path/to/assets \
  --mode sample --pairs-per-grasp 100 --seed 17 /path/to/success
```

原生输入会测量 h32 并对每项施加冻结权重。`--save-features` 保存每条抓取的 76 个加权坐标（3+9+63+1），可用 `--metric diversity-V1C --features FILE.npy` 复算。已持有同样顺序的标准 hand50 V1-A 特征和米制 h32 时，也可调用 `v1c_features_from_v1a(z75, h32_m)`，然后将所得数组传给 `evaluate_pair_features(z76, metric="diversity-V1C", ...)`。

## diversity-V1.1-C

V1.1-C 在原生物体坐标系中计算掌根位置与缩放网格表面质心的偏移，单位为米。掌根项的指数是 `w_t_m_inv2 * ||t_i - t_j||²`。旋转矩阵、掌局部 21 点、米制 h32、配对方式和核函数沿用 V1-C。发布系数、2000N 抽样基准及来源摘要见 `DexGrasp/Evaluation/diversity/resources/diversity_v11c.json`。

```sh
python -m DexGrasp.Evaluation.diversity --metric diversity-V1.1-C --asset-root /path/to/assets \
    /path/to/success --device cuda --mode sample --pairs-per-grasp 100
```

已有标准 hand50 V1-A 的 75 维档案时，可用 `v11c_features_from_v1a(z75, h32_m, object_radius_m)` 转换。`object_radius_m` 为与每行顺序对应的原始缩放后网格 RMS 表面半径，用于还原米制掌根位置。对同一物体跨尺度配对时，每行使用其自身尺度的半径还原。已加权的 V1.1-C 76 维档案可通过 `evaluate_pair_features(z76, metric="diversity-V1.1-C")` 或 CLI 的同名指标直接评分。V1-C 和 V1.1-C 的加权档案应分别保存。


## diversityV1-D

V1-D 使用物体坐标系中从掌心指向缩放网格表面面积质心的单位向量。掌心为 h32 采样区域的中心，在官方手掌坐标系中为 (0.026, 0, 0.050) 米。令 t 为掌根相对于物体表面质心的位置，R 为手掌到物体坐标系的旋转，则 u = -(t + R a) / ||t + R a||。方向项使用 w_direction ||u_i - u_j||²。

V1-D 的完整平方距离为以下四项之和，其中 k 为掌局部关键点，R 为手掌到物体坐标系的旋转。

    D² = w_direction ||u_i - u_j||²
       + w_R ||R_i - R_j||²_F / (2 (π/6)²)
       + w_h mean_k ||k_i - k_j||² / (0.02 m)²
       + w_h32 (h32_i - h32_j)²

| 方向系数 | 旋转系数 | 手型系数 | h32 系数，m⁻² |
| --- | --- | --- | --- |
| 0.05747743435673071 | 0.014435877985731243 | 0.15424829341425572 | 228.43332727273506 |

旋转项、掌局部等权 21 关键点项、米制 h32 和指数核沿用 V1-C。四项采用固定 Dexonomy 参考集上的 2000N 同条件随机配对标定，平均指数贡献分别为 10%、15%、50%、25%。冻结的系数、抽样规则与数据来源摘要见 [diversity_v1d.json](../../Evaluation/diversity/resources/diversity_v1d.json)。掌心到质心距离小于等于 1e-8 米的输入会报错，并指出行号。

    python -m DexGrasp.Evaluation.diversity --metric diversityV1-D --asset-root /path/to/assets /path/to/success --device cuda --mode sample --pairs-per-grasp 100

原生入口生成 76 维加权特征，分块顺序为方向 3、旋转 9、局部关键点 63、h32 1。诊断字段为 scores.direction、scores.rotation、scores.hand、scores.h32。使用 --save-features 保存的数组可由同名指标的 --features 入口复算。

已有标准 hand50 V1-A 档案时调用 v1d_features_from_v1a(z75, h32_m, object_radius_m)。每行原始缩放后 RMS 半径用于还原档案中的米制掌根坐标，随后计算掌心方向。旋转、手型和距离各块的定义与 V1-C 对应。单位方向丢弃径向位置，具体接触部位仍可能在该描述中合并。跨物体全局配对会受到原生模型坐标轴约定影响。
