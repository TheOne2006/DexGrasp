# Sharpa 训练数据

每条样本绑定一份目标物体观测和一条抓姿。模型使用 Sharpa 的 22 个有序关节和 21 个固定关键点。物体、手根与关键点的长度单位为米，关节角为弧度。三帧样本中的 pregrasp、grasp、squeeze 来自同一候选，顺序写在分片属性 `stage_order` 中。[读取器](../DexGrasp/data/hdf5.py) · [阶段与坐标约定](../DexGrasp/geometry/frames.py)

## 输入与标签

| 格式 | 一条观测 | 一条抓姿 |
| --- | --- | --- |
| HDF5 `data_v1` | `observations/object_points[1024,3]`、`scene_points[2048,3]`、`scene_mask[2048]`，以及场景、视图、物体 ID。 | `grasps/observation_index`、`grasp_id`、`R[3,3]`、`t[3]`、`q[22]`、`K[21,3]`、`d[3]`、`h[1]`、`hit_ratio`。 |
| HDF5 `data_v2` | 目标点云与场景、视图标识。场景条件启用时同时提供 `scene_points` 和 `scene_mask`，尺寸与上行相同。物体身份也可取自对应的场景记录。 | `grasps/observation_index`、`candidate_id`、`R[3,3,3]`、`t[3,3]`、`q[3,22]`、`keypoints_gt[3,21,3]`、`grasp_direction_cmd[3]`、`h32[1]`。方向和 h32 均取 grasp 帧。 |
| `packed` / `packed_v2` | `packed.json` 指定每种条件的数组、dtype、形状和所需的观测索引。多条抓姿可共享一份点云。 | 只读 mmap 的 NumPy 数组存规范化后的输入、目标与划分行。冻结训练表提供 `train_rows.npy`、`test_rows.npy` 和划分协议。每批按所选行读取，噪声在训练时生成。[packed 读取](../DexGrasp/data/packed.py) |
| `object_corpus` | 原交付包逐样本读取接口，保留来源与对象索引。 | 正式 object-only 对照使用该来源产生的冻结 packed 表。[交付包读取](../DexGrasp/data/object_corpus.py) · [正式表核验](../DexGrasp/data/formal_corpus.py) |

HDF5 中点云、旋转、平移、关节与关键点为 float32，`observation_index` 是本分片内的 int64 行号。场景点由 512 个目标点和 1,536 个环境／桌面点组成，uint8 mask 中目标为 1。目标分支独立取 1,024 点。Data v1 的 full-mesh 采样按实例变换后的三角形面积加权，场景点与 mask 同步重排。[制表](../DexGrasp/data/prepare.py)

训练和从新点云推理都先求目标点均值 `o`，对目标点、场景点与关键点使用 `(x−o)/L`。固定尺度 `L` 由配置给出（常用 0.2 m）。推理还原为 `K_m = L × K_norm + o`。方向保持单位向量，掌距条件保留米制并在模型内除以手标定的参考长度。[原始点云推理](../DexGrasp/inference/predict.py)

## 手标定、腕轴和掌距

`hand/hand_spec.json` 绑定 URDF、关节顺序、关键点的连杆与局部位置、掌部刚性锚点、手坐标变换和参考长度。解码用至少三个不共线的掌锚点配准手根，再以同一标定做手指 IK。官方腕轴 +Zh 由 `official_from_grasp_rotation` 映射到数据手系。11 月 10 日腕轴修订后的 Sharpa 标定满足 `d=R_g[:,1]`，同批早期标签采用 `R_g[:,2]`。新批次按各自标定求轴。[标定模板](../config/data/hand_spec.template.json) · [腕轴实现](../DexGrasp/geometry/direction.py)

- 早期 Data v1 的 `h` 是掌面射线与完整目标 mesh 的首次前向交点距离中位数，要求至少 64 条射线命中。无效命中及起点穿入物体的情况进入无效记录。[射线与几何](../DexGrasp/geometry/mesh.py)
- 三帧数据的 `h32` 是 grasp 帧官方掌面 32 个采样点到缩放后的物体三角面**无符号最近距离的均值**。正式 object-only 数据接收交付方的 surface-meanh。11 月 18 日单帧 C_h32 明确把这批 h32 接到存量模型字段 `palm_gap`。解释既有字段须同时核对源标签、手标定和配方。[掌面测量](../DexGrasp/geometry/palm_depth.py) · [C_h32 的数据与标签记录](../../outputs/2026-11-18/depth_h32_20261118/design.json)

## 已冻结划分

| 批次 | 可核对的训练／测试范围 |
| --- | --- |
| 2026-11-10 Dexonomy→Sharpa 诊断 | 20 个物体、1,000 条运动学重定向标签。早期实验为 800/100/100，之后合并为 800 train / 200 test。筛选覆盖关键点拟合、关节限位和部分几何，未测 Sharpa 物理成功率。[筛选与上游数据摘要](https://github.com/TheOne2006/DexGrasp/blob/8db17f8124e48468efbf8caa8d32032c1b401f2c/docs/data.md) · [修订后数据配置](../config/data/sharpa_1k_wrist_z.json) |
| 2026-11-11 正式 object-only | 3,899,610 train / 429,119 test。按 object ID 与字节相同的 mesh 合并分组，同一资产组不跨划分。生成父模板可跨物体复用，近似网格去重不在该协议内。[冻结划分](../../data/2026-11-11/sharpa_formal_20261111/local_cache/split_protocol.json) |
| 2026-11-18 Floating V2 全量批次 | 3,091,851 train / 732,582 test，分别覆盖 4,230 / 1,039 个物体。test 对齐 Dexonomy 官方 DGN 测试物体，与 train 无物体交叉。[数据回执](../../outputs/2026-11-18/floating_v2_full_300k_20261118/full_data_verified.json) · [正式数据配置](../config/data/floating_full300.json) |
| 2026-11-28 Tabletop V3 | 1,510,124 train / 166,176 test。按物体和场景隔离，提供成对的场景点与 mask。[准备和核验记录](../../data/2026-11-28/tabletop_data_v2_20261128_seed42/PREPARATION_STATUS.json) · [数据配置](../config/data/tabletop_v3.json) |

## 制表与审计

原始 V1 根目录提供 `assets/`、`scenes/<scene_id>.json`、`hand/hand_spec.json`。场景指定实例的 mesh、尺度、姿态、目标和抓姿文件。运行 `scripts/tools/python.sh -m DexGrasp prepare-data --root "$V1_ROOT"` 建立分片、划分、制表指纹和无效行记录。已有 HDF5 使用相应版本的审计命令。团队盘官方 test 清单可通过 `--official-test-root` 提供。[审计实现](../DexGrasp/data/audit.py)

```bash
scripts/tools/python.sh -m DexGrasp audit-data --dataset-format data_v2 --root "$V2_ROOT"
scripts/tools/python.sh -m DexGrasp plan --config config/train/formal/Full300_B2.json
```

第二条命令用于核对现有 packed 训练配方。数据、缓存和新制表目录写入 `../data/YYYY-MM-DD/<批次>/`，原编排与权重另见[训练台账](architecture/experiments.md)。[展示板](../../site/README.md)
