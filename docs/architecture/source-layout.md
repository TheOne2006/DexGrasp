# DexGrasp 源码与文件职责

外层工作区管理团队盘、实验产物、上游参考仓库和展示板。内层是 Git 仓库。在内层运行 `python -m DexGrasp --help`。Python 包名区分大小写。

| 位置 | 维护对象 |
| --- | --- |
| [DexGrasp/](../../DexGrasp) | 可导入、可打包的业务实现。包根的 [命令行](../../DexGrasp/__main__.py) 解析参数并将工作交给对应功能包。 |
| [config/](../../config) | `data/` 绑定数据格式、根目录与手标定。`models/` 描述网络。`train/` 绑定数据、网络、优化器、预算、初始化和产物。`simulation/` 保存 Hydra 配置、环境约束、资产清单和任务模板。`references.json` 记录上游来源。 |
| [scripts/](../../scripts) | 日期目录保存训练、数据制作和对应批次的评测入口。日期按北京时间的批次记录归档，历史脚本缺少批次记录时使用首次入库日期。通用构建、环境检查、审计、计时和 profiling 在 `tools/`，编译补丁在 `tools/patches/`。 |
| [tests/](../../tests) | 软件回归。顶层覆盖模型、数据、训练、恢复和物理判定。`simulation/` 覆盖引擎和预测请求，子目录 `production/`、`diversity/` 覆盖调度和多样性。 |
| [docs/](..) | 数据协议在 `data.md`。本目录的日期页解释结构与训练别名，台账给出实训权重和启动依据。 |
| [licenses/](../../licenses) 与 [.github/](../../.github) | 第三方许可、贡献模板及自动测试。仿真派生实现和 Sharpa 标定资源随包携带其来源与许可。 |

## 从样本到判定

```mermaid
flowchart LR
    C[config 与日期脚本] --> T[train]
    D[data] --> T
    T --> M[models]
    M --> W[checkpoint]
    W --> I[inference]
    K[geometry] --> D
    K --> I
    I --> E[Evaluation]
    E --> S[simulation]
    R[RL/agents] --> S
    S --> V[逐候选物理结果]
    V --> E
```

### 数据、几何和公共记录

| 文件或目录 | 实现职责 |
| --- | --- |
| [data/hdf5.py](../../DexGrasp/data/hdf5.py)、[splits.py](../../DexGrasp/data/splits.py)、[packed.py](../../DexGrasp/data/packed.py) | HDF5 单帧与三帧标签、划分行和 mmap 批量读取各有一个入口。优化后的批读取保留输入顺序、重复行和共享点云索引。`object_corpus.py` 为原交付包提供读取和 I/O 对照。 |
| [data/prepare.py](../../DexGrasp/data/prepare.py)、[data/audit.py](../../DexGrasp/data/audit.py) | 前者制作分片，后者校验 train/test 泄漏、FK 与校准。`audit_receipt.py` 重验已审核数据的指纹，`formal_corpus.py` 核验正式 packed 表、物体划分和来源。 |
| [data/](../../DexGrasp/data) 的源适配与传输 | `dexonomy_scale.py`、`source_objects.py` 处理发布尺度与物体身份。`retarget.py`、`sharpa_assets.py` 处理重定向和手资产。`device.py` 负责张量迁移和 CUDA 预取，训练与推理共用。 |
| [geometry/](../../DexGrasp/geometry) | `frames.py` 定义三个控制阶段和坐标变换。`hand.py` 提供标定、FK 和 Jacobian，`inverse_kinematics.py` 负责刚体配准、IK 和关键点重建误差。`direction.py` 定义腕轴，`mesh.py` 处理网格采样和射线，`palm_depth.py` 测量掌面深度。数据标注、推理解码和多样性评测共享这些定义，因此保留此包。 |
| [artifacts.py](../../DexGrasp/artifacts.py)、[provenance.py](../../DexGrasp/provenance.py) | 文件摘要、原子产物发布、归档记录里的数据位置，以及代码版本和运行环境指纹。新训练配方直接解析其声明的路径。 |

### 模型和训练

| 文件或目录 | 实现职责 |
| --- | --- |
| [models/registry.py](../../DexGrasp/models/registry.py)、[checkpoint.py](../../DexGrasp/models/checkpoint.py) | 注册项绑定 family 名、配置类型、构造函数、采样器、默认步数及执行配置。checkpoint 按记录的 family 建模并严格加载参数。公开入口为 `from DexGrasp.models import build_model, config_from_settings, configure_execution, load_model`。 |
| [keypoint_flow/](../../DexGrasp/models/keypoint_flow)、[frozen_grasp_residual/](../../DexGrasp/models/frozen_grasp_residual) | 每个族的 `config.py` 保存结构约束，`model.py` 保存参数和前向计算。前者包含单帧、三帧、共享循环块、场景条件及 FM/FlowMap。后者冻结 grasp 主干并训练 pregrasp 和 squeeze 两条残差流。 |
| [models/shared/](../../DexGrasp/models/shared) | `geometry_encoder.py` 编码稀疏点云，`conditioning.py` 组织条件与嵌入，`attention.py`、`transformer.py` 实现两个模型族共用的注意力与块。 |
| [models/backends/](../../DexGrasp/models/backends)、[models/vendor/](../../DexGrasp/models/vendor) | `execution.py`、`fps_triton.py` 处理精度、编译、激活重算与采样内核。MinkUNet 和 Muon 移植源码放在 vendor。机器差异由执行配置表达。 |
| [train/](../../DexGrasp/train) | `config.py` 解析配方，`runner.py` 和 `distributed.py` 管单进程及 DDP 生命周期。`batches.py` 管数据流、各 rank 游标和缓存，`initialization.py` 管教师、冻结及权重初始化。`objectives.py`、`optimizers.py`、`schedule.py` 分别管目标、优化器和学习率。`checkpoints.py` 与 `recovery.py` 分别负责原子存储和恢复约束。 |

增加不同网络族时，新增对应族目录与注册项。改变掌距、方向、点云来源、循环深度或优化器的实验，优先使用已有族和独立配方。硬件执行策略与网络参数名分开，使同一权重能选择不同后端。[注册接口](../../DexGrasp/models/registry.py) · [结构配方](../../config/models)

### 推理、评测、仿真和 RL

| 文件或目录 | 实现职责 |
| --- | --- |
| [inference/](../../DexGrasp/inference) | `predict.py` 从新点云生成世界坐标关键点，`sampling.py` 复用编码和 KV 缓存，执行 FM、FlowMap 或 G7 采样。`generate.py` 批量写 HDF5，`decode.py` 生成逐候选 IK 记录，`likelihood.py` 提供条件流似然积分。 |
| [Evaluation/](../../DexGrasp/Evaluation) | `outcomes.py` 关联 IK 与物理判定，`metrics.py` 汇总姿态和条件误差。`formal.py`、`checkpoint_policy.py`、`frozen.py` 定义冻结样本、权重选择和分片。`physics_input.py`、`prediction_eval.py`、`physics_report.py` 对接三端点请求和物理报告。`force_summary.py` 和 `source_receipts.py` 审核求解或物理覆盖，`directions.py`、`contact_kernels.py` 实现方向和接触指标。 |
| [Evaluation/generated/](../../DexGrasp/Evaluation/generated)、[diversity/](../../DexGrasp/Evaluation/diversity) | 前者分为解码、回放调度、控制审计、分母汇总、报告。后者维护 CPU/GPU 版本化的多样性定义和冻结资源。几何 5 mm 达标、物理六向通过、有效样本覆盖分别计数。 |
| [simulation/](../../DexGrasp/simulation) | `dexgraspbench.py` 绑定公开回放，`pose.py` 做单姿态诊断，`controllers/` 生成控制命令，`grip.py` 和 `grip_commands.py` 描述 RL 环境与动作时钟。`sim/` 管 MuJoCo/Warp 场景，`qp/` 管接触优化，`op/` 管初始化、精化和力测试。`data/`、`util/` 管仿真资产 I/O、轨迹和坐标。`production/` 管分组生产、工作进程和断点核验。引擎入口与物理协议详见[仿真说明](../../DexGrasp/simulation/README.md)。 |
| [RL/](../../DexGrasp/RL) | `agents/approach.py` 是 ApproachBC，`agents/grip.py` 是直接和残差 actor/critic，`agents/options.py` 是离散握紧策略，`agents/networks.py` 定义输入维度和 MLP。`demonstrations.py` 构造模仿目标，`rollout.py` 锁定每个候选的动作，`training.py` 执行 BC 或 on-policy 更新。 |

## 批次与复现

通用训练配置引用 `dataset_config` 和 `model_config`。两者相对于训练 JSON 解析，数据根、手标定和可选的冻结测试清单、审计回执相对于其数据 JSON 解析。Full300 B2 的完整配方可直接核对 3,824,433 条冻结记录。[B2 正式配方](../../config/train/formal/Full300_B2.json)

每次启动用独立输出和权重目录。模型清单列出历史脚本、训练日期、真实终点、对照别名与仅留有配方的实验。[训练批次与权重](experiments.md)

在内层仓库运行以下命令可以检查入口及正式三帧配方。训练计划依照真实 packed 数据、官方测试物体清单和手标定检查前置条件。

```bash
scripts/tools/python.sh -m DexGrasp --help
scripts/tools/python.sh -m DexGrasp plan --config config/train/formal/Full300_B2.json
scripts/tools/python.sh -m DexGrasp.Evaluation.prediction_eval --help
```
