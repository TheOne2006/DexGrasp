# 源码导览

从内层 Git 仓库运行 `scripts/tools/python.sh -m DexGrasp --help`。Python 导入根为 `DexGrasp`。下图显示从物理场景、训练样本到逐候选结果的两条路径，箭头表示数据或产物流向。

```mermaid
flowchart LR
    E[envs 物理环境] --> G[data/generation 生成与闭环评估]
    G --> D[data 训练样本]
    D --> T[train 训练]
    M[models 模型定义] --> T
    T --> W[checkpoint]
    W --> I[inference 生成关键点与解码]
    I --> V[evaluation 候选与统计]
    V --> E
    E --> V
    R[rl 控制策略] <--> E
```

## 从样本到模型输出

| 位置 | 何时修改 |
| --- | --- |
| [data/](../../DexGrasp/data/) | HDF5 单帧或三帧标签在 `hdf5.py`，划分在 `splits.py`，冻结 NumPy 表的 mmap 批读取在 `packed.py`。制表和审计分别是 `prepare.py`、`audit.py`，正式 packed 数据的身份与来源规则在 `formal_corpus.py`。[数据协议](../data.md) |
| [geometry/](../../DexGrasp/geometry/) | 数据标注、推理与评测共享手标定、腕轴、FK、解析 Jacobian 和 IK。`frames.py` 定义三阶段顺序和坐标变换，`mesh.py` 与 `palm_depth.py` 分别包含射线和掌面表面距离。 |
| [models/](../../DexGrasp/models/) | `keypoint_flow/` 含单帧、三帧、共享循环块、场景条件及 FM/FlowMap。`frozen_grasp_residual/` 冻结 grasp 主干并训练 pregrasp 和 squeeze 两条残差流。各族的 `config.py` 定义结构约束，`model.py` 持有参数与前向计算。[逐模型索引](README.md) |
| [models/shared/](../../DexGrasp/models/shared/)、[backends/](../../DexGrasp/models/backends/)、[vendor/](../../DexGrasp/models/vendor/) | 条件嵌入、稀疏几何编码、注意力和 Transformer block 由模型族共享。硬件执行策略和 FPS 内核在 backends。MinkUNet 和 Muon 移植源码在 vendor。 |
| [models/registry.py](../../DexGrasp/models/registry.py)、[checkpoint.py](../../DexGrasp/models/checkpoint.py) | 增加模型族时在 registry 登记配置、构造、采样和执行设置。checkpoint 根据保存的 family 重建网络并严格加载参数。公开接口是 `from DexGrasp.models import build_model, config_from_settings, configure_execution, load_model`。 |
| [train/](../../DexGrasp/train/) | `runner.py`、`distributed.py` 驱动单进程和 DDP。数据流和游标在 `batches.py`。教师、初始化、目标、优化器与按样本／步数计的学习率各自有模块。checkpoint 发布和恢复约束见 `checkpoints.py`、`recovery.py`。 |
| [inference/](../../DexGrasp/inference/) | 公共 `predict` 接受米制点云并返回同坐标系的关键点。`sampling.py` 复用条件与注意力缓存并调用相应模型采样，`generate.py` 写 HDF5，`decode.py` 输出逐候选手姿，`likelihood.py` 计算条件流似然。 |

数据、模型、训练配方分别在 `config/data/`、`config/models/` 和 `config/train/`。训练 JSON 通过相对路径关联数据与模型 JSON，数据路径相对于其数据 JSON 解析。带来新权重的结构变化与单纯改变条件、优化器或微批的配方可在台账中分别核对。[B2 的完整配方](../../config/train/formal/Full300_B2.json) · [训练批次与启动脚本](experiments.md)

## 从物理运行到评价指标

| 位置 | 何时修改 |
| --- | --- |
| [envs/dexonomy/](../../DexGrasp/envs/dexonomy/) | Dexonomy 场景与手资产读取在 `assets/`，MuJoCo / Warp 世界在 `physics/`。接触优化在 `solvers/`，单次初始化、精化和施力在 `stages/`，控制器在 `controllers/`，数值和轨迹工具在 `util/`。 |
| [envs/tabletop/](../../DexGrasp/envs/tabletop/)、[envs/grip/](../../DexGrasp/envs/grip/)、[envs/dexgraspbench.py](../../DexGrasp/envs/dexgraspbench.py) | Tabletop 定义带桌面的 Slide 和施力协议，共用 CPU / Warp 的轨迹规则。grip 定义动作、观测与六向批环境。DexGraspBench 适配器构建公开回放模型和执行器。环境版本检查在 [runtime.py](../../DexGrasp/envs/runtime.py)。 |
| [data/generation/](../../DexGrasp/data/generation/) | 按配置将真实物体与手资产制成原生抓姿。分组配置器、资源守卫、顺序 worker、事务和恢复身份在 `jobs/`。[运行方法](../environments.md) · [两套协议模板](../../config/data/generation/) |
| [evaluation/](../../DexGrasp/evaluation/) | 定义物理请求、测量协议、测试划分与指标。`physics_input.py` 写版本化请求，`prediction_eval.py` 运行回放，`replay_recipe.py` 绑定三端点协议，`single_pose.py` 检查单姿态。`force_summary.py`、`source_receipts.py` 核验求解覆盖与物理分母。 |
| [evaluation/generated/](../../DexGrasp/evaluation/generated/)、[evaluation/diversity/](../../DexGrasp/evaluation/diversity/) | 前者生成逐候选的解码、控制、回放及汇总记录。后者实现 CPU/GPU 的数据集级别多样性及版本化的标定资源。[物理评测](../evaluation.md) · [多样性](../diversity.md) |
| [rl/](../../DexGrasp/rl/) | `agents/` 定义 ApproachBC、直接与残差 actor/critic、离散握紧选择器。`demonstrations.py` 构造模仿标签，`rollout.py` 让同一候选的六个世界共用动作，`training.py` 更新策略。[控制器运行说明](../rl.md) |

[config/envs/](../../config/envs/) 保存引擎、手型、算子、依赖和资产配置。[artifacts.py](../../DexGrasp/artifacts.py) 与 [provenance.py](../../DexGrasp/provenance.py) 管理文件摘要、原子写入、历史位置解析以及运行身份。日期脚本保存各批次入口，跨批工具在 `scripts/tools/`。物理环境、生成流程与评测的软件回归分别在 [tests/envs/](../../tests/envs/)、[tests/generation/](../../tests/generation/) 和 [tests/evaluation/](../../tests/evaluation/)。第三方来源与许可证见[来源清单](../../licenses/sources.json)。
