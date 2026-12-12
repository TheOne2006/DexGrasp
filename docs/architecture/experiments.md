# 训练批次与模型权重

日期取批次启动时的北京时间。表中步数以权重内的 `step`、训练指标或完结回执为依据。一次结构可以对应多个优化器、数据集和初始化。C1、C2 等别名沿用原批次的命名。各模型的输入、输出和结构图见[架构索引](README.md)。

2026-12-11 已清理启动日期截至 2026-11-18（含）的四个批次权重。下文保留当时的训练过程和保存步数。可按[原权重路径与步数](../../../outputs/2026-12-11/checkpoint_retirement_through_20261118/index.csv)查找[训练配置和数据标识](../../../outputs/2026-12-11/checkpoint_retirement_through_20261118/recipes/)。这些记录不包含模型参数和优化器状态，无法直接续训。[清理回执](../../../outputs/2026-12-11/checkpoint_retirement_through_20261118/receipt.json)

## 模型与启动入口

| 日期与模型 | 当前入口 | 历史运行或配方 |
| --- | --- | --- |
| 11-10 Full FM 与 FlowMap | 单机 `python -m DexGrasp train --execute --config …`，多卡 FM 走 [DDP 启动脚本](../../scripts/2026-11-10/train_fm_ddp.py) | [FM](../../config/train/fm.json) · [FlowMap](../../config/train/flowmap.json) |
| 11-11 起的 A/B/C/D 单帧及 11-13 修复 | [DDP 启动脚本](../../scripts/2026-11-10/train_fm_ddp.py) 接收各组配置。[调度脚本](../../scripts/2026-11-13/schedule_experiments.py) 选定 GPU 与队列。 | [按组的正式配方](../../config/train/formal/) · [修复批次实际启动代码](../../../outputs/2026-11-13/recovery_20261113/launch.py) |
| 11-18 A1/A2/B1/B2/D1/D2 与 G7 | [DDP 启动脚本](../../scripts/2026-11-10/train_fm_ddp.py) 接收联合三帧或冻结残差模型配置。 | [七组实际调度器](../../../outputs/2026-11-18/floating_v2_full_300k_20261118/lane.py) · [B2 完整配方](../../config/train/formal/Full300_B2.json) |
| 11-27 A1 Loop、A1 Middle Pair 与 11-28 Tabletop V3 | [DDP 启动脚本](../../scripts/2026-11-10/train_fm_ddp.py) 使用各自的回环或场景条件配方。 | [回环模型配置](../../config/models/loop/) · [合并数据续训脚本](../../../outputs/2026-11-27/a1_loop_merged_b750_20261127/handoff.py) |
| 11-27 ApproachBC、Direct、Residual 与 GripOptions | [数据准备](../../scripts/2026-11-27/prepare_grip_rl.py) 和 [BC、策略训练与回放](../../scripts/2026-11-27/train_grip_rl.py)。GripOptions 的拟合按基础、接触与延迟三个归档脚本区分。 | [抓取控制批次](../../../outputs/2026-11-27/grip_rl_four_gpu_20261127/) |

同一份 DDP 脚本跨多个批次复用，脚本目录日期记录它的来源。下文的批次日期、已保存步数和训练终点分别有对应的运行证据。

## 2026-11-10 · Full FM 与 FlowMap

| 数据与模型 | 已执行的训练 | 运行依据 |
| --- | --- | --- |
| 12 条合成运动学样本，Full | 8 条 train 上先做 800 步 FM，再以新 AdamW 细调 2,400 步。两个独立的 400 步 FlowMap 学生分别使用 Heun32、Euler20 教师轨迹，后者从前者的选中权重启动。 | 当时的 `python -m dexgrasp train --execute`、各 run 的局部步数与选中权重摘要见[原提交的过拟合记录](https://github.com/TheOne2006/DexGrasp/blob/28a2cc2a53f78f9fde5f2376c0ac372faf361c3b/docs/overfit-v1.md)。 |
| 1,000 条 Dexonomy→Sharpa 重定向样本，Full | 20 个物体按物体划为 800/100/100。记录含随机初始化 FM、从其权重初始化的 FlowMap，以及 32 条训练样本的 FM 和细调对照。小数据诊断使用当时的 train/val/test 划分。 | [历史结果与配置](https://github.com/TheOne2006/DexGrasp/blob/28a2cc2a53f78f9fde5f2376c0ac372faf361c3b/docs/sharpa-1k.md) |
| 同一批次的八卡 FM | `fm_batch256_continue19k/last.pt` 记录的是第 1,000 步。`fm_ddp8_batch2048` 从该模型权重开始，新 run 的保存终点为 18,000 步。腕轴标签修订的 `fm_wrist_z_ddp8_10k` 独立随机初始化，训练到 10,000 步。 | [DDP 入口](../../scripts/2026-11-10/train_fm_ddp.py) · [18k 训练配置](../../config/train/sharpa_1k_fm_ddp8_batch2048.json) · [腕轴修订的 10k 训练配置](../../config/train/sharpa_1k_fm_wrist_z_ddp8_10k.json) |

Full 使用独立的物体与场景编码器、方向几何偏置、连续掌距。FM 回归单时刻速度，FlowMap 学生读起止两个时刻并预测区间终点。两种方法均有上述早期训练记录。仓库中的通用训练配置可指定数据、教师和输出目录。[Full](2026-11-10/full.md) · [FlowMap](2026-11-10/flowmap.md) · [现行训练配置](../../config/train/)

## 2026-11-11 与 11-13 · 单帧 A/B/C/D

四组均为物体单编码器、无掌距输入，输出 grasp 的 21 个关键点。原 A、B 的权重分别保存至 90,000、115,000 步。原批次评估策略选用的上限分别为 40,000、90,000 步。11 月 13 日修复把自注意力切为 centered FP32，A、B 分别从上述两个上限接续优化器与采样状态。C、D 从随机初始化训练。四组均训练至第 200,000 步。另有四步的开发环境恢复检查。[原批次筛选记录](../../../checkpoints/2026-11-11/sharpa_formal_20261111/evaluation_policy.json) · [恢复协议](../../../outputs/2026-11-13/recovery_20261113/protocol.json) · [真实启动器](../../../outputs/2026-11-13/recovery_20261113/launch.py) · [开发检查记录](../../../outputs/2026-12-11/checkpoint_retirement_through_20261118/index.csv)

| 训练别名 | 方向条件 | 优化器 | 训练配置 |
| --- | --- | --- | --- |
| A / A_fixed | 方向相对几何生成 cross-attention 偏置 | AdamW | [200k](../../../outputs/2026-11-13/recovery_20261113/A_fixed.json) |
| B / B_fixed | 方向向量调制 AdaLN | AdamW | [200k](../../../outputs/2026-11-13/recovery_20261113/B_fixed.json) |
| C / C_fixed | 同 A | Muon 与配套 AdamW 参数组 | [200k](../../../outputs/2026-11-13/recovery_20261113/C_fixed.json) |
| D / D_fixed | 同 B | Muon 与配套 AdamW 参数组 | [200k](../../../outputs/2026-11-13/recovery_20261113/D_fixed.json) |

场景分支去掌距 `full_h_less`、目标分支同时用方向 AdaLN 与掌距 `object_direction_adaln` 均有可加载的消融配置。以上四组的训练清单里没有这两种组合。[消融配置](../../config/train/ablations/) · [单帧正式配置](../../config/train/formal/)

## 2026-11-18 · 单帧深度对照与三帧联合生成

**单帧 C_h32。** 在 C 的方向几何偏置和 Muon 设置上增加连续掌距，随机初始化。四卡运行的 `C_h32` 与较小微批的 `C_h32-micro320` 分别留有到 50、9,230 步的指标。归档中另有与第 5,000 步权重绑定的深度扫描和恢复身份核对。用于对照的 AdamW 加 h32 训练配置未找到相应正式权重。[设计](../../../outputs/2026-11-18/depth_h32_20261118/design.json) · [训练指标](../../../outputs/2026-11-18/depth_h32_20261118/C_h32-micro320/metrics.jsonl) · [5k 恢复核对](../../../outputs/2026-11-18/depth_h32_20261118/resume_source_verification.json)

早期 `1_geometry`、`2_geometry_h32`、`3_direction_adaln`、`4_direction_adaln_h32` 是四个三帧绝对坐标配方，几何偏置组默认使用各阶段状态。本次七组正式训练使用后续六个联合配方及 G7。下表的几何偏置取决于本次带噪 grasp，由三帧共享。残差目标在积分后把端点位移加回同一个 grasp。[早期编号配方](../../config/models/three_stage/) · [正式联合模型配方](../../config/models/paired/) · [B2 完整训练配置](../../config/train/formal/Full300_B2.json) · [双路残差配方](../../config/models/frozen_residual/)

| 正式别名 | 生成目标 | 方向与深度条件 | 实际完成的优化器步数 |
| --- | --- | --- | ---: |
| A1 | 三帧绝对坐标 | 几何偏置 | 300,000 |
| A2（C2） | pregrasp、squeeze 相对 grasp 的位移，加上绝对 grasp | 几何偏置 | 300,000 |
| B1 | 三帧绝对坐标 | 方向 AdaLN | 300,000 |
| B2（C1） | 两端位移与绝对 grasp | 方向 AdaLN | 300,000 |
| D1 | 两端位移与绝对 grasp | 方向 AdaLN、h32 | 300,000 |
| D2 | 两端位移与绝对 grasp | 几何偏置、h32 | 300,000 |
| G7 | 冻结 B_fixed 200k 的单帧 grasp 主干，pregrasp 和 squeeze 各训练 4 层 × 320 维、5 头的残差 FM | 残差分支读取 grasp 终点隐状态和物体 tokens | 254,180 |

四个相邻实验目录中的 `200k`、`10k`、`300k` 均是当时的预算标签。实际执行顺序和终点如下。

1. 前缀集 70,624 条的 200k 队列已停止。四个正式运行目录的最后指标分别为 A1 350、B1 470、D2 340、G7 1,600 步。A2、B2、D1 留有独立的预检记录。[前缀协议](../../../outputs/2026-11-18/floating_v2_200k_20261118/protocol.json) · [运行指标目录](../../../outputs/2026-11-18/floating_v2_200k_20261118/runs/) · [停机记录](../../../outputs/2026-11-18/floating_v2_200k_20261118/stop.json)
2. 全量 10k 健全性计划在启动前被替换，回执登记 0 步。随后的全量 200k 队列中，A1、B1、D2、G7 留有训练指标，G7 当时保存了第 20,000 步权重；该队列随后转入 300k 批次。[10k 回执](../../../outputs/2026-11-18/floating_v2_full_10k_20261118/superseded.json) · [200k 运行](../../../outputs/2026-11-18/floating_v2_full_200k_20261118/runs/) · [200k 交接](../../../outputs/2026-11-18/floating_v2_full_200k_20261118/superseded.json)
3. 全量 300k 批次冻结 3,824,433 条，其中 train 3,091,851、test 732,582。A1、A2、B1、B2、D1、D2 最终每卡 750、四卡、累积 1。G7 从 45,000 步权重恢复，两个可训练分支改用 centered FP32，每卡由 840 改为 1,024，终点共消费 1,008,001,280 条样本。C1 与 B2、C2 与 A2 各共享一套权重。[划分回执](../../../outputs/2026-11-18/floating_v2_full_300k_20261118/full_data_verified.json) · [分队列启动器](../../../outputs/2026-11-18/floating_v2_full_300k_20261118/lane.py) · [七个终点](../../../outputs/2026-11-18/floating_v2_full_300k_20261118/final_verified.json) · [G7 故障和恢复](../../../outputs/2026-11-18/floating_v2_full_300k_20261118/numerical_recovery/Full300_G7_step047794/README.md)

G7 的 `2×256` 有真实优化器更新、恢复及性能验证，`4×256` 是宽深对照配方。正式 G7 采用表中的 `4×320`。D2 跑通过短程 FlowMap 蒸馏与一步采样，七个正式运行配置均选择 FM。其他模型可配置的场景条件也须逐批查证。[合成数据验证入口](../../scripts/2026-11-18/smoke_paired.py) · [历史验证记录](https://github.com/TheOne2006/DexGrasp/blob/95398853e968833f6d4fd3fcde072d7356590477/README.md) · [G7 宽深配置](../../config/models/frozen_residual/)

## 2026-11-27 · A1 回环与抓取控制策略

| 模型和数据 | 实际执行 | 证据 |
| --- | --- | --- |
| A1 Loop，Objaverse | 四个独立 block，两个核心 block 重复三次，带 xSA 与多轮深监督。单源运行保留第 200 步权重，日志指标至第 850 步，随后改训合并数据。 | [启动器](../../../outputs/2026-11-27/a1_loop_objaverse_20261127/start.py) · [取消记录及原命令](../../../outputs/2026-11-27/a1_loop_objaverse_20261127/loop.json) |
| A1 Loop，DGN + Objaverse | 6,528,981 条合并记录。前 5,000 步四卡 × 512 后接四卡 × 750。第二阶段最后指标为 203,500，203,506 步触发梯度保护且未更新，最近保存为 200,000 步。 | [5k 交接](../../../outputs/2026-11-27/a1_loop_merged_20261127/loop.json) · [续训脚本](../../../outputs/2026-11-27/a1_loop_merged_b750_20261127/handoff.py) · [失败步](../../../outputs/2026-11-27/a1_loop_merged_b750_20261127/runs/A1_Loop_Merged_B750/numerical_failure.json) · [最后保存的权重](../../../checkpoints/2026-11-27/a1_loop_merged_b750_20261127/A1_Loop_Merged_B750/step_200000.pt) |
| A1 Middle Pair，DGN + Objaverse | 八个独立 block，第 4、5 层作一对重复三次，合计十二次 block 前向，只监督最终速度。从随机权重开始，四卡 × 750 完成 300,000 步。协议中的普通 A1 权重用于验证一次循环的等价性。 | [运行协议](../../../outputs/2026-11-27/a1_middle_pair_20261127/实验协议.md) · [DDP 调度记录](../../../outputs/2026-11-27/a1_middle_pair_20261127/runs/A1_MiddlePair3_Merged_process.json) · [300k 权重](../../../checkpoints/2026-11-27/a1_middle_pair_20261127/A1_MiddlePair3_Merged/step_300000.pt) |
| ApproachBC、Direct、Residual | 输入来自冻结的 Full300_A1 和训练集示范。BC 首轮 200、扩量后 600 次更新。直接与残差策略用六向回报优化，原试验各 12 次更新，扩大后各 48 次。每个扩大试验做 6,144 个候选回放。 | [训练入口](../../scripts/2026-11-27/train_grip_rl.py) · [首轮方案](../../../outputs/2026-11-27/grip_rl_four_gpu_20261127/plan.json) · [扩量启动脚本](../../../outputs/2026-11-27/grip_rl_four_gpu_20261127/expanded.sh) |
| GripOptions | 冻结 BC 接近段，从 8 个闭合动作中选一个。`options64` 为 grasp 时决策，`contact64` 增加接触观测，`late64` 延迟到收紧阶段决策。拟合脚本用配对物理回放表做 ridge 回归，权重名中的 `step_000048` 沿用这一批的回放预算。 | [基础选择器](../../../outputs/2026-11-27/grip_rl_four_gpu_20261127/fit_options.py) · [接触特征](../../../outputs/2026-11-27/grip_rl_four_gpu_20261127/fit_contact.py) · [延迟选择器](../../../outputs/2026-11-27/grip_rl_four_gpu_20261127/fit_late.py) · [策略权重](../../../checkpoints/2026-11-27/grip_rl/grip_rl_four_gpu_20261127/) |

控制策略使用自己的回放包、训练程序和权重格式。A1 的输出是三帧关键点。GripPolicy 的六个动作分量控制腕与五指的轨迹进度，GripOptions 输出离散动作选择。[配对物理回放记录](../../../outputs/2026-11-27/grip_rl_four_gpu_20261127/结果.md)

## 2026-11-28 · Tabletop V3

Tabletop V3 沿用 A1 Middle Pair 的八个独立 block 与十二次执行，在明确启用 `scene_conditioning` 的三帧结构中同时编码物体与桌面场景。每路独立 MinkUNet 产生 128 个 token。目标为三帧绝对坐标，几何偏置取 grasp，未使用 h32。`step_045000.pt` 记录 `family=keypoint_flow`、`schema=dexgrasp-v2`、八卡 × 125、300,000 步预算，训练提交为 `803e8fb2408e63e493d4199e92cd255e183e71b5`。本次读取该权重并严格加载全部 822 个状态项，使用双路输入获得有限的 `[1,3,21,3]` 速度输出。[结构配置](../../config/models/loop/A1_middle_pair_scene.json) · [训练时源码](https://github.com/TheOne2006/DexGrasp/tree/803e8fb2408e63e493d4199e92cd255e183e71b5) · [45k 权重](../../../checkpoints/2026-11-28/tabletop_v3_20261128/step_045000.pt)

桌面数据有 1,510,124 条 train 和 166,176 条 test，物体和场景均隔离。云端运行入口为当时源码的 `scripts/train_fm_ddp.py`。数据准备回执记录了真实数据的八卡 60 步预检与正式启动。可读正式权重序列到 45,000 步。团队盘上另有 11 月 30 日的续训目录，本次账号无法读取其中的元数据，因此后续更新数与最终权重仍待核实。[数据与训练回执](../../../data/2026-11-28/tabletop_data_v2_20261128_seed42/PREPARATION_STATUS.json) · [正式权重序列](../../../checkpoints/2026-11-28/tabletop_v3_20261128/)

## 2026-11-30 · 分支配方与数据准备

项目实验分支保留了 Floating C S10 的四个 A1 示例，覆盖从头训练、从已有 A1 300k 只载入权重，以及这两条路径的计时。分支记录给出四卡 × 750 和 300,000 步训练设置。工作区可读的运行回执和权重未能独立核对这两个 run 的最终步数。[原分支说明和配方](https://github.com/TheOne2006/DexGrasp/tree/a429cc49cd51b226da773ede20cb8c6f25e84215/configs/floating_c_s10)

同日 `a1-data-lora-ablation-20261130` 的 `s10_equal`、`s12`、`s14` 已有打包清单，训练行数分别为 2,378,015、2,378,015、1,595,540。可读产物证明了数据准备，尚缺能确认 LoRA 模型结构、实际训练进度的 run 或 checkpoint。[S10 清单](../../../data/2026-11-30/a1-data-lora-ablation-20261130/s10_equal/packed.json) · [S12 清单](../../../data/2026-11-30/a1-data-lora-ablation-20261130/s12/packed.json) · [S14 清单](../../../data/2026-11-30/a1-data-lora-ablation-20261130/s14/packed.json)

## 2026-12-02 Final Tabletop

[共享点云基座与交替场景注意力](2026-12-02/final-tabletop.md) 保留物体与场景两组 token。本批记录真实训练输入的短测吞吐、显存余量与单次前向 FLOPs。[短测记录](../../../outputs/2026-12-02/tabletop_training_speed/README.md)

12 月 2 日批次的 Floating 和 Tabletop 训练统一每卡 750、四卡、累积 1，全局 batch 3,000，固定 200K 更新。Floating 通过正式 DDP 入口 100 步复测；Tabletop 已完成 512 步常规验证和 20 步高密度验证。[Floating 配置](../../config/train/formal/Final_floating_20261202_200k.json) · [Tabletop 配置](../../config/train/formal/Final_tabletop.json) · [实测记录](../../../outputs/2026-12-02/tabletop_b750_stability/README.md)

## 2026-12-02 · Official-v1-Floating 数据量 scaling

全量 5,250,616、3M、1M、0.5M 四档使用相同的 8,537 个训练物体、A1 Middle Pair 和 200k 更新预算。三个子集按物体无放回均匀抽取并严格嵌套。每 5k 步在独立评估机上对同一候选池做 Floating 与 Tabletop 两场景 Tiny Test，按相同步数对照五项物理指标。[实验目录与调度](../../../outputs/2026-12-02/floating_data_scaling/README.md) · [划分核验](../../../outputs/2026-12-02/floating_data_scaling/split_verification.json) · [逐 checkpoint 对照表](../../../outputs/2026-12-02/floating_data_scaling/tiny_test_scaling.csv)

## 2026-12-09 · Floating 随机条件掩码

从 Floating 数据量对照 full 的第 200,000 步权重初始化，按原划分训练 33,333 步。8 卡、每卡 750、全局 batch 6,000。进度以实际优化器步和 checkpoint 为准。[模型及掩码概率](2026-12-09/floating-masked.md) · [配置](../../../outputs/2026-12-09/floating_full200k_masked_8gpu/config.json) · [训练指标](../../../outputs/2026-12-09/floating_full200k_masked_8gpu/train/metrics.jsonl) · [权重](../../../checkpoints/2026-12-09/floating_full200k_masked_8gpu/)

## 2026-12-10 · Floating S10 J2

12 月 10 日的四卡 RTX 5090 Floating A1 Middle Pair 三帧 FM 配方使用 J2，每卡 1,200、累积 1、全局 batch 4,800，正式实验固定 200,000 个优化器更新步。J2 启用参考 H₃₂、稀疏体素卷积、异步取数和重复 block 的条件复用，重算前五次 block 前向。12 月 10 日已启动的滚动换版对照采用 300,000 步预算，下表为该批实测。本批使用 F1–F5 合并后的 S10 训练划分，共 18,470,896 条，从 seed 42 随机初始化。AdamW 在前 5,000 步从 4×10⁻⁵ 线性升至 2×10⁻⁴，再按 cosine 衰减至 2×10⁻⁵，每 5,000 步永久保存权重。[当时的 200K 配方](../../config/train/formal/Final_floating_20261210_s10_j2.json) · [300K 对照配置](../../../outputs/2026-12-10/floating_s10_hpc_4gpu_300k/config.json) · [批次协议、数据与评测计划摘要](../../../outputs/2026-12-10/floating_s10_hpc_4gpu_300k/protocol.json)

| 四卡完整训练步 | raw | J2 |
| --- | ---: | ---: |
| 正式训练第 101–5,000 步（样本/秒） | 5,779 | 13,129 |
| 同窗口平均毫秒/步 | 831 | 366 |
| 短测最忙卡峰值，已分配 / 整卡（GiB） | 20.37 / 21.49 | 26.86 / 28.07 |

同窗口用 4,900 × 4,800 条样本除以训练日志的墙钟时间差，加速 **2.27×**。两组的 5K 权重使用同一推理实现，在相同 200 个物体、每物体 36 个条件上各随机取十抓。六向物理 GSR 为 raw 21,473/72,000（29.82%）、J2 22,028/72,000（30.59%），无缺测。按物体配对重采样，差值为 +0.77 个百分点，95% 区间为 [+0.32, +1.21]。[完整步测速和峰值](../../../outputs/2026-12-10/floating_s10_hpc/results.md) · [正式训练与配对汇总](../../../outputs/2026-12-10/floating_s10_hpc_4gpu_300k/paired/comparison.md) · [5K 逐项统计](../../../outputs/2026-12-10/floating_s10_hpc_4gpu_300k/paired/005000.json)

## 2026-12-11 · Floating S12 AL3 200K

**Floating 完整条件预训练冻结在 AL3 第 200,000 步。** [正式配方](../../config/train/formal/Final_floating.json)沿用 [A1 Middle Pair](2026-11-27/A1_middle_pair.md) 三帧 FM，输入点云、方向和参考 H₃₂。训练使用 G7 与 F1–F5 合并的 S12 train 共 14,458,523 条。四张 RTX 5090 每卡 1,200，累积 1，全局 batch 4,800，累计消费 960,000,000 条。每 5,000 步保存独立权重。[永久权重](../../../checkpoints/2026-12-11/floating_s12_kernel_AL3Fresh/step_200000.pt) · [SHA-256](../../config/pretrained/floating_al3_200k.sha256) · [停止与校验记录](../../../outputs/2026-12-11/floating_s12_kernel_AL3Fresh/full_condition_stop.json)

从 seed 42 随机初始化，AdamW 前 5,000 步从 4×10⁻⁵ 线性升至 2×10⁻⁴，随后沿 300K cosine 曲线向 2×10⁻⁵ 衰减。原实验用 300K 预算和 `--stop-after 200000`，发布配方把停止点写入 `max_steps=200000`，单独用 `lr_horizon_steps=300000` 保持曲线。第 200,000 次更新使用 6.639126×10⁻⁵。模型和数据身份、20,000 个日志窗口的学习率均与原运行匹配。新任务加载这份预训练权重时使用 `initialization=pretrained_weights`，`initial_checkpoint` 指向上述永久权重。[原始配置](../../../outputs/2026-12-11/floating_s12_kernel_AL3Fresh/config.json) · [运行环境](../../../outputs/2026-12-11/floating_s12_kernel_AL3Fresh/train/provenance.json)

AL3 使用自适应梯度缩放的 NVFP4 投影，拆分权重梯度归约，最后一层 FFN 保留 BF16。三帧交叉注意力共用 21 行几何偏置。稀疏解码器在最后一个残差块的第一层卷积将权重缩小到 1/16，BN 同步调整 ε 并把运行统计量还原到原尺度。前向使用各卡局部统计量，按体素数汇总全局运行统计量。训练机设置为 `NCCL_P2P_DISABLE=1`、`NCCL_CUMEM_HOST_ENABLE=0`、`NCCL_CUMEM_ENABLE=0`。最后一段训练的单卡最高分配显存为 23.84 GiB，四卡模型和 BN 缓冲区摘要相同。[四卡回执](../../../outputs/2026-12-11/floating_s12_kernel_AL3Fresh/train/rank_consistency.json)

### 完整训练步吞吐

三组使用相同的 S12 数据、初始参数摘要、采样种子、模型、全局 batch 和学习率日程。raw 与 AL3 使用 0–3 卡，J2 使用 4–7 卡。raw 只运行到 240 步。剔除前 100 步后，以 672,000 条样本除以第 240 与第 100 步日志的 `seconds` 差值，覆盖取数、传输、前反向、通信、裁剪和 AdamW 更新。

| 第 101–240 步 | 耗时（秒） | 毫秒/步 | 样本/秒 | 相对 raw |
| --- | ---: | ---: | ---: | ---: |
| [raw](../../../outputs/2026-12-11/floating_s12_kernel_RawCal/train/metrics.jsonl) | 115.995 | 828.53 | 5,793 | 1.00× |
| [J2](../../../outputs/2026-12-10/floating_s12_j2_4gpu_300k/train/metrics.jsonl) | 50.903 | 363.59 | 13,202 | 2.28× |
| [AL3](../../../outputs/2026-12-11/floating_s12_kernel_AL3Fresh/train/metrics.jsonl) | 37.770 | 269.78 | 17,792 | **3.07×** |

在这批完成 200K 的 S12 版本中，AL3 最快。第 101–200,000 步按两边都有记录的 19,989 个十步窗口，累计样本数除以累计训练步耗时，AL3 为 17,766 条/秒，J2 为 13,129 条/秒，提升 **35.3%**。此统计排除存盘、进程重启间隔及 J2 缺失的第 16,201–16,210 步窗口。已停用的 [Z1](../../../outputs/2026-12-10/floating_s12_z1_4gpu_100k/train/metrics.jsonl) 短测为 17,963 条/秒，未完成 200K。[短测汇总](../../../outputs/2026-12-11/floating_s12_kernel_AL3Fresh/comparison/short_training.json) · [长程对照](../../../outputs/2026-12-11/floating_s12_kernel_AL3Fresh/comparison/summary.json)

速度与抓取质量分开判断。最后 100 步的平均训练 loss 为 AL3 0.03082、J2 0.02894。四卡逐步审计日志均缺第 38,401–38,410 步，另有三卡缺第 151,501–151,510 步。AL3 的十步汇总完整，每个窗口均报告 10 次更新，最终 402 组 AdamW 计数均为 200,000。[训练指标](../../../outputs/2026-12-11/floating_s12_kernel_AL3Fresh/train/metrics.jsonl) · [100K 六向配对记录](../../../outputs/2026-12-11/floating_s12_kernel_AL3Fresh/paired/review_100k.json)
