# 训练台账

[模型索引](README.md)按设计日期归档，以下记录按训练批次区分。日期取启动时的北京时间。配方保存在 Git，原始指标和权重分别由团队工作区的 `../outputs/`、`../checkpoints/` 提供。下文的相对路径从仓库根目录解析。

## 2026-12-13 · Clutter AL3 八卡场景微调

[Clutter AL3](2026-12-13/clutter-al3.md) 从 Floating S12 AL3 累计 300K 步的永久权重迁移。使用 [100K 配方](../../config/train/formal/Clutter_AL3_8gpu_100k.json)，Clutter 5M train 的 5,140,229 行，八张 RTX 5090，每卡 800，累积 1，全局 6,400。每个微批随机选 160 行关闭环境，方向和参考 H₃₂ 独立各以 50% 概率提供。

正式运行位于 [clutter_al3_8gpu_100k](../../../outputs/2026-12-13/clutter_al3_8gpu_100k/README.md)。[短测对照](../../../outputs/2026-12-13/clutter_al3_8gpu_100k/benchmarks.json)保留批量探索和首轮 720 明细缺失记录。每 5,000 步独立保存[模型与恢复状态](../../../checkpoints/2026-12-13/clutter_al3_8gpu_100k/weights/)。抓取验证以每目标 12 次的原始抽样预算、完整取出与六向加载为准。

## 2026-12-12 · Tabletop J2 1024 初始化

[Tabletop J2 1024](2026-12-12/tabletop-j2.md) 由 Floating S12 J2 完整条件 200K 加掩码 70K 的永久权重迁移。初始化文件为 `../checkpoints/2026-12-12/tabletop_j2_270k_init/step_000000.pt`，见 [SHA-256](../../config/pretrained/tabletop_j2_270k_init.sha256)。尚未训练 Tabletop。

在 8 个训练物体上做 CPU FP32 诊断。原有 498 个状态项全部继承，四种方向与参考 H₃₂ 条件组合关闭环境后，同噪声 20 步 Euler 的最大三维关键点偏差为 0 mm。加入纯环境点后，单步速度相对 L₂ 差异为 5.81%，四个场景输出投影梯度均非零。详见 `../outputs/2026-12-12/tabletop_j2_270k_init/verified.json`。未评测物理抓取。

## 2026-12-11 · Floating S12 AL3 200K

**Floating 完整条件预训练冻结在 AL3 第 200,000 步。** [正式配方](../../config/train/formal/Final_floating.json)沿用 [A1 Middle Pair](2026-11-27/A1_middle_pair.md) 三帧 FM，输入点云、方向和参考 H₃₂。训练使用 G7 与 F1–F5 合并的 S12 train 共 14,458,523 条。四张 RTX 5090 每卡 1,200，累积 1，全局 batch 4,800，累计消费 960,000,000 条。每 5,000 步保存独立权重。[SHA-256](../../config/pretrained/floating_al3_200k.sha256)

从 seed 42 随机初始化，AdamW 前 5,000 步从 4×10⁻⁵ 线性升至 2×10⁻⁴，随后沿 300K cosine 曲线向 2×10⁻⁵ 衰减。原实验用 300K 预算和 `--stop-after 200000`，发布配方把停止点写入 `max_steps=200000`，单独用 `lr_horizon_steps=300000` 保持曲线。第 200,000 次更新使用 6.639126×10⁻⁵。模型和数据身份、20,000 个日志窗口的学习率均与原运行匹配。新任务加载这份预训练权重时使用 `initialization=pretrained_weights`，`initial_checkpoint` 指向下方的永久权重。

AL3 使用自适应梯度缩放的 NVFP4 投影，拆分权重梯度归约，最后一层 FFN 保留 BF16。三帧交叉注意力共用 21 行几何偏置。稀疏解码器在最后一个残差块的第一层卷积将权重缩小到 1/16，BN 同步调整 ε 并把运行统计量还原到原尺度。前向使用各卡局部统计量，按体素数汇总全局运行统计量。最后一段训练的单卡最高分配显存为 23.84 GiB，四卡模型和 BN 缓冲区摘要相同。

### 完整训练步吞吐

三组使用相同的 S12 数据、初始参数摘要、采样种子、模型、全局 batch 和学习率日程。raw 与 AL3 使用 0–3 卡，J2 使用 4–7 卡。raw 只运行到 240 步。剔除前 100 步后，以 672,000 条样本除以第 240 与第 100 步日志的 `seconds` 差值，覆盖取数、传输、前反向、通信、裁剪和 AdamW 更新。

| 第 101–240 步 | 耗时（秒） | 毫秒/步 | 样本/秒 | 相对 raw |
| --- | ---: | ---: | ---: | ---: |
| raw | 115.995 | 828.53 | 5,793 | 1.00× |
| J2 | 50.903 | 363.59 | 13,202 | 2.28× |
| AL3 | 37.770 | 269.78 | 17,792 | **3.07×** |

在这批完成 200K 的 S12 版本中，AL3 最快。第 101–200,000 步按两边都有记录的 19,989 个十步窗口，累计样本数除以累计训练步耗时，AL3 为 17,766 条/秒，J2 为 13,129 条/秒，提升 **35.3%**。此统计排除存盘、进程重启间隔及 J2 缺失的第 16,201–16,210 步窗口。已停用的 Z1 短测为 17,963 条/秒，未完成 200K。

速度与抓取质量分开判断。最后 100 步的平均训练 loss 为 AL3 0.03082、J2 0.02894。四卡逐步审计日志均缺第 38,401–38,410 步，另有三卡缺第 151,501–151,510 步。AL3 的十步汇总完整，每个窗口均报告 10 次更新，最终 402 组 AdamW 计数均为 200,000。

### 复核 AL3

- [发布包与加载方式](../../README.md#floating-预训练--al3-200k)使用 `../checkpoints/2026-12-11/floating_s12_kernel_AL3Fresh/step_200000.pt`。[后续掩码阶段](2026-12-09/floating-masked.md)单独记录。
- AL3 的运行目录为 `../outputs/2026-12-11/floating_s12_kernel_AL3Fresh/`。核对 `full_condition_stop.json`、`train/provenance.json`、`train/rank_consistency.json` 和 `comparison/summary.json`。
- raw 和 J2 分别位于 `../outputs/2026-12-11/floating_s12_kernel_RawCal/` 和 `../outputs/2026-12-10/floating_s12_j2_4gpu_300k/`。各组的逐窗口计时均在 `train/metrics.jsonl`。

## 2026 年历史批次

| 日期 | 模型与配方 | 运行记录 |
| --- | --- | --- |
| 12-10 | [S10 J2](../../config/train/formal/Final_floating_20261210_s10_j2.json) | S10 共 18,470,896 条。300K 日程对照第 101–5,000 步，raw 与 J2 分别为 5,779 和 13,129 条/秒，提速 2.27 倍。5K 六向通过数为 21,473 和 22,028，各 72,000 条。见 `../outputs/2026-12-10/floating_s10_hpc_4gpu_300k/paired/comparison.md`。 |
| 12-09 | [八卡可选条件 FM](../../config/train/formal/Floating_masked_full200k_8gpu.json) | 从 12 月 2 日全量 200K 权重初始化，全局 batch 6,000，预算 33,333 步。见 `../outputs/2026-12-09/floating_full200k_masked_8gpu/train/metrics.jsonl`。 |
| 12-02 | [Floating](../../config/train/formal/Final_floating_20261202_200k.json) 与 [Final Tabletop](../../config/train/formal/Final_tabletop.json) | 四卡 × 750，全局 batch 3,000，预算 200K。Floating 的全量 5,250,616 条及 3M、1M、0.5M 三个嵌套子集覆盖同一组 8,537 个物体。见 `../outputs/2026-12-02/floating_data_scaling/tiny_test_scaling.csv`。 |
| 11-28 | [Tabletop V3](2026-11-28/tabletop-v3.md) | 双编码器，八卡 × 125，300K 预算。曾在 `tabletop_v3_20261128/step_045000.pt` 核验 822 个模型状态项。 |
| 11-27 | [A1 Loop](2026-11-27/A1.md) 与 [Middle Pair](2026-11-27/A1_middle_pair.md) | 合并数据 6,528,981 条。Loop 第 203,506 步触发梯度保护，最近保存点为 200K。Middle Pair 四卡 × 750 完成 300K。运行目录为 `../outputs/2026-11-27/` 下的 `a1_loop_merged_b750_20261127` 和 `a1_middle_pair_20261127`。 |
| 11-27 | [握紧控制策略](../rl.md) | 扩量实验中 BC 更新 600 次，直接与残差策略各更新 48 次，各回放 6,144 个候选。GripOptions 用配对回放表拟合八个动作的评分器。见 `../outputs/2026-11-27/grip_rl_four_gpu_20261127/`。 |

## 早期实验与权重状态

2026-12-11 已清理启动日期截至 2026-11-18 的四批历史权重。以下数字表示当时的训练进度。配置和数据身份不能恢复模型参数或优化器状态。原路径、配方及清理回执保存在 `../outputs/2026-12-11/checkpoint_retirement_through_20261118/`。

| 日期 | 训练别名 | 实际记录 |
| --- | --- | --- |
| 11-18 | [A1、A2（C2）、B1、B2（C1）、D1、D2](2026-11-18/paired.md) | 3,824,433 条冻结数据，每组完成 300K。见[完整 B2 配方](../../config/train/formal/Full300_B2.json)及 `../outputs/2026-11-18/floating_v2_full_300k_20261118/final_verified.json`。 |
| 11-18 | [G7](2026-11-18/G7.md) | 在 47,794 步触发保护，从 45K 恢复，增大全局 batch 后按样本预算在 254,180 步结束，共消费 1,008,001,280 条。故障与恢复记录在同批 `numerical_recovery/Full300_G7_step047794/`。 |
| 11-18 | [C_h32](../../config/train/formal/C_object_only_h32_muon.json) | 采用 Muon 与连续掌距。原微批与每卡 320 的两组指标分别记录到第 50 和 9,230 步，后者留有 5K 深度扫描记录。 |
| 11-11 至 11-13 | [A / C、B / D](2026-11-11/single-frame.md) | 四组各完成 200K。A、B 切换到 centered FP32 后分别从 40K 和 90K 续训，C、D 从随机初始化开始。运行别名为 `A_fixed` 至 `D_fixed`，见 `../outputs/2026-11-13/recovery_20261113/`。 |
| 11-10 | [Full](2026-11-10/full.md) 与 [FlowMap](2026-11-10/flowmap.md) | 早期诊断包括 12 条合成样本的 FM 和蒸馏、1,000 条重定向标签的八卡 FM。[18K 配方](../../config/train/sharpa_1k_fm_ddp8_batch2048.json)与[腕轴修订后 10K 配方](../../config/train/sharpa_1k_fm_wrist_z_ddp8_10k.json)分开记录。 |

旧版的[训练明细](https://github.com/TheOne2006/DexGrasp/blob/ea6f2f0767f9e67171842d16113ef2c8ea3e10ad/docs/architecture/experiments.md)和 [12 月 1 日重构验收](https://github.com/TheOne2006/DexGrasp/blob/ea6f2f0767f9e67171842d16113ef2c8ea3e10ad/docs/architecture/validation.md)保留在 Git 历史中。
