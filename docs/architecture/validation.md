# 2026-12-01 重构验收

对照基线已经合并当时的远端主分支和本地实验源码，其中包含桌面场景编码、抓取控制策略和多样性评测。性能对照使用两份独立的 Git 快照。归档协议中记录的本地基线和候选提交分别为 `f513cef` 与 `7444395`。对应发布提交的 Git 源码树完全一致。后续改动涉及运行来源记录、数据配置解析和文档。[基线源码](https://github.com/TheOne2006/DexGrasp/tree/dd772c5a037c7e646d469614853110ac83c06047) · [重构源码](https://github.com/TheOne2006/DexGrasp/tree/2913fa61a87d48db5c2aa0f5f7a6e2b2266d3c15)

## 真实加载与结果

| 核验 | 输入与结果 |
| --- | --- |
| 模型权重 | B_fixed 200k、B2 300k、G7 254,180、A1 Loop 200k、A1 Middle Pair 300k、Tabletop V3 45k。逐一严格加载参数和缓冲区。每种模型从各自真实训练集取两个条件，单线程 CPU FP32 的 FM 损失与固定噪声 20 步输出逐位一致。Tabletop 同时读取物体、桌面场景点云。[逐模型检查](../../../outputs/2026-12-01/architecture_refactor/performance/compatibility_refactored.json) |
| CUDA 生成 | B2 在相同 128 个真实条件下生成三帧、每帧 21 个关键点。新旧结果的点位欧氏误差最大 0.531 µm，P99 为 0.108 µm。训练过程中各版均实际执行反向传播、梯度裁剪与 fused AdamW 更新。[配对报告](../../../outputs/2026-12-01/architecture_refactor/performance/README.md) |
| 冻结数据 | 正式 B2 配方同时读取 Sharpa 手标定和两份官方测试物体清单。训练计划返回 `ready`，共核实 train 3,091,851 条、test 732,582 条。[真实配方](../../config/train/formal/Full300_B2.json) · [数据核验记录](../../../outputs/2026-12-01/architecture_refactor/full300-plan.json) |
| 六向物理 | MuJoCo 3.12.0、DexGraspBench 浮空协议。4 个计时场景 × 9 个组的 36 个归档候选中，34 个通过全部六向。通过、缺失、警告以及执行器范围逐候选与原版和归档一致。样本中包含 GT，用于检查回放等价性。[回放证据](../../../outputs/2026-12-01/architecture_refactor/performance/README.md) |
| RL 策略 | 用当前数据准备入口从真实训练行 718346 重建场景，读取 `direct64`、`residual64`、`late64` 的第 48 步策略权重，分别在 MuJoCo Warp GPU 环境完成一个候选。三个策略在此候选上各通过六个方向。该检查覆盖动作和回报链路。 [Direct](../../../outputs/2026-12-01/architecture_refactor/grip_direct64/metrics.jsonl) · [Residual](../../../outputs/2026-12-01/architecture_refactor/grip_residual64/metrics.jsonl) · [延迟 GripOptions](../../../outputs/2026-12-01/architecture_refactor/grip_late64/metrics.jsonl) |

## 吞吐

单卡固定使用 RTX 5090、同一份 B2 300k 权重、同一组数据行和噪声、相同的真实稀疏编码器。训练每卡 128、累积 1，使用 BF16、两个输入工作进程、CUDA 预取以及 checkpoint 中的 AdamW 状态。生成使用 FP32、20 步 Euler，计入输入传输、点云编码、K/V 缓存、积分和输出回传。物理回放在固定 CPU 核上计入场景编译和写结果。吞吐列是各轮中位数，配对变化是逐对吞吐比的几何均值。

| 工作负载 | 原版，样本或候选/秒 | 新版，样本或候选/秒 | 配对变化与约 95% 区间 |
| --- | ---: | ---: | --- |
| 流式训练，正式十步日志节奏，6 对 | 1,249.2 | 1,255.2 | +0.83% ［−1.04%，+2.74%］ |
| 20 步生成，同一组长窗口，6 对 | 400.5 | 402.3 | +2.71% ［−4.41%，+10.35%］ |
| 20 步生成，独立短窗口，8 对 | 402.3 | 403.3 | +0.87% ［−0.75%，+2.51%］ |
| 六向物理回放，4 对 | 1.287 | 1.283 | −0.09% ［−1.94%，+1.80%］ |
| 驻卡完整训练，逐步同步，8 对 | 1,300.3 | 1,290.7 | −1.30% ［−4.10%，+1.58%］ |
| 流式完整训练，逐步同步，8 对 | 1,266.5 | 1,228.1 | −2.52% ［−5.56%，+0.61%］ |

逐步同步的流式短窗口包含超过 5% 回退的可能。随后按正式每十步归约节奏独立登记六对，在每臂每轮预热 20 步、计时 100 步，保留全部轮次。每版共计时 600 次更新和 76,800 条样本。长窗口的流式训练、生成以及独立六向回放均通过事前采用的 5% 工程回退界线。训练峰值分配显存两版均为 3.78 GiB，生成均为 0.96 GiB（单卡短窗口）。这些区间描述此次负载和硬件的重复测量波动。[全部短窗口及协议](../../../outputs/2026-12-01/architecture_refactor/performance/README.md) · [长窗口、原始值与区间](../../../outputs/2026-12-01/architecture_refactor/performance/sustained/README.md)

### 四卡正式启动器

另用项目实际的 DDP 启动器跑了四对 B2，新旧版本在各两对中先运行。输入为同一份 B2 300k 权重，采用权重初始化与新 AdamW。每卡 750、四卡、累积 1、全局 3,000，使用 BF16、SyncBatchNorm、真实数据流、裁剪保护和编译后的模型。每臂各做 30 次优化器更新并保存 checkpoint。排除含编译的前 10 步，每版计时 80 个更新、240,000 条样本。

| 指标 | 原版 | 新版 |
| --- | ---: | ---: |
| 各轮稳态吞吐中位数（样本/秒） | 6,751.1 | 6,703.6 |
| 四对吞吐变化与约 95% 区间 | 基线 | −0.28% ［−2.38%，+1.88%］ |
| 每个运行的最终消费样本数 | 90,000 | 90,000 |

两版每轮的四个 rank 均给出相同的组内参数摘要。两版四卡实测最高分配显存均为 16.60 GiB/卡，最高预留均为 21.41 GiB/卡。四卡实测与上述单卡对照覆盖不同的初始化与样本游标。[训练协议](../../../outputs/2026-12-01/architecture_refactor/ddp/protocol.json) · [交换顺序与停止条件](../../../outputs/2026-12-01/architecture_refactor/ddp/additional-protocol.json) · [逐轮吞吐、峰值及权重核验](../../../outputs/2026-12-01/architecture_refactor/ddp/results.json)

## 软件与打包

- 核心套件在启用 GPU 测试的环境通过 159 项。另用受控输入比较了 24 个模型配置与方法组合的状态与采样输出，其中 21 组 FM 还比较了梯度。[核心测试日志](../../../outputs/2026-12-01/architecture_refactor/core-tests.log) · [配置对照](../../../outputs/2026-12-01/architecture_refactor/model-config-parity.log)
- 仿真套件共 163 项，其中 161 项在 CPU 套件通过，两项接触测试在真实 GPU 上单独通过。生成、预测和多样性工作进程的源码快照从独立目录导入通过。[CPU 日志](../../../outputs/2026-12-01/architecture_refactor/simulation-cpu-tests.log) · [GPU 日志](../../../outputs/2026-12-01/architecture_refactor/simulation-gpu-tests.log)
- 构建 wheel 后从仓库外安装并运行 CLI、Hydra 配置、多样性冻结资源和工作进程，已核对可安装包与仓库执行的入口。[打包声明](../../pyproject.toml) · [仿真测试](../../tests/simulation)

计时覆盖以上训练、生成、仿真回放路径。LoRA 正式训练、单独的全量 IK 求解吞吐、其他显卡和整段 300k 训练耗时缺少本次配对测量。各历史实验的证据和可读终点见[训练台账](experiments.md)。
