# DexGrasp

[源码与文件职责](docs/architecture/source-layout.md) · [训练批次、脚本与权重](docs/architecture/experiments.md) · [重构验收](docs/architecture/validation.md)

新实验使用 `../outputs/YYYY-MM-DD/<子实验>/`，日期取北京时间的启动日。跨日恢复使用同一目录。训练配置中的 `run_dir` 填入该次实验的完整路径。

## 生成抓取的默认物理评测

自 2026-11-24 起，三帧生成抓取统一采用无手指角度上下限的 IK 和 MuJoCo **3.12.0** 的 DexGraspBench 浮空六向回放。此前 Native / Dexonomy 的 0.10 秒回放和旧的有限位 IK 结果保存在历史报告中。

从项目根目录运行 `scripts/2026-11-24/evaluate_generated_grasps.sh FROZEN_BUNDLE OUTPUT CPU_WORKERS`。输入是归档的预测关键点及原始 paired 条件索引。直接采样沿用 1,039 个物体各 10 条互异条件。C1 引用 B2，C2 引用 A2。GT 直接使用源 pregrasp 首帧、grasp、squeeze 控制目标，只做正向运动学一致性检查。G7_GT 从真值 grasp 关键点作为锚的模型三帧关键点重新求解。

掌部刚体配准后，22 个手指角采用原初始化和解析 Jacobian 最小二乘，无角度边界、不回绕、不投影。每帧报告 21 个三维关键点中**最大欧氏距离 ≤5 mm** 的比例，另报三帧同时达标率。越限按原 URDF 静态限位判断，一帧任一关节越限即计一次；默认对浮点存储使用 1e-6 rad 容差，CSV 另留严格计数。所有三帧有限的控制目标进入物理测评。初始穿透和六向测试采用上游判定，缺失、非有限或回放异常保留在分母中。警告与异常另存。

`reference/DexGraspBench` 的 `fc_mocap` 和默认 `config/task/eval.yaml` 决定测试。每段 10 个等分指令，各运行 10 个 4 ms 子步，接近与收紧各 0.40 秒。两端之间使用手腕位置线性插值、旋转 SLERP 和执行器目标线性插值。IK 解到 `data.ctrl` 完整保留，MuJoCo 在计算驱动力时执行 actuator ctrlrange 裁剪。机械关节限位、执行器参数、接触、摩擦、初始穿透门槛以及六向力保持原配置。初始化因接触约束工作内存不足而原生退出时，可在独立进程仅增大 arena 容量复试；这些行在回执中标出。

### 每条条件的似然前十

直接采样的 `verified.json` 发布后，使用同一 frozen bundle，将下列命令的输出目录设为 `OUTPUT/ranked`：

1. 对 A1、A2、B1、B2、D1、D2、G7 分别运行 `scripts/2026-11-24/rank_heldout_candidates.py BUNDLE OUTPUT/ranked MODEL --lane L --lanes N`。每条原始记录固定点云、腕部方向及模型需要的 h32。100 个独立 CPU 生成器采用种子 `112503000000 + 100 * 原始行号 + 候选编号`；每个生成器先产生高斯噪声再产生固定 Rademacher 探针。复用原 5 步 Euler 与 CNF 似然积分，G7 按 grasp 和两个条件残差的对数密度加总。按得分降序稳定排序，平分时较小候选编号优先。每 16 条条件写一份原子分片，记录全部 100 个候选的编号、种子、得分、排名及入选十个的关键点。保存完整排序后才执行 IK 和物理回放。
2. `scripts/2026-11-24/decode_ranked_heldout.py decode BUNDLE OUTPUT/ranked --workers W --lane L --lanes N` 可边生成边解码。只解每条条件的十个入选三帧，保存姿态、最大误差、有限/缺失/非有限状态及排名输入摘要。全部完成后执行同一脚本的 `assemble` 模式形成连续结果索引。
3. `scripts/2026-11-24/replay_ranked_heldout.py BUNDLE OUTPUT/ranked --lane L --weights W0,W1,... --workers W` 在 CPU 上消费已就绪条件。每个条件的全部模型在同一场景下重放；原子记录含排名顺序、回放判定、异常、告警、越执行器范围标记和每个 IK 输入分片摘要。中断后复用同协议的已核验分片。
4. `python -m DexGrasp.Evaluation.generated.summary OUTPUT/ranked` 从逐候选判定复算 GSR、三帧均达标子集的 GSR 和按原始条件统计的 OSR@10，并复核每条条件的 100 个编号、种子、排序、十个唯一入选候选和输入摘要。直接采样的 OSR@10 以物体计。直接采样用原 20 步生成，前十用 5 步生成和似然排序，两列 GSR 的差值反映整套设置的变化。 CPU 空闲时可运行 `scripts/2026-11-24/assist_ranked_replay.py BUNDLE OUTPUT/ranked --workers W --seed S` 协助尚未认领的条件；逐条件文件锁和输入摘要与正式进程共用。保存的逐条件分数和已选关键点是复算名次与物理结果的依据。GPU 重新编码点云可能有浮点差异，单凭噪声种子不保证逐位复现。 最后执行 `python -m DexGrasp.Evaluation.generated.report OUTPUT` 生成中文分子分母总表。

2026-11-24 项目的结果入口是 `../outputs/2026-11-24/final_unbounded_bench_20261124/physics-bench/`。直接采样见 `直接采样.md`，前十逐条件结果见 `ranked/`，两组并列见 `评测总表.md` 和 `评测总表.csv`。


EPIC 的 Sharpa 21 点抓姿生成与评测代码。单帧基线的四个 200k Flow Matching 模型使用 1,024 个目标物体表面点和指定方向，输出整手关键点，再经掌部 SVD 与有界手指 IK 恢复 `R,t,q[22]`。几何方向 bias / AdaLN 与 AdamW / Muon 构成单帧对照。

深度对照在 C 的配置上额外输入连续 `palm_gap`。仓库也保留原模型设计中的场景编码与 FlowMap 蒸馏入口。四模型冻结配置、物理控制及验收进度见[实验报告](../outputs/2026-11-18/gsr_osr_200k/验收报告.md)。

本批四模型六向力主表以 pregrasp 与有效 squeeze 同时求出为条件，并列出求解覆盖、条件 GSR 和原始预算下的条件 OSR。自有 Test 按物体计，公开 Test 的 OSR@10 按物体×尺度计。可在外层工作区运行 `python DexGrasp/scripts/2026-11-19/summarize_solved_force.py outputs/2026-11-18/gsr_osr_200k paired` 重建自有主表；公开与随机方向使用 `official`、`random`。分子、分母和排除规则见[条件指标结果](../outputs/2026-11-18/gsr_osr_200k/conditional/)。

## RL 握紧控制与 GPU 并行仿真

这组入口训练 Sharpa 浮空抓取的控制器。给定世界坐标下固定的 pregrasp、grasp、squeeze 三帧，每 40 ms 根据目标、实际手物位姿、速度、执行器力和上次进度，分别调整手腕和五指的插值进度。进度单调，每段结束时指令到达给定终点。两条训练路线共用相同的数据、动作和六向力环境。

| 模式 | 策略如何学习 |
| --- | --- |
| `bc` → `residual` | BC 将原始 pregrasp 多个姿态投影为手腕和五指的接近进度。缺少原始时间戳，按姿态的存储顺序等距采样。收紧段的初始策略为线性。RL 冻结 BC，在两个阶段各学习最多 ±0.25 的归一化动作修正。 |
| `direct` | 从线性均值和随机探索开始，仅用六向物理回报训练完整的握紧控制器。两条路线均用带状态价值基线的 on-policy 策略梯度。 |

每张卡负责一个场景的一批候选。每个候选展开为六个物理世界，接近和收紧均各进行 0.40 秒，六个副本共享策略动作。然后向物体分别施加沿 ±X、±Y、±Z 的 1 N 力，保持 2 秒，每 0.20 秒检查相对初始位姿的移动 <5 cm、转动 <15°。初始穿透超过 1 cm 或状态非有限计失败。缓冲溢出会报告错误。单候选训练奖励为 `0.5 × 六向全通过 + 0.5 × 通过方向数/6`。历史成功率继续使用 MuJoCo 3.12.0 的正式回放协议。

以下命令从内层仓库根目录执行。安装脚本为 Kingsoft 的 Python 3.12、R570 驱动与 RTX 5090 配置 MuJoCo Warp 4.0.1、MuJoCo Core 4.0.1 和 Warp 1.19.0+cu12。私有虚拟环境从镜像只读加载支持 sm_120 的 PyTorch。[MuJoCo Warp 版本](https://pypi.org/project/mujoco-warp/4.0.1/) · [NVIDIA Warp CUDA 12 构建](https://github.com/NVIDIA/warp/releases/tag/v1.19.0)

```bash
scripts/tools/setup_grip_rl.sh
py=.venv-rl-warp/bin/python
day=$(TZ=Asia/Shanghai date +%F)
pack="../data/$day/grip_rl_train_example"
scripts/tools/python.sh scripts/2026-11-27/prepare_grip_rl.py "$pack" --count 64 --seed 27
CUDA_VISIBLE_DEVICES=0 "$py" scripts/2026-11-27/train_grip_rl.py smoke "$pack" ../outputs/"$(TZ=Asia/Shanghai date +%F)"/grip_smoke --batch 1
```

准备器按 `train_rows.npy` 选取训练行，复用 DexGraspBench 的手、物体网格和物理参数。默认用源三帧做输入。对冻结生成器的候选训练控制器时，准备命令用 `--generated PATH.npz` 替换 `--count 64`。该文件包含同一冻结数据集的整数 `rows[N]` 和解码后的 `qpos[N,3,29]`，允许同一行多个候选。每帧依次为世界平移（米）、wxyz 四元数和 hand_spec 顺序的 22 个关节角（弧度）。BC 始终配对源示范的起点与轨迹。

```bash
CUDA_VISIBLE_DEVICES=0 "$py" scripts/2026-11-27/train_grip_rl.py bc "$pack" ../outputs/"$(TZ=Asia/Shanghai date +%F)"/grip_bc --updates 100
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1
export NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 NCCL_IB_DISABLE=1
launcher=("$py" -m torch.distributed.run --standalone --nproc-per-node=2 scripts/2026-11-27/train_grip_rl.py)
"${launcher[@]}" residual "$pack" ../outputs/"$(TZ=Asia/Shanghai date +%F)"/grip_residual --bc ../checkpoints/2026-11-27/grip_rl/grip_bc/bc.pt --updates 100
"${launcher[@]}" direct "$pack" ../outputs/"$(TZ=Asia/Shanghai date +%F)"/grip_direct --updates 100
```

`--batch B` 表示每卡 B 个候选、6B 个物理世界。多卡按 rank 分配场景并同步策略梯度。按场景复杂度通过 `--nconmax` 与 `--njmax` 设置接触和约束容量。每次运行使用新输出目录，参数、代码指纹和运行指标写入 `../outputs/`，权重默认写入 `../checkpoints/2026-11-27/grip_rl/<运行目录名>/`。用 `smoke --policy <step_XXXXXX.pt>` 可在训练场景包上回放已学控制器的确定性动作。

四卡小试另实现了八种离散收紧动作的配对训练。该策略冻结 BC 接近段，每次执行只选择一个动作。时机类动作保持给定终点，幅度类动作沿原有闭合方向调整指关节，最多为原位移的一半，每关节不超过 0.12 rad。策略可在 grasp 处决策，或在收紧开始后的首次接触决策，最迟 280 ms。两种权重均支持上述 `smoke --policy` 入口。训练回放表、选择器拟合脚本、四卡与原生 CPU 的配对结果见[实验记录](../outputs/2026-11-27/grip_rl_four_gpu_20261127/结果.md)。

## DataV2 场景点云输入

普通三帧 Transformer（早期四组和 A1–D2）、A1 Loop、A1 MiddlePair 和 G7 冻结双残差都使用模型 JSON 顶层的 `scene_conditioning` 开关。设为 `true` 时训练和推理都需要场景点云及逐点标记；设为 `false` 或省略时沿用原输入和权重结构。开关在建模时生效，并随检查点保存。

普通版和 Loop 版在每个块增加独立的场景交叉注意力。G7 继续加载并冻结原单帧 grasp 检查点；一个可训练的独立 MinkUNet 将场景编码成 tokens，与物体 tokens 沿序列维拼接，供冻结 grasp 和两个残差分支共同关注。开启时对 grasp 速度和前后帧残差速度的三个 FM 损失取均值，让场景编码器也从 grasp 标签学习。关闭时沿用前后帧两个残差损失。旧 G7 检查点按原配置加载，场景版从原单帧 grasp 检查点初始化后训练。

训练模板的 `model_config` 可指向 [A1 MiddlePair 场景版](config/models/loop/A1_middle_pair_scene.json)。它沿用 [A1 MiddlePair](config/models/loop/A1_middle_pair.json) 的抓取方向条件和三帧速度头。8 个独立 Transformer 块中，第 4、5 块连续执行三轮，共执行 12 层。每层先关注目标 tokens，再关注场景 tokens，两路都由带噪 grasp 帧计算方向偏置。

调用 `DexGrasp.inference.predict.predict` 时，提供同一坐标系下的米制 `object_points[B,1024,3]`、`scene_points[B,2048,3]`、逐点 `scene_mask[B,2048]` 和 `grasp_direction_cmd[B,3]`。物体独立采样 1024 点。场景重新采样 512 个目标表面点（标记 1）和 1536 个周围物体或桌面点（标记 0）。两路共用目标中心与 0.2 m 尺度，各自用独立 MinkUNet 和 FPS 编码为 128 个 tokens。返回米制关键点 `[B, candidates, 3, 21, 3]`，阶段顺序为 pregrasp、grasp、squeeze。

在 DataV2 HDF5 的 `observations/` 下按观测行存放 `scene_points`（float32）和 `scene_mask`（uint8），与 `object_points` 共用抓姿的 `observation_index`。网格场景可用 `dexgrasp.geometry.mesh.sample_observation` 生成三组对齐字段。已有仅含目标点云的数据可继续使用原配置；训练场景版需要带真实环境表面的观测。

## DataV2 三帧生成

2026-11-18 同步的飞书《模型架构 11.18》修订 121、《实验 11.25》修订 20 和《模型架构 残差小模型》修订 8 对应下面七种训练配置。DataV2 的每行保存同一候选的三帧绝对坐标，按 pregrasp、grasp、squeeze 排列。物体和三帧共用点云中心与 0.2 m 尺度，方向取 grasp 腕系的 +Zh，深度取米制 h32。正式训练使用按物体隔离的划分。

| 运行 | 三帧训练终点 | 腕轴方向 | 深度 |
|---|---|---|---|
| A1 | 绝对坐标 | grasp 几何偏置 | 关闭 |
| A2，同 C2 | 前后帧位移及 grasp 坐标 | grasp 几何偏置 | 关闭 |
| B1 | 绝对坐标 | 方向 AdaLN | 关闭 |
| B2，同 C1 | 前后帧位移及 grasp 坐标 | 方向 AdaLN | 关闭 |
| D1 | 前后帧位移及 grasp 坐标 | 方向 AdaLN | h32 |
| D2 | 前后帧位移及 grasp 坐标 | grasp 几何偏置 | h32 |

六组使用 63-token 联合主干和三个速度头。每层的几何偏置由当次带噪的 grasp 帧计算，按关键点编号在三帧复用。残差组学习 `(pregrasp − grasp, grasp, squeeze − grasp)`，完成 FM 积分后加回本次生成的 grasp，再反归一化。C1 和 C2 分别链接到 B2 和 A2，共用权重和训练记录。早期四个编号配置保留其逐阶段几何偏置语义。[当前六组结构](config/models/paired/) · [历史四组结构](config/models/three_stage/)

结构配置中的 `conditioning` 可以是所有 Transformer 层共用的对象，也可以是长度等于层数的数组。每层可独立设置 `direction_adaln`、`geometry_bias` 和 `depth`。关闭该层的 `adaln` 后使用普通 pre-LN 残差，时间和启用的深度以加法注入。方向 AdaLN 需要同层开启 `adaln`。

第七组冻结已有单帧 FM 和物体编码器。训练时把真实 grasp 在 τ=1 送入冻结主干，取速度头之前的逐点特征。当前 pregrasp 与 squeeze 各用 4 层、320 维、5 头的残差 FM，噪声、时间和参数独立。每个分支有 9,160,835 个参数。两个分支合计训练 18,321,670 个参数，加上冻结的 B_fixed 共 83,298,281 个。可在相同主干上用 [2 层、256 维](config/models/frozen_residual/B_fixed_2x256.json) 和 [4 层、256 维](config/models/frozen_residual/B_fixed_4x256.json) 分别对照深度和宽度。采样时物体只编码一次，先生成 grasp，再做一次终点前向，两路积分后的位移分别加回同一个 grasp。checkpoint 内含冻结权重及两路可训练权重。训练配置中设置 `initialization="frozen_grasp"` 和 `initial_checkpoint`，后者指向与手型标定及结构一致的单帧模型。本次软件验证使用 B_fixed 的第 200,000 步。[双路残差结构](config/models/frozen_residual/B_fixed.json)

训练配置用 `model_config` 引用结构文件，路径相对该训练配置。A1–D2 的四卡 5090 模板使用每卡 840、梯度累积 1、全局 3,360，反向时重算前 2 个 Transformer block。训练步数和正式数据清单待登记。冻结双路模型复用模板时，将 `checkpoint_transformer_blocks` 设为 0，并填写冻结主干的初始化设置。全局 batch 等于每卡微批 × 卡数 × 梯度累积步数。采样返回每个候选三帧米制关键点，`decode` 逐帧运行 SVD/IK，`test` 汇总几何诊断。[5090 训练模板](config/train/three_stage_v2.template.json)

### 四卡 5090 复现

以下命令从仓库根目录执行。这台主机通过 PCIe 和主机共享内存归约 DDP 梯度。加速配置使用数据加载 worker、页锁定批次和独立 H2D stream，并启用 Triton FPS、稀疏特征索引合并、Transformer 编译和几何偏置激活重算。稀疏骨干、坐标和损失使用 FP32，联合模型保留 centered FP32 自注意力，稠密投影使用 BF16。梯度范数在参数更新前做有限值检查。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 NCCL_IB_DISABLE=1
export TORCHINDUCTOR_COMPILE_THREADS=2

# 真实 DDP 更新、保存、第 2 步续训、采样及三帧 IK。每次选择新的 name。
./scripts/tools/python.sh scripts/2026-11-18/smoke_paired.py --name example-D2 --model config/models/paired/D2.json
./scripts/tools/python.sh scripts/2026-11-18/smoke_paired.py --name example-dual --model config/models/frozen_residual/B_fixed.json \
  --frozen-grasp ../checkpoints/2026-11-13/recovery_20261113/B_fixed/step_200000.pt \
  --hand-spec ../data/2026-11-11/sharpa_formal_20261111/local_cache/hand/hand_spec.json

# 四卡稳态吞吐与逐卡显存
./scripts/tools/python.sh -m torch.distributed.run --standalone --nproc-per-node=4 \
  scripts/tools/benchmark_fake.py --model config/models/paired/A2.json --batch 256 \
  --compile --checkpoint-bias --warmup 3 --steps 12 --output ../outputs/"$(TZ=Asia/Shanghai date +%F)"/example-A2-b256.json

# 从离 --start 最近的每卡档位开始，先测 2^n 或 5×2^n（等距取小档）
./scripts/tools/python.sh scripts/tools/sweep_fake_batches.py --ranks 4 --start 1024 \
  --model config/models/paired/A2.json --compile --checkpoint-bias --output-dir ../outputs/"$(TZ=Asia/Shanghai date +%F)"/example-A2-capacity
```

容量报告同时记录每卡微批、四卡或实际卡数对应的总 batch，以及实测 OOM 的相邻上档。比较速度时采用通过实测的档位，例如每卡 640 对应四卡 2,560，每卡 1,280 对应四卡 5,120。每卡 1,024 出现 OOM 时，额外按 1,000、960、840、800 的顺序试跑，供多模型统一比较。诊断整数边界时可显式使用 `--exact`。

`--model KPGrasp` 加载本地上游 Final_base 的 Shadow 28 点模型、FP32 和原始 Muon 优化器分组。需要在当前解释器可导入上游训练依赖，并用 `--kpgrasp-root` 指定可选的源码位置。双路残差测速的 `--frozen-grasp` 和 `--hand-spec` 与 smoke 相同。一次测速使用相同的一批合成球面点云反复做 H2D，每次重新采样 FM 噪声和时间，统计同步前后向、裁剪和真实优化器更新。按最慢 rank 的稳态墙钟计算整机吞吐，记录 PyTorch 峰值和每 40 ms 采样的整卡显存。合成 HDF5 读盘、保存及 IK 通过另一条 smoke 命令验证。

### 四卡 5090 的每卡 800 与 840 吞吐对照（2026-11-18）

A1–D2 通过同一 DataV2 HDF5 夹具循环读取两个合成训练候选，共用一个体积内均匀采样的 1,024 点观测。每步包含 DDP 反向与同步、梯度裁剪和 fused AdamW 更新。BF16 稠密投影、FP32 稀疏骨干与 centered FP32 自注意力，梯度累积 1。A1/A2/D2 使用 GPU 0–3，B1/B2/D1 使用 GPU 4–7，两组各自绑定其 NUMA 节点，同时测速。同一模型的两档使用同一组卡。

先通过 4 步预热、12 步计时测试原配置和显存不足后的 block 重算。随后独立启动四卡，按 800、840 的顺序再跑 4 步预热、16 步计时。下表吞吐和显存取第二轮，整卡峰值由 NVML 每 40 ms 采样。表中的原配置列为第一轮未开启整块重算时的结果，括号内为通过时的候选/秒。

| 模型 | 原配置 800 / 840 | 每卡 800 候选/s | 每卡 840 候选/s | 最高单卡显存 MiB，800 / 840 |
|---|---|---:|---:|---:|
| A1 | OOM / OOM | 3,761 | 3,738 | 29,695 / 31,245 |
| A2 | OOM / OOM | 3,777 | 3,766 | 29,775 / 31,329 |
| B1 | 通过（3,880） / OOM | 3,711 | 3,717 | 29,125 / 30,445 |
| B2 | 通过（3,808） / OOM | 3,729 | 3,781 | 29,043 / 30,535 |
| D1 | 通过（3,874） / OOM | 3,708 | 3,792 | 29,053 / 30,539 |
| D2 | OOM / OOM | 3,771 | 3,799 | 29,661 / 31,247 |

每卡 800 和 840 分别重算前 2 和 2 个 Transformer block，对应四卡全局 3,200 和 3,360。按六个模型各处理相同数量候选计算，总候选数除以总用时等于六项吞吐的调和平均。每卡 800 为 3,743 候选/s，每卡 840 为 3,765 候选/s。按这次吞吐对照，四卡联合模型模板选择每卡 840，全局 3,360。

此前各配置在球面合成输入上均通过每卡 1,000。HDF5 体积点云的常规配置六组在每卡 960、1,000、1,024 均出现 OOM，改为重算八个 block 后全部通过每卡 1,024（全局 4,096）。大 batch 的适用性取决于实际点云体素分布，使用相同数据形状和加载路径进行对照。

若需复测指定批次，在四卡环境下执行以下命令，替换模型、HDF5 夹具和新输出目录。

```bash
./scripts/tools/python.sh scripts/tools/sweep_fake_batches.py --ranks 4 --batches 800 840 \
  --model config/models/paired/A2.json --synthetic-hdf5 ../data/2026-11-18/synthetic_smoke/paired-D2-v20 \
  --compile --checkpoint-bias --checkpoint-blocks 2 --warmup 4 --steps 16 \
  --output-dir ../outputs/"$(TZ=Asia/Shanghai date +%F)"/compare-800-840-A2
```

第一轮对每个模型只启用通过该档位所需的最少重算层数，800 和 840 的六组等样本吞吐分别为 3,770 和 3,806 候选/秒。两轮均为短时合成数据实测。

### RTX 5090 四卡实测（2026-11-18）

每卡 256 对应全局 1,024 个抓取候选，每个候选只计一次。固定 batch 的各项均在 GPU 0–3 独占运行，预热 4 步后计时 16 个完整训练步。每步包含页锁定 CPU 张量传输、前后向、DDP 同步、梯度裁剪和优化器更新。物体输入为 1,024 个合成球面点。新模型统一 BF16 稠密层、FP32 稀疏骨干和 AdamW。本节冻结双路的吞吐、容量及生成耗时均来自当时的 2 层、256 维、4 头配置。V1 使用其最初的物体与场景双编码器、方向与深度条件，按同一混合精度计时。KPGrasp 使用上游提交 `89716dd` 的 28 点 Shadow Final_base、原版 FP32 网络和 Muon，每个观测配一个候选。

| 模型 | 每卡 256 时整机候选/s | ms/步 | 最大实测每卡 batch | 四卡总 batch | 边界候选/s | 四张卡峰值显存 MiB，按 rank 顺序 |
|---|---:|---:|---:|---:|---:|---|
| A1 | 4,531 | 226.0 | 1,026 | 4,104 | 6,443 | 32331 / 32459 / 32343 / 32469 |
| A2 / C2 | 4,547 | 225.2 | 1,026 | 4,104 | 6,678 | 32333 / 32459 / 32345 / 32471 |
| B1 | 4,763 | 215.0 | 1,078 | 4,312 | 6,941 | 32449 / 32397 / 32455 / 32363 |
| B2 / C1 | 4,692 | 218.3 | 1,078 | 4,312 | 6,899 | 32449 / 32555 / 32455 / 32363 |
| D1 | 4,727 | 216.6 | 1,079 | 4,316 | 6,831 | 32423 / 32489 / 32489 / 32423 |
| D2 | 4,553 | 224.9 | 1,027 | 4,108 | 6,676 | 32345 / 32345 / 32411 / 32347 |
| 冻结 B_fixed + 双路 FM | 16,251 | 63.0 | 5,952 | 23,808 | 26,587 | 31723 / 32519 / 31999 / 32527 |
| 原始 V1，物体 + 场景 | 2,115 | 484.1 | 714 | 2,856 | 2,777 | 32223 / 32227 / 32225 / 32241 |
| KPGrasp Final_base | 3,524 | 290.6 | 976 | 3,904 | 4,614 | 32399 / 32397 / 32391 / 32397 |

容量测试固定硬件、种子、模型尺寸及精度，梯度累积为 1。每种微批都用新四卡进程，预热 2 步、计时 4 步。V1 在较早的一次每卡 704 探测中也出现 OOM，同样配置每卡 714 后来通过。上表各行的相邻更大微批（每卡再加一个候选）均实际出现显存分配失败。边界随点云体素占用、稀疏工作区和分配器状态而变化。显存列为 NVML 每 40 ms 采样到的整卡峰值，每张卡报告总量 32,607 MiB。A1、A2、B1、V1 和 KPGrasp 的容量扫描使用 GPU 0–3，其余使用 GPU 4–7。两组容量扫描曾同时运行，固定 batch 表单独复测。

固定每卡 256 时，四卡中最高的实测显存为 A1 9,949、A2 9,949、B1 9,647、B2 9,659、D1 9,679、D2 9,953、frozen 2,959、V1 13,559、KP 10,487 MiB。冻结双路训练只更新 6,338,566 个参数，冻结的 64,976,611 个参数用真实 grasp 做一次终点前向。其训练吞吐与整网更新的计算量不同。

在每卡 256 下，A2 从 eager 执行的 4,050 提升至 4,547 候选/s（1.12×），B2 从 4,065 提升至 4,692（1.15×）。通过正式 HDF5 DataLoader 读取两条重复合成训练记录，A2 为 3,124 候选/s。上述数据用于比较软件吞吐，真实数据的磁盘局部性与稀疏体素分布需要另测。

在 A2 同一微批下，关闭几何 MLP 重算测得 4,573 候选/s，将稀疏隐藏层切至 COPY_GEMM 测得 4,489 候选/s。表中容量对应默认稀疏模式与启用重算的配置。


### 合成数据全流程与生成耗时

七个模型都从真实优化器第 1 步保存的 checkpoint 恢复到第 2 步，随后完成采样、三帧 SVD/IK 和几何评估。D2 和冻结双路模型使用四卡，其余五组使用单卡验证完整存取流程。四卡恢复后各 rank 的参数与缓冲区一致。冻结的 grasp 主干及其缓冲区与 B_fixed 第 200,000 步权重逐项相同，两路残差头的参数均已更新。D2 还跑通了在线 FlowMap 蒸馏、一步生成及三帧解码。

下表使用同一型号 GPU 上的正式采样与 IK 函数，每批输入同一测试观测的两条记录，各生成一个候选，七组共享 B_fixed 的 Sharpa URDF、手型标定、方向与噪声。联合模型使用 20 步 Euler，双路模型使用主干 20 步、一次终点前向与每路 20 步残差积分。采样沿用 CLI 默认的 FP32 推理与缓存的交叉注意力 K/V。固定每组噪声，预热两批后取三批中位数，单位为毫秒。编码计入 KV 准备，FM 列包含归一化还原和回传 CPU，解码列包含三帧 IK 和 h32 测量。总耗时从采样开始至两个候选均解码结束，各分项分别取中位数。两步合成训练的模型用于软件验收，物理抓取成功率留待真实数据和回放。

| 模型 | 物体编码 | FM 采样及坐标回传 | 三帧解码 | 合计 |
|---|---:|---:|---:|---:|
| A1 | 23.1 | 133.8 | 490.8 | 648.3 |
| A2 / C2 | 23.2 | 134.0 | 651.1 | 812.5 |
| B1 | 23.8 | 116.7 | 537.1 | 677.3 |
| B2 / C1 | 23.6 | 117.7 | 633.9 | 775.6 |
| D1 | 23.7 | 118.7 | 652.5 | 795.3 |
| D2 | 23.3 | 136.7 | 582.0 | 747.0 |
| 冻结 B_fixed + 双路 FM | 23.4 | 173.9 | 376.9 | 571.0 |

## 文件夹职责

Python 导入根为 `DexGrasp`。仓库根的 `config/` 保存数据、模型、训练和仿真配方，`scripts/YYYY-MM-DD/` 保存可复现实验入口，`scripts/tools/` 保存可跨批使用的工具。仿真和 RL 共用训练产物，独立的 `tests/` 运行软件回归。文件级设计、公开入口和新模型的接入方式见[源码导览](docs/architecture/source-layout.md)。

实际数据、权重和结果仍分别放在外层 `../data/`、`../checkpoints/`、`../outputs/`；参考源码留在 `../reference/`。数据展示板及其服务、展示导出工具位于同级的 [`../site/`](../site/README.md)，独立于本实验代码仓库。模型架构见 [按日期归档的架构说明](docs/architecture/README.md)，数据协议与来源见 [data](docs/data.md)。

### 常用代码入口

| 任务 | 入口 | 实现与协议 |
| --- | --- | --- |
| data · 准备和核验数据 | `python -m DexGrasp` 的 `prepare-data` 和 `audit-data` 子命令（Data v1） | [Data v1 读写与审计](DexGrasp/data/) · [正式 packed 数据与划分](docs/data.md#2026-11-11-正式-object-only-数据) |
| train · 训练与恢复 | `python -m DexGrasp` 的 `plan` 和 `train` 子命令（单卡），多卡 FM 用 `torchrun` 启动 [train_fm_ddp.py](scripts/2026-11-10/train_fm_ddp.py) | [训练实现](DexGrasp/train/) · [四组正式配置](config/train/formal/) |
| test · 关键点生成与 IK | [evaluate_formal.py](scripts/2026-11-13/evaluate_formal.py)（固定条件抽样）或 [evaluate_final.py](scripts/2026-11-18/evaluate_final.py)（全量 test 与 26 方向） | [运动学指标](DexGrasp/Evaluation/metrics.py) · [分片解码与回执](DexGrasp/Evaluation/frozen.py) |
| test · 物理回放 | [evaluate_source_tasks.py](scripts/2026-11-18/evaluate_source_tasks.py)（原场景任务）或 [replay_source_scenes.py](scripts/2026-11-18/replay_source_scenes.py)（批量回放） | [Floating 与 Tabletop 执行协议](DexGrasp/simulation/docs/generation-evaluation.md#两个固定物理协议) |

## 镜像执行环境

当前默认复用 `/opt/isaacsim`（Isaac Sim 6.2 / Python 3.12 / Torch 2.11 cu128），
不再要求建立 `.venv` 与 `.venv-simulation`。在仓库根目录执行：

```bash
./scripts/tools/setup_image_environment.sh
./scripts/tools/python.sh -m DexGrasp plan --config config/train/fm.json
./scripts/tools/python.sh -m DexGrasp.simulation.preflight
./scripts/tools/python.sh -m DexGrasp.Evaluation.prediction_eval --help
```

`python.sh` 使用镜像解释器，并仅对该进程移除 WebIDE 注入的旧 SQLite 库路径；
子进程继承修正后的环境。可通过 `DEXGRASP_PYTHON` 显式覆盖解释器。
安装脚本冻结镜像核心包后补齐或更新项目辅助依赖，版本冲突时报错。
环境约束见 `config/simulation/environments/isaacsim-6.2.txt`。
训练包、仿真包与展示板统一 NumPy **2.3.1**；展示板轻量环境约束位于同级
`../site/requirements.txt`，默认服务入口也复用镜像解释器。
2026-11-17 已核对 PyPI：Isaac Sim 6.2.0.0 为当前发行版；其 kernel/core
元数据严格锁定 NumPy 2.3.1、Torch 2.11.0、SciPy 1.17.0、MuJoCo/MJWarp
3.12.0、Newton 1.6.1、trimesh 4.11.1、imageio 2.37.2、coacd 1.0.7。
这些核心包不能在保持 Isaac 依赖一致的同时独立追新。项目辅助包更新为
qpsolvers 4.13.0、hydra-core 1.3.8、ruamel.yaml 0.19.1；安装脚本允许
这三个包按已核对的约束升级，其余已安装包继续冻结。
下文命令中的 `python` 请使用 `./scripts/tools/python.sh`，避免调用不支持 RTX5090 的系统 Torch。

镜像上的真实 MinkowskiEngine 0.5.4 已用 CUDA 12.8 / sm_120 编译，GPU 前后向通过。
复建入口：`./scripts/tools/python.sh scripts/tools/build_image_minkowski.py`；源码、工具链 SHA-256
和兼容补丁保存在 `scripts/tools/patches/`，不修改系统驱动或安装系统 CUDA。
Warp 使用 NVIDIA 官方 **1.19.0+cu12**；普通 PyPI 1.19 CUDA 13 wheel 不适用于当前 R570 驱动。
混合场景适配器支持镜像 MJWarp 3.12，已验证不同网格/缺失 geom 槽位的 CPU/GPU 接触步进和重新绑定。
当前 Floating / Tabletop 评估及生产生成协议原本就固定 `noslip_iterations=0`，
本次镜像适配保持该设置，没有新增协议限制或降低参数。历史单姿态诊断的 noslip=2
属于另一套协议；镜像 GPU 不支持该旧选项时仍明确拒绝，不静默修改。
软件与接触回归不代表完整抓取成功率验收；旧结果仍保留实际后端版本。

本机恢复记录位于 `../outputs/2026-11-17/isaac_environment_adaptation/`。
历史正式数据入口为 `../data/2026-11-11/sharpa_formal_20261111/local_cache`；七个数组按原哈希恢复，
较新的 floating 增量仅登记为源包，不混入旧划分。
本机四组配置在 `../outputs/2026-11-17/isaac_environment_adaptation/configs/`，仅重新绑定路径；
仓库内的历史配方按数据集和模型拆分。生产资产为 `../data/2026-11-13/simulation_assets`，35 类模板和 100 文件清单已校验。

## 运行

使用包含 PyTorch、NumPy、h5py、SciPy 的项目环境。真实几何编码还需要与 PyTorch/CUDA 匹配的 **MinkowskiEngine**；缺失时明确报错，不替换成其他模型。OBJ/STL/PLY 导入额外需要 `trimesh`；NPZ 三角网格不需要它。

```bash
# 在内层仓库中执行；先检查真实数据、手模型标定与依赖。
python -m DexGrasp plan --config config/train/fm.json
python -m DexGrasp plan --config config/train/flowmap.json

# 读取已准备好的原始 assets、scenes、hand 并生成 HDF5 与 splits。
python -m DexGrasp prepare-data --root ../data/2026-11-10/dataset_v1
python -m DexGrasp audit-data --root ../data/2026-11-10/dataset_v1

# 不带 --execute 只显示计划。FM 完成后再使用其检查点训练 FlowMap。
python -m DexGrasp train --config config/train/fm.json --execute
python -m DexGrasp train --config config/train/flowmap.json --execute

python -m DexGrasp sample --checkpoint ../checkpoints/2026-11-10/v1/flowmap/best.pt \
  --dataset-root ../data/2026-11-10/dataset_v1 --output ../outputs/2026-11-10/v1/flowmap_samples.h5 \
  --steps 1 --device cuda:0
python -m DexGrasp decode --samples ../outputs/2026-11-10/v1/flowmap_samples.h5 \
  --output ../outputs/2026-11-10/v1/decoded.jsonl
python -m DexGrasp test --decoded ../outputs/2026-11-10/v1/decoded.jsonl
```

`dataset_config` 和 `model_config` 指向相对于训练配方的 JSON。数据路径相对于数据配方，其余运行路径相对于训练配置，URDF 路径相对于 `hand_spec.json`。恢复使用同一配置加 `--resume /absolute/path/last.pt`。运行前写入源码、配置、划分、手模型和教师指纹；拒绝覆盖已有运行目录。

数值修复续训可通过 DDP 的 `--fork-from /absolute/path/step_XXXXXX.pt` 创建独立运行：
保留权重、优化器矩、逐 rank RNG、数据游标与原学习率日程，记录父 checkpoint SHA256 和父源码；
只允许更换输出目录、`model.self_attention_backend` 与 `abort_grad_norm`，其他配方、数据、运行环境和卡数必须一致。
这不等同于只加载权重的 `initialization=checkpoint`，也不放宽普通 `--resume` 的源码一致性检查。
`self_attention_backend=centered_fp32` 对短 self-attention 使用显式 FP32 softmax/反向和均值 key 中心化，
保持数学目标和参数结构，避免融合反向从大数值 LSE 重建概率；BF16 投影、cross-attention 和块编译保留。
该路径禁用 FP32 matmul 的 TF32，评估加载时同样生效。`abort_grad_norm>0` 在更新前停止异常的大梯度；
日志同时记录窗口内最大梯度范数，调度器遇到数值故障不自动从 `last.pt` 重试。

## 当前边界

- `config/data/hand_spec.template.json` 是未标定模板。实际 Sharpa URDF、22 个关节顺序、21 个关键点 link/局部坐标、刚性掌部锚点、掌面射线区域和固定参考长度需要真实数值。
- 当前 Data v1 采用你最新指定的**完整 mesh 表面积均匀采样**；不是可见表面的单视角渲染协议。相机信息保留在场景 JSON，不参与本版采样。
- FlowMap 使用训练 split 条件下冻结 FM 的真实 ODE 轨迹，默认 Heun32，并混入完整 `(0,1)` 区间；学生有独立参数。
- 碰撞与抓稳结果由外部评估器提供。没有外部结果时物理成功率返回 `null`，不会把 IK 成功当作物理成功。

## 验证

从内层仓库运行软件测试。仿真套件使用安装了项目仿真依赖的解释器。

```bash
(
  set -e
  export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for suite in tests tests/simulation; do
    ./scripts/tools/python.sh -m unittest discover -s "$suite" -v
  done
)
```

展示板的接口与静态资源测试在同级目录，运行方式见 [site/README.md](../site/README.md#data-components)。

训练循环软件测试禁用 `optimizer.step`。MinkowskiEngine 不可用时，仅真实稀疏网络测试跳过；其他模型测试使用限定在 `tests/` 的编码器替身。验证记录保存在外层 `../outputs/`；模型与优化细节见 [模型 v1](docs/architecture/2026-11-10/full.md)。

### Sharpa 1000 条数据与实验展示

基于现有 Dexonomy 物体与 Shadow 抓姿做 Sharpa 显式重定向，保持 22 DOF 与 21 个诊断关键点。数据来源、尺度、筛选与划分见 [data 说明](docs/data.md)。[Tailscale 数据浏览网站](http://100.91.234.79:8766) 展示真实 mesh、重定向骨架、检查结果与训练日志。运动学 / 几何检查通过不代表物理抓取成功。

## 配置与实验记录

`config/data/` 保存数据绑定与手标定，`config/models/` 保存模型结构，`config/train/` 保存 FM、FlowMap、分布式和消融训练配方。新增运行配置与日志放入外层 `../outputs/YYYY-MM-DD/<批次>/`。训练配方相对于自身路径解析数据和模型配置，其 `initialization` 字段指定初始化方式。

通过 `model.variant` 选择 `full`、`full_h_less`、`object_only`、`object_only_h_less`、`object_direction_adaln` 或 `object_direction_adaln_h_less`。省略时默认为 `full`，兼容原有模型权重。各版本的分支、方向注入和输入要求见 [模型说明](docs/architecture/2026-11-10/full.md#对照实验版本)。例如，`python -m DexGrasp plan --config config/train/ablations/object_direction_adaln_h_less.json` 只检查配置和依赖，不启动训练。六份对照配置统一随机初始化、数据划分和训练预算，输出路径互相独立；正式八卡运行使用 `scripts/2026-11-10/train_fm_ddp.py`。

单卡与多卡训练每 1,000 个 optimizer step 保留 `step_001000.pt`、`step_002000.pt` 等完整检查点（模型、优化器和恢复状态），训练结束时也保留最终版本；`last.pt` 继续指向最新保存结果。历史检查点不自动清理。保存使用原子替换与同目录硬链接，更新 `last.pt` 不会覆盖已归档版本。这里按 optimizer step 计数，不按遍历数据集的 epoch 计数。

对于已启动、仍使用旧保存逻辑的训练，可以运行 `python scripts/tools/archive_live_checkpoints.py --checkpoint <last.pt> --pid <训练进程 PID>`：每两秒检查一次已完成的原子保存，按检查点内的步数归档，训练进程退出后做最后检查并结束。它不修改训练状态或源版本信息；旧进程的严格断点恢复仍需匹配其记录的源代码版本。

历史合成过拟合、32 条排错及批量／续训配置已移出代码仓库，清理时的临时归档和旧合成实验输出已删除。现有 Sharpa 实验的配置身份、指标与评估结果仍保留在对应运行目录。

`DexGrasp/train/` 实现训练，`DexGrasp/inference/` 生成和解码抓取，`DexGrasp/Evaluation/` 组织评测，根目录 `tests/` 验证软件行为。`licenses/` 与 `THIRD_PARTY_NOTICES.md` 保存第三方代码许可证和来源。

### 正式 packed checkpoint 的运动学评估

`scripts/2026-11-13/evaluate_formal.py` 支持正式 object-only、h-less FM 权重。先冻结按物体均衡的
train 诊断或 test 条件清单，再对各 checkpoint 使用相同条件、噪声和 Euler 步数：

```bash
./scripts/tools/python.sh scripts/2026-11-13/evaluate_formal.py prepare --root <formal-packed-root> \
  --output <selection.json> --split test --conditions 4
./scripts/tools/python.sh scripts/2026-11-13/evaluate_formal.py run --checkpoint <step_XXXXXX.pt> \
  --selection <selection.json> --output <new-output-directory> \
  --device cuda:0 --candidates 8 --batch-size 8 --workers 8 --steps 20
```

输出平均关键点 L2 误差、每姿态最大点误差的均值、IK Fit Success Rate（最大点误差 ≤5 mm
且关节合法）、官方手腕 +Zh 的方向夹角、条件内 22 关节角的样本标准差均值，以及生成与 IK 耗时。
IK 从关节限位中点初始化，不借用 GT q；求解器收敛状态与现有 RMSE≤3 mm 判据另行保存。
正式旧 hand_spec 缺少 direction_condition 时，仅在评估内存中明确官方 +Zh 的轴定义，
选择阶段逐条核对源数据 d=R[:,1]、归一化和样本身份，不改冻结数据。

同一物体内按条件等权、物体间等权聚合；失败保留在通过率分母中，连续误差有覆盖率，
不足两个可解码/IK 通过候选时多样性为 null。置信区间按资产组 bootstrap；不代表独立训练种子的波动。
条件选择不使用模型得分，test 不用于选择 checkpoint。生成计时使用预热后的 CUDA 同步，
包括编码器与采样，不包括加载、H2D、IK；默认 BF16 autocast、FP32 ODE 累加、关闭编译。
输出目录保存 protocol.json、逐候选 JSONL、原始关键点与噪声数组、summary.json。
`evaluate_formal.py compare --runs <run-a> <run-b> ... --output <new-summary-directory>`
校验条件清单、噪声、数据身份和指标协议一致且候选数完整后，导出 comparison.csv 与 comparison.json。
这是运动学评估，穿透、接触和物理成功率未测量，不以 IK 成功替代抓稳。

## 通用 DDP 与性能核验

`scripts/2026-11-10/train_fm_ddp.py` 支持单机任意卡数；`batch_size` 是**每卡、每个 microbatch** 的样本数。
全局 batch = `batch_size × WORLD_SIZE × accumulation`。当前两个 object-only 对照固定每卡 1280、累积 1：双卡全局 batch 是 2560，四卡是 5120；
改变每卡 batch 也会改变优化器更新的全局 batch，不能只当成无关的性能选项。两种模型对照应使用相同的卡数、batch 和累积次数。

默认 `data_loading="stream"`，按批读取 HDF5，通过有界 worker 预取和 pinned memory 传输；
训练索引用紧凑整数数组保存，HDF5 按 shard 批量读取并恢复采样顺序。预取不推进检查点里的已训练游标。
`data_loading="gpu_cache"` 仅供能完整装入单卡的小数据集诊断；百万级数据使用 stream。
此入口使用当前 `data-v1` 数据协议，新的原始数据包需要先适配和冻结 train/test；不能把尚未适配的归档目录直接作为 dataset_root。

可选 `fps_backend="triton"` 使用融合 FPS，保留最远质心起点、最小索引 tie-break 和不重复选择规则。
`compile_transformer=true` 仅编译 Transformer block；动态稀疏骨干保留原实现，参数名和检查点结构不变。
编译启动开销不计入稳态吞吐。`sparse_convolution_mode` 可选 default/direct/copy/copy_hidden 用于实测调优；
不同点云的最优值可能不同，不能假定强制 GEMM 路径必然更快。核验环境中 default 最快。

FM 训练使用随机高斯噪声和均匀时间的直线路径，以 21×3 关键点速度 MSE 为目标；物体点云和关键点以物体质心居中并按 0.2 m 缩放（以配置为准）。
全参数训练保留 MinkUNet14 FP32、Transformer BF16、SyncBatchNorm、梯度裁剪和跨卡梯度平均。
累积时仅最后一个 microbatch 同步 DDP 梯度，但 SyncBatchNorm 每个 microbatch 都同步；因此累积不等价于一次大 batch 的 BN 统计。
仅 train 用于优化；test 不用于选 checkpoint。学习率固定，没有隐式调度器或自动按 batch 缩放学习率。

`optimizer="adamw"` 使用 fused AdamW（CUDA）；`optimizer="muon"` 使用 PyTorch v2.9.0 Muon 兼容实现加辅助 AdamW。
Muon 仅作用于隐藏 nn.Linear 权重；稀疏卷积、关键点输入投影、输出头、embedding、bias 和 norm 使用 AdamW。
默认 Muon 参数是 lr=0.02、momentum=0.95、5 次 Newton–Schulz、original LR 调整；辅助 AdamW 使用配置中的 lr。
两组参数和各自状态一起保存；改变分组、源码、配置、数据身份或 world size 会拒绝严格恢复。
严格恢复指状态与实验身份一致：模型和优化器完整恢复、每个 rank 的 RNG 恢复、按已消费 microbatch 恢复采样。
MinkowskiEngine CUDA 稀疏计算的独立重复运行并不逐位一致，因此不承诺恢复后的浮点训练轨迹与一次连续运行逐位一致。
每 1000 optimizer step 和最终 step 保留独立检查点，last.pt 是恢复入口。

性能脚本例子（需要当前项目环境及其可用 NCCL runtime）：

```bash
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 \
./scripts/tools/python.sh -m torch.distributed.run --standalone --nproc_per_node=2 \
  scripts/tools/benchmark_ddp.py --config <config.json> --output <result.json> --updates
```

`benchmark_ddp.py` 测量真实骨干、DDP 同步、流式输入和可选的真实优化器更新；每轮取最慢 rank 的耗时，检查所有参数梯度有限且跨 rank 完全一致。
默认不更新权重，`--updates` 仅作短程软件核验，不保存正式训练模型。GPU 算子回归测试：

```bash
DEXGRASP_GPU_TESTS=1 PYTHONPATH=tests ./scripts/tools/python.sh -m unittest test_execution -v
```

显存选项 `checkpoint_direction_bias=true` 仅重算方向几何偏置 MLP 的激活，不重算整个 Transformer；
该 MLP 没有随机操作，保留输出及梯度语义。AdaLN 版本没有该分支，设置同样选项即可。
`select_tokens_before_slice=true` 将 FPS 索引与稀疏逆映射组合，直接提取 128 个点的特征，避免先恢复全部 1024 点的 512 维特征。
这两个选项与上述编译、融合 FPS 可独立核验；不要把单算子的加速倍数当成整网加速倍数。

百万级数据应先在进程组外做一次完整审计，再设置配置的 `data_audit` 指向审计结果：

```bash
./scripts/tools/python.sh scripts/tools/audit_training_data.py --dataset-root <data-v1-root> --output <audit.json>
```

DDP 会重新检查审计代码、手模型、划分和所有 shard 的 SHA-256，不会仅凭 READY 文件跳过内容验证。
未经完整审计、协议适配或划分冻结的新归档不能直接训练。

本机 RTX 5090 的多卡验证使用镜像内的 NCCL 和以下进程级通信设置。

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 \
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 \
./scripts/tools/python.sh -m torch.distributed.run --standalone --nproc_per_node=2 \
  scripts/2026-11-10/train_fm_ddp.py --config <validated-config.json>
```

四卡运行把 nproc_per_node 改成 4；两个四卡任务分别用 CUDA_VISIBLE_DEVICES=0,1,2,3 与 4,5,6,7。
环境和数据准备完成前只运行 plan 或有界 benchmark；上面的训练命令会实际更新并保存权重。

最终双卡开发核验将两个 object-only 版本都固定为每卡 1280、累积 1；优先 fused AdamW。
相同 50 步稳态测试中，进程级 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
将几何偏置版的 PyTorch 峰值预留显存从 29.91 降到 25.25 GiB，方向 AdaLN 版从 28.57 降到 24.01 GiB，
吞吐分别约 4194 / 4580 samples/s，较默认分配器变化不足 0.5%。实际分配峰值分别约 25.03 / 23.92 GiB。
这些数值包含真实反向与 AdamW 更新，来自旧 800 条 train 样本的重复采样，不包含编译启动和 checkpoint 写盘；
不能作为新百万级数据或四卡吞吐的实测。新数据适配后需再次验证相同 batch 的显存和 I/O。
使用此选项时将它加在上面的启动命令前；恢复必须保持同一 allocator 配置。
[PyTorch 2.7 分配器说明](https://docs.pytorch.org/docs/2.7/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)。

## 新数据 I/O profiling 与可复用训练表

`dataset_format` 默认 `data_v1`；`object_corpus` 是原始 object-only 数据的参考读取器适配层，
`packed` 是独立于具体数据包、样本数和模型权重的只读训练表。后两者目前供有界 benchmark/profile 使用：
新语料的研究划分尚未冻结，正式 DDP 入口会明确拒绝使用诊断划分，不能把性能测量当作正式训练。

训练表通过 `.npy` memory mapping 按批读取，使用观测索引共享点云，支持重复/乱序样本并保持原采样顺序。
它只预计算确定性的归一化，不存储网络特征、不改变随机采样、不把整套数据复制到每卡显存，也不要求整套数据常驻 RAM。
后续数据适配器可以发布相同 `packed.json` 数组/索引契约；训练表读取器不包含包名或数据量特例。
源文件 SHA-256、变换源码、数组形状/类型/哈希和划分身份随产物保存；源数据或确定性预处理变化后需构建新目录。
未来在线随机增强应在读取之后执行，不能烘焙成这一层静态缓存。

当前原始数据适配器可这样构建训练表（输出目录必须不存在）：

```bash
day=$(TZ=Asia/Shanghai date +%F)
mkdir -p "../data/$day"
TMPDIR="../data/$day" ./scripts/tools/python.sh scripts/2026-11-13/pack_object_corpus.py --source <raw-corpus-root> --output "../data/$day/<new-packed-directory>"
```

它选择一个 frozen base 及有排重证明的增量，排除重叠首批，完整校验源清单，保留真实 h32 和 +Z 方向。
生成的 object-hash train/test 仅用于性能诊断；不会自行宣布研究协议冻结。
`raw-index.json` 与 `packed.json` 共享相同样本索引，可用相同配置对比原始 reader 与训练表。
原始 reader 仍读取提供方的 HDF5/NPZ，因此它衡量的是现有参考管线；训练表的收益包括减少文件打开、解压/解码和逐样本拼装。

`benchmark_input.py` 支持 torchrun 双进程，隔离测量 DataLoader 首批延迟、后续吞吐、进程 RSS 与读取/缺页计数。
`profile_ddp.py` 单独输出稳态阶段计时和 CUDA trace，覆盖 input wait、H2D、forward、backward/DDP、clip/optimizer，
并在结束检查各 rank 完整模型与 BN 状态一致、所有参数有梯度。Trace 和其额外开销不计入稳态吞吐。
CPU/GPU profiling 工具只做有限步真实更新，不保存正式模型；不要同时运行两组性能测试。
输入测速不清理系统 page cache，首次进程读取不能直接称为“冷盘吞吐”。

新全量＋增量（4,328,729 条）已在独立双卡 dev 上完成实际更新 profiling。
同为每卡 batch 1280、2 workers、预热 5 步、对齐前 30 个测量步，原始 reader 与训练表分别为：

| 版本 | 原始 reader samples/s | packed samples/s | 倍率 |
| --- | ---: | ---: | ---: |
| object_only_h_less | 1076 | 4691 | 4.36× |
| object_direction_adaln_h_less | 1063 | 5229 | 4.92× |

训练表每卡峰值实际分配显存（包含预热，55 次更新）分别约 22.59 / 21.48 GiB。
原始 reader 调至每卡 8 workers 后，在预热缓存条件下也能基本喂满 GPU；因此上述倍率是同 2 workers 的管线改进，
不能解释为对已充分并行的热缓存 reader 仍有 4–5 倍整网加速。
只回收本次任务的本地训练文件页缓存后，packed 2 workers 双进程吞吐约 7853 samples/s（含启动），
原始 reader 8 workers 约 1636 samples/s。读取字节计数确认发生实际磁盘读取，没有清理系统全局 page cache。
本语料的训练表约 1.56 GiB，能放入机器 page cache；尚未实测超过 RAM 容量的数据规模，不能保证任意存储上的同等倍率。

一次性源校验与训练表构建约 58 秒；首次传输不是每轮训练成本。checkpoint 测量使用约 779 MB 完整模型＋优化器状态：
GPU→CPU 约 0.41 秒，共享盘序列化写入及 fsync 约 2.40 秒，按每 1000 步保存摊销约 0.5%，保留原有原子保存与永久归档。
完整阶段计时、两卡 trace、冷/热读取、worker 对照、校验与配置保存在外层 `outputs/dev_newdata_profile_20261111/`。

## 崩溃前已保存 checkpoint 的测评

`scripts/2026-11-13/evaluate_checkpoint_sweep.py prepare` 盘点正式 A/B 的所有 `step_*.pt`，记录权重 SHA-256，
核对 `last.pt` 是否为已盘点版本，冻结选择清单与评估源码。相同权重、选择、采样和指标代码的完整结果可以复用。
它只读取权重，不训练、不清理历史版本，也不按 test 指标选择 checkpoint。

```bash
./scripts/tools/python.sh scripts/2026-11-13/evaluate_checkpoint_sweep.py prepare \
  --checkpoints ../checkpoints/2026-11-11/sharpa_formal_20261111 \
  --selection ../outputs/2026-11-12/ckpt_metrics_20261112/selection.json \
  --reuse-root ../outputs/2026-11-12/ckpt_metrics_20261112 --output <new-sweep-directory>
./scripts/tools/python.sh scripts/2026-11-13/evaluate_checkpoint_sweep.py run \
  --plan-path <new-sweep-directory>/plan.json --gpus 0 1 2 3 --workers 12
```

运行前核对 GPU 是否可用；`workers` 是每个并行任务的 IK worker 数。调度器使用文件锁防止重复启动，
原子更新 `status.json`，为每个任务保留日志，全部成功后生成 `comparison/comparison.csv` 和 JSON。
中断后可用同一命令恢复：完整结果保留复用，不完整结果改名留档；已有活跃 worker 时拒绝重复运行。
使用持久进程启动方式可让任务在终端断开后继续。

历史归档 `../outputs/2026-11-12/ckpt_sweep_20261112/plan.json` 固定了 41 个独立版本（A 18、B 23），
407 个 test 物体，每物体 4 个条件、每条件 8 个候选，共 533,984 个候选。
当前按 `../checkpoints/2026-11-11/sharpa_formal_20261111/evaluation_policy.json` 排除训练崩溃后的权重：
A 仅保留 ≤40k、B ≤90k，共 26 个、338,624 个候选。排除依据是训练异常记录，不按 test 指标筛选。
当前 `evaluate_checkpoint_sweep.py` 的 prepare/run、formal run/compare 与 physics run 遵循该策略；
后续执行使用当前脚本入口，历史源码快照仅保留审计，不改写旧计划、权重或原始结果。
网站的只读展示适配器位于 `../site/`；生成耗时为当前设备上的批量摊销测量，不是单请求延迟。

## 复用 inference 的几何与物理评估

`scripts/2026-11-13/evaluate_physics.py` 接在 `evaluate_formal.py` 之后，读取保存的 `candidates.jsonl`
中的 `R/t/q`，恢复逐条件物体中心与缩放，不再 inference。准备碰撞资产、评估、汇总可分别执行：

```bash
./scripts/tools/python.sh scripts/2026-11-13/evaluate_physics.py prepare \
  --selection ../outputs/2026-11-12/ckpt_sweep_20261112/selection.json \
  --assets ../data/2026-11-13/eval_physics_sharpa_v1 --workers 12
./scripts/tools/python.sh scripts/2026-11-13/evaluate_physics.py run \
  --selection ../outputs/2026-11-12/ckpt_sweep_20261112/selection.json \
  --assets ../data/2026-11-13/eval_physics_sharpa_v1 \
  --runs ../outputs/2026-11-12/ckpt_metrics_20261112/A_040000 ../outputs/2026-11-12/ckpt_metrics_20261112/B_090000 \
  --output ../outputs/physics_eval_20261113 --workers 24
```

可用 `--limit 4` 在独立目录冒烟测试，或 `--geometry-only` 仅计算几何指标。正式结果要求
`full_selection=true`；限制条件数的结果不能当作完整 test。中断后使用同一命令恢复已完成的条件；
输入、协议、源码或资产变化时拒绝混用。完整结果是 `summary.json`、`comparison.csv`、
`candidates.jsonl`，逐条件明细在 `chunks/`，完成状态在 `status.json`。

全量 41 个 checkpoint 的补测位于 `../outputs/2026-11-13/physics_all_20261113`，输入清单在
`../outputs/physics_all_20261113_plan.json`，复用原 533,984 个生成候选，另测 1,628 个 GT 姿态。
全量批次统一使用 128 MiB MuJoCo arena；静态几何只执行运动学与碰撞查询，先筛除严重穿透，
再进入动力学，避免崩溃后的重叠手姿耗尽约束求解内存。源码、运行参数均保存在该批次协议中。
网站 `/#test` 展示 26 个崩溃前 checkpoint 的全部指标、GT 基线、逐候选受力诊断及 CSV；正式可比 GSR/OSR 仍未建立。

指标参考 [KPGrasp §5.1](https://arxiv.org/html/2606.09314v1#S5.SS1)、
[DexGraspBench 的几何定义](https://github.com/JYChen18/DexGraspBench/blob/d9ea6cf282de1f463c20fa54b4f68d7025bad40e/src/task/eval_func/base.py)
和 [PCA 定义](https://github.com/JYChen18/DexGraspBench/blob/d9ea6cf282de1f463c20fa54b4f68d7025bad40e/src/task/statistic.py)。
实现为独立代码，物理协议名称是 `sharpa-single-pose-force-test-v1`。

| 指标 | 定义与边界 |
| --- | --- |
| 手物 PD / 自穿透，mm | MuJoCo 碰撞接触中最深负距离，非关键点/点云穿透；无负距离为 0 |
| 接触距离 / CDC，mm | 每根手指最近距离的正部均值 / 五指距离极差；搜索截断 10 mm，CDC 保留负穿透 |
| 接触链接数 | 与物体距离绝对值小于 2 mm 的不同手指链接数，不含手掌 |
| 单姿态 GSR / OSR | 全部候选的六方向受力通过率 / 至少一个候选通过的物体比例 |
| PCA 多样性，% | 未标准化的物体坐标平移(m)、官方手腕旋转向量(rad)、22 关节(rad)；累计前 1–5 PC 方差占比，越低越分散 |
| IK / 方向 / 耗时 | 合并原评估结果；IK 成功与物理成功分别统计，并另报二者同时成功率 |

碰撞模型使用官方 Sharpa XML 的碰撞体、位置控制器、惯性和自碰撞排除项；每个条件都验证其 FK 与
训练 URDF 一致（最大关键点偏差必须低于 0.1 mm）。物体使用归档完整网格的 CoACD 分解，按该条件真实
scale 缩放；这是碰撞几何近似，不用整个凹物体的单一凸包替代。下载资产与许可、分解参数和哈希放在 data。
评估协议记录代码版本/源码快照、输入与权重身份、冻结 test 划分、资产哈希、MuJoCo/CoACD 版本。

物理测试固定手腕，原生位置控制器保持预测关节角，物体质量 0.1 kg，关闭重力和桌面，摩擦 0.6/0.02，
每方向独立复位，先稳定 1 s，再施加 1 N 外力 2 s，每 0.2 s 检查位移 < 5 cm、转角 < 15°。
初始手物或自穿透 > 10 mm 计失败，六方向全部通过才成功，模拟告警也计失败。
当前模型只有单姿态，**没有生成 pregrasp/squeeze**；这与 KPGrasp 的 Shadow 三阶段、候选排序和数据划分不同，
因此单姿态 GSR/OSR 是 Sharpa 诊断，不能直接与论文成功率比较，也不测桌面接近/抬升。
同条件 GT 单姿态一起运行，用于揭示协议差异；其源数据的成功标签不自动转移为本测试成功。

聚合先对条件、再对物体等权，95% CI 对 asset group 做 2000 次 bootstrap。
失败不从成功率分母删除，连续指标附覆盖率；PCA 同时报全部可解码姿态与受力成功子集，样本不足或零方差为 null。
CDC 为 0 也可能是五指全部远离物体（均被截断），必须与接触距离、接触数一起读。
本轮 A40k/B90k 来自训练失稳前的保存节点，依据与训练日志哈希记录在外层
`outputs/physics_eval_20261113_plan.json`，不按 test 质量选择最优 checkpoint。

2026-11-13 已完成这两个 checkpoint 各 13,024 个候选及 1,628 个 GT 单姿态的完整评估，
结果在外层 `outputs/physics_eval_20261113/`，独立核验记录为 `verification.json`。
A40k/B90k 的手物 PD 为 2.712/2.085 mm，自穿透为 0.0526/0.0224 mm，CDC 为 8.214/7.466 mm。
单姿态受力通过率为 1.643%/1.674%，同条件 GT 只有 0.676%；这说明该执行协议尚不能承接源数据的
物理成功标签，不能将这些低通过率归因于生成模型。正式可比的 GSR/OSR 仍需补齐并验证抓握闭合和
pregrasp/squeeze 执行协议。GT 每条件 1 个、模型每条件 8 个，其 OSR 候选预算也不同。
18 项相关软件测试、实际远离物体负对照、力/质量数值校验与续跑测试通过；FK 最大偏差小于 0.0001 mm。

## 2026-11-11 正式四组对照

用户授权正式训练：每组 4×RTX 5090，每卡 1280，累积 1，全局 5120，200,000 optimizer steps。
A/B 为几何方向偏置/AdaLN + AdamW；C/D 为相同两结构 + Muon/辅助 AdamW。
按最新修正，GPU 0–3 顺序 A→D，GPU 4–7 顺序 B→C；后继随机初始化，不继承前驱权重。
四组都使用基准 lr=muon_lr=2e-4，前 5k 从 4e-5 线性预热，随后 cosine 至 2e-5；
weight decay=0、grad_clip=1、seed=42。每 5k 永久保留 checkpoint，结束保留 step_200000。
`last.pt` 原子替换，学习率由已完成的 optimizer step 确定，混合优化器两分支共同恢复。

配置源位于 `config/train/formal/`。已验证代码和启动配置另行冻结在外层
`outputs/2026-11-11/formal_schedule_20261111/{source,configs}/`；训练从冻结源码执行，后续工作区修改不会影响它。
`plan.json` 定义两条队列；`lane_AD.json`、`lane_BC.json` 与 `supervisor.json` 记录实际状态。
后台调度器是持久进程，不是系统启动服务；训练异常仅在已有可恢复 checkpoint 时最多重试三次，
失败时保留日志并阻止该队列后继，其它队列继续。不能把已提交调度当成四组已完成。

在外层工作区，用现有项目 Python 运行冻结的 `source/scripts/2026-11-13/schedule_experiments.py --plan <plan.json>`。
启动前核对 supervisor 和训练进程，勿启动第二个管理器。持久锁防止重复调度器；已有活跃 worker 时拒绝重复启动。
该批次运行时从节点的 `/var/tmp` 读取训练表。严格续训会检查冻结配置中记录的绝对路径、代码、数据、运行环境和每组四卡。
现行配置通过工作区软链接读取团队盘数据。源包在 `../data/2026-11-17/source_packages/`，正式训练表与冻结划分在 `../data/2026-11-11/sharpa_formal_20261111/local_cache/`（从仓库根目录访问）。
面板复用工作区 site，读取 `outputs/2026-11-11/sharpa_formal_20261111`，展示四组排队状态、实际 LR、loss、吞吐和 GPU 分配。

## 预测物理评估与数据生成

抓取执行协议以 [Floating / Tabletop 协议](DexGrasp/simulation/docs/generation-evaluation.md#两个固定物理协议)
及其 `DexGrasp/Evaluation/prediction_eval.py` 入口为准。两套评估用途如下：

| 入口 | 用途与边界 |
| --- | --- |
| `scripts/2026-11-13/evaluate_physics.py` / `sharpa-single-pose-force-test-v1` | 历史单姿态诊断；没有 pregrasp/squeeze，移除桌面，结果不能替代完整抓取执行成功率 |
| `DexGrasp.Evaluation.prediction_eval` → `dexgrasp test-physics` | 显式提供完整控制轨迹和坐标变换，执行 Floating 六向或 Tabletop 抬升后六向测试，保留无效输入与模拟异常 |

接入新入口不代表已有 checkpoint 已通过物理验收。必须先提供版本明确的
pregrasp/squeeze 控制，核对手标定、场景资产、源码与 checkpoint 身份，再验证 GT 和
预测候选；不能从旧单姿态报告换名得到新协议结果。IK 拟合成功不替代物理成功，
与论文比较还须对齐数据划分、候选预算和执行协议。

Sharpa 仿真支持 Floating 六向与
Tabletop Slide 后六向协议，以及有界单卡 Init → Refine → Eval / 恢复。
参见 [接口、安装与验证边界](DexGrasp/simulation/docs/generation-evaluation.md)。
正式 packed 评测记录训练与评测两份源码指纹，几何拟合率和物理成功率分别汇报。

项目 wheel 提供 `DexGrasp.simulation` 和 `DexGrasp.Evaluation`。安装 `.[simulation]` 可启用 MuJoCo、Warp 和 Hydra 仿真依赖。
`test-physics --decoded decoded.jsonl --report physics.json` 校验 decoded SHA256 与候选身份，
汇总 `dexgrasp-physics-result/v1`，保留异常和未测状态；旧 `test --verdicts` 接口保持不变。
Data v1 的场景点云、射线 h 与单物体 h32 协议不可混用。

## 最终四组全量 test 与 26 方向评测

`./scripts/tools/python.sh scripts/2026-11-18/evaluate_final.py prepare --output ../outputs/"$(TZ=Asia/Shanghai date +%F)"/<new-run>` 校验当前正式 packed 数据、冻结全部 429,119 条 test 行与 ABCD 修复后的 200k 权重。随后 `run --output ../outputs/"$(TZ=Asia/Shanghai date +%F)"/<new-run> --workers 96` 启动 8 个推理进程，A/B/C/D 分别使用 GPU 0–1 / 2–3 / 4–5 / 6–7；两卡按奇偶索引分片。每卡实测 batch 128/256/512/1024，选择吞吐最高的设置，遇显存不足减半。20 步 Euler、BF16 模型计算、FP32 状态累计，不更新权重。

每条原始 test 条件生成一个候选，噪声由 `8401 + packed_row` 固定，四组一致。方向测试覆盖全部 407 个 test 物体，每个物体选择最小 packed test 行，固定点云与噪声，遍历 6 个面法向、12 个面对角线和 8 个体对角线；额外生成同噪声的原标注方向对照，单独统计。该方向测试不是每条 test 条件的 26 倍展开。

GPU 推理结束后，CPU 进程池执行全部 IK。保存预测关键点、逐行解码 R/t/q 与指标、分片索引、吞吐测试、原子进度和物体等权汇总。失败保留在通过率分母。没有碰撞或物理仿真；单候选不报告固定条件多样性。`decode --output ... --workers 96` 续跑时按回执核验已有解码文件的行数与 SHA-256，完成剩余分片，并补写缺失的汇总。

可追加 `scripts/2026-11-18/evaluate_quality_gpu.py` 的 `prepare`、`diversity`、`run --root ../outputs/YYYY-MM-DD/<run>` 阶段，使用 8 卡、每批 512 姿态进行静态碰撞查询。CDC 是五指最近有符号距离的极差，未接触距离截断至 10 mm；PD 是最大手物穿透；两者物体等权汇总。每个几何组最多抽检 8 姿态，GPU 与原 CPU 查询偏差超过 0.2 mm 时整组回退 CPU。全量姿态 PCA 使用平移（m）、手腕旋转向量（rad）和 22 关节角（rad），不标准化、不按物理成功过滤；它是跨条件多样性，不能等同固定条件的采样多样性。协议与校验值保存在 `quality/`，不计算 GSR/OSR，也不与 KPGrasp 论文作同协议排名。

### 冻结预测的物理复测与条件多样性

完整 test 先运行 `evaluate_final.py` 并准备 `quality/protocol.json` 的碰撞资产。
`scripts/2026-11-18/evaluate_frozen_force.py --root <final-run> --output <force-run> --workers 64`
用原生 MuJoCo 保留单姿态六向协议的 noslip 参数，按几何组复用模型。输入和输出均在实验目录。
`summary.json` 的 GSR 按候选计数，OSR 按至少成功一次的物体计数。比较 OSR 时须同时给出每物体候选预算。

`scripts/2026-11-18/evaluate_random_directions.py` 的 `--mode random` 为同一物体固定噪声、均匀采球面方向，
`--mode noise` 为同一观测固定真实标签方向、独立采生成噪声。两种实验均接受
`--root <final-run> --output <trial-run> --count N`。用 `evaluate_frozen_force.py`
追加 `--inputs <trial-run> --mode random` 或 `--mode noise` 复测动力学。
`analyze_direction_coverage.py` 和 `analyze_noise_diversity.py` 分别读取
`--root <final-run> --inputs <trial-run> --force <force-run>`。
后者在手腕局部坐标系度量指尖差异，并报告同一条件下可组成成功姿态对的物体数。

自有 GT 的生产六向证据用 `scripts/2026-11-18/audit_source_force.py --root <final-run>
--packages <source-packages> --output <source-audit>` 逐行核验，保留 Floating FC 和 Tabletop
Slide → FC 的分母及每条来源记录。独立回放同源 GT 需要源 Refine 的完整控制。
`prepare_self_force.py` 从冻结解码和源手姿准备场景；
`evaluate_self_force.py paired` 使用每物体相同的十条条件，`full` 使用全部条件。
这两个入口都执行重新构造控制的 Floating 实验，`--help` 列出资源和路径参数。

Dexonomy 外测采用独立解释器。训练镜像运行 `evaluate_dexonomy_objects.py` 的
`prepare`、`generate`、`decode`。输入优先使用发布的完整点云；
`--allow-mesh-clouds` 允许在缺少完整点云时从发布的 simplified.obj 重建，
每个物体的来源和 SHA256 写入 plan。物理环境由 `setup_dexonomy_benchmark.sh`
安装。在该解释器内执行 `dexonomy_force_test.py --inputs <official-run>
--reference <Dexonomy-checkout> --bench <DexGraspBench-checkout> --hand <Sharpa-xml>`，
可用 `--image-packages` 提供训练镜像中的 Torch。上游接触 QP 和 pregrasp
rollout 生成三阶段位置控制，同一候选分别调用 Dexonomy eval_fc 和 DexGraspBench fc_mocap。
用 `evaluate_dexonomy_objects.py audit-mesh --root <final-run> --assets <official-assets> --packages <source-packages> --output <official-run>` 核对训练原始网格。聚合报告给出全测试集、训练同 ID、未见 ID 和同时未见 ID/网格的 GSR、逐尺度 OSR@10 与物体 OSR@60。
多进程执行原生 QP 时设置 `RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`，
防止每个 worker 再创建节点级线程池。

`scripts/2026-11-18/evaluate_palm_depth.py` 用原始三角形网格复算 formal h32；
`scripts/2026-11-18/evaluate_depth_control.py` 在相同观测、方向与噪声下扫描五个训练集深度分位数。
深度条件对照 `config/train/formal/C_object_only_h32_muon.json` 与 C 的 h-less 模型配对。

在已有 32 次固定条件噪声实验上，`scripts/2026-11-18/evaluate_noise_scale.py` 可选同一批物体和噪声向量，改变初始标准差，1.0 档直接读取同一候选的缓存。物理回放复用 `evaluate_conditioned_force.py`，手型比较复用 `analyze_noise_diversity.py`。

`scripts/2026-11-18/evaluate_source_tasks.py` 的 `prepare`、`controls`、`run`、`summarize` 依次准备原世界坐标场景、冻结单帧输入与回退控制、执行原任务、统计结果。在生产环境中运行；`run` 支持每卡一个进程的 `--rank` 和 `--world-size`。每个物体默认十条，`prepare --all-rows` 使用冻结 test 全部条件。此入口复用 Weilun 的 resident 接触求解、pregrasp、Floating FC、Tabletop Slide→FC。一律保留给定的抓姿，控制构造失败的候选计入分母，原始交付的轨迹和重建的轨迹分别记录。

大批量回放使用 `scripts/2026-11-18/replay_source_scenes.py --inputs <上述输入目录> --output <结果目录> --rank <卡序号> --world-size <卡数>`。每个进程读取已就绪的场景控制文件，复用仿真模型与 CUDA 计算图，把控制求解状态和逐候选物理判定写到 `controller/`、`verdicts/`。各进程在 `protocol-*.json` 留存批次配置与代码摘要，支持按已完成场景续跑。

冻结的随机方向和噪声预测可通过 `scripts/2026-11-18/prepare_conditioned_source.py` 绑定到自有 test 的原始物体位姿。随后复用上述 `controls` 和大批量回放入口。`scripts/2026-11-18/summarize_conditioned_source.py` 按各组的原始行号核对输出，并计算方向与物理联合成功率、标签覆盖和成功抓姿的手型差异。

生产协议对照可用 `scripts/tools/setup_dexonomy_benchmark.sh sharpa-production-replay` 建立独立的 MuJoCo/MJWarp 3.17 + Warp 1.16 环境。生产回执、恢复原始三段控制的独立回放以及从单帧重建控制的试验分别记分。
