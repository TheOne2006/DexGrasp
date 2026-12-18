# 抓姿评测

## 抓握执行方式

Sharpa 三帧物理回放默认使用 50 Hz 轻量闭环。每 5 个 4 ms 物理步，根据当前腕位姿和接触负载更新一次控制目标。已有 IK 输出作为参考轨迹，仍由方案 C 限制执行器力矩。收紧结束后保留最后一条修正指令。Tabletop 从该指令起按原轨迹竖直提起 10 cm，六向加载与 S 测试不再调整手部指令。

不同入口保留各自的参考轨迹与总时长。Tiny 和生产三端点回放使用 20 拍抓握、5 拍收紧。常规预测请求的每两个相邻轨迹点之间插入 5 拍。DexGraspBench 采用下文的两段 0.40 秒协议。只有一帧、固定手腕的历史保持力测试没有抓握阶段，仍按原协议执行。

在启动进程前设置 `DEXGRASP_GRASP_CONTROL=open` 可用同一批 IK 复测开环。默认值为 `closed`。切换模式时使用独立的输出目录。报告或运行标识中的 `grasp_control` 记录执行方式，`control_policy` 仍标记方案 C。预测结果缓存和提起快照按执行方式隔离。汇总 Final 条件时禁止混合开闭环报告。

## Tiny GPU 的三帧 IK

[Tiny GPU](../DexGrasp/evaluation/tiny_gpu.py) 使用 `finite-three-controls/v2`。预抓、抓取和挤压三帧的控制完整且数值有限，就进入物理评测。优化器状态、关键点重建误差、掌部配准误差和关节限位标记只用于诊断。Floating 和 Tabletop 的生产与评测使用 `sharpa-squeeze-c/v1`。预抓和抓取在 URDF 范围内求解，收紧允许无界 IK。Refine 使用抓取帧重新生成的收紧目标也允许越界。仿真保留机械关节限位，取消手指执行器的位置目标裁剪，所有阶段按关节名施加对称力矩上限。详见[参数表与实现](../DexGrasp/envs/sharpa_control.py)和 [Sharpa 官方资产](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/87de65dc893569ea638a69853ef6340008898eb1/wave_01/right_sharpa_wave)。历史协议使用原提交与原配置复现。切换方案时重新解码，使用新输出目录。

`python -m DexGrasp.evaluation.tiny_gpu --help` 列出运行参数。用 `--environment floating` 或 `--environment tabletop` 选择场景，分别使用独立输出目录。两者共用冻结的 36 个条件、随机十抓和 CNF 前十。Tabletop 使用 scale011 的 pose000，保留预抓穿桌检查、提起和世界坐标六向加力。可选深度的模型只输入点云和方向，必须输入深度的模型仍用计划中的 h32。

每个物体目录下的 `inputs.npz` 保存候选编号、三帧控制和诊断，`results.json` 中的 `ik_unknown` 列出无法得到完整有限控制的候选。它们保留在 GSR 分母里，S 留空。用 `python -m DexGrasp.evaluation.tiny_summary OUTPUT --plan PLAN` 分别汇总两种选抓方式的 GSR、OSR@10、未知数、S 中位数和可评分比例。Tiny Tabletop 的报告标识为 `tiny-tabletop-gpu/v2`，与下文的 Tabletop v4 预测回放分开统计。

## Final 的 Dexonomy 官方 Test 方案

Floating 与 Tabletop 分别评测官方 Test 的全部 2,139 个物体（DGN 1,140 个，Objaverse 999 个）。每物体从单位球面独立均匀采样 36 个给定腕轴方向。每个方向配一个参考 H₃₂，每档分配 12 个方向，H₃₂ 在该档的毫米区间内均匀采样。两种场景共用以下固定默认区间。P25、P50、P75 是区间来源的标签。更换数据包时沿用这些毫米端点，另设区间的批次在评测配置中记录实际端点。

| 深度档 | 默认参考 H₃₂（mm） | 每物体条件数 |
| --- | ---: | ---: |
| P25 | 20.66–25.52 | 12 |
| P50 | 45.66–51.02 | 12 |
| P75 | 64.85–68.97 | 12 |

每个固定条件用 100 个独立噪声生成同一候选池。无放回随机选 10 个和按 CNF 对数似然取前 10 个，分别报告逐候选 GSR 和逐条件 OSR@10；另报似然第一名的 GSR。每个条件的 OSR@10 只看该策略选中的十个候选是否至少成功一次。

Tabletop 预测回放默认使用 [v4](tabletop-replay.md)。它沿用历史脚本的接触规则，不能按严格 Official v1 报告。汇总器可单独读取历史 v2，拒绝混合不同版本的报告。

生成条件计划时，`--config` 可覆盖三组毫米端点。NPZ 按官方来源、物体 ID 和物体内条件顺序排列，保存方向 `dirs`、米制深度 `h32`、噪声起始种子 `pool_seed` 和随机十个的池内编号 `random_id`。池内第 j 个候选使用起始种子加 j。两种测试共享条件计划，分别提供各自模型的 CNF 分数与回放结果。[默认配置](../config/test/final_conditions.json)

```bash
scripts/tools/python.sh -m DexGrasp test-final-plan --official-root ../data/2026-11-18/dexonomy_official_test --seed 42 --output "$out/conditions.npz"
scripts/tools/python.sh -m DexGrasp test-final-select --plan "$out/conditions.npz" --scores "$out/scores.npy" --output "$out/selection.npz"
scripts/tools/python.sh -m DexGrasp test-final-summary --selection "$out/selection.npz" --reports "$out"/physics-*.json
```

其中 `out` 是本批评测目录。`scores.npy` 为模型推理产生的 `[物体数, 36, 100]` CNF 对数似然。回放两个入选集合的并集，`sample_index = 36 × 物体序号 + 物体内条件序号`，`candidate_index` 保留 0–99 的原池编号；生成预测请求时将 `selection.npz` 路径传给 `export_request(final_selection=...)`。汇总按选择文件哈希核对回放报告。缺少入选候选的物理判定时，受影响的比率记缺测，并报告缺测数；同条件已有一个成功时，OSR@10 判定已确定。[条件采样、选择与汇总](../DexGrasp/evaluation/final_conditions.py)

### Tiny Test（固定 200 个物体）

快速比较 checkpoint 时使用同一份 Tiny Test 名单。DGN 107 个、Objaverse 93 个，按官方 Test 两个来源的比例取整。制订名单时已核对 12 月 2 日批次的 Floating 测试观测，并排除当时 Floating 与 Tabletop 训练划分中的物体 ID。新训练集需另行核对重叠。官方 1,140 个 DGN Test 物体中，535 个也出现在本批 Tabletop V3 train。这一排除只用于 Tiny Test 的固定选样。[物体名单及来源哈希](../config/test/tiny_test.json)

给 `test-final-plan` 加 `--subset tiny`。相同 seed 下，每个物体的腕轴、H₃₂、100 个候选种子和随机十抓都与全量计划逐项一致。`full_object_index` 保存其在全量名单中的零基序号；Tiny Test 的 `sample_index` 仍按子集内的物体序号计算。

```bash
scripts/tools/python.sh -m DexGrasp test-final-plan --official-root ../data/2026-11-18/dexonomy_official_test --subset tiny --seed 42 --output "$out/tiny-conditions.npz"
```

两种场景沿用同一份计划，每种场景各 7,200 个条件、720,000 个池内候选、预计 136,800 个去重回放。两项前十 GSR 的分母各为 72,000，两个 OSR@10 和似然第一 GSR 的分母各为 7,200。后续选择与汇总使用同一组 CLI，分数形状为 `[200, 36, 100]`。

## 三帧留出集的默认物理评测

输入是冻结的观测、候选和三帧关键点。解码先用刚性掌部锚点配准手根，再用解析 Jacobian 最小二乘求 22 个手指角。默认留出集仅收紧帧允许无界 IK，按帧另报越限数。每帧 21 点的**最大欧氏误差 ≤5 mm**，以及三帧同时达标的比例，是 IK 诊断。所有三帧有限的控制目标进入物理回放。真值组使用源控制目标并校验 FK。[解码与执行实现](../DexGrasp/evaluation/generated/)

回放使用 MuJoCo **4.1.0** 和 DexGraspBench 的 `fc_mocap`。pregrasp→grasp、grasp→squeeze 各有 10 个等分参考点，每个参考点占 10 个 4 ms 子步，各段 **0.40 秒**。位置和关节参考线性插值，腕旋转使用 SLERP。闭环在每个参考点的起始和中间各更新一次指令，全程 40 拍。开环直接执行插值参考。MuJoCo 按 `forcerange` 限制电机力矩。逐候选记录初始穿透、六向判定、越界、警告与异常。六向均通过才记一次成功，缺失、非有限或异常候选留在原抽样分母。[DexGraspBench 适配器](../DexGrasp/envs/dexgraspbench.py)

将 `bundle` 指向已归档的留出集预测包。首次回放使用新的输出目录，恢复时复用同一目录及已核验的分片。

```bash
out="../outputs/$(TZ=Asia/Shanghai date +%F)/full300-six-direction"
bash scripts/2026-11-24/evaluate_generated_grasps.sh "$bundle" "$out" 16
```

CPU 预算可分给场景和施力方向两层。脚本的第三个参数是场景进程数，第四个是每进程的施力线程数（1–6，默认 1）。例如 `4 6` 使用 4 个场景进程，每进程最多用 6 个 CPU 线程。直接或排序回放的 Python 入口使用 `--force-threads 6`。每个并行场景为六个方向各保留一份 MuJoCo 状态，按原顺序取首个失败方向及其首个失败检查点。恢复同一批次时沿用已记录的线程配置。[MuJoCo Batch 接口](https://mujoco.readthedocs.io/en/4.1.0/python.html#batch)

历史留出集直接采样对 1,039 个物体各取 10 条不同条件，OSR@10 的单位是物体。另一个实验对每条条件取 100 个独立噪声，用 5 步 Euler 和 CNF 对数密度排序后保留十个，其中 G7 的得分是 grasp 与两个条件残差的对数密度之和。先保存完整排名，再对入选项解码和回放。该实验的 OSR@10 单位是条件，直接采样则使用 20 步。比较时同时标明步数、排序预算与统计单位。[生成排行](../scripts/2026-11-24/rank_heldout_candidates.py) · [入选项解码](../scripts/2026-11-24/decode_ranked_heldout.py) · [回放](../scripts/2026-11-24/replay_ranked_heldout.py)

## 对新预测执行 Floating 或 Tabletop 回放

[预测回放入口](../DexGrasp/evaluation/prediction_eval.py) 分别输出 `floating-noslip0/v1` 和 `tabletop-noslip0/v4`。常规预测入口根据编译后的手模型校验 grasp 关节限位，越限候选记为 `invalid_input`。GPU 配置与判定规则见 [Tabletop 回放](tabletop-replay.md)。

`export_request` 将逐候选解码 JSONL、手 XML、22 个关节名、场景路径和显式坐标变换写入 `dexgrasp-physics/v1`。每个场景提供 `world_from_input_R`、`world_from_input_t`、`official_from_decoded_R`。单帧预测另需同一候选的世界坐标 pregrasp 和 squeeze 轨迹及求解来源。三帧预测自带全部阶段。下例用 `decoded` 和 `request` 指向解码文件和导出的请求，`out` 指向评测目录。请求绑定 `decoded_sha256`，声明米、弧度和官方手根。米制位置只应用场景旋转与平移，物体尺度在加载场景时施加。[请求接口](../DexGrasp/evaluation/physics_input.py) · [坐标变换](../DexGrasp/geometry/frames.py)

```bash
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_eval "$request" \
  --check-only --output "$out/input-check.json"
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_eval "$request" \
  --backend cpu --trusted-scenes --result-cache "$cache_dir" --output "$out/physics.json"
scripts/tools/python.sh -m DexGrasp test-physics --decoded "$decoded" --report "$out/physics.json"
```

CPU 默认按场景分配进程，受进程亲和性与 cgroup 配额限制。`--cpu-workers N` 可指定进程上限，`--cpu-workers 1` 用于单进程复核。将 `cache_dir` 设为本批 `../data/YYYY-MM-DD/` 下的缓存目录，续跑指向同一路径。首次回放将已测候选的成功、失败和逐向明细写入缓存，再次回放核对候选控制、场景、编译模型、评测源码和依赖版本。报告的 `result_cache_hits` 给出实际复用数，仿真异常会在下次重试。已有编译模型缓存可通过 `DEXONOMY_MJB_CACHE` 指定。

`--trusted-scenes` 用于读取可信本地 pickle-backed `.npy` 场景。Floating 的 CPU 回放执行一次抓取轨迹，保存收紧后的完整 MuJoCo 状态，从该状态独立施加 ±X、±Y、±Z，每向检查十轮、每轮 50 个物理步，平移须小于 5 cm，旋转须小于 15°。Tabletop 保留桌面，先做 +Z 10 cm Slide，通过的候选从同一完整终态分别开始六向测试。GPU 三端点 Floating 另可用 `--three-pose-config` 选择版本化的六向稳定性或物体系首次边界载荷协议。按报告中的候选状态区分已测、无效输入与仿真异常，覆盖不足时该入口的完整成功率为 `null`。[评测入口](../DexGrasp/evaluation/prediction_eval.py) · [三端点配方](../DexGrasp/evaluation/replay_recipe.py)

## 2026-11-11 单帧 A/B/C/D 的条件指标

将 `SOLVED_FORCE_DIR` 指向该批求解记录目录。单帧预测需要从 grasp 控制求解 pregrasp 与 squeeze。该批主表仅把**同次求出 pregrasp 轨迹和有效 squeeze** 的候选计为合格，退回保持的候选仍计入总抽样数。每组同时汇报以下量。

- 求解覆盖为合格候选数 / 总抽样数。GSR 为合格且六向全通过数 / 合格候选数。
- 条件 OSR@K 保留原始 K 次抽样预算。分母是至少有一个合格候选的物体数，分子是其中有合格候选六向通过的物体数，另报有效物体数 / 全部物体数。公开 Test 按物体×尺度场景统计。分母为零记缺测。

```bash
scripts/tools/python.sh scripts/2026-11-19/summarize_solved_force.py \
  "$SOLVED_FORCE_DIR" paired
```

切换到 `official` 或 `random` 可分别汇总公开测试和随机方向。结果与论文比较时注明手型、执行器、筛选及候选预算。
