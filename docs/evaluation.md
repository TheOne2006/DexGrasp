# 抓姿评测

## Floating 和 Tabletop 的三帧 IK

新版评测使用 `finite-three-controls/v2`。预抓、抓取和挤压三帧的控制完整且数值有限，就进入物理评测。优化器状态、关键点重建误差、掌部配准误差和关节限位标记只用于诊断。IK 求解器原有的约束、执行器和物理判定保持不变。新建的模型引导生产任务默认也用 v2，只有复现旧实验时才显式指定 v1。

`python -m DexGrasp.evaluation.tiny_gpu --help` 列出运行参数。用 `--environment floating` 或 `--environment tabletop` 选择场景，分别使用独立输出目录。两者共用冻结的 36 个条件、随机十抓和 CNF 前十。Tabletop 使用 scale011 的 pose000，保留预抓穿桌检查、提起和世界坐标六向加力。可选深度的模型只输入点云和方向，必须输入深度的模型仍用计划中的 h32。

每个物体目录下的 `inputs.npz` 保存候选编号、三帧控制和诊断，`results.json` 中的 `ik_unknown` 列出无法得到完整有限控制的候选。它们保留在 GSR 分母里，S 留空。用 `python -m DexGrasp.evaluation.tiny_summary OUTPUT --plan PLAN` 分别汇总两种选抓方式的 GSR、OSR@10、未知数、S 中位数和可评分比例。不同协议的结果不能混用。


## Final 的 Dexonomy 官方 Test 方案

Floating 与 Tabletop 分别评测官方 Test 的全部 2,139 个物体（DGN 1,140 个，Objaverse 999 个）。每物体从单位球面独立均匀采样 36 个给定腕轴方向。每个方向配一个参考 H₃₂，每档分配 12 个方向，H₃₂ 在该档的毫米区间内均匀采样。两种场景共用以下固定默认区间。P25、P50、P75 是区间来源的标签。更换数据包时沿用这些毫米端点，另设区间的批次在评测配置中记录实际端点。

| 深度档 | 默认参考 H₃₂（mm） | 每物体条件数 |
| --- | ---: | ---: |
| P25 | 20.66–25.52 | 12 |
| P50 | 45.66–51.02 | 12 |
| P75 | 64.85–68.97 | 12 |

每个固定条件用 100 个独立噪声生成同一候选池。无放回随机选 10 个和按 CNF 对数似然取前 10 个，分别报告逐候选 GSR 和逐条件 OSR@10；另报似然第一名的 GSR。每个条件的 OSR@10 只看该策略选中的十个候选是否至少成功一次。

Official v1 的 Tabletop 规范要求初始手碰桌拒绝、全过程手碰桌失败，并检查物体离桌后的再接触。当前用户指定的物理迁移版 **v4** 则保留历史 v1 脚本：Slide 仅检查目标位姿，过程中碰桌只记录；抬升终点及六向期间的手／物体碰桌在六向判定中失败。抬升仍为 +Z 10 cm，六向从相同完整终态独立开始，mg（g=9.8），10×50 步，平移严格 <5 cm、旋转严格 <15°。预测报告标为 `tabletop-noslip0/v4`，须单独报告，不能标为完全符合 Official v1 或混入 v2。下述候选池选择与指标分母规则不变。[v4 判定与迁移依据](tabletop-replay.md)

生成条件计划时，`--config` 可覆盖三组毫米端点。NPZ 按官方来源、物体 ID 和物体内条件顺序排列，保存方向 `dirs`、米制深度 `h32`、噪声起始种子 `pool_seed` 和随机十个的池内编号 `random_id`。池内第 j 个候选使用起始种子加 j。两种测试共享条件计划，分别提供各自模型的 CNF 分数与回放结果。[默认配置](../config/test/final_conditions.json)

```bash
scripts/tools/python.sh -m DexGrasp test-final-plan --official-root ../data/2026-11-18/dexonomy_official_test --seed 42 --output "$out/conditions.npz"
scripts/tools/python.sh -m DexGrasp test-final-select --plan "$out/conditions.npz" --scores "$out/scores.npy" --output "$out/selection.npz"
scripts/tools/python.sh -m DexGrasp test-final-summary --selection "$out/selection.npz" --reports "$out"/physics-*.json
```

其中 `out` 是本批评测目录。`scores.npy` 为模型推理产生的 [物体数, 36, 100] CNF 对数似然。回放两个入选集合的并集，`sample_index = 36 × 物体序号 + 物体内条件序号`，`candidate_index` 保留 0–99 的原池编号；生成预测请求时将 `selection.npz` 路径传给 `export_request(final_selection=...)`。汇总按选择文件哈希核对回放报告。缺少入选候选的物理判定时，受影响的比率记缺测，并报告缺测数；同条件已有一个成功时，OSR@10 判定已确定。[条件采样、选择与汇总](../DexGrasp/evaluation/final_conditions.py)

### Tiny Test（固定 200 个物体）

快速比较 checkpoint 时使用同一份 Tiny Test 名单。DGN 107 个、Objaverse 93 个，按官方 Test 两个来源的比例取整。全部物体在 Final Floating 的测试包中有观测，并已排除 Final Floating 与 Final Tabletop 训练划分中的物体 ID。官方 1,140 个 DGN Test 物体中，535 个也出现在本批 Tabletop V3 train。这一排除只用于 Tiny Test 的固定选样。[物体名单及来源哈希](../config/test/tiny_test.json)

- DGN 从 Core 取 10 个类别、ShapeNetSem（ID 前缀 `sem`）取 72 个类别，另取 10 个 DDG 和 15 个 MuJoCo 来源物体。产品类别按物体名称标注。候选覆盖碗、瓶、相机、键盘、乐器、鞋和积木等。
- Objaverse 取 67 个可用 LVIS 类别各一个，余下 26 个从无 LVIS 标签的物体中按形状轮流抽取。[Objaverse LVIS 标注](https://objaverse.allenai.org/docs/objaverse-1.0/)
- 对 OBB 三边排序为 `a ≤ b ≤ c`，用 `a/b < 0.55` 表示扁平，`b/c < 0.55` 表示细长。整份名单含 63 个紧凑、74 个扁平、35 个细长、28 个兼具扁平与细长特征的物体。Tiny Test 优先覆盖类别，其成功率须标注为 Tiny Test。

给 `test-final-plan` 加 `--subset tiny`。相同 seed 下，每个物体的腕轴、H₃₂、100 个候选种子和随机十抓都与全量计划逐项一致。`full_object_index` 保存其在全量名单中的零基序号；Tiny Test 的 `sample_index` 仍按子集内的物体序号计算。

```bash
scripts/tools/python.sh -m DexGrasp test-final-plan --official-root ../data/2026-11-18/dexonomy_official_test --subset tiny --seed 42 --output "$out/tiny-conditions.npz"
```

两种场景沿用同一份计划，每种场景各 7,200 个条件、720,000 个池内候选、预计 136,800 个去重回放。两项前十 GSR 的分母各为 72,000，两个 OSR@10 和似然第一 GSR 的分母各为 7,200。后续选择与汇总使用同一组 CLI，分数形状为 `[200, 36, 100]`。[已生成的 seed 42 计划](../../data/2026-12-02/tiny_test/conditions.npz) · [资产与划分核验](../../outputs/2026-12-02/tiny_test/verification.json)

## 三帧留出集的默认物理评测

输入是冻结的观测、候选和三帧关键点。解码先用刚性掌部锚点配准手根，再用解析 Jacobian 最小二乘求 22 个手指角。默认留出集协议允许角度越过 URDF 静态限位，按帧另报越限数。每帧 21 点的**最大欧氏误差 ≤5 mm**，以及三帧同时达标的比例，是 IK 诊断。所有三帧有限的控制目标进入物理回放。真值组使用源控制目标并校验 FK。[解码与执行实现](../DexGrasp/evaluation/generated/)

回放使用 MuJoCo **4.1.0** 和 DexGraspBench 的 `fc_mocap`。pregrasp→grasp、grasp→squeeze 各有 10 个等分指令，每指令 10 个 4 ms 子步，各段 **0.40 秒**。位置和执行器目标线性插值，腕旋转使用 SLERP。MuJoCo 根据执行器 `ctrlrange` 计算实际驱动力。逐候选记录初始穿透、六向判定、越界、警告与异常。六向均通过才记一次成功，缺失、非有限或异常候选留在原抽样分母。[DexGraspBench 适配器](../DexGrasp/envs/dexgraspbench.py)

从仓库根目录可重算 2026-11-23 留出批次的直接采样。下面的输出目录属于本次回放，已有核验分片可在同一目录恢复。

```bash
bundle=../outputs/2026-11-23/full300_test_20261123
out="../outputs/$(TZ=Asia/Shanghai date +%F)/full300-six-direction"
bash scripts/2026-11-24/evaluate_generated_grasps.sh "$bundle" "$out" 16
```

CPU 预算可分给场景和施力方向两层。脚本的第三个参数是场景进程数，第四个是每进程的施力线程数（1–6，默认 1）。例如 `4 6` 使用 4 个场景进程，每进程最多用 6 个 CPU 线程。直接或排序回放的 Python 入口使用 `--force-threads 6`。每个并行场景为六个方向各保留一份 MuJoCo 状态，按原顺序取首个失败方向及其首个失败检查点。恢复同一批次时沿用已记录的线程配置。[MuJoCo Batch 接口](https://mujoco.readthedocs.io/en/4.1.0/python.html#batch)

在 4.1.0 上用同一场景进程、相同的六核亲和性测试，预热后对四个场景的 36 个候选计时，含场景编译。1 线程为 1.07 候选/秒，6 线程为 2.86 候选/秒（2.68 倍）。两种设置都通过 35/36，逐候选判定、警告、异常、缺失和控制越界标记一致。这组数据衡量单个场景进程的延迟。[计时与对照记录](../../outputs/2026-12-09/mujoco_410_force_threads/)

直接采样对 1,039 个物体各取 10 条不同条件，OSR@10 的单位是物体。另一个实验对每条条件取 100 个独立噪声，用 5 步 Euler 和 CNF 对数密度排序后保留十个，其中 G7 的得分是 grasp 与两个条件残差的对数密度之和。先保存完整排名，再对入选项解码和回放。该实验的 OSR@10 单位是条件，直接采样则使用 20 步。比较时同时标明步数、排序预算与统计单位。[生成排行](../scripts/2026-11-24/rank_heldout_candidates.py) · [入选项解码](../scripts/2026-11-24/decode_ranked_heldout.py) · [回放](../scripts/2026-11-24/replay_ranked_heldout.py) · [归档结果与分子分母](../../outputs/2026-11-24/final_unbounded_bench_20261124/评测总表.md)

## 对新预测执行 Floating 或 Tabletop 回放

Tabletop 已恢复 v2 判定。最小 GPU 启动方式及回退说明见 [Tabletop 原管线回放](tabletop-replay.md)。

`export_request` 将逐候选解码 JSONL、手 XML、22 个关节名、场景路径和显式坐标变换写入 `dexgrasp-physics/v1`。每个场景提供 `world_from_input_R`、`world_from_input_t`、`official_from_decoded_R`。单帧预测另需同一候选的世界坐标 pregrasp 和 squeeze 轨迹及求解来源。三帧预测自带全部阶段。请求绑定 `decoded_sha256`，声明米、弧度和官方手根。米制位置只应用场景旋转与平移，物体尺度在加载场景时施加。[请求接口](../DexGrasp/evaluation/physics_input.py) · [坐标变换](../DexGrasp/geometry/frames.py)

```bash
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_eval request.json \
  --check-only --output input-check.json
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_eval request.json \
  --backend cpu --trusted-scenes --result-cache "$cache_dir" --output physics.json
scripts/tools/python.sh -m DexGrasp test-physics --decoded decoded.jsonl --report physics.json
```

CPU 默认按场景分配进程，受进程亲和性与 cgroup 配额限制。`--cpu-workers N` 可指定进程上限，`--cpu-workers 1` 用于单进程复核。将 `cache_dir` 设为本批 `../data/YYYY-MM-DD/` 下的缓存目录，续跑指向同一路径。首次回放将已测候选的成功、失败和逐向明细写入缓存，再次回放核对候选控制、场景、编译模型、评测源码和依赖版本。报告的 `result_cache_hits` 给出实际复用数，仿真异常会在下次重试。已有编译模型缓存可通过 `DEXONOMY_MJB_CACHE` 指定。MuJoCo 3.12 首次编译和从 MJB 重载的模型签名可能不同，首次切换会重新回放；后续沿用相同来源即可命中。

5090_train_kingsoft 上，534 个历史 Floating 候选首次回放在 16、64、96、178 进程下分别达到 21.88、46.22、49.25、46.71 候选/秒。同等规模可用 `--cpu-workers 96`；续跑同时指定原 `--result-cache` 目录。[实测配置与逐候选核对](../../outputs/2026-12-02/six_force_cpu_speed/README.md)

`--trusted-scenes` 用于读取可信本地 pickle-backed `.npy` 场景。Floating 的 CPU 回放执行一次抓取轨迹，保存收紧后的完整 MuJoCo 状态，从该状态独立施加 ±X、±Y、±Z，每向检查十轮、每轮 50 个物理步，平移须小于 5 cm，旋转须小于 15°。Tabletop 保留桌面，先做官方 +Z 10 cm Slide，通过的候选从同一完整终态分别开始六向测试。GPU 三端点 Floating 另可用 `--three-pose-config` 选择版本化的六向稳定性或物体系首次边界载荷协议。按报告中的候选状态区分已测、无效输入与仿真异常，覆盖不足时该入口的完整成功率为 `null`。[评测入口](../DexGrasp/evaluation/prediction_eval.py) · [三端点配方](../DexGrasp/evaluation/replay_recipe.py)

## 2026-11-11 单帧 A/B/C/D 的条件指标

单帧预测需要从 grasp 控制求解 pregrasp 与 squeeze。该批主表仅把**同次求出 pregrasp 轨迹和有效 squeeze** 的候选计为合格，退回保持的候选仍计入总抽样数。每组同时汇报以下量。

- 求解覆盖为合格候选数 / 总抽样数。GSR 为合格且六向全通过数 / 合格候选数。
- 条件 OSR@K 保留原始 K 次抽样预算。分母是至少有一个合格候选的物体数，分子是其中有合格候选六向通过的物体数，另报有效物体数 / 全部物体数。公开 Test 按物体×尺度场景统计。分母为零记缺测。

```bash
scripts/tools/python.sh scripts/2026-11-19/summarize_solved_force.py \
  ../outputs/2026-11-18/gsr_osr_200k paired
```

切换到 `official` 或 `random` 可分别汇总公开测试和随机方向。结果与论文比较时注明手型、执行器、筛选及候选预算。[条件指标](../../outputs/2026-11-18/gsr_osr_200k/conditional/) · [历史验收记录](../../outputs/2026-11-18/gsr_osr_200k/验收报告.md)
