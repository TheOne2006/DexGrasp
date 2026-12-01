# 抓姿评测

## 三帧留出集的默认物理评测

输入是冻结的观测、候选和三帧关键点。解码先用刚性掌部锚点配准手根，再用解析 Jacobian 最小二乘求 22 个手指角。默认留出集协议允许角度越过 URDF 静态限位，按帧另报越限数。每帧 21 点的**最大欧氏误差 ≤5 mm**，以及三帧同时达标的比例，是 IK 诊断。所有三帧有限的控制目标进入物理回放。真值组使用源控制目标并校验 FK。[解码与执行实现](../DexGrasp/evaluation/generated/)

回放使用 MuJoCo **3.12.0** 和 DexGraspBench 的 `fc_mocap`。pregrasp→grasp、grasp→squeeze 各有 10 个等分指令，每指令 10 个 4 ms 子步，各段 **0.40 秒**。位置和执行器目标线性插值，腕旋转使用 SLERP。MuJoCo 根据执行器 `ctrlrange` 计算实际驱动力。逐候选记录初始穿透、六向判定、越界、警告与异常。六向均通过才记一次成功，缺失、非有限或异常候选留在原抽样分母。[DexGraspBench 适配器](../DexGrasp/envs/dexgraspbench.py)

从仓库根目录可重算 2026-11-23 留出批次的直接采样。下面的输出目录属于本次回放，已有核验分片可在同一目录恢复。

```bash
bundle=../outputs/2026-11-23/full300_test_20261123
out="../outputs/$(TZ=Asia/Shanghai date +%F)/full300-six-direction"
bash scripts/2026-11-24/evaluate_generated_grasps.sh "$bundle" "$out" 16
```

直接采样对 1,039 个物体各取 10 条不同条件，OSR@10 的单位是物体。另一个实验对每条条件取 100 个独立噪声，用 5 步 Euler 和 CNF 对数密度排序后保留十个，其中 G7 的得分是 grasp 与两个条件残差的对数密度之和。先保存完整排名，再对入选项解码和回放。该实验的 OSR@10 单位是条件，直接采样则使用 20 步。比较时同时标明步数、排序预算与统计单位。[生成排行](../scripts/2026-11-24/rank_heldout_candidates.py) · [入选项解码](../scripts/2026-11-24/decode_ranked_heldout.py) · [回放](../scripts/2026-11-24/replay_ranked_heldout.py) · [归档结果与分子分母](../../outputs/2026-11-24/final_unbounded_bench_20261124/评测总表.md)

## 对新预测执行 Floating 或 Tabletop 回放

`export_request` 将逐候选解码 JSONL、手 XML、22 个关节名、场景路径和显式坐标变换写入 `dexgrasp-physics/v1`。每个场景提供 `world_from_input_R`、`world_from_input_t`、`official_from_decoded_R`。单帧预测另需同一候选的世界坐标 pregrasp 和 squeeze 轨迹及求解来源。三帧预测自带全部阶段。请求绑定 `decoded_sha256`，声明米、弧度和官方手根。米制位置只应用场景旋转与平移，物体尺度在加载场景时施加。[请求接口](../DexGrasp/evaluation/physics_input.py) · [坐标变换](../DexGrasp/geometry/frames.py)

```bash
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_eval request.json \
  --check-only --output input-check.json
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_eval request.json \
  --backend cpu --trusted-scenes --output physics.json
scripts/tools/python.sh -m DexGrasp test-physics --decoded decoded.jsonl --report physics.json
```

`--trusted-scenes` 用于读取可信本地 pickle-backed `.npy` 场景。Floating 在自由物体上独立 reset 后分别测 ±X、±Y、±Z，每向检查十轮、每轮 50 个物理步，平移须小于 5 cm，旋转须小于 15°。Tabletop 保留桌面，先做官方 +Z 10 cm Slide，通过的候选从同一完整终态分别开始六向测试。GPU 三端点 Floating 另可用 `--three-pose-config` 选择版本化的六向稳定性或物体系首次边界载荷协议。按报告中的候选状态区分已测、无效输入与仿真异常，覆盖不足时该入口的完整成功率为 `null`。[评测入口](../DexGrasp/evaluation/prediction_eval.py) · [三端点配方](../DexGrasp/evaluation/replay_recipe.py)

## 2026-11-11 单帧 A/B/C/D 的条件指标

单帧预测需要从 grasp 控制求解 pregrasp 与 squeeze。该批主表仅把**同次求出 pregrasp 轨迹和有效 squeeze** 的候选计为合格，退回保持的候选仍计入总抽样数。每组同时汇报以下量。

- 求解覆盖为合格候选数 / 总抽样数。GSR 为合格且六向全通过数 / 合格候选数。
- 条件 OSR@K 保留原始 K 次抽样预算。分母是至少有一个合格候选的物体数，分子是其中有合格候选六向通过的物体数，另报有效物体数 / 全部物体数。公开 Test 按物体×尺度场景统计。分母为零记缺测。

```bash
scripts/tools/python.sh scripts/2026-11-19/summarize_solved_force.py \
  ../outputs/2026-11-18/gsr_osr_200k paired
```

切换到 `official` 或 `random` 可分别汇总公开测试和随机方向。结果与论文比较时注明手型、执行器、筛选及候选预算。[条件指标](../../outputs/2026-11-18/gsr_osr_200k/conditional/) · [历史验收记录](../../outputs/2026-11-18/gsr_osr_200k/验收报告.md)
