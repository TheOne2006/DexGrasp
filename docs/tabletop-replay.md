# Tabletop 物理回放修正与四卡批量评估（2026-12-07）

## 修改范围与误判来源

网络预测入口和 Dexonomy 原生数据生成共同调用 `DexGrasp/envs/tabletop/protocol.py`。本次同步 CPU 与 Warp 的桌面接触判定，并让网络预测复用现有 Tabletop 混合场景批处理、完整状态恢复和 CUDA graph 执行。Floating、三端点 Floating 配方和默认 DexGraspBench 留出评测不改物理规则。

本地历史 v1 只记录了部分 Slide 接触，没有完整用于成功判定，可能放过初始手穿桌、过程手碰桌或物体离桌后回落的候选。PR 基于的主分支 `eaa78d7` 已升级至 v2：初始手碰桌、过程手碰桌、抬升阶段物体再碰桌和抬升终点仍接触均可拒绝。但 v2 只在 `lifting=True` 时跟踪离桌历史，抓握或收紧阶段发生的离桌／回落仍可能漏判。以上是代码路径确认的潜在误判，**没有据此统计历史 DGN5k 的误判数量**。

本次使用 `tabletop-slide-fc/v3`，预测报告标为 `tabletop-noslip0/v3`，规则字段为 `all-stages-liftoff-recontact/v3`：

| 阶段／事件 | v3 判定 |
| --- | --- |
| 初始 pregrasp 手碰桌或穿桌 | 第一次动力学积分前失败，`simulation_steps=0` |
| 抓握、收紧、抬升、六向期间手碰桌 | 失败，累计接触不因随后分离而清除 |
| 物体尚未离桌 | 允许桌面支撑 |
| 物体在任意阶段离桌后再次碰桌 | 失败；离桌历史从初始状态贯穿抓握、收紧与抬升 |
| 抬升终态仍接触桌面 | 失败，不进入六向 |
| 六向期间物体或手碰桌 | 失败 |
| 只有正距离的 contact margin | 不当作实际接触；默认接触阈值仍为距离 ≤ 0 m |

CPU 与 Warp 都检查每个物理步的接触，并对积分后的终态另做接触查询。终态查询使用副本，不改变后续六向恢复所用的仿真状态；同一终态的重复查询复用结果。初始查询直接使用初始化后的碰撞结果，减少额外 Data 分配和 forward。Warp 的逐世界接触计数与离桌历史在每个新批次重置。

抬升仍为世界 +Z 10 cm，抬升终态相对目标位姿判定；六向分别从相同完整抬升终态恢复，相对实际抬升终态判定。外力仍为 mg（g=9.8），每向 10×50 步，平移严格 <5 cm、旋转严格 <15°，`noslip_iterations=0`。接触检查针对手／物体与场景桌面；报告的 `collision_free=null` 不代表已独立验证所有手物穿透或自碰撞。

原生生成入口 `TabletopSlideFCBatcher` 使用同一规则，接触失败返回 `success=false`、`output_data=null`。预测入口保留候选编号与输入顺序，失败不补采。无效输入和仿真异常作为缺测保留分母，不冒充物理失败；只要有缺测，完整成功率为 `null`，同时报告成功数、原分母和缺测数。

## 批量执行与资源边界

GPU Tabletop 预测按场景聚合，默认同时保留 8 个场景模型，每块准备 1,024 个候选，最多执行 64 个仿真 world。每场景只编译、计算模型签名一次；模型 bank 在块间保留。工作区只保留一个匹配场景行、容量和阶段的 Data；匹配时重置后复用，CUDA graph 绑定该工作区，换模型或阶段时失效。六向 world 扁平批量调度，尾批不补造候选。

完成块按输入控制、模型／场景签名、手 XML、源码、依赖版本、接触规则和执行设置生成缓存键。只缓存完整成功或物理失败结果，仿真异常下次重试。结果与内容摘要同时校验。恢复时仍需要加载输入和编译模型以验证身份，不承诺零启动开销。整个 JSON 请求与结果仍在主机内存；有界的是仿真模型、准备后的候选和完整状态。

单 GPU 直接回放：

```bash
out="../outputs/$(TZ=Asia/Shanghai date +%F)/tabletop-predictions"
mkdir -p "$out"
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_eval request.json \
  --backend warp --trusted-scenes --batch-size 64 --scene-batch-size 8 \
  --candidate-chunk-size 1024 --checkpoint-dir "$out/chunks" --output "$out/physics.json"
```

生产运行建议使用下述多卡入口，其每个 rank 都经过现有资源守卫。CPU 入口继续保留按场景多进程与 `--result-cache` 的现有接口。

## 金山云单节点四 GPU

在已经分配好的 **4 张 GPU、至少 4 个 CPU 核**的作业内执行。首次验证采用 4×RTX 5090、24 CPU、192 GiB 内存；具体显存容量取决于场景碰撞网格，可减小 `--batch-size` 或 `--scene-batch-size`。解释器须符合 [环境约束](environments.md)，当前代码同时支持文档列出的 3.12 与历史 3.17 依赖族。

```bash
out="../outputs/$(TZ=Asia/Shanghai date +%F)/tabletop-four-gpu"
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_multigpu plan request.json \
  --output "$out" --gpus 4 --batch-size 64 --scene-batch-size 8 --candidate-chunk-size 1024
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_multigpu check "$out"
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_multigpu run "$out" \
  --name attempt-01 --hours 2 --trusted-scenes
# 中断后保持同一启动日期、输入、源码和配置，换 attempt 名称：
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_multigpu run "$out" \
  --name attempt-02 --hours 2 --resume --trusted-scenes
```

`plan/check` 不初始化 GPU。按估计轨迹步数将完整场景优先分配给当前负载最小的 rank，一张卡一个进程、一个独立模型缓存，不做跨卡集合通信。场景少于四个或成本高度偏斜时不保证四卡满载。`run` 要求可见设备恰好与计划数量一致，并绑定实际 GPU UUID，按 CPU 配额拆分亲和性。每个 rank 复用现有三把兼容锁、PID 归属核验、显存／内存检查和超时守卫，不自行申请云资源。

输出位于 `invocations/<attempt>/physics.json`，`latest.json` 指向最新结果。合并按原始 `(sample_index, candidate_index)` 恢复顺序，核对输入、源码及依赖版本，拒绝重复或缺项的 rank 报告。整个 rank 缺失则留下缺测行和原分母；选样摘要 `selection_sha256` 同步保留，供五项条件指标汇总。

## 旧结果与验证边界

v1/v2 历史结果不自动更改标签。需要修正成功率时，用原候选、原场景和原选样计划重放；不能只把成功样本筛出来重测。v3 使用新的 Slide checkpoint 目录，旧块缓存也因源码和规则变化而失效。Final 指标汇总要求当前 v3 Tabletop 报告，防止把旧接触判定混入同一结果。

本 PR 新增专用 CPU CI：覆盖初始碰桌零步拒绝、真实 MuJoCo 接触历史、抓握阶段离桌／回落、终态查询不修改状态、六向完整恢复、原生生成拒绝产物、Warp 接触内核的 CPU 执行、缓存变更／损坏、缺测分母、四 rank 分配及合并。它不替代 CUDA 硬件回放。

2026-12-07 的**迁移前实现**在金山云已有工程回放：同 GPU、同 16 个候选、预热后串行 49.891 s，批量 5.678 s（8.79×）；16 个候选、96 个方向、960 个检查点的通过／失败一致。四 GPU 跑 128 个候选共 768 个方向、7,680 个检查点，无缺测，含启动和守卫 66.351 s。恢复测试未重复执行已完成物理块。

这些样本来自两个保存的抓姿，设 pregrasp=grasp、桌面上调 1 mm 后重复，专门覆盖六向和批量调度；不是 DGN5k 全量实测，也不是 Official v1 模型准确率或线性四卡加速证据。底层环境为 MuJoCo/MJWarp 3.17.0、Warp 1.16.0。迁移前硬件结果不能视为本 PR 最终提交的 CUDA 验收；当前实现另在两条真实手／物体资产工程候选上完成 CPU 回放：12 个方向，无缺测，1 成功、1 失败，与迁移前 CPU 结果一致。完整 DGN5k 吞吐需在固定输入上另测。

实现入口：[物理判定](../DexGrasp/envs/tabletop/protocol.py) · [GPU 执行](../DexGrasp/envs/tabletop/warp.py) · [生成适配器](../DexGrasp/envs/tabletop/batcher.py) · [预测批处理](../DexGrasp/evaluation/prediction_tabletop.py) · [四卡调度](../DexGrasp/evaluation/prediction_multigpu.py)
