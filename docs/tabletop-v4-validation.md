# Tabletop v4：历史 v1 迁移至 MuJoCo 4.1

2026-12-11 完成 v4 代码迁移，并用同一批网络抓姿开展配对回放。可以沿用组员的升级方式，但需要 4.1 接口适配；不能假定仅换包后物理结果逐条相同。

## 迁移依据

- 物理规则取自 [v1 基线 aacd7e5](https://github.com/TheOne2006/DexGrasp/tree/aacd7e57045579727d1fb4b33b79f0a7a5b48170/DexGrasp/envs/tabletop)。轨迹规划源码保持不变。
- 4.1 兼容层取自组员的 [0123c08](https://github.com/TheOne2006/DexGrasp/commit/0123c08a1cdd13e1e0125a5365e68e8fd25478bb)。Tabletop 状态使用 `xiquat`，移除冗余 Data 初始化；复用当前主线的接触布局、模型打包及溢出检查。
- [3f8e0da](https://github.com/TheOne2006/DexGrasp/commit/3f8e0da812ec417910a8acb37f63866e43832e36) 的批量 CPU 六向回放位于 DexGraspBench。Tabletop 继续使用 v1 的独立终态恢复及逐步接触检查，原预测入口负责 CPU 调度。
- 预测、原生、快照和 checkpoint 均标记为 v4；历史缓存不能跨版本复用。Final 汇总保留历史 v2 可读性，并拒绝混合 v2/v4 报告。

v4 明确保留历史 v1 的接触语义：Slide 途中碰桌只记录，Slide 以目标位姿判定；抬升终点及六向保持期间的桌面接触令方向失败。此协议不同于更严格的 Official v1，详细规则见 [回放说明](tabletop-replay.md)。

## 配对 CPU 结果

输入为上次网络生成的冻结样本：12 个固定等距物体索引，每个物体 6 种尺度，每尺度 8 个固定等距候选，共 **576 条**。选择不依赖本次结果，不重新生成或 IK，不补采。原归档为 `data/2026-12-09/dgn5k_tabletop_model_comparison/old_v3_replay_576/`；目录名中的 v3 是历史归档名称，不是本次执行协议。

两端都使用 CPU、同一手资产、同一请求、原 grasp 关节限位检查、相同 v1 物理规则。旧端从 v1 Git 提交完整归档运行，新端使用 v4 工作区；每个实际 worker 均通过项目环境检查并保存回执。

| 结果 | v1 / MuJoCo 3.12.0 | v4 / MuJoCo 4.1.0 |
| --- | ---: | ---: |
| 原始候选数 | 576 | 576 |
| 成功 | 191 | 196 |
| 物理失败 | 331 | 327 |
| 输入无效（相同 grasp 关节越限） | 53 | 53 |
| 仿真异常／缺测 | 1 | 0 |
| 已知成功 / 原始候选数 | 33.16% | 34.03% |

最后一行是保留分母的已知成功占比下界；由于输入无效及缺测，完整物理成功率字段仍为 `null`。本样本是迁移工程对照，不是 Tiny Test 或正式 Test。

逐候选变化：**12 条失败→成功，7 条成功→失败，1 条旧版仿真异常→新版物理失败**；184 条两端成功，319 条两端失败，53 条两端输入无效。旧版异常位于 `sample_index=21002, candidate_index=98`，原回执为 `MuJoCo warning: [0 0 0 0 0 1 0]`，不计为旧版物理失败。

在两端均完成回放的 522 条中，Slide 判定 13 条失败→通过、6 条通过→失败。抬升终点位置差的中位数 **1.11 mm**、P95 **10.55 cm**、最大 **36.04 cm**；该统计包含失败、掉落的候选，不代表成功抓取都有这么大的偏移。净成功数上升不表示升级对每一抓都改善。

## MJWarp 4.1 验证

同一冻结请求的前 4 条在 RTX 5090 上经原三把设备锁、PID 归属与资源守卫回放：**2 条成功、1 条物理失败、1 条 grasp 越限输入，0 条仿真异常**。3 条有效候选均完成执行，其中成功候选完成完整六向状态恢复。worker 按既有约定返回退出码 2，原因是该无效输入，不是模拟异常。本验证不用于估算 GPU 成功率，也不与 576 条 CPU 结果合并。

首次尝试因原始 cgroup 内存余量触发守卫停止。确认冷文件缓存占用后，第二次使用仓库已有的 `cache_aware_memory=true`、`host_memory_policy=conservative`，保留 16 GiB 有效余量和 OOM/PSI 压力检查，完成回放。记录分别保存在 `attempt-01`、`attempt-02`，没有降低阈值或修改系统资源限制。

## 参数与软件核验

从上述 12 个物体各取一条相同有效输入编译模型，12/12 的完整控制计划摘要相同；共同 MuJoCo option 值相同。实际编译模型的执行器 `actuator_biasprm`、网格 `geom_size` 有差异，惯量只有极小浮点差；4.1 另有 `fricmix` 和 `solmix` option。以首个场景为例，执行器 bias 参数最大绝对差为 0.00894885333。迁移未添加手工补偿。这些核对证明输入及控制计划未变，不能据此将所有判定变化归因于某一个引擎改动。

34 项软件回归通过，覆盖 v1 接触语义、终点碰桌、六向完整状态独立恢复、阈值、请求导出、CPU 缓存、异常分类、Tabletop 清单和版本隔离汇总。

本机证据归档：`/mnt/chenyihan/diversity/outputs/2026-12-11/tabletop-v4-mujoco41/`。

- `input-manifest.json`：原始请求和分片 SHA-256。
- `v1-312/part-*.json`、`v4-410/part-*.json`：逐候选回放、执行及环境回执。
- `comparison.json`、`paired-results.json`：汇总与逐候选转移。
- `model-comparison.json`、两端 `model-audit.json`：控制计划及物理参数核对。
- `gpu/runs/`：独立 MJWarp 验证的资源守卫记录，不与 CPU 结果合并。

依赖为 MuJoCo/MJWarp 3.12.0 + Warp 1.19.0+cu12（旧端），MuJoCo/MJWarp 4.1.0 + Warp 1.20.0+cu12（新端）。其他共同依赖保持固定。NVIDIA Warp 独立编号，不存在本任务所指的“Warp 4.1”。本机新环境通过 `scripts/python.sh --profile simulation-v4` 使用，原 3.12 环境保留为对照。


## 默认入口与实际生成检查（2026-12-11）

后续运行默认使用 v4。北京 diversity 部署的 simulation、controls、model 均固定 MuJoCo/MJWarp 4.1.0 与 Warp 1.20.0+cu12；仓库普通入口通过机器本地 `.local/python` 接入统一检查，生成 worker 保留环境检查路径及独立 PID 回执。旧 3.12 环境仅作显式历史复现。

实际生成暴露出仅做预测回放未覆盖的依赖：阶段边界释放 CUDA 图内存需要 `cuda-bindings`。独立环境已补齐 `cuda-bindings==12.9.4`、`cuda-pathfinder==1.9.1`；仓库约束同步固定版本，CPU runtime 预检提前检查这两个包，避免开始 GPU 任务后才报缺失。

原生 `DexGrasp.data.generation` 经原三把锁、资源与 PID 守卫执行：固定一个 DGN 训练瓶子 `core_bottle_1071fa4cddb2da2fc8724d5673a063a6`、pose000、完整六个尺度、seed 42，每个模板／场景最多保留 2 条 Init，最多 1 轮。Init、Refine 与 v4 Eval 的物理阈值不变。

| 有界检查 | Init | Refine 通过／实际 Eval | v4 稳定成功 | 仿真异常 |
| --- | ---: | ---: | ---: | ---: |
| Small Diameter、Medium Wrap 两模板 | 3 | 0 | 0 | 0 |
| 补充 Lateral Tripod、Precision Disk、Lateral、Quadpod、mug、Large Diameter 六模板 | 42 | 9 | 6 | 0 |

首个未补齐依赖的 attempt 在 Init 前退出，保留其失败记录。补齐后的两模板 attempt 正常结束，但 Eval 为空，不能作为完整生成验收；CPU 静态复核显示三条抓姿都缺少模板要求的接触组。因此追加六模板检查，最终实际走完 Init → Refine → v4 Slide/六向 Eval → feedback → checkpoint。六模板 attempt 的阶段账本、原生 artifact 校验与反馈归档均 PASS，持久化 6 条反馈；所有非空 Eval 标签均为 `tabletop-slide-fc/v4`。worker 环境回执与 GPU PID 归属一致。

六模板检查约 258 秒（包含新缓存的内核编译），采样峰值显存 1,892 MiB，结束后 GPU 释放至 1 MiB。该检查只验收管线连通和产物一致性，不代表正式生产成功率、吞吐或 Tiny Test。

本机证据：`/mnt/chenyihan/diversity/outputs/2026-12-11/dexonomy-v4-generation-smoke/`。重点文件为 `config-expanded.json`、`tabletop-expanded/runs/smoke-01/generation-acceptance.json`、同 attempt 的 `verification.json` 与 `audit/environment-checks/`。生成 checkpoint 位于本项目 `checkpoints/2026-12-11/dexonomy-v4-generation-smoke/tabletop-expanded/`。
