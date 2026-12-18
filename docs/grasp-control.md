# Sharpa 三帧抓握闭环

生产数据和模型物理评测默认使用同一套 50 Hz 闭环。每拍先读取当前状态，按手腕姿态误差和各指接触压力调整参考，再由一步轻量 MPC 求受约束的运动增量。控制器仅在抓握和收紧时更新，Clutter 额外在竖直进场时执行反馈。收紧结束后保留修正后的最后一拍。提起只叠加原来的竖直位移，六向测试和递增加载期间固定手部指令。控制器不接收之后的测试方向、评分或成功标签。

## 使用与回退

启动现有生产或评测命令即可。无需重训，也无需改动原始 IK 抓姿。以下变量在启动进程、创建 CUDA 图和建立检查点前设置。

```bash
# 默认模式
export DEXGRASP_GRASP_CONTROL=closed

# 用原始插值方式做对照时，在另一轮启动前切换
export DEXGRASP_GRASP_CONTROL=open
```

用独立的输出和检查点目录跑两轮。未设置时使用 `closed`，无效值会报错。代理工作进程继承调用进程的选择。既有权重、原始三帧和选择顺序可复用。物理结果和提起快照必须重新计算。新旧控制会改变物理标签和下一轮生产反馈，不能在同一个生产任务中途切换。

- `control_policy` 描述 Sharpa 方案 C 的机械和执行器约束。`grasp_control` 描述轨迹的执行方式。两种控制均保留同一物理模型、机械止挡和力矩上限。收紧参考可超过机械角限，闭环下发的关节目标另有速度和角度约束。
- [生产清单](../DexGrasp/data/generation/floating/run.py)、[任务身份](../DexGrasp/data/generation/jobs/identity.py)、预测回放缓存、Tiny 结果签名和 Tabletop 快照都区分执行方式。[运行时清单](../DexGrasp/data/generation/provenance.py) 包含原生实现和 CUDA 源文件。下载或复制代码时应使用整个包。
- 闭环版本对应收紧结束后固定的实验。它不执行后续扰动阶段的自适应抗滑实验。输入点云生成、IK、候选排名、refine 优化、物理阈值和每向独立加载的规则没有改变。

## 入口与时序

| 路径 | 抓握、收紧与保持 |
|---|---|
| [Floating 三端点评测](../DexGrasp/envs/dexonomy/stages/three_pose_eval.py)、[生产评分](../DexGrasp/envs/dexonomy/stages/eval_floating_ramp.py) | 20 + 5 拍，分别接原六向稳定性判定和物体局部坐标的递增加载 |
| [普通预测](../DexGrasp/evaluation/prediction_eval.py)和[混合物体 GPU 回放](../DexGrasp/envs/dexonomy/stages/eval_force_closure_warp_mixed.py) | 保留原生规划器每段 5 拍，可处理不同的前缀长度 |
| [Tabletop v4](../DexGrasp/envs/tabletop/protocol.py)和[质量评测](../DexGrasp/envs/tabletop/quality.py) | 预测按每段 5 拍，三端点质量评测按 20 + 5 拍。用真实控制终点作提起锚点，保留各自的碰桌判据和参照位姿 |
| [DexGraspBench](../DexGrasp/envs/dexgraspbench.py) | 接近和收紧各 0.40 秒。保留每段 10 个 40 ms 参考，每个参考更新两次反馈 |
| [Clutter](../scripts/2026-12-13/clutter/playback.py) | 使用已验证的进场反馈和 10 + 10 拍抓握、收紧，开环对照保留历史 20 + 5 拍。两者时长不同，比较时须注明 |

只有单帧、固定手腕的历史保持测试没有三帧抓握入口。RL 已在每个动作步接受策略控制。上述两个流程和外部历史快照保持原样。几何预筛选、关节拟合与接触优化也保持原有职能。各协议的详细定义见[评测说明](evaluation.md)。

## 运行依赖与排查

CPU 使用[原生回放适配器](../DexGrasp/envs/closed_loop/replay.py)和[控制器](../DexGrasp/envs/closed_loop/cpu.py)。需要 MuJoCo 4.1.0、NumPy、Clarabel 和支持 C++17 的编译器。首次使用时编译，默认编译器为 `g++`，可用 `CXX` 指定。可将 `DEXGRASP_CONTROL_CACHE` 设为节点本地的缓存根目录。工作进程通过文件锁和原子发布复用库。可在创建 CPU 进程池之前调用 `DexGrasp.envs.closed_loop.cpu.prepare()` 预热。传感器在独立数据上计算接触，求解器不推进原仿真时钟。

GPU 使用[批量控制器](../DexGrasp/envs/closed_loop/gpu.py)、[CUDA 求解器](../DexGrasp/envs/closed_loop/grasp.cu)和[图调度](../DexGrasp/envs/dexonomy/physics/warp_grasp.py)。物理栈为 MuJoCo、MJWarp 4.1.0 和 Warp 1.20.0+cu12，依赖 `cuda-bindings` 与匹配显卡的 NVRTC。GPU 评分继续通过[资源守卫](../DexGrasp/data/generation/jobs/run.py)启动。首次创建控制器时在捕获 CUDA 图之前编译，后续相同 CUDA 上下文和容量复用模块。

每个并行世界有独立的姿态、上一拍增量、分指压力积分和收紧标志。在同一 CUDA 流上获取端点接触，并在上一条有界指令处计算雅可比。一个 32 线程组协同求解一个世界，保留双精度控制状态。常规接触使用共享内存，超过 64 点的世界通过单独的设备工作区求解，容量跟随 MJWarp 的约束上限。图复用时刷新物体质量、初始姿态和控制状态。闭环不会每拍把接触下载到 CPU。原有物理检查、结果读回和控制诊断仍在批次边界执行。

CPU 和 CUDA 共用[摩擦锥计算](../DexGrasp/envs/closed_loop/cone.h)。CPU 对退化或大接触面可调用 Clarabel，GPU 继续在设备上求解。求解拒绝时保持上拍目标并记录计数。超容量、非法状态和设备错误按失败处理。物理引擎、浮点精度和接触顺序不同都可能影响临界样本，应分别检验同观测控制输出和实际物理结果。

## 性能回归

[计时 worker](../DexGrasp/data/generation/jobs/control_benchmark.py) 由项目原有守卫调用。在有效的单卡守卫配置里指定 `worker="control_benchmark.py"`、`modes=["open","closed"]`、`repeats=3`。配置中的 `phases` 可选以下任务。

| 任务 | 额外配置与计时范围 |
|---|---|
| `refined_production` | `production_config` 为单场 train 生产配置。从模型采样、IK、精修、物理回放，到写入和读回。只用 train 输入 |
| `stability`、`ramp` | `inputs` 为含 index、scene、ik 列的清单，`hand` 为手模型 XML。按 `samples`、`per_scene` 读入冻结 IK，`world_limit` 控制方向批次 |
| `production` | 同上，清单还需 oid、scene_sha256、mesh、mesh_sha256。从已有三帧经生产评分和发布，不计生成、IK 和精修 |
| `tabletop` | `tabletop` 为原始预测请求，`hand` 为同一手模型。保留无效样本并标记 |

分别运行 train 生成和冻结候选的测试。第 0 轮预热，之后交替顺序运行。建议分别报告候选吞吐和实际物理步数。更多候选成功提起或进入六向测试时，即使控制本身很快，总物理工作量也会增加。端到端吞吐测试中每轮重新生成的动作可能有浮点差异。验证控制器本身时应固定候选和传感器观测。
