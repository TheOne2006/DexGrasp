# 物理环境与抓姿数据生成

## 选择解释器

项目默认物理运行栈为 v4（MuJoCo/MJWarp 4.1.0）。`scripts/tools/python.sh` 按 `DEXGRASP_PYTHON`、机器本地文件 `.local/python`、`/opt/dexgrasp/bin/python` 的顺序选择入口。`.local/python` 只写一行可执行的 Python 兼容入口路径，不提交机器路径。正式物理回放使用 MuJoCo/MJWarp 4.1.0、NVIDIA Warp 1.20.0+cu12；Floating 和 Tabletop 仍显式使用 `noslip_iterations=0`。RTX 5090 的 R570 驱动使用 CUDA 12 wheel。解释器独立于 Isaac Sim。[环境约束](../config/envs/environments/dexgrasp-cu12.txt) · [精确 wheel 与 SHA-256](../config/envs/environments/physics-cu12-cp312.lock)

```bash
# 已有镜像上的依赖检查，仅查询包元数据
scripts/tools/python.sh -m DexGrasp.envs.runtime

# 新的项目镜像安装依赖
scripts/tools/setup_image_environment.sh
```

训练或调用点云生成模型还需要与本机 PyTorch、CUDA 匹配的 MinkowskiEngine。镜像的构建工具在项目目录内准备源码、补丁和工具链。其他兼容解释器可以用 `python -m pip install -e '.[envs]'` 安装本项目及环境依赖。[稀疏算子构建](../scripts/tools/build_image_minkowski.py)

| 运行目标 | 解释器或配置 |
| --- | --- |
| 三帧留出集默认六向回放 | MuJoCo 4.1.0 和 DexGraspBench `fc_mocap`。[评测说明](evaluation.md) |
| 复算公开 Dexonomy / DexGraspBench 的 CPU 测试 | `scripts/tools/setup_dexonomy_benchmark.sh dexonomy-benchmark` 创建项目内的 `.venv-dexonomy-benchmark`（MuJoCo 3.3.3）。[依赖约束](../config/envs/environments/dexonomy-benchmark.txt) |
| 复算历史 Sharpa 生产求解 | 同一脚本选择 `sharpa-production-replay`，使用 `.venv-weilun-source` 中的 MuJoCo/MJWarp 3.17.0 和 Warp 1.16.0。[生产回放配置](../config/envs/environments/sharpa-production-replay.txt) · [当时的硬件与有界验证记录](https://github.com/TheOne2006/DexGrasp/blob/8db17f8124e48468efbf8caa8d32032c1b401f2c/DexGrasp/simulation/docs/generation-evaluation-validation.md) |
| 训练握紧控制器 | `scripts/tools/setup_grip_rl.sh` 使用项目默认物理环境。[RL 运行说明](rl.md) |

## 物理运行与缓存

Tabletop 预测回放使用 [v4](tabletop-replay.md)，Floating 和 DexGraspBench 各自保留独立的评测协议。每个 worker 都需核对解释器和依赖版本。引擎、输入或协议变更时新建输出目录和缓存，避免混用历史结果。

生成阶段释放 CUDA 图内存依赖 `cuda-bindings` 与 `cuda-pathfinder`。安装脚本按锁文件校验物理依赖，版本约束见[环境清单](../config/envs/environments/dexgrasp-cu12.txt)。

## 输入资产

提供依法取得的 Sharpa `hand/sharpa_v2/right_kp.xml`、它引用的网格、场景描述和按真实姿态与尺度加载的物体表面与碰撞几何。原生数据生产还读取 35 类抓型模板、骨架和关键点标注。目标网格决定表面采样与掌面距离，碰撞几何参与接触求解。可用 `scripts/tools/python.sh -m DexGrasp.envs.dexonomy.assets.validation --asset-root "$ASSETS"` 核对资产摘要、模板种类和引用文件。引擎实现、版本化标定和上游许可的归属可从清单追溯。[Sharpa 资产清单](../config/envs/asset_manifest.json) · [场景与手资产读取](../DexGrasp/envs/dexonomy/assets/) · [来源清单](../licenses/sources.json)

## 原生分组生成

复制 Floating 或 Tabletop 模板到自己的运行配置。填写本机的源码根、解释器、资产、输入物体组索引及其 SHA-256、输出与 checkpoint 根、GPU UUID、CPU 和显存余量、三把既存兼容锁与运行期限。每个所选物体／姿态保留六种尺度。单卡顺序入口使用 `rank=0`、`world_size=1`，部署配置须填写真实值并关闭 `deployment_template_only`。[Floating 模板](../config/data/generation/floating.json) · [Tabletop 模板](../config/data/generation/tabletop.json)

```bash
scripts/tools/python.sh -m DexGrasp.data.generation check "$RUN_CONFIG"
scripts/tools/python.sh -m DexGrasp.data.generation run "$RUN_CONFIG" --name attempt-01
scripts/tools/python.sh -m DexGrasp.data.generation read "$RUN_CONFIG"
scripts/tools/python.sh -m DexGrasp.data.generation stats "$ATTEMPT_DIR"
scripts/tools/python.sh -m DexGrasp.data.generation verify "$ATTEMPT_DIR"
```

已安装项目也可使用 `dexgrasp-generate`。先用 `check` 核对配置、依赖、索引与调度约束。执行 `run` 后，资源守卫取得兼容锁，核对 GPU 归属和资源余量，worker 记录实际硬件并依次执行初始化、精化和物理评估。`read` 读取 checkpoint 的汇总，`stats` 和 `verify` 接收具体的 attempt 目录，分别写 `progress-stats.json` 与 `verification.json`。以逐任务 Eval、反馈与产物核验结果判断生成质量。[分组配置器](../DexGrasp/data/generation/jobs/configure.py) · [资源守卫](../DexGrasp/data/generation/jobs/run.py)

中断后在相同的输入、源码和配置上运行 `scripts/tools/python.sh -m DexGrasp.data.generation resume "$RUN_CONFIG" --name attempt-02`。更换来源或实验协议时新建批次。对已生成的抓姿可计算原生多样性，模型输出的三端点则走版本化物理请求。[多样性](diversity.md) · [模型预测回放](evaluation.md)

## Floating F1 模型引导生成

复制 [F1 模板](../config/data/generation/floating_f1.json)，填写训练物体与尺度清单、资产目录、原生配方、手型、模型权重及 GPU 锁目录，并核对输入文件的 SHA-256。每组物体与尺度固定 200 个候选编号。将 `F1_CONFIG` 指向副本，`out` 指向本批运行目录。

```bash
scripts/tools/python.sh -m DexGrasp.data.generation floating check "$F1_CONFIG"
scripts/tools/python.sh -m DexGrasp.data.generation floating run "$F1_CONFIG" --output "$out"
# 中断时使用相同源码、配置和目录恢复
scripts/tools/python.sh -m DexGrasp.data.generation floating resume "$F1_CONFIG" --output "$out"
scripts/tools/python.sh -m DexGrasp.data.generation floating eval "$F1_CONFIG" --source "$out" --output "$out/replay"
```

场景文件保存初始化、控制端点、六向结果与分数。缺少任一方向时分数未知。通过 `partial.json` 查看隔离场景与待回放项，设备停止后检查 `device-failures/` 和 `alarm.json`。
