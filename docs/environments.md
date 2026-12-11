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

## 北京 diversity 项目的默认入口

2026-12-11 起，该部署的 simulation、controls、model 三种角色默认均为 4.1 物理栈；省略 profile 即为 simulation。`/mnt/chenyihan/diversity/scripts/python.sh -- ...` 同时固定 v4 源码并检查依赖，`scripts/python-runtime.sh` 提供普通 Python 参数形式，供生成和预测 GPU 配置的 `python` 字段使用。本机 `.local/python` 已配置为该入口，因此上述仓库命令也默认进入 v4。

Tabletop 使用历史 v1 规则迁移后的 v4；Floating、DexGraspBench 保留自己的协议名称和判定规则。更换环境不会自动更改历史报告、输入 schema 或生成 checkpoint 存储格式。[Tabletop 使用说明](tabletop-replay.md)

每个新 Python worker 都须检查自己的环境。资源守卫保留父进程的检查路径，不能覆盖为只有源码目录的 PYTHONPATH。每批使用新的输出与物理缓存目录；旧运行仅能显式选择部署的 legacy profile 并配套历史源码复现。

生成管线还依赖 `cuda-bindings==12.9.4` 和 `cuda-pathfinder==1.9.1` 完成阶段边界的 CUDA 图内存释放，已列入精确约束及 CPU runtime 预检。只完成预测回放不能替代造数据验收。[v4 原生生成小检查](tabletop-v4-validation.md#默认入口与实际生成检查2026-12-11)

## 4.1.0 迁移验收

2026-12-09 在 RTX 5090（驱动 570.195.03）上核对了以下回放。DexGraspBench 的输入取自 11 月 24 日的冻结归档，先预热场景 912，再对四个场景各取九组首个候选。4.1.0 六向通过 35/36，3.12.0 归档为 34/36。场景 1828 的 D1 由失败变为通过，其余 35 条一致；两次的缺失、警告和控制范围标记逐项一致。该小样本用于迁移回归。

- Floating GT/101989 与 Tabletop GT/319129 分别在 CPU、MJWarp 上通过六向，Tabletop GT/309927 在两端均因抬升时物体重新接触桌面而失败。
- GPU 双场景接触回归按 world 对照 CPU，并重新绑定两个单场景。主动缩小缓冲区能捕获 NEFC 和 BROADPHASE。RL 样本 2716197 的六个施力副本完成一次策略环境回放。
- 对同一条 Tabletop 请求、同一缓存依次运行 3.12、4.1、4.1，命中数依次为 0、0、1。引擎、适配器或输入变化时使用新的回放输出目录。[本机回放记录](../../outputs/2026-12-09/mujoco_410_migration/)

预置镜像已具备依赖时，可执行 `PIP_NO_INDEX=1 scripts/tools/setup_image_environment.sh` 离线注册当前代码。重新构建物理环境时，安装脚本按锁文件核验六个 wheel；点云训练还需要与 Torch 2.11.0+cu128 匹配的 SM120 MinkowskiEngine 构建。

## 输入资产

提供依法取得的 Sharpa `hand/sharpa_v2/right_kp.xml`、它引用的网格、场景描述和按真实姿态与尺度加载的物体表面与碰撞几何。原生数据生产还读取 35 类抓型模板、骨架和关键点标注。目标网格决定表面采样与掌面距离，碰撞几何参与接触求解。可用 `scripts/tools/python.sh -m DexGrasp.envs.dexonomy.assets.validation --asset-root "$ASSETS"` 核对资产摘要、模板种类和引用文件。引擎实现、版本化标定和上游许可的归属可从清单追溯。[Sharpa 资产清单](../config/envs/asset_manifest.json) · [场景与手资产读取](../DexGrasp/envs/dexonomy/assets/) · [来源清单](../licenses/sources.json)

## 本机分组生成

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

网络 Tabletop 抓姿使用 v4（历史 v1 规则迁移到 4.1）预测入口；最小资源守卫启动脚本与配置见 [Tabletop 原管线回放](tabletop-replay.md)。
