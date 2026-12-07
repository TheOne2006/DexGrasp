# 物理环境与抓姿数据生成

## 选择解释器

从内层仓库运行命令。训练镜像的包装脚本默认调用 `/opt/isaacsim/bin/python`。单次命令可覆盖 `DEXGRASP_PYTHON`。镜像内的物理协议固定 MuJoCo 与 MuJoCo Warp 3.12.0、Warp 1.19.0+cu12，Floating 和 Tabletop 的混合网格回放均使用 `noslip_iterations=0`。[镜像约束](../config/envs/environments/isaacsim-6.2.txt) · [启动包装](../scripts/tools/python.sh)

```bash
# 已有镜像上的依赖检查，仅查询包元数据
scripts/tools/python.sh -m DexGrasp.envs.runtime

# 新的项目镜像安装依赖
scripts/tools/setup_image_environment.sh
```

训练或调用点云生成模型还需要与本机 PyTorch、CUDA 匹配的 MinkowskiEngine。镜像的构建工具在项目目录内准备源码、补丁和工具链。其他兼容解释器可以用 `python -m pip install -e '.[envs]'` 安装本项目及环境依赖。[稀疏算子构建](../scripts/tools/build_image_minkowski.py)

| 运行目标 | 解释器或配置 |
| --- | --- |
| 三帧留出集默认六向回放 | 镜像的 MuJoCo 3.12.0 和 DexGraspBench `fc_mocap`。[评测说明](evaluation.md) |
| 复算公开 Dexonomy / DexGraspBench 的 CPU 测试 | `scripts/tools/setup_dexonomy_benchmark.sh dexonomy-benchmark` 创建项目内的 `.venv-dexonomy-benchmark`（MuJoCo 3.3.3）。[依赖约束](../config/envs/environments/dexonomy-benchmark.txt) |
| 复算历史 Sharpa 生产求解 | 同一脚本选择 `sharpa-production-replay`，使用 `.venv-weilun-source` 中的 MuJoCo/MJWarp 3.17.0 和 Warp 1.16.0。[生产回放配置](../config/envs/environments/sharpa-production-replay.txt) · [当时的硬件与有界验证记录](https://github.com/TheOne2006/DexGrasp/blob/8db17f8124e48468efbf8caa8d32032c1b401f2c/DexGrasp/simulation/docs/generation-evaluation-validation.md) |
| 训练握紧控制器 | `scripts/tools/setup_grip_rl.sh` 创建隔离的 MuJoCo/MJWarp 4.0.1 环境。[RL 运行说明](rl.md) |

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

网络 Tabletop 抓姿通过原 `prediction_worker → prediction_eval → tabletop.protocol.evaluate` 回放。最小启动脚本、配置与 v3 接触修正见 [Tabletop 原管线回放](tabletop-replay.md)。
