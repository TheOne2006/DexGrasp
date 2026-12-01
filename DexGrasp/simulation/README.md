# DexGrasp 仿真

`DexGrasp.simulation` 提供 Dexonomy 抓姿生成、MuJoCo/MJWarp 物理引擎和受资源限制的分组生成流程。对模型预测执行物理评测使用 `DexGrasp.Evaluation.prediction_eval`，计算原生抓姿的多样性使用 `DexGrasp.Evaluation.diversity`。

| 目录或模块 | 职责 |
| --- | --- |
| `sim/`、`qp/`、`op/` | 场景与物理后端、接触优化、初始化、精化和力测试算子 |
| `data/`、`util/` | 物体、手模板和场景输入，轨迹及坐标变换 |
| `generation.py`、`production/` | 分组配置、GPU 资源检查、worker 调度、恢复和产物核对 |
| `tabletop_protocol.py`、`three_pose_recipe.py` | Tabletop 滑移至六向受力的执行协议，以及三端点 Floating 配方校验 |
| [config/simulation](../../config/simulation) | Hydra 的手型与算子配置、资产清单、分组模板和环境约束 |

从仓库根目录使用已有的 Isaac Sim 镜像环境。镜像安装入口会按项目约束安装所需依赖。

```bash
./scripts/tools/setup_image_environment.sh
./scripts/tools/python.sh -m DexGrasp.simulation.preflight
./scripts/tools/python.sh -m DexGrasp.Evaluation.prediction_eval --help
```

其他环境可通过 `python -m pip install -e '.[simulation]'` 安装同一项目。生成入口为 `dexgrasp-generate`，多样性入口为 `dexgrasp-diversity`。参数和输入示例见 [预测与生成](docs/generation-evaluation.md) 和 [多样性](docs/diversity.md)。

镜像组合使用 MuJoCo/MJWarp 3.12.0 和 Warp 1.19.0+cu12。该组合的混合场景只接受明确的 `noslip_iterations=0`。实际 GPU 接触回归覆盖不同几何、缺少的 geom 槽和单世界重绑定。历史 4090 环境使用 MuJoCo/MJWarp 3.17.0、Warp 1.16.0。已验证的物理范围、硬件与依赖约束分别记录在 [历史验证](docs/generation-evaluation-validation.md) 和 [环境表](../../config/simulation/environments/README.md)。

调用方需提供具有使用许可的 Sharpa XML、网格、模板和物体场景。引擎保留 Dexonomy 的 CC BY-NC 4.0 声明，来源和其他许可证见 [NOTICE](NOTICE.md) 与 [提取清单](SOURCES.json)。
