# DexGrasp

物理运行默认使用 MuJoCo/MJWarp 4.1.0；Tabletop 采用保留历史 v1 规则的 v4。普通入口按本机 `.local/python` 选择已检查环境。[环境与调用](docs/environments.md) · [Tabletop v4](docs/tabletop-replay.md)


DexGrasp 根据物体点云和指定腕轴方向生成 Sharpa 灵巧手的 21 个关键点。单帧模型输出 grasp，三帧模型联合输出 pregrasp、grasp、squeeze。关键点经掌部刚体配准和手指 IK 转成手姿，再交给物理环境回放。训练过的架构、数据批次与可读权重见[模型索引](docs/architecture/README.md)和[训练台账](docs/architecture/experiments.md)。

## Floating 预训练更新 · AL3 200K

Floating 三帧 FM 的最终训练包采用 **S12 AL3**。冻结的 200K 权重接收物体点云、腕轴方向和参考 H₃₂。四张 RTX 5090 上，第 101–240 步的完整训练吞吐为 **17,792 条/秒**，是同数据 raw 的 **3.07 倍**。在覆盖至 200K 的共同训练窗口中，AL3 比 J2 快 35.3%。[测速方法和运行记录](docs/architecture/experiments.md#2026-12-11--floating-s12-al3-200k)

团队盘的 `../checkpoints/2026-12-12/floating_s12_al3_200k_release/floating-s12-al3-200k.tar.gz` 含源码、配方和原始永久权重。解压到空目录后进入其中的 `DexGrasp/`。Git 用户可直接使用团队盘的权重入口。训练数据另从 `../data/` 读取。

```bash
sha256sum -c config/pretrained/floating_al3_200k.sha256
export CHECKPOINT=../checkpoints/2026-12-11/floating_s12_kernel_AL3Fresh/step_200000.pt
```

[下方推理示例](#从点云生成抓姿)使用这个 `CHECKPOINT`。AL3 的 NPZ 需要 `object_points[B,1024,3]`、`grasp_direction_cmd[B,3]`、`h32[B,1]`，长度单位为米。后续掩码续训权重另行管理。

## 运行入口

以下命令从本仓库根目录执行。`scripts/tools/python.sh` 默认使用 `/opt/dexgrasp/bin/python`，也可通过 `DEXGRASP_PYTHON` 选择项目解释器。生成模型需要与 PyTorch、CUDA 匹配的 MinkowskiEngine。物理评测与 RL 使用同一套物理依赖。[环境与依赖](docs/environments.md)

```bash
scripts/tools/python.sh -m DexGrasp --help
scripts/tools/python.sh -m DexGrasp plan --config config/train/formal/Final_floating.json
```

[四卡默认配方](config/train/formal/Final_floating.json)从 seed 42 随机初始化 A1 Middle Pair，每卡 1,200、累积 1、全局 batch 4,800。完整条件预训练在 200,000 次更新时结束，沿用原实验的 300,000 步学习率曲线。实测环境为 RTX 5090、PyTorch 2.11.0+cu128、MinkowskiEngine、Triton 3.6.0、`spconv-cu126==2.3.8` 和 `cumm-cu126==0.8.2`。

新开训练时，在同一配置目录复制配方，填写本批数据、手型、输出和权重路径，用 `RUN_CONFIG` 指向副本，并将 `CUDA_VISIBLE_DEVICES` 设置为分配的四张卡。`plan` 可核对数据、手型标定和模型结构。原训练机的 NCCL 设置见[训练台账](docs/architecture/experiments.md#2026-12-11--floating-s12-al3-200k)。

```bash
# 四卡 Floating FM
scripts/tools/train_hpc.sh --config "$RUN_CONFIG" --execution-profile AL3

# 单卡实验使用该实验自己的单卡配方
scripts/tools/python.sh -m DexGrasp train --config "$SINGLE_GPU_CONFIG" --execute
```

同一实验恢复时，在原命令末尾加 `--resume /absolute/path/to/last.pt`。新实验从既有权重初始化则通过配置选择 `pretrained_weights` 并填写 `initial_checkpoint`，优化器、步数和采样游标重新开始。FlowMap 的 `teacher_checkpoint` 应指向相同模型结构、数据划分和手标定的 FM 教师。[训练实现](DexGrasp/train/) · [模型与数据配方](config/)

## 从点云生成抓姿

`predict` 接受米制 `object_points[B,1024,3]`。`grasp_direction_cmd[B,3]` 表示同坐标系中的腕轴方向。其余字段由 checkpoint 决定，见 `model.cfg.condition_keys`。场景模型还需同一坐标系内的 `scene_points[B,2048,3]` 与 `scene_mask[B,2048]`。三帧结果按 pregrasp、grasp、squeeze 排列，形状为 `[B, candidates, 3, 21, 3]`，与输入使用相同坐标系和长度单位。以下示例通过环境变量传入权重和按上述字段保存的原始点云 NPZ。

```python
import os
import numpy as np

from DexGrasp.inference import predict
from DexGrasp.models import load_model

model, _ = load_model(os.environ["CHECKPOINT"], device="cuda:0")
with np.load(os.environ["CONDITION_NPZ"]) as condition:
    keypoints = predict(model, condition, candidates=10, steps=20)
print(tuple(keypoints.shape))
```

已有标注 HDF5 数据集可用 `python -m DexGrasp sample` 按划分生成候选，再用 `decode` 写出逐帧手姿和拟合误差，`test` 汇总运动学指标。[推理实现](DexGrasp/inference/) · [输入与手坐标](docs/data.md)

## 生成抓取的默认物理评测

三帧留出集默认采用逐候选无手指角度边界 IK，再用 MuJoCo 4.1.0 执行 DexGraspBench 浮空六向回放。接近和收紧各 0.40 秒。每帧最大关键点误差 ≤5 mm 单独统计，所有三帧有限的候选进入回放。历史 200k 单帧模型另用同次求出 pregrasp 与有效 squeeze 的条件指标。[评测协议、分母与运行示例](docs/evaluation.md)

| 任务 | 入口 |
| --- | --- |
| 核对格式、划分与标定 | [数据协议](docs/data.md) |
| 查找模型、添加条件或接入模型族 | [源码导览](docs/architecture/source-layout.md) |
| Floating / Tabletop 场景生成与预测回放 | [环境运行说明](docs/environments.md) · [物理评测](docs/evaluation.md) |
| 对比抓姿多样性 | [多样性定义与运行方法](docs/diversity.md) |
| 训练和回放握紧控制器 | [RL 运行说明](docs/rl.md) |
| 运行软件回归 | `scripts/tools/python.sh -m unittest discover -s tests -v`。[测试目录](tests/) |
| 复核已公布的实验结果 | [训练与权重](docs/architecture/experiments.md) · [真实 checkpoint、吞吐与回放对照](docs/architecture/validation.md) |

团队盘的 `../data/`、`../checkpoints/` 和工作区 `../outputs/` 均按实验启动的北京时间 `YYYY-MM-DD/<实验名>/` 组织，续训沿用原批次。仓库中的 `scripts/YYYY-MM-DD/` 保存批次入口，`scripts/tools/` 提供通用工具。独立上游源码在同级 `../reference/`，展示板在同级 `../site/`。定位历史命令与性能明细可查[重构前的完整说明](https://github.com/TheOne2006/DexGrasp/blob/8db17f8124e48468efbf8caa8d32032c1b401f2c/README.md)。

### Floating F1 production

Copy `config/data/generation/floating_f1.json` and bind the roster, asset catalog,
native Sharpa recipe, hand, checkpoint, and shared GPU UUID lock directory to
the installation. Supply SHA-256 digests for the bound files. One train
object/scale owns 200 deterministic candidate IDs. Use the same output directory
and source version to resume an interrupted job.

```sh
python -m DexGrasp.data.generation floating check config.json
python -m DexGrasp.data.generation floating run config.json --output runs/f1
python -m DexGrasp.data.generation floating resume config.json --output runs/f1
python -m DexGrasp.data.generation floating eval config.json --source runs/f1 --output runs/replay
```

Each scene file stores the initialization outcome, native control endpoints,
six direction results, and score. A missing direction yields an unknown score.
`partial.json` indexes scene quarantines and pending CPU replay inputs.
`device-failures/` records disabled workers. If the remaining workers cannot
finish the roster, inspect `alarm.json` and its guard receipts before restarting.
