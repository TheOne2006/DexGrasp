# 模型架构

按项目设计或实验启动日期归档。A–D 对应单帧 200k 对照，A1–D2 对应三帧联合生成模型。Grip 页描述在给定手姿上学习控制的策略。每页解释输入、输出和结构，实际训练步数、权重或仅有配方的状态在训练台账核对。

[源码与文件职责](source-layout.md) · [训练批次与权重](experiments.md) · [重构验收](validation.md)

## 2026-11-10

- [Full · 双分支条件关键点模型](2026-11-10/full.md)
- [FlowMap · 双时间端点蒸馏](2026-11-10/flowmap.md)

## 2026-11-11

- [Full h-less · 双分支几何偏置](2026-11-11/full_h_less.md)
- [Object-only · 单帧目标几何偏置与掌距](2026-11-11/object_only.md)
- [A / C · 单帧目标几何偏置](2026-11-11/object_only_h_less.md)
- [单帧方向 AdaLN 与掌距](2026-11-11/object_direction_adaln.md)
- [B / D · 单帧方向 AdaLN](2026-11-11/object_direction_adaln_h_less.md)

## 2026-11-18

- [1_geometry · 三帧绝对关键点](2026-11-18/1_geometry.md)
- [2_geometry_h32 · 三帧绝对关键点](2026-11-18/2_geometry_h32.md)
- [3_direction_adaln · 三帧绝对关键点](2026-11-18/3_direction_adaln.md)
- [4_direction_adaln_h32 · 三帧绝对关键点](2026-11-18/4_direction_adaln_h32.md)
- [A1 · 三帧绝对关键点](2026-11-18/A1.md)
- [A2（C2） · 三帧相对位移](2026-11-18/A2.md)
- [B1 · 三帧绝对关键点](2026-11-18/B1.md)
- [B2（C1） · 三帧相对位移](2026-11-18/B2.md)
- [D1 · 三帧相对位移](2026-11-18/D1.md)
- [D2 · 三帧相对位移](2026-11-18/D2.md)
- [G7 · 冻结 grasp 主干与双路残差 FM](2026-11-18/G7.md)
- [G7 对照 · 2 层 × 256 维残差分支](2026-11-18/G7-2x256.md)
- [G7 对照 · 4 层 × 256 维残差分支](2026-11-18/G7-4x256.md)

## 2026-11-27

- [A1 Loop](2026-11-27/A1.md)
- [A1 Middle Pair](2026-11-27/A1_middle_pair.md) · [Floating S12 AL3 200K 预训练](experiments.md#2026-12-11--floating-s12-al3-200k) · [四卡配方](../../config/train/formal/Final_floating.json) · [历史 S10 J2](../../config/train/formal/Final_floating_20261210_s10_j2.json)
- [ApproachBC · 接近轨迹模仿](2026-11-27/approach-bc.md)
- [GripPolicy Direct · 直接握紧策略](2026-11-27/grip-direct.md)
- [GripPolicy Residual · 握紧残差策略](2026-11-27/grip-residual.md)
- [GripOptions · 离散收紧选择器](2026-11-27/grip-options.md)

## 2026-11-28

- [Tabletop V3 · 场景条件三帧生成](2026-11-28/tabletop-v3.md)

## 2026-12-02

- [Final Tabletop · 共享点云基座与交替场景注意力](2026-12-02/final-tabletop.md)

## 2026-12-09

- [Floating 全量 200k 接续 · 可选腕轴与参考深度](2026-12-09/floating-masked.md)
