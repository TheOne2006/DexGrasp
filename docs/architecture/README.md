# 模型架构

当前 Floating 使用 [A1 Middle Pair](2026-11-27/A1_middle_pair.md) 的 [S12 AL3 200K 配方](../../config/train/formal/Final_floating.json)。Tabletop 使用[共享点云基座](2026-12-02/final-tabletop.md)。以下按设计或实验启动日期归档。

[源码导览](source-layout.md) · [训练台账与权重状态](experiments.md)

## 2026-11-10

- [Full · 双分支条件关键点模型](2026-11-10/full.md)
- [FlowMap · 双时间端点蒸馏](2026-11-10/flowmap.md)

## 2026-11-11

- [单帧条件对照](2026-11-11/single-frame.md) · Full h-less、Object-only、方向 AdaLN、A / C、B / D

## 2026-11-18

- [联合三帧 FM](2026-11-18/paired.md) · A1、A2（C2）、B1、B2（C1）、D1、D2
- [早期绝对坐标配方](2026-11-18/paired.md#早期绝对坐标配方) · 1_geometry、2_geometry_h32、3_direction_adaln、4_direction_adaln_h32
- [G7 冻结主干与双路残差 FM](2026-11-18/G7.md) · 4×320 主配置与 2×256、4×256 对照

## 2026-11-27

- [A1 Loop](2026-11-27/A1.md)
- [A1 Middle Pair](2026-11-27/A1_middle_pair.md) · [Floating S12 AL3 200K 预训练](experiments.md#2026-12-11--floating-s12-al3-200k)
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

## 2026-12-12

- [Tabletop J2 1024 · 可选纯环境点云与 Floating 权重迁移](2026-12-12/tabletop-j2.md)

## 2026-12-13

- [Clutter AL3 · 场景逐样本开关与三帧联合微调](2026-12-13/clutter-al3.md)
