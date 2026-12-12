# A1 Middle Pair

沿用 A1 的三帧绝对关键点、grasp 几何偏置与三路速度头。八个独立 block，第 4、5 层作为一对共享权重并重复三次，总共执行十二次 block。其余层各执行一次。

[基础结构配置](../../../config/models/loop/A1_middle_pair.json) 未启用深度条件。[Floating S12 AL3](../../../config/train/formal/Final_floating.json) 在此结构上启用参考 H₃₂。[可选条件版本](../2026-12-09/floating-masked.md) 还支持按样本屏蔽腕轴或深度。
