# 三帧联合生成

pregrasp、grasp、squeeze 各有 21 个关键点，合计 63 个 token。三帧共享物体编码，八层、宽度 512 的 Transformer 使用八个注意力头，三个速度头分别预测三帧的 FM 更新。

绝对坐标模型对三帧使用相同的物体中心和 0.2 m 尺度。相对位移模型的目标依次为 `pregrasp − grasp`、`grasp`、`squeeze − grasp`，积分后把两端位移加回同一 grasp。几何偏置组使用当前带噪 grasp 与物体 token 的相对几何，在三帧间复用偏置。

| 配置与别名 | 目标 | 方向条件 | 参考 H₃₂ |
| --- | --- | --- | --- |
| [A1](../../../config/models/paired/A1.json) | 绝对坐标 | 几何偏置 | 无 |
| [A2（C2）](../../../config/models/paired/A2.json) | 相对位移 | 几何偏置 | 无 |
| [B1](../../../config/models/paired/B1.json) | 绝对坐标 | AdaLN | 无 |
| [B2（C1）](../../../config/models/paired/B2.json) | 相对位移 | AdaLN | 无 |
| [D1](../../../config/models/paired/D1.json) | 相对位移 | AdaLN | 有 |
| [D2](../../../config/models/paired/D2.json) | 相对位移 | 几何偏置 | 有 |

C1 与 B2、C2 与 A2 分别共用配置和权重。六个模型均完成 300K 更新。历史权重状态见[训练台账](../experiments.md)。

## 早期绝对坐标配方

早期几何偏置按各帧的带噪关键点分别计算。四个编号标识配方，正式训练别名见上表。

| 方向条件 | 省去深度 | 输入 H₃₂ |
| --- | --- | --- |
| 几何偏置 | [1_geometry](../../../config/models/three_stage/1_geometry.json) | [2_geometry_h32](../../../config/models/three_stage/2_geometry_h32.json) |
| AdaLN | [3_direction_adaln](../../../config/models/three_stage/3_direction_adaln.json) | [4_direction_adaln_h32](../../../config/models/three_stage/4_direction_adaln_h32.json) |
