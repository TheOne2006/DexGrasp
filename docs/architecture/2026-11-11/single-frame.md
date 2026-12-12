# 单帧条件对照

单帧 FM 以 1,024 个物体点、单位腕轴和 21 个带噪关键点为输入。稀疏编码与 FPS 产生 128 个物体 token，双分支模型另编码 2,048 个场景点。八层、宽度 512 的主干输出 21×3 关键点速度，积分得到 grasp。

几何偏置将沿腕轴的投影和垂直距离映射为交叉注意力偏置。方向 AdaLN 将腕轴嵌入加入时间条件。启用掌距时，标量嵌入也参与 AdaLN 调制。

| 点云与方向条件 | 含掌距 | 省去掌距 |
| --- | --- | --- |
| 物体和场景，几何偏置 | [Full](../2026-11-10/full.md) | [Full h-less](../../../config/train/ablations/full_h_less.json) |
| 仅物体，几何偏置 | [Object-only](../../../config/train/ablations/object_only.json) | [A / C](../../../config/train/ablations/object_only_h_less.json) |
| 仅物体，方向 AdaLN | [Object direction AdaLN](../../../config/train/ablations/object_direction_adaln.json) | [B / D](../../../config/train/ablations/object_direction_adaln_h_less.json) |

A、B 使用 AdamW，C、D 使用 Muon 和配套 AdamW 参数组。[G7](../2026-11-18/G7.md) 冻结 B_fixed 主干。后续 C_h32 使用带掌距的 Object-only 结构，把掌面距离接入 `palm_gap`。参见[数据定义](../../data.md)与[训练台账](../experiments.md)。
