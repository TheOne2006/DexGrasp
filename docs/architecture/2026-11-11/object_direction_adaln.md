# 单帧方向 AdaLN 与掌距

输入包括 1,024 个物体表面点、单位腕轴方向和当前带噪的 21 个关键点。仅对目标点云做稀疏编码和 FPS，下采样得到 128 个几何 token。

方向经 MLP 嵌入后加入时间条件，调制各层 AdaLN。连续掌距也进入 AdaLN。八层、宽度 512 的主干输出 21×3 关键点速度，FM 积分得到单帧 grasp。

[结构配置](../../../config/train/ablations/object_direction_adaln.json)
