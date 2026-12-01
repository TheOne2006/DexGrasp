# Object-only · 单帧目标几何偏置与掌距

输入包括 1,024 个物体表面点、单位腕轴方向和当前带噪的 21 个关键点。仅对目标点云做稀疏编码和 FPS，下采样得到 128 个几何 token。

对每个关键点与点云 token，沿腕轴的投影和垂直距离经逐层 MLP 转为 cross-attention logits 偏置。连续掌距也进入 AdaLN。八层、宽度 512 的主干输出 21×3 关键点速度，FM 积分得到单帧 grasp。

C_h32 深度实验沿用此结构，额外提供连续掌距，训练与采样按该实验的标定解释深度。

[结构配置](../../../config/train/ablations/object_only.json)
