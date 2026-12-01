# Full h-less · 双分支几何偏置

输入包括 1,024 个物体表面点、单位腕轴方向和当前带噪的 21 个关键点。独立的场景编码器再读取 2,048 个场景点。

对每个关键点与点云 token，沿腕轴的投影和垂直距离经逐层 MLP 转为 cross-attention logits 偏置。模型省去掌距通道。八层、宽度 512 的主干输出 21×3 关键点速度，FM 积分得到单帧 grasp。

[结构配置](../../../config/train/ablations/full_h_less.json)
