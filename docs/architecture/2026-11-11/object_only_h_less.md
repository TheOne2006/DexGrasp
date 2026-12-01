# A / C · 单帧目标几何偏置

输入包括 1,024 个物体表面点、单位腕轴方向和当前带噪的 21 个关键点。仅对目标点云做稀疏编码和 FPS，下采样得到 128 个几何 token。

对每个关键点与点云 token，沿腕轴的投影和垂直距离经逐层 MLP 转为 cross-attention logits 偏置。模型省去掌距通道。八层、宽度 512 的主干输出 21×3 关键点速度，FM 积分得到单帧 grasp。

200k 批次中，A 使用 AdamW，C 使用 Muon。

[结构配置](../../../config/train/ablations/object_only_h_less.json)

[A 的第 200,000 步权重](../../../../checkpoints/2026-11-13/recovery_20261113/A_fixed/step_200000.pt) · [C 的第 200,000 步权重](../../../../checkpoints/2026-11-13/recovery_20261113/C_fixed/step_200000.pt)
