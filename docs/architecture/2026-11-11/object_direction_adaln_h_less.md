# B / D · 单帧方向 AdaLN

输入包括 1,024 个物体表面点、单位腕轴方向和当前带噪的 21 个关键点。仅对目标点云做稀疏编码和 FPS，下采样得到 128 个几何 token。

方向经 MLP 嵌入后加入时间条件，调制各层 AdaLN。模型省去掌距通道。八层、宽度 512 的主干输出 21×3 关键点速度，FM 积分得到单帧 grasp。

200k 批次中，B 使用 AdamW，D 使用 Muon。G7 使用 B_fixed 作为冻结主干。

[结构配置](../../../config/train/ablations/object_direction_adaln_h_less.json)

[B 的第 200,000 步权重](../../../../checkpoints/2026-11-13/recovery_20261113/B_fixed/step_200000.pt) · [D 的第 200,000 步权重](../../../../checkpoints/2026-11-13/recovery_20261113/D_fixed/step_200000.pt)
