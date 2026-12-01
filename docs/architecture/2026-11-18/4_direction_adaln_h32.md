# 4_direction_adaln_h32 · 三帧绝对关键点

模型将 pregrasp、grasp、squeeze 各 21 个关键点组成 63 个 token。三帧共享物体点云编码；八层宽度 512 的 Transformer 使用八个注意力头，三个速度头分别预测三帧的 FM 更新。

方向嵌入进入 AdaLN，调制每层特征。 深度条件使用 h32。

三帧都以同一物体中心和 0.2 m 尺度表示，积分到终点后分别反归一化成米制关键点。

[结构配置](../../../config/models/three_stage/4_direction_adaln_h32.json)
