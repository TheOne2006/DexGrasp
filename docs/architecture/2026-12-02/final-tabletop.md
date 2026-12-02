# Final Tabletop · 共享点云基座与交替场景注意力

Final Tabletop 以物体中心为原点，将 1,024 个物体点和 2,048 个场景点拼在同一坐标系中，物体点的目标标记为 1，场景点沿用输入的目标掩码。同一 MinkUNet14 只对联合体素图执行一次前向。物体和场景各自在原点集上做 FPS，从共享稀疏特征图各取 128 个 token，保留各自的中心位置与交叉注意力参数。

A1 Middle Pair 的执行顺序为 B1、B2、B3、B4、B5、B4、B5、B4、B5、B6、B7、B8。物体交叉注意力执行 12 次。场景交叉注意力在第 2、4、6、8、10、12 次 block 前向中执行，共 6 次。H₃₂ 经标量 MLP 加入时间条件，由 AdaLN 调制各 block。D 为给定腕轴，在物体与场景的交叉注意力中提供方向几何偏置。输出为 pregrasp、grasp、squeeze 各 21 个绝对关键点。[模型配置](../../../config/models/loop/Final_tabletop.json)

在相同的 128 条 tabletop train 样本上，按一次条件编码和一次 FM 速度预测统计，历史双基座的 H₃₂ 开启版为 13.86 GFLOPs/样本，新模型为 12.00 GFLOPs/样本。参数量分别为 91,669,321 和 72,354,121。FLOPs 按稀疏邻接中的卷积、线性层和注意力矩阵乘法计，1 MAC = 2 FLOPs。[同输入对照](../../../../outputs/2026-12-02/tabletop_training_speed/flops.json)
