# Full · 双分支条件关键点模型

Full 从独立的目标与场景点云、指定的腕轴方向和连续掌距生成 grasp 的 21 个关键点。方向约束绕轴仍有一个自由度，运动学与物理可执行性分别由解码与回放测量。训练时使用完整 mesh 的表面积采样。[数据协议](../../data.md)

## 编码与条件

两个独立的 MinkUNet14 分别接收 1,024 个目标点与 2,048 个场景点。前者使用常数 1 作标记，后者使用逐点目标 mask。体素特征恢复到原点顺序后，两路各做 128 点 FPS，投影到 512 维并加入位置嵌入。当前关键点坐标嵌入与 21 个点的身份嵌入相加，构成查询。[几何编码](../../../DexGrasp/models/shared/geometry_encoder.py)

八个独立 Transformer block 各含八头自注意力、目标 cross-attention、场景 cross-attention、宽度 2,048 的 FFN。每个子层独立做 AdaLN 调制和门控残差。全局条件来自时间嵌入与 `palm_gap / hand_reference_length` 的嵌入。对每个关键点 x 与点云 token 中心 p，以单位腕轴 d 计算轴向位移 `s=(p−x)·d` 和径向距离 `ρ=||p−x−sd||`。每层每分支都有独立的 MLP，把二者变成八个注意力头的 logits 偏置。[关键点网络](../../../DexGrasp/models/keypoint_flow/model.py) · [条件与注意力](../../../DexGrasp/models/shared/)

FM 在噪声和目标的线性插值上拟合常速目标，以 Euler 步生成关键点。FlowMap 学生在同一冻结 FM 教师轨迹上拟合两个时间点的端点映射，以一次或串联数次区间调用生成目标。评估模式可复用同一批条件和交叉注意力的 K/V 投影。[FlowMap 模型页](flowmap.md) · [采样实现](../../../DexGrasp/inference/sampling.py)

六种单帧配方的场景、腕轴与掌距对照见[单帧条件对照](../2026-11-11/single-frame.md)。
