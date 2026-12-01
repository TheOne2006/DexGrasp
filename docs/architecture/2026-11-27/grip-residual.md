# GripPolicy Residual · 握紧残差策略

演员与价值网络读取反馈状态；冻结的 ApproachBC 提供基础动作，演员追加最多 ±0.25 的六路进度修正，最终动作限幅到 [-1,1]。

[策略实现](../../../dexgrasp/train/grip_policy.py)
