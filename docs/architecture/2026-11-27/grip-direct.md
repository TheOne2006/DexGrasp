# GripPolicy Direct · 直接握紧策略

演员和价值网络各用两层 128 维 tanh 隐层。演员从状态生成六维高斯动作，经 tanh 调整腕与五指进度，价值网络输出标量。训练使用六向物理回报。

[策略实现](../../../dexgrasp/train/grip_policy.py)
