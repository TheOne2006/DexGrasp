# Tabletop V3 · 场景条件三帧生成

第 40,000 步权重内的 model_config 启用场景条件。主干宽度 512、八头、八个独立 block，中间一对重复三次。三帧目标为绝对关键点，几何偏置来自 grasp，省去 h32。数据准备记录给出了桌面场景来源与验证范围。

[权重元数据](../../../../checkpoints/2026-11-28/tabletop_v3_20261128/step_040000.pt) · [数据准备记录](../../../../data/2026-11-28/tabletop_data_v2_20261128_seed42/PREPARATION_STATUS.json)
