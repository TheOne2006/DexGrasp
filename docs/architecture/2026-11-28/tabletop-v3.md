# Tabletop V3 · 场景条件三帧生成

Tabletop V3 继承 A1 Middle Pair。宽度 512、八头、八个独立 block，中间一对共享权重重复三次，总共执行十二次。配置启用 `scene_conditioning`，两套独立 MinkUNet 分别把物体和桌面场景编码成 128 个 token。三帧目标为绝对关键点，几何偏置来自 grasp，条件中省去 h32。[结构配置](../../../config/models/loop/A1_middle_pair_scene.json) · [Middle Pair](../2026-11-27/A1_middle_pair.md)

可读的第 45,000 步权重记录八卡 × 125 和 300,000 步预算，已严格加载全部 822 个状态项。数据准备记录给出源桌面场景、划分与正式启动证据。后续续训目录的进度以可读权重或运行记录为准。[45k 权重](../../../../checkpoints/2026-11-28/tabletop_v3_20261128/step_045000.pt) · [数据准备回执](../../../../data/2026-11-28/tabletop_data_v2_20261128_seed42/PREPARATION_STATUS.json) · [训练台账](../experiments.md)
