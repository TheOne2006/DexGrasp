# Tabletop V3 · 场景条件三帧生成

Tabletop V3 继承 A1 Middle Pair。宽度 512、八头、八个独立 block，中间一对共享权重重复三次，总共执行十二次。配置启用 `scene_conditioning`，两套独立 MinkUNet 分别把物体和桌面场景编码成 128 个 token。三帧目标为绝对关键点，几何偏置来自 grasp，条件中省去 h32。[结构配置](../../../config/models/loop/A1_middle_pair_scene.json) · [Middle Pair](../2026-11-27/A1_middle_pair.md)

V3 是历史模型名称。当前 [Final Tabletop](../2026-12-02/final-tabletop.md) 共享点云基座。物理回放版本另见 [Tabletop v4](../../tabletop-replay.md)。
