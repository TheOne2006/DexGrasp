# Clutter Clear60

用同一组内部布局、同一 G2 生成器与 E2 对候选的排序，对比 Random、Visibility、E2-Max 和 E2-Mean10 四种连续清台策略。每条策略从同一初态独立执行，按原物体数 N 最多尝试 3N 次。

## 运行依赖

需要 Python、NumPy、SciPy、PyTorch、MinkowskiEngine、h5py、MuJoCo 4.1.0、C++17 编译器和 G2/E2 所需 CUDA 环境。

公开仓库已有 Clutter 的容器、网格、回放封装、采样函数和可见率投影代码。还需用户从原评测工程提供与 G2/E2 兼容的运行源码目录，以下为外部接口及必要文件。

- 原 G2 AL3 60000 步 checkpoint，模型使用目标点云和纯环境点云，无 d/h。
- E2 epoch 16 / step 20544 权重，原 `infer27.py` 提供 `load(weight, device)` 与 `score(model, object_points, scene_points, raw)`，返回 `[B,100]` 的固定抓取成功概率。还需原分数验收 fixture，字段为 object_points、scene_points、raw、scores、order。
- 原 G2 评测运行源码，包含兼容的 DexGrasp 模型、`DexGrasp/evaluation/tiny_ik_nodh.py`、`scripts/2026-12-13/al3/solve_c.py`、Clutter 的 `replay_c.cpp`、`torque_audit.h` 及原 Clutter 运行脚本。后两份 native 源文件的原 SHA256 分别为 `c6c99972f2a8a4579b72773968e06cafd37a76747c9f89238ee6465722caac82` 和 `31e679915d40f4f81bd7d89dad90c0e1c295d2093438cb8d6b220896c8d89f3f`。
- Clutter-v2 的数据目录，含 assets、hand、scenes 和 shards。冻结名单为 JSON 数组，元素包含 scene_id、recipe、n、assets（原 slot 顺序的资产 ID）。只使用内部布局。

源仓库的 G2/E2 专用实现、权重、fixture 和实际场景名单需要另行取得。配置示例列出原模型的 SHA256。当前公开分支只提供本次 Clear60 基线及其依赖入口。

## 构建与运行

从本目录复制 `config.example.json`，填写数据、外部运行源码、模型、fixture、GPU 名单和输出路径。相对路径以配置文件所在目录为准。需要先构建三份 native 库，第二个参数为原 G2 运行源码中的 Clutter 脚本目录。

```bash
bash build.sh python /path/to/runtime/scripts/2026-12-13/clutter /path/to/native
python run.py --config clear60.json --check
python run.py --config clear60.json
python summarize.py --output /path/to/results > summary.json
```

`--check` 核对配置与必要文件，检查模型和 E2 fixture 的 SHA256。执行时对 E2 的原分数和稳定排序进行 CUDA fixture 验收。先跑每个布局类型的首场四策略，再完成剩余冻结列表。使用显式可用 GPU 与 CPU worker 数，在使用方安排的资源窗口执行。

输出根中每个 `scene_id/arm` 保存逐步结果，配置和索引在 `.clear60/` 下。恢复使用同一配置和输出根。已完成场次直接读取 DONE，已提交的逐步结果通过 before/after 状态核对并恢复；已有完整输入但还未产生轨迹时可复用输入。若中途只落盘部分轨迹或 after 状态，原基线会停止该恢复，保留该目录供人工检查。改变配置、依赖摘要或名单时使用新的输出目录。

## 策略和物理

- 每步按 active mask 和当前物体位姿重新采样 1024 个目标点与 1024 个纯环境点，使用原 slot、历史 seed 公式和 100 个候选，G2 采样 20 步。Random 均匀选一个活动 slot，Visibility 选可见率最大者。E2-Max、E2-Mean10 对全部活动 slot 排序，分别使用该 slot 的最大概率与前十均值，平分时较小原 slot 优先。
- 每步对所选 slot 的 E2 最高分原候选求三帧 IK 并执行。控制为目标物体系的位置（米）、wxyz 及 22 个手关节角（弧度）。一个成功的实际移出按该原 slot 登记，错抓单件仍记成功，多抓失败，掉出另计。上一尝试的失败或成功均从其稳定后状态延续。
- 原容器几何和厚度来自输入 scene（Clear60 的原厚度为 4、6、8 或 10 mm），保持 MuJoCo 4.1.0、4 ms、Sharpa C 力矩与机械限位配置，关闭 speculative 接触并沿用原安全阈值。提起判据为原抓紧相对位姿、接触、滑移、抬升和净空检查。本基线存在夹持后接触/滑移失败和最多 13 个 settling window 的稳定超时。异常保留前缀，回到原状态并标 UNKNOWN 后终止该臂。
- GSR 使用成功次数除以已执行尝试数，UNKNOWN 保留在分母，后续未执行名额不补失败。移出率以原 N 为分母，全清率以确认全部成功移出的场数为分子。以 N、ceil(1.5N)、2N、3N 截取已执行前缀。

## 轨迹格式

每次尝试的 `before.npz`、`after.npz`、`input.npz`、`info.json` 和可用的 `trace.npz` 保留原 slot 和实际控制。轨迹 `qpos[F,29+7N]` 为实际世界坐标状态，`time_s[F]` 为同场累计仿真秒，`active[F,N]`、`hand_active[F]` 控制显隐，`phase[F]` 与 `command[F,29]` 记录动作及驱动目标。Phase 0 进场闭合提起，1 开手，2 撤离，3 落稳。读取实际 qpos 播放，并按帧处理同一时间的显隐变化，未知状态保留实际记录前缀。

## 验证

```bash
# 从仓库根执行
python -m unittest discover -s tests/evaluation -p test_clutter_clear.py -v
```

本次整理采用原 Clear60 连续物理和策略代码。CPU 清洁构建与原控制轨迹和统计回读用于代码变更验证；完整 GPU/物理复测需使用原冻结名单和指定的外部模型依赖。
