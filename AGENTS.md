# DexGrasp 自有代码仓库

## 代码与文档

- 本目录是 Git/GitHub 根目录。Python 导入根为 `DexGrasp`。`data` 组织样本，`train` 负责训练，`envs` 提供环境，`evaluation` 负责指标，`rl` 管理控制策略。业务评测称 `test`，自有划分命名为 `train`、`test`，`tests/` 只放软件测试。上游 `test.json` 保留原名。
- 每种模型架构按设计或实验启动日期归入 `docs/architecture/YYYY-MM-DD/`，在架构索引登记训练别名，在训练台账列出运行证据。数据协议见 `docs/data.md`，目录职责见 `docs/architecture/source-layout.md`。
- 自有模型训练独立于 `../reference/`。上游项目有各自的 Git 历史，研究参考项目的接口在 `config/references.json` 登记。移植代码时在 `licenses/sources.json` 记录来源、保留版权与许可，在本仓库实施业务修改。多样性正式实现及其标定资源位于 `DexGrasp/evaluation/diversity/`。
- 数据展示板、服务及其导出工具放在同级 `../site/`。日期脚本放在 `scripts/YYYY-MM-DD/`，跨批工具放在 `scripts/tools/`。公开配置、正式 CLI/worker 与软件测试纳入版本管理。

## 数据与运行

训练诊断只读 train，test 仅用于最终评测。Dexonomy 官方测试物体不得用作训练抓取目标，背景可重合，按 ID 和网格核查。核对实验归属、数据版本及评测分母。未经明确授权不跨云调度 GPU、传输数据、预取权重或启动正式训练。

本库嵌在研究工作区中。做数据、训练、评测或展示前，读[外层工作区](../AGENTS.md)中相应任务的规则，包括批次预算、故障恢复、评测机限定与条件指标。若是独立克隆，先定位对应研究工作区。

- 四张 RTX 5090 的 Floating A1 Middle Pair 三帧 FM 固定采用 S12 AL3，启用参考 H₃₂，每卡 1,200、累积 1、全局 batch 4,800，正式实验固定 200,000 个优化器更新步。学习率前 5,000 步从 4×10⁻⁵ 线性升至 2×10⁻⁴，再沿 300,000 步 cosine 日程衰减，完整条件预训练在 200,000 步停止。保留 `lr_horizon_steps=300000`。新建批次从标准配方复制，填写对应的数据、手型、输出与权重路径。[Floating 标准配方](config/train/formal/Final_floating.json) · [Tabletop 四卡配方](config/train/formal/Final_tabletop.json)

- 通过 `../data/` 和 `../checkpoints/` 软链接访问团队盘。原始包、工作副本、训练表和缓存写到数据入口。链接失效时先恢复挂载与软链接。
- 正式数据、权重和结果分别落在 `../data/YYYY-MM-DD/`、`../checkpoints/YYYY-MM-DD/`、`../outputs/YYYY-MM-DD/`。日期取批次启动时的北京时间，续训沿用原目录。三个入口的顶层只按日期组织。
- 机器专用配置、临时脚本和中间 profiling 产物放在 Git 忽略的 `.local/experiments/<experiment_id>/`。提交前用 `git ls-files -ci --exclude-standard` 和待提交清单核对忽略范围。团队数据、实验输出、权重和临时材料留在版本管理之外。
- 新训练遵从外层工作区的显存、样本预算与数值恢复约定。每批记录代码、配置、数据划分和评价协议。训练诊断只读 train，test 用于最终评估。沿用每个正式运行的 `save_every` 永久保留独立权重及最终版本，2026-11-11 四组对照的保存间隔为 5,000 步，`last.pt` 用作最近的恢复入口。历史权重的清理须获用户明确授权。
- 修改数据或评测接口后运行相应软件回归。训练循环单元测试禁用 `optimizer.step`。未经明确授权不提交、不推送、不启动正式训练。不修改其他 EPIC 项目、共享环境或系统配置。

## 评测

- 物理运行默认使用 v4 栈（MuJoCo/MJWarp 4.1.0、Warp 1.20.0+cu12）。Tabletop 默认 `tabletop-noslip0/v4`，保留历史 v1 接触规则；Floating、DexGraspBench 保留各自协议。不得把 v4 Tabletop 报告标为严格 Official v1。解释器选择及版本检查见[环境说明](docs/environments.md)；物理 worker 保留检查路径和独立回执，GPU 仍经过原资源 guard。

- 三帧生成评测使用 README 的[默认物理评测](README.md#生成抓取的默认物理评测)。自有留出集按方案 C 做预抓和抓取有界 IK、收紧无界 IK，保留机械限位并限制执行器力矩，5 mm 拟合率单列。MuJoCo 4.1.0 的 DexGraspBench 接近和收紧各 0.40 秒，逐候选保留六向物理结果。
- 历史 A/B/C/D 四个 200k 单帧模型按[条件 GSR 和 OSR](docs/evaluation.md#2026-11-11-单帧-abcd-的条件指标)汇总。使用 `scripts/2026-11-19/summarize_solved_force.py` 汇总同次求出 pregrasp 与有效 squeeze 的候选、分子、分母与覆盖率。
