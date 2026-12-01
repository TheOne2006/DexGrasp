# DexGrasp 自有代码仓库

- 本目录是 Git/GitHub 根目录。上层是研究工作区，`../reference/` 中每个项目是独立上游仓库，不是本仓库子模块。
- 数据业务称 data、训练称 train，评测包名为 `DexGrasp/Evaluation/`。自有最终评估划分称 `test`，并保留上游 `test.json` 作为官方测试物体清单。`tests/` 仅用于软件单元测试。
- 每种模型架构单独写在 `docs/architecture/YYYY-MM-DD/`，按设计或实验批次日期归类，在架构索引中列出训练别名。数据协议与来源见 `docs/data.md`。目录职责见 `README.md`；参考清单 `config/references.json` 记录来源和接口，不要求固定上游 commit。
- 自有模型训练不依赖 reference；FK/IK 等显式适配器按需使用参考代码。移植代码时保留来源说明及对应版权/许可证文本，业务修改在本仓库落地。
- diversity 算法、GPU 执行和评估入口统一在 `DexGrasp/Evaluation/diversity/` 内维护；仓库外实验脚本仅作历史快照和结果追溯，不作为正式评估的运行依赖。
- 本地实验的临时脚本、机器专用配置、日志、结果、图表和 profiling 产物统一放在 `.local/experiments/<experiment_id>/`，该目录由根 `.gitignore` 整体忽略。历史仓库外数据可保留原路径并在该忽略目录内建立链接；需要版本管理的实验入口按北京时间批次归入 `scripts/YYYY-MM-DD/`，跨批工具归入 `scripts/tools/`。
- 可复用算法、正式 CLI/worker、软件测试和公开配置模板仍纳入版本管理，不得为隐藏实验而忽略整个源码、tests 或 config 目录。提交前核对 `git ls-files -ci --exclude-standard` 和待提交清单；本地实验产物不得用 `git add -f` 强制加入。
- 数据展示板及其服务、展示导出工具放在上层 `../site/`，与本仓库同级，不纳入训练和测试代码仓库。
- 从仓库使用 `../data/` 和 `../checkpoints/` 软链接访问团队盘 `/mnt/dexsimdata/wangtangxinyu/DexGrasp/` 下的同名目录。原始包、用于处理的副本、派生数据和训练数据缓存均写入 `../data/`。若链接失效，先恢复团队盘入口。运行结果使用 `../outputs/YYYY-MM-DD/<子实验>/`，按北京时间的启动日期归档，续训沿用原目录。本地临时工作目录使用上述 `.local/experiments/` 约定。不要将这些大文件提交到 GitHub。
- 训练按实验配置的 save_every 永久保留独立的 `step_XXXXXX.pt` 检查点；2026-11-11 正式四组对照按用户要求每 5,000 个 optimizer step 保存，历史实验保留原间隔，结束时也保留最终版本；`last.pt` 仅作为最新恢复入口。未经用户明确要求，不清理这些历史检查点。
- 不修改其他 EPIC 项目、共享环境或系统设置。没有明确授权时不提交、不推送、不启动正式训练。
- 修改数据或评估接口后运行相关软件测试；不得把 IK 拟合成功当作物理抓取成功。当前训练循环单元测试禁用 optimizer.step。

- 自有数据仅保留 train/test；原 val 合并入 test。训练诊断只读取 train，不使用 test 选 checkpoint。

- 已冻结 A/B/C/D 四个 200k 模型后续六向力汇报采用外层 AGENTS.md 的 pregrasp、squeeze 同时求出条件。运行 scripts/2026-11-19/summarize_solved_force.py 汇总该批数据的条件 GSR、OSR、求解覆盖和分子分母。

- 当前三帧生成评测走 README 的「生成抓取的默认物理评测」和 scripts/2026-11-24/evaluate_generated_grasps.sh。自有留出集默认逐候选无手指角度边界 IK、5 mm 只统计、MuJoCo 3.12.0 DexGraspBench 0.40 秒回放；旧 200k 条件指标限于历史实验。

数据、权重与结果按北京时间的批次日期存入 `data/YYYY-MM-DD/`、`checkpoints/YYYY-MM-DD/` 和 `outputs/YYYY-MM-DD/`。三个目录顶层不创建旧名称软链接。续训沿用批次启动日。
