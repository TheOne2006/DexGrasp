# 网络 Tabletop 抓姿的原管线回放

本版本替代 PR #8 的独立批处理方案。执行网络抓姿时使用仓库现有的 `physics_input.export_request → prediction_eval → tabletop.protocol.evaluate`。GPU 通过现有 `jobs.run → pid_bootstrap → prediction_worker` 启动。新增的唯一启动脚本是 [evaluate_tabletop.sh](../scripts/tools/evaluate_tabletop.sh)，它只把参数交给现有资源守卫，不转换姿态、不调度候选、不调用底层物理循环。

## 修复内容与边界

此前另一个实验的包装直接调用物理内核，绕过 `candidate_data` 的 grasp 关节限位校验，又加入 GPU 异常后的 CPU 回放。首批 600 条网络候选中有 59 条本应被原入口拒绝，其中 8 条曾在包装结果中记为成功。该问题属于实验包装；它使用 main 的 v2，没有使用 PR #8 的 v3。

本版本不引入 PR #8 的 `prediction_tabletop.py`、`prediction_multigpu.py`、块缓存或对应 worker 改写。网络评估保留 main 的逐候选入口、默认 `batch_size=6`、CPU 多进程／结果缓存，以及原 GPU worker：

- 姿态经过原有坐标、22 关节名称与 grasp 关节限位检查。输入不合格记为 `invalid_input`，保留原编号，不补采。
- 一条候选数值异常记为 `simulation_error`，继续记录其他候选。其 `physical_success=null`，不冒充物理失败或成功。
- GPU 结果不自动用 CPU 重测结果覆盖。需要 CPU 对照时单独运行、单独保存报告。
- 报告保留原候选数量与覆盖率；有无效输入或异常时完整成功率为 `null`。原 `prediction_worker` 先写 `physics.json`，存在这些状态时以 2 退出；资源守卫会报告进程失败。进程退出状态与逐候选物理结果需分别阅读。

保留的物理修正直接位于原 `envs/tabletop/`：v2 已检查初始手碰桌和抬升期间接触，但只在抬升阶段记录物体离桌历史。v3 从初始 pregrasp 贯穿抓握、收紧、抬升，离桌后再次碰桌即失败；手在初始状态或任一阶段碰桌也失败。初始手碰桌在动力学积分前拒绝，`simulation_steps=0`。抬升终点仍接触桌面、六向期间再碰桌仍失败。正距离 contact margin 不当作实际接触，默认阈值仍为距离 ≤0 m。

CPU 与 Warp 均保留逐物理步接触记录，积分终态另用副本查询，避免修改六向恢复状态。原生生成适配器使用同一物理判定，失败不会产出成功抓姿。抬升仍为世界 +Z 10 cm，六向从完整抬升终态独立恢复，外力 mg（g=9.8），每向 10×50 步，平移严格 <5 cm、旋转严格 <15°，`noslip_iterations=0`。本次没有修改外力更新频率、求解器参数、轨迹或 Floating／DexGraspBench 规则，也没有声称修复所有数值不稳定。

预测报告标为 `tabletop-noslip0/v3`，原生报告为 `tabletop-slide-fc/v3`。旧结果不自动改标签，旧 checkpoint 不混用；Final 汇总要求 v3 Tabletop 报告。复算时保留原选样、失败候选和分母。`collision_free=null` 表示未单独验证一般手物穿透或自碰撞，不等同于碰撞自由。

## 输入

复用 [export_request](../DexGrasp/evaluation/physics_input.py)，将现有三帧解码 JSONL 导出为 `dexgrasp-physics/v1` 请求。每条数据保留 `sample_index`、`candidate_index`、`scene_id` 和 `stages.pregrasp/grasp/squeeze` 的 `R/t/q`；提供手 XML、22 个关节名、场景映射与显式坐标变换。`protocol` 必须为 `tabletop`，世界坐标以米和弧度表示，手根为 `official_hand_root`。推荐使用绝对资产路径。单帧 grasp 数据必须另外提供已有 pregrasp/squeeze 控制及其来源，不能假造另外两帧。

已导出的请求可以直接交给原入口：

```bash
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_eval request.json \
  --check-only --output input-check.json
```

`--check-only` 检查请求结构、单位和有限性，不编译手模型，**不代替回放入口的关节限位检查或物理检验**。只能读取可信本地 `.npy` 场景。

## 最小 GPU 启动

准备原资源守卫的 JSON 配置，例如：

```json
{
  "source": "/absolute/path/to/DexGrasp",
  "python": "/opt/isaacsim/bin/python",
  "worker": "prediction_worker.py",
  "prediction_request": "/absolute/path/to/request.json",
  "output_root": "/absolute/path/to/outputs/YYYY-MM-DD/tabletop-native",
  "gpu_uuid": "GPU-实际分配的UUID",
  "locks": [
    "/absolute/path/to/attempt.lock",
    "/tmp/dexgrasp-simulation-GPU-实际分配的UUID.lock",
    "/tmp/dexonomy-GPU-实际分配的UUID.lock"
  ],
  "eval_batch": 6,
  "capture_qp": false,
  "archive_runtime": true,
  "execution_mode": "sequential",
  "blas_threads": 1,
  "case_limit_s": 7200
}
```

填写当前机器的真实路径、分配的 GPU UUID，并预先创建三个锁文件；`source` 与实际导入的仓库须一致，解释器符合 [环境约束](environments.md)。输出日期取批次启动时的北京时间；续跑沿用原目录，使用新的 attempt 名称。启动命令只有：

```bash
DEXGRASP_PYTHON=/opt/isaacsim/bin/python \
  scripts/tools/evaluate_tabletop.sh gpu-config.json --name attempt-01
```

这等价于现有的 `scripts/tools/python.sh -m DexGrasp.data.generation.jobs.run gpu-config.json --name attempt-01`。GPU PID 归属、三把锁、资源余量、超时及源码归档均由原资源守卫负责。报告位于 `<output_root>/runs/attempt-01/data/physics.json`。

四张金山云 GPU 可各自运行一份现有配置和互不重叠的已导出请求，每份配置绑定不同 GPU、独立输出和分配的 CPU 核；仍执行上述原入口。本版本不新增分片器、合并器、批量物理包装或自动 CPU 回退。原入口逐候选执行，不承诺 PR #8 工程包装的吞吐。

## CPU 对照与已有缓存

```bash
out="../outputs/$(TZ=Asia/Shanghai date +%F)/tabletop-native-cpu"
mkdir -p "$out"
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_eval request.json \
  --backend cpu --trusted-scenes --cpu-workers 4 \
  --result-cache "$out/cache" --output "$out/physics.json"
```

进程数受原 CPU 亲和性与 cgroup 配额限制。缓存仍由原 `ReplayCache` 按控制、模型、源码和依赖身份校验；异常结果不缓存。CPU 对照不能与 GPU 报告拼接为一个后端的成功率。

## 验证记录（2026-12-07）

- 原入口回归覆盖真实 MuJoCo 的 22 关节限位：越限输入不进入物理回放；中间候选抛出异常后，后续候选仍执行并保留编号与六向结果；没有 CPU 回退。
- 接触回归覆盖初始零步拒绝、抓握阶段离桌／再接触、终态查询不改变状态、六向独立恢复、原生生成失败不产出，以及实际 Warp 接触内核的 CPU 执行。CI 分别检查 MuJoCo 3.12 和 3.17。
- 对现有网络输出的一个 DGN 物体、六种尺度共 600 条候选，使用原请求、原 CPU CLI 与 MuJoCo 3.12.0，得到 120 成功、421 失败、59 无效输入、0 仿真异常；总数仍为 600，完整成功率为 `null`。135 条通过抬升的候选完成 810 个方向。59 条越限拒绝与此前官方入口核验一致。
- 金山云单张 RTX 5090 使用 5 行启动脚本、原资源守卫和原 `prediction_worker`，对 16 条选定候选完成 GPU 验收（MuJoCo/MJWarp 3.12.0、Warp 1.19.0+cu12）：4 成功、10 失败、2 无效输入、0 仿真异常，完成 42 个方向。全部候选编号保留；报告、归档源码和当前分支的运行源码摘要逐项一致。原 worker 因 2 条无效输入以 2 退出，守卫没有触发资源停止，云任务随后结束；这不是缺失报告或自动回退。
- 此 GPU 子集中候选 12、35、39、61、122 的 CPU 结果为成功、GPU 为失败；两套结果独立保存，未用 CPU 替换 GPU。该子集含已知问题候选和选定的 CPU 成功候选，不能用于估计模型准确率或两后端总体一致率。
- v3 下候选 20、63 先因接触规则失败，未进入此前出现数值异常的后续阶段；不能据此声称底层数值不稳定已修复。
- 这些是入口与接触修正的验收，不是 DGN5k 全量成绩；PR #8 的工程包装提速数字不适用于本版本。
