# 网络 Tabletop 抓姿的原管线回放

本版本替代 PR #8 的独立批处理方案。执行网络抓姿时使用仓库现有的 `physics_input.export_request → prediction_eval → tabletop.protocol.evaluate`。GPU 通过现有 `jobs.run → pid_bootstrap → prediction_worker` 启动。新增的唯一启动脚本是 [evaluate_tabletop.sh](../scripts/tools/evaluate_tabletop.sh)，它只把参数交给现有资源守卫，不转换姿态、不调度候选、不调用底层物理循环。

## 当前判定：v4（v1 规则迁移至 MuJoCo 4.1）

v4 以 v1 提交 `aacd7e57045579727d1fb4b33b79f0a7a5b48170` 的物理脚本为基准，沿用组员 `0123c08` 的 4.1 适配。MuJoCo 与 MJWarp 固定为 **4.1.0**，NVIDIA Warp 固定为 **1.20.0+cu12**；Warp 是独立项目，不使用 MuJoCo 的版本号。预测报告为 `tabletop-noslip0/v4`，原生报告为 `dexonomy-tabletop-slide-fc/v4`，快照与 Slide checkpoint 也分别使用 v4 schema 和目录。历史报告保留原标签，不混合汇总。

v1 保持的规则如下：

- 仍执行 pregrasp → grasp → squeeze → 世界 +Z 抬升 10 cm，沿用原插值、控制频率、物体质量 0.1 kg、摩擦参数和 `noslip_iterations=0`。
- Slide 仅以抬升目标位姿判定，平移严格 <5 cm、旋转严格 <15°。抓握、收紧和抬升途中的手／物体碰桌计入诊断，不直接导致 Slide 失败；不新增初始手碰桌拒绝或离桌后再接触的历史判定。
- 六向分别从同一完整抬升终态恢复，清零外力；不重新 reset、forward 或重复接近。每向施加 mg（g=9.8），保持 10×50 步，以实际抬升终态为参考检查同样的严格位姿阈值。
- 抬升终点的手／物体碰桌，以及任一六向保持期间的碰桌，都令相应方向失败；六向全部通过才成功。接触阈值仍为距离 ≤0 m，正距离 margin 不算接触。

这是用户指定的历史 v1 物理规则。**v4 不是更严格的 Official v1 接触协议，也不是 v2/v3**；v4 结果须独立标注。迁移不手工补偿引擎改变的阻尼或接触行为，因此控制和判定相同也不保证轨迹、成功率逐条相同。

4.1 兼容层复用组员的接触布局、混合模型和溢出检查适配。Tabletop 状态快照用 `xiquat` 代替旧惯性旋转矩阵字段，移除冗余的 GPU Data 初始化；状态身份包含引擎、模型、源码及输入摘要，旧快照不能跨版本复用。`3f8e0da` 的 CPU 并行六向示例属于 DexGraspBench；Tabletop 保留 v1 的逐步接触检查和独立恢复逻辑，CPU 并行仍由现有预测入口按场景调度。

原入口的 grasp 关节限位校验、逐候选异常记录和统计方式继续沿用：不合格输入记为 `invalid_input`，数值异常记为 `simulation_error`，其 `physical_success=null`；候选保留原编号和分母，不补采，也不自动用 CPU 结论覆盖 GPU 结果。存在无效输入或异常时，完整成功率为 `null`。原 GPU worker 先写完整报告，再以退出码 2 表示存在这些状态。`collision_free=null` 表示没有单独验证一般手物穿透或自碰撞。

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
  "python": "/opt/dexgrasp/bin/python",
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
DEXGRASP_PYTHON=/opt/dexgrasp/bin/python \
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

## 迁移验证

软件回归覆盖 v1 的初始／轨迹碰桌语义、抬升终点碰桌拒绝、六向相同完整状态独立恢复、严格位姿阈值、原入口错误分类、CPU 缓存，以及 v4 与历史 v2 报告禁止混合汇总。物理比较须用同一冻结候选、相同后端分别运行旧 v1 与 v4，并同时保留缺测数和逐候选转移；历史 GPU 结果不能充当新的 CPU 基线。

2026-12-11 的 576 条 CPU 配对结果及 MJWarp 验证见 [v4 迁移验证](tabletop-v4-validation.md)。
