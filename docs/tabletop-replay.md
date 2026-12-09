# 网络 Tabletop 抓姿的原管线回放

本版本替代 PR #8 的独立批处理方案。执行网络抓姿时使用仓库现有的 `physics_input.export_request → prediction_eval → tabletop.protocol.evaluate`。GPU 通过现有 `jobs.run → pid_bootstrap → prediction_worker` 启动。新增的唯一启动脚本是 [evaluate_tabletop.sh](../scripts/tools/evaluate_tabletop.sh)，它只把参数交给现有资源守卫，不转换姿态、不调度候选、不调用底层物理循环。

## 当前判定：v2（2026-12-09 回退）

本次按要求撤回 PR #9 的 v3 物理修改。`envs/tabletop/` 的四个模块、`prediction_eval.py` 和 `final_conditions.py` 已恢复到 v3 提交前 `eaa78d7` 的内容；最小启动脚本继续调用原入口。预测报告恢复为 `tabletop-noslip0/v2`，原生报告恢复为 `tabletop-slide-fc/v2`，Slide checkpoint 恢复使用 v2 目录，Final 汇总接受 v2 Tabletop 报告。

v2 的接触规则如下：

- 初始 pregrasp 手碰桌或穿桌，在第一步动力学积分前判失败；抓握、收紧、抬升或六向期间手碰桌也失败。
- 物体离桌后再接触的历史只在抬升阶段跟踪；抓握、收紧阶段没有 v3 新增的全程离桌历史判定。
- 抬升阶段离桌后再碰桌、抬升终点仍接触桌面、六向保持期间碰桌均失败。默认接触阈值仍为距离 ≤0 m，正距离 contact margin 不算实际接触。
- 抬升仍为世界 +Z 10 cm，六向从完整抬升终态独立恢复，外力 mg（g=9.8），每向 10×50 步，平移严格 <5 cm、旋转严格 <15°，`noslip_iterations=0`。

原入口的 grasp 关节限位校验、逐候选异常记录和统计方式继续沿用：不合格输入记为 `invalid_input`，数值异常记为 `simulation_error`，其 `physical_success=null`；候选保留原编号和分母，不补采，也不自动用 CPU 结论覆盖 GPU 结果。存在无效输入或异常时，完整成功率为 `null`。原 GPU worker 先写完整报告，再以退出码 2 表示存在这些状态。

回退不改变历史 v3 结果或缓存的标签。此前 v3 的 600 条 CPU 和 16 条 GPU 验收记录不能作为当前 v2 的结果；需要 v2 指标时重新使用原输入回放。`collision_free=null` 仍表示没有单独验证一般手物穿透或自碰撞。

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

## 回退验证

上述六个运行模块已与 `eaa78d7` 逐文件核对一致。原入口、v2 接触、CPU 缓存、Final 汇总和请求导出的 19 项软件回归，在 MuJoCo 3.12、3.17 环境均通过；最小启动脚本也通过 Bash 语法检查。删除 v3 专用接触内核、全程接触及生成断言，保留原入口校验回归。该次回退使用 3.12 和 3.17；当前 CI 验证 4.1.0。

本次只恢复 v2 协议，不重跑网络生成或完整物理批次。历史 v3 的实现和验收记录可在 [PR #9 的提交](https://github.com/TheOne2006/DexGrasp/tree/362e947d40e9a68c894c501317917d017162af32) 查看。
