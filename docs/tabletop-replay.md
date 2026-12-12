# Tabletop 预测回放

[预测评测入口](../DexGrasp/evaluation/prediction_eval.py) 调用 [Tabletop 物理协议](../DexGrasp/envs/tabletop/protocol.py)。预测报告使用 `tabletop-noslip0/v4`，原生报告使用 `dexonomy-tabletop-slide-fc/v4`。两者运行于 MuJoCo/MJWarp 4.1.0 和 Warp 1.20.0+cu12。跨版本运行时使用新目录和新缓存。

## v4 判定

v4 沿用[历史 v1 脚本](https://github.com/TheOne2006/DexGrasp/tree/aacd7e57045579727d1fb4b33b79f0a7a5b48170/DexGrasp/envs/tabletop)的接触规则。严格 Official v1 还要求拒绝初始手碰桌、检查全过程手碰桌和离桌后再接触。两种结果须分别标注。

1. 按 pregrasp、grasp、squeeze 顺序执行，沿世界 +Z 抬升 10 cm。物体质量 0.1 kg，`noslip_iterations=0`。
2. Slide 以目标位姿为参考，要求平移严格小于 5 cm、旋转严格小于 15°。过程中的手或物体碰桌只记录为诊断。
3. 从同一完整抬升终态分别恢复六次，每向施加 mg（g=9.8），保持 10×50 步。以实际抬升终态为参考，逐次检查相同的位姿阈值。
4. 抬升终点或保持期间手或物体碰桌，相关方向失败。距离 ≤0 m 计为接触。六向均通过才算成功。

grasp 关节越限记为 `invalid_input`，仿真异常记为 `simulation_error`。两者的 `physical_success` 均为 `null`，保留原编号和抽样分母，完整成功率记缺测。GPU worker 写出报告后以退出码 2 标记这些情况。`collision_free=null` 表示未单独验证一般手物穿透或自碰撞。

## 输入

使用 [export_request](../DexGrasp/evaluation/physics_input.py)，将现有三帧解码 JSONL 导出为 `dexgrasp-physics/v1` 请求。每条数据保留 `sample_index`、`candidate_index`、`scene_id` 和 `stages.pregrasp/grasp/squeeze` 的 `R/t/q`，提供手 XML、22 个关节名、场景映射与显式坐标变换。`protocol` 必须为 `tabletop`，世界坐标以米和弧度表示，手根为 `official_hand_root`。推荐使用绝对资产路径。单帧 grasp 数据必须另外提供已有 pregrasp/squeeze 控制及其来源，不能假造另外两帧。

将 `request` 指向导出的请求，`out` 指向本批评测目录。

```bash
scripts/tools/python.sh -m DexGrasp.evaluation.prediction_eval "$request" \
  --check-only --output "$out/input-check.json"
```

`--check-only` 检查请求结构、单位和有限性，不编译手模型，**不代替回放入口的关节限位检查或物理检验**。只能读取可信本地 `.npy` 场景。

## 最小 GPU 启动

为[启动脚本](../scripts/tools/evaluate_tabletop.sh)准备资源守卫配置。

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

填写当前机器的真实路径、分配的 GPU UUID，并预先创建三个锁文件，`source` 与实际导入的仓库须一致，解释器符合 [环境约束](environments.md)。输出日期取批次启动时的北京时间，续跑沿用原目录，使用新的 attempt 名称。

```bash
DEXGRASP_PYTHON=/opt/dexgrasp/bin/python \
  scripts/tools/evaluate_tabletop.sh gpu-config.json --name attempt-01
```

资源守卫核对 GPU 归属、锁和资源余量，报告写入 `<output_root>/runs/attempt-01/data/physics.json`。多卡运行时为各卡分配互不重叠的请求、独立输出和 CPU 核。

CPU 回放与缓存见[评测命令](evaluation.md#对新预测执行-floating-或-tabletop-回放)。同一批次的 CPU 和 GPU 成功率分别报告。

## 迁移验证

2026-12-11 用同一手资产和冻结请求，在 CPU 上对照 MuJoCo 3.12.0 与 4.1.0。12 个物体各取 6 个尺度，每尺度 8 个候选，共 576 条。两端均保留相同的 53 条 grasp 越限输入。

| 版本 | 成功 | 物理失败 | 输入无效 | 仿真异常 |
| --- | ---: | ---: | ---: | ---: |
| 历史 v1 | 191 | 331 | 53 | 1 |
| v4 | 196 | 327 | 53 | 0 |

其中 12 条由失败转为成功，7 条由成功转为失败，1 条旧版异常在 v4 中判为失败。MJWarp 对前四条单独回放，得到 2 条成功、1 条失败、1 条输入无效。原生生成另以六个模板跑通 Init、Refine、Eval 和反馈归档，9 条进入 Eval，6 条通过。以上小样本用于迁移回归，正式结果按[评测协议](evaluation.md)另算。

[接触与状态恢复回归](../tests/envs/test_tabletop_contacts.py) · [版本隔离测试](../tests/evaluation/test_final_conditions.py)
