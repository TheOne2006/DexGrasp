# 握紧控制策略

控制器接受固定的 Sharpa 三帧世界手姿，在 MuJoCo Warp 环境中根据反馈调整手腕和五指的运动进度。六个力方向对应六个世界，同一候选在各世界共享动作。每次接近和握紧各 0.40 秒，每 40 ms 决策一次。随后分别施加 1 N 外力 2 秒，检查平移 <5 cm、旋转 <15°。训练奖励为 `0.5 × 六向全通过 + 0.5 × 通过方向数 / 6`。[环境与动作](../DexGrasp/envs/grip/) · [策略和训练](../DexGrasp/rl/)

| 模式 | 条件与输出 |
| --- | --- |
| `bc` | 从示范 pregrasp 序列学习接近进度。输入序列按存储顺序等距取点，输出腕和五指六路修正。 |
| `direct` | 直接用六向物理回报训练高斯策略和状态价值网络。 |
| `residual` | 冻结 BC，学习最多 ±0.25 的六路动作修正。 |
| GripOptions | 保留 BC 接近段，让 ridge 评分器从八个收紧动作中选一个。不同配方在 grasp 或首次接触后决策。 |

## 准备与回放

物理依赖见[环境说明](environments.md)。`GRIP_SOURCE` 指向含原始 HDF5 分片和场景的目录，下例通过 `--source` 指定路径。若已设置 `DEXGRASP_GRIP_SOURCE`，可省略整个 `--source` 参数。准备器从冻结的 `train_rows.npy` 取候选，场景包存入团队数据目录。以下命令准备 64 条训练行，用一个候选检查 GPU 回放；`smoke` 可通过 `--policy` 直接读取已训练策略。

```bash
scripts/tools/setup_grip_rl.sh
day=$(TZ=Asia/Shanghai date +%F)
pack="../data/$day/grip-replay"
out="../outputs/$day/grip-replay"
scripts/tools/python.sh scripts/2026-11-27/prepare_grip_rl.py "$pack" --source "$GRIP_SOURCE" --count 64 --seed 27
CUDA_VISIBLE_DEVICES=0 scripts/tools/python.sh scripts/2026-11-27/train_grip_rl.py \
  smoke "$pack" "$out" --batch 1
```

已有生成器三帧可将 `--count 64` 换为 `--generated predictions.npz`。输入含同一冻结数据集的整数 `rows[N]` 和解码后的 `qpos[N,3,29]`。每帧依次为世界平移 3 维、wxyz 四元数、手标定顺序的 22 个关节角。BC 仍使用相应源示范学习接近目标。

`train_grip_rl.py` 使用位置参数 `模式 数据包 结果目录`。`bc` 和 `direct` 可独立训练，`residual` 通过 `--bc` 引用对应 `bc.pt`。新训练用 `--checkpoints` 指定本批次的团队权重目录。BC 使用单进程。直接与残差策略支持 `torch.distributed.run` 的 DDP，每卡 `--batch B` 个候选、六倍数量的物理世界。[训练参数](../scripts/2026-11-27/train_grip_rl.py) · [历史训练与回放预算](architecture/experiments.md)
