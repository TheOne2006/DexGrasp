"""Train an approach prior or an on-policy grip controller; torchrun shards scenes across GPUs."""
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path

import mujoco
import torch
import torch.distributed as dist

from DexGrasp.RL.training import train_bc, train_rl
from DexGrasp.artifacts import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["smoke", "bc", "residual", "direct"])
    p.add_argument("pack", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--bc", type=Path, help="Frozen approach prior for residual mode")
    p.add_argument("--policy", type=Path, help="Run a trained controller deterministically in smoke mode")
    p.add_argument("--checkpoints", type=Path, help="New weights directory; default ../checkpoints/YYYY-MM-DD/grip_rl/<output name>")
    p.add_argument("--batch", type=int, default=8, help="Candidates per GPU (six physics worlds each)")
    p.add_argument("--updates", type=int, default=1)
    p.add_argument("--scene-updates", type=int, default=4)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=27)
    p.add_argument("--nconmax", type=int, default=192)
    p.add_argument("--njmax", type=int, default=768)
    args = p.parse_args()
    if min(args.batch, args.updates, args.save_every, args.scene_updates, args.lr) <= 0:
        p.error("batch, updates, scene-updates, save-every and lr must be positive")
    if (args.mode == "residual") != (args.bc is not None):
        p.error("--bc is required exclusively in residual mode")
    if args.policy is not None and args.mode != "smoke":
        p.error("--policy is for deterministic smoke rollouts")
    repo = Path(__file__).resolve().parents[2]
    if args.checkpoints is None and args.mode != "smoke":
        day = args.output.parent.name
        try:
            datetime.strptime(day, "%Y-%m-%d")
        except ValueError:
            day = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        args.checkpoints = repo.parent / "checkpoints" / day / "grip_rl" / args.output.name
    manifest_path = args.pack / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["schema"] != 1 or manifest["split"] != "train" or not manifest["scenes"]:
        p.error("Expected a non-empty train pack from prepare_grip_rl.py")
    rank, local, size = [int(os.getenv(k, d)) for k, d in (
        ("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1"))]
    if args.mode == "bc" and size > 1:
        p.error("Use one process for supervised BC")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    if size > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
            if args.mode != "smoke":
                args.checkpoints.mkdir(parents=True, exist_ok=False)
            files = [
                Path(__file__).resolve(),
                *(repo / "DexGrasp/RL").rglob("*.py"),
                repo / "DexGrasp/simulation/grip.py",
                repo / "DexGrasp/simulation/grip_commands.py",
                repo / "DexGrasp/train/checkpoints.py",
                repo / "DexGrasp/artifacts.py",
            ]
            protocol = dict(args=vars(args), world_size=size, split=manifest["split"],
                            mujoco=mujoco.__version__, mjwarp=version("mujoco-warp"), warp=version("warp-lang"),
                            torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
                            git=subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip(),
                            sources={str(path.relative_to(repo)): sha256(path) for path in sorted(files)},
                            manifest_sha256=sha256(manifest_path),
                            evaluation="GPU training reward: equal parts six-pass and fraction of directions passed")
            (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2, default=str))
        if size > 1:
            dist.barrier()
        if args.mode == "bc":
            train_bc(args, manifest, device)
        else:
            train_rl(args, manifest, device, rank, size)
    finally:
        if size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
