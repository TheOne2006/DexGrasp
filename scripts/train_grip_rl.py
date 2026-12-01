"""Train an approach prior or an on-policy grip controller; torchrun shards scenes across GPUs."""
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import hashlib
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.distributed as dist
from torch.distributions import Normal
from torch.nn.parallel import DistributedDataParallel

from dexgrasp.train.checkpoints import atomic_checkpoint
from dexgrasp.train.grip_env import GripEnv, TICKS
from dexgrasp.train.grip_options import GripOptions, OptionRollout
from dexgrasp.train.grip_policy import ApproachBC, CONDITION_DIM, GripPolicy, bc_loss, demonstrations


def load_scene(root, record):
    with np.load(root / (record["stem"] + ".npz")) as z:
        return dict(z)


def setup_sim(args, scene, order, device):
    return GripEnv(args.pack / (scene["stem"] + ".xml"), order, args.batch, device,
                   args.nconmax, args.njmax)


def train_bc(args, manifest, device):
    model = ApproachBC().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    examples = [demonstrations(load_scene(args.pack, scene), manifest["joint_order"])
                for scene in manifest["scenes"]]
    x, y, mask = [torch.cat(parts) for parts in zip(*examples)]
    use = mask.any(dim=1)
    x, y, mask = x[use], y[use], mask[use]
    if not len(x):
        raise ValueError("No train examples with intermediate approach knots and moving joints")
    for _ in range(args.updates):
        idx = torch.randint(len(x), (args.batch,))
        loss = bc_loss(model, x[idx].to(device), y[idx].to(device), mask[idx].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    atomic_checkpoint(args.checkpoints / "bc.pt", dict(model=model.state_dict(),
                      joint_order=manifest["joint_order"], step=args.updates))


@torch.no_grad()
def collect(env, poses, object_pose, model, smoke):
    observations, latents = [], []
    obs = env.reset(poses, object_pose)
    options = OptionRollout(model, env.batch) if isinstance(model, GripOptions) else None
    for tick in range(2*TICKS):
        observations.append(obs)
        gain = None
        if options is not None:
            command, gain = options.command(env, obs, tick)
        else:
            mean, std, _ = model(obs)
            latent = mean if smoke else Normal(mean, std).sample()
            latents.append(latent)
            command = model.action(obs, latent)
        obs, reward, done, info = env.step(command, squeeze_gain=gain)
    if not done:
        raise RuntimeError("Grip episode did not finish")
    return torch.stack(observations), torch.stack(latents) if latents else None, reward, info


def train_rl(args, manifest, device, rank, size):
    baseline = None
    saved = torch.load(args.policy, map_location=device, weights_only=True) if args.policy else None
    if saved is not None:
        if saved["joint_order"] != manifest["joint_order"] or saved["mode"] not in ("residual", "direct", "residual_options"):
            raise ValueError("Incompatible grip policy checkpoint")
        if saved["mode"] == "residual":
            baseline = ApproachBC().to(device)
    if args.mode == "residual":
        bc = torch.load(args.bc, map_location=device, weights_only=True)
        if bc["joint_order"] != manifest["joint_order"]:
            raise ValueError("BC checkpoint hand ordering differs from the scene pack")
        baseline = ApproachBC().to(device)
        baseline.load_state_dict(bc["model"])
    if saved is not None and saved["mode"] == "residual_options":
        model = GripOptions(manifest["joint_order"], use_contact=saved.get("use_contact", False),
                            delayed=saved.get("delayed", False)).to(device)
    else:
        model = GripPolicy(baseline).to(device)
    if saved is not None:
        model.load_state_dict(saved["model"])
    if args.mode != "smoke":
        learner = DistributedDataParallel(model, device_ids=[device.index]) if size > 1 else model
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    torch.manual_seed(args.seed + rank)
    rng = np.random.default_rng(args.seed + rank)
    # Share a scene permutation across ranks, with rank-strided assignment.
    permutation = np.random.default_rng(args.seed).permutation(len(manifest["scenes"]))
    previous = None
    for step in range(1, args.updates + 1):
        scene_id = permutation[(((step-1)//args.scene_updates)*size + rank) % len(permutation)]
        scene = manifest["scenes"][scene_id]
        if previous != scene_id:
            if previous is not None:
                del env
            env = setup_sim(args, scene, manifest["joint_order"], device)
            pack = load_scene(args.pack, scene)
            previous = scene_id
        targets = pack["targets"][rng.integers(len(pack["rows"]), size=args.batch)]
        obs, z, reward, info = collect(env, targets, pack["object_pose"], model, args.mode == "smoke")
        if args.mode != "smoke":
            mean, std, value = learner(obs.flatten(0, 1))
            # Score the sampled latent. The fixed tanh/action transform is part of the environment.
            log_prob = Normal(mean, std).log_prob(z.flatten(0, 1)).sum(-1)
            returns = reward.repeat(len(obs))
            advantage = returns - value.detach()
            # Both segment endpoints are fixed at progress 1, independently of
            # the sampled timing action. Keep their value targets, omit their score.
            actionable = obs[:, :, CONDITION_DIM-1].reshape(-1) < 1
            score = (log_prob*advantage).masked_fill(~actionable, 0)
            loss = -score.mean() + .5*((value-returns).square()).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        totals = torch.stack((reward.sum(), info["six_pass"].sum().float(),
                              info["direction_pass"].sum().float()))
        if size > 1:
            dist.all_reduce(totals)
        if rank == 0:
            r, s, d = totals.tolist()
            line = json.dumps(dict(update=step, candidates=args.batch*size, reward=r/(args.batch*size),
                                   six_pass=int(s), direction_pass=int(d)))
            print(line, flush=True)
            with (args.output / "metrics.jsonl").open("a") as stream:
                print(line, file=stream)
            if args.mode != "smoke" and (step % args.save_every == 0 or step == args.updates):
                atomic_checkpoint(args.checkpoints / f"step_{step:06d}.pt", dict(
                    mode=args.mode, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    step=step, joint_order=manifest["joint_order"]))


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
    repo = Path(__file__).resolve().parents[1]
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
            files = [Path(__file__), *(repo/"dexgrasp/train").glob("grip_*.py")]
            protocol = dict(args=vars(args), world_size=size, split=manifest["split"],
                            mujoco=mujoco.__version__, mjwarp=version("mujoco-warp"), warp=version("warp-lang"),
                            torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
                            git=subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip(),
                            sources={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                            manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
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
