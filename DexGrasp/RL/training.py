"""Behavior cloning and on-policy training with the six-force grip environment."""
import json
import numpy as np
import torch
import torch.distributed as dist
from torch.distributions import Normal
from torch.nn.parallel import DistributedDataParallel
from DexGrasp.train.checkpoints import atomic_checkpoint
from DexGrasp.simulation.grip import GripEnv
from DexGrasp.simulation.grip_commands import TICKS
from DexGrasp.RL.agents.options import GripOptions
from DexGrasp.RL.rollout import OptionRollout
from DexGrasp.RL.agents.approach import ApproachBC
from DexGrasp.RL.agents.networks import CONDITION_DIM
from DexGrasp.RL.agents.grip import GripPolicy
from DexGrasp.RL.demonstrations import bc_loss, demonstrations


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
