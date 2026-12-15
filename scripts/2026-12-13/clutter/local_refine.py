"""Last-chance, bounded SE(3) perturbations of three-stage poses from unresolved layouts.
Targets, objects, output thresholds and dynamics stay the same as in the first pass.
"""

import io
import multiprocessing as mp
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from batch import path, store_scene, summarize
from candidates import attempt, bank
from common import HAND, OUT, STAGE, WORK, read, save
from playback import Replay
from results import trials
from scenes import read_scene
from world import Rotation, rotation

from DexGrasp.geometry.hand import URDFHand

hand = URDFHand(STAGE / "hand/hand_spec.json")
align = np.array(hand.spec["official_from_grasp_rotation"])


def proposals(sid, j, q, z):
    obj = rotation(q[3:])
    inv = obj.inv()
    choices = np.where(z["target"] == j)[0]
    # Prefer extra attempts which made it to lift and then slipped.
    merit = {0: 0, 9: 1, 7: 2, 6: 3, 5: 4, 8: 5, 4: 6, 2: 7, 3: 8, 10: 9, 11: 10}
    chosen = sorted(choices, key=lambda c: (merit[z["status"][c]], -int(z["pass_id"][c]), int(c)))[:6]
    w = z["ctrl"][chosen]
    xyz = w[:, :, :3] - q[:3]
    wr = rotation(w[:, :, 3:7].reshape(-1, 4)).as_matrix().reshape(-1, 3, 3, 3)
    base = np.array(
        [
            [hand.world_keypoints(r @ align, t, stage[7:]) for r, t, stage in zip(rots, ps, seq)]
            for rots, ps, seq in zip(wr, xyz, w)
        ]
    )
    rng = np.random.default_rng([1213, sid, j])
    n = len(w)
    # All three stages receive the same transform about the target origin. Small standoff changes are included.
    ix = np.repeat(np.arange(n), 18)
    size = len(ix)
    delta = np.deg2rad(rng.uniform([-3, -3, -14], [3, 3, 14], size=(size, 3)))
    d = Rotation.from_euler("xyz", delta).as_matrix()
    d[::18] = np.eye(3)
    shift = rng.uniform([-0.004, -0.004, -0.002], [0.004, 0.004, 0.007], (size, 3))
    shift[::18] = [0, 0, 0.003]
    M = inv.as_matrix() @ d
    offset = shift @ inv.as_matrix().T
    ctr = w[ix].copy()
    ctr[:, :, :3] = xyz[ix] @ M.swapaxes(1, 2) + offset[:, None, :]
    ctr[:, :, 3:7] = (
        Rotation.from_matrix((M[:, None] @ wr[ix]).reshape(-1, 3, 3))
        .as_quat(scalar_first=True)
        .reshape(-1, 3, 4)
    )
    key = base[ix] @ M[:, None].swapaxes(-1, -2) + offset[:, None, None, :]
    src = -2001 - np.array(chosen)[ix] * 18 - np.tile(np.arange(18), n)
    return ctr, key, -np.linalg.norm(delta, axis=1) * 6.0, src


def run_local(sid):
    dst = path(sid, "fallback-rollouts")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        with np.load(io.BytesIO(dst.read_bytes())) as cache:
            return summarize(cache)
    z = trials(sid)
    s = read_scene(sid)
    mask = (z["target"] == s["targets"][0]) if "focus" in s else np.ones(len(z["target"]), bool)
    if z["strict"][mask].any():
        raise ValueError("selected focus already solved")
    items = [bank()[i] for i in s["assets"]]
    sim = Replay(s, items, WORK / "meshes", HAND / "right_kp.xml", WORK / "replay.so")
    eligible = set(z["target"][z["pass_id"] == 1].tolist())
    pools = []
    rs = []
    for j, q in enumerate(sim.obj):
        if j in eligible:
            data = proposals(sid, j, q, z)
        else:
            data = (np.array([]), np.array([]), np.array([]), np.array([], dtype="i4"))
        pools.append(data)
        rs.append(attempt(sim, j, data, cap=12, early=True))
    return summarize(store_scene(sid, s, sim, pools, rs, dst))


def launch(name, workers):
    ids = read(WORK / "extra" / name / "unresolved.json")
    bank()
    total = Counter()
    miss = []
    start = time.monotonic()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        fs = {ex.submit(run_local, i): i for i in ids}
        for n, f in enumerate(as_completed(fs), 1):
            r = f.result()
            total.update(r)
            if not r["strong_scenes"]:
                miss.append(fs[f])
            if n % 25 == 0 or n == len(fs):
                print(n, len(fs), total["strong_scenes"], total["strong"], total["trials"], flush=True)
    save(
        OUT / "receipts" / (name + "-local.json"),
        dict(**total, unresolved=sorted(miss), seconds=time.monotonic() - start),
    )


if __name__ == "__main__":
    launch(sys.argv[1], int(sys.argv[2]))
