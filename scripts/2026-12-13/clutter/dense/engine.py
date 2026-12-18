"""CPU staging for additional physical trials. Stored controls always in the scaled object frame."""

import io, json, time, os, socket
from collections import Counter
from pathlib import Path
from functools import lru_cache
import numpy as np
from common import read, save, arrays
from world import rotation, controllers
from playback import Replay, STRESS, mode, native
from partitions import filename
from DexGrasp.geometry.hand import URDFHand

W, V, J = [Path(os.environ[k]) for k in ("W", "V2", "JOB")]


def init():
    global hand, frame, keep, catalog, order, plan
    hand = URDFHand(V / "hand/hand_spec.json")
    frame = np.asarray(hand.spec["official_from_grasp_rotation"])
    keep = set(read(W / "train_ids.json"))
    plan = read(W / "plan.json")
    assert len(keep) == plan["base"]["scenes"] and not keep.intersection(
        read(W / "experimental.json")["smoke"]
    )
    catalog = {
        int(k): v for k, v in read(V / "assets/catalog.json").items() if v["role"] == "train"
    }
    order = {r["asset"]: i for i, r in enumerate(read(W / "bank.json"))}
    assert len(order) == plan["pairs"]
    allowed = read(V / "reports/official-objects.json")["records"]
    denied = {v[field] for v in allowed for field in ("oid", "sha", "geom")}
    records = {v["oid"]: v for v in read(V / "assets/inventory.json")}
    for key in order:
        obj = catalog[key]
        uid = obj["oid"]
        assert (
            obj["sha"] == records[uid]["sha"]
            and not {uid, obj["sha"], records[uid]["geom"]} & denied
        )


def chunks():
    return sorted(set(i // 10 * 10 for i in keep))


def load(path):
    with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@lru_cache(5)
def base(b):
    tag = filename(b * 50)
    arr = load(W / "unplayed" / f"{b:04d}.npz")
    scenes = {
        s["id"]: s
        for s in map(json.loads, (V / "scenes" / (tag + ".jsonl")).read_text().splitlines())
        if s["id"] in keep
    }
    shifts = {int(i): j for j, (i, t, k) in enumerate(arr["slot"]) if not t}
    assert set(scenes) == set(shifts)
    return scenes, arr, shifts


def keys(ctrl):
    n = len(ctrl)
    u = ctrl.reshape(-1, 29).astype(float)
    tr = {hand.spec["root_link"]: np.broadcast_to(np.eye(4), (len(u), 4, 4))}
    from scipy.spatial.transform import Rotation

    for parent, child, T, axis, kind, k in hand.edges:
        t = tr[parent] @ T
        if k is not None:
            t[:, :3, :3] = t[:, :3, :3] @ Rotation.from_rotvec(u[:, 7 + k, None] * axis).as_matrix()
        tr[child] = t
    xyz = np.stack(
        [tr[p["link"]][:, :3, :] @ np.r_[p["local_xyz_m"], 1.0] for p in hand.spec["keypoints"]], 1
    )
    return (
        xyz @ (rotation(u[:, 3:7]).as_matrix() @ frame).swapaxes(1, 2) + u[:, None, :3]
    ).reshape(n, 3, 21, 3)


def duplicate(x, refs):
    if not len(refs):
        return False
    mask = np.max(abs(refs[:, :3] - x[:3]), axis=1) < 0.002
    if not mask.any():
        return False
    near = refs[mask]
    return bool(
        np.any(
            (abs(near[:, 3:7] @ x[3:7]) > 0.9996573)
            & (np.linalg.norm(near[:, 7:] - x[7:], axis=1) < 0.12)
        )
    )


def simulator(s):
    return Replay(
        s,
        [catalog[k] for k in s["assets"]],
        V / "assets/objects",
        V / "assets/sharpa/right_kp.xml",
        W / "replay.so",
    )


class Record:
    def __init__(self):
        self.counts = Counter()
        self.rows = []
        self.stable = []

    def attempt(self, sim, j, c, w, entry, lift, seq, source, previous, goal, cap):
        if not len(c) or goal <= 0 or cap <= 0:
            return
        n = len(previous)
        existing = np.empty((n + cap, 29), float)
        existing[:n] = previous
        success = tested = 0
        for ix in seq:
            if duplicate(w[ix, 1], existing[: n + tested]):
                self.counts["near_duplicates"] += 1
                continue
            code, met, axes, phase, trace = sim.execute(j, w[ix], float(entry[ix]), float(lift))
            assert code != 1 and np.isfinite(met).all() and np.isfinite(trace).all()
            strict = bool(code == 0 and np.all(axes == STRESS))
            quiet = strict and met[6] <= 0.020 and met[7] <= 15
            existing[n + tested] = w[ix, 1]
            tested += 1
            self.rows.append(
                (
                    sim.scene["id"],
                    j,
                    int(source[ix]),
                    code,
                    axes,
                    met,
                    entry[ix],
                    lift,
                    strict,
                    quiet,
                )
            )
            if strict:
                assert met[5] >= 0.01 and met[9] >= 0.08 and met[10] >= 0.01 and met[8] >= 2
                self.stable.append(c[ix])
                success += 1
            self.counts.update(
                attempts=1, positive=int(strict), quiet=int(quiet), extracted=int(code == 0)
            )
            if success >= goal or tested >= cap:
                break
        self.counts.update(
            tested_instances=int(tested > 0), new_positive_instances=int(success > 0)
        )

    def finish(self, out):
        def col(k, tp, extra=()):
            return np.array([r[k] for r in self.rows], tp).reshape((len(self.rows), *extra))

        arr = dict(
            grasp_control=mode(),
            native_sha256=native(W / "replay.so").fingerprint,
            scene=col(0, "i4"),
            slot=col(1, "u1"),
            source=col(2, "i4"),
            status=col(3, "u1"),
            axes=col(4, "i2", (6,)),
            metrics=col(5, "f4", (13,)),
            entry=col(6, "f8"),
            lift=col(7, "f8"),
            strict=col(8, bool),
            quiet=col(9, bool),
            ctrl=np.asarray(self.stable, "f4").reshape(-1, 3, 29),
            counts=json.dumps(self.counts),
        )
        assert len(self.stable) == arr["strict"].sum()
        arrays(out, **arr)
        return self.counts


def previous(src, row):
    first, last = src["ptr"][row : row + 2]
    return src["seen"][first:last], int(src["good"][first:last].sum())


def first_pass(start, out):
    scenes, src, shifts = base(start // 50)
    rec = Record()
    for sid in range(start, start + 10):
        if sid not in keep:
            continue
        s = scenes[sid]
        assert s["split"] == "train"
        sim = None
        rec.counts.update(scenes=1, instances=s["n"])
        for j, k in enumerate(s["assets"]):
            row = shifts[sid] + j
            assert k in order and tuple(src["slot"][row]) == (sid, j, k)
            a, b = src["start"][row : row + 2]
            if b == a:
                continue
            before, ok = previous(src, row)
            c = src["ctrl"][a:b]
            rec.counts["available"] += len(c)
            if ok >= 32:
                continue
            if sim is None:
                sim = simulator(s)
            w = controllers(c, sim.obj[j])
            xyz = keys(c)[:, 0] @ rotation(sim.obj[j, 3:]).as_matrix().T + sim.obj[j, :3]
            entry = np.maximum(
                0.08, max(sim.rim, s["physics"]["top"]) + 0.088 - xyz[:, :, 2].min(1)
            )
            lift = max(0.115, sim.rim + 0.052 - s["physics"]["min_z"][j])
            seq = np.random.default_rng([40133, sid, j]).permutation(len(c))
            rec.attempt(
                sim,
                j,
                c,
                w,
                entry,
                lift,
                seq,
                src["source"][a:b],
                before,
                32 - ok,
                max(0, 64 - len(before)),
            )
    return rec.finish(out)
