"""Recorded release versus plain Python mj_step. This check does not use the C++ rollout helper."""

import copy
import json
from concurrent.futures import ProcessPoolExecutor

import h5py
import mujoco as mj
import numpy as np
from common import OUT, STAGE, WORK, read, save
from scipy.spatial.transform import Slerp
from world import assemble, rotation


def commands(a, when, entry, lift):
    start, grasp, squeeze, out, last = when
    P, Q, T = a

    def line(x, y, n):
        # The exact original 64-bit control stream is required for reproducible contacts.
        A = x + (y - x) * (np.arange(1, n + 1, dtype=float) / n)[:, None]
        A[:, 3:7] = Slerp([0, 1], rotation(np.array([x[3:7], y[3:7]])))(
            np.arange(1, n + 1) / n
        ).as_quat(scalar_first=True)
        return A

    path = np.repeat(a[0:1], start + 1, 0)
    x = np.linspace(0, 1, start + 1)
    path[:, 2] += entry * (1.0 - x * x * (3.0 - 2 * x))
    ending = np.repeat(a[2:3], out - squeeze + 10, 0)
    u = np.minimum(1.0, np.arange(1, len(ending) + 1) / (out - squeeze))
    ending[:, 2] += lift * u * u * (3.0 - 2 * u)
    if (grasp - start, squeeze - grasp) == (10, 10):
        def closed_segment(x, y):
            refs = np.linspace(x, y, 11)[1:]
            refs[:, 3:7] = Slerp([0, 1], rotation(np.array([x[3:7], y[3:7]])))(
                np.linspace(0, 1, 11)
            )[1:].as_quat(scalar_first=True)
            return refs

        return np.concatenate([path, closed_segment(P, Q), closed_segment(Q, T), ending])
    if (grasp - start, squeeze - grasp) != (20, 5):
        raise ValueError(f"Unknown Clutter schedule {when}")
    return np.concatenate([path, line(P, Q, 20), line(Q, T, 5), ending])


def relative(q, target):
    a = q[:7]
    b = q[29 + 7 * target : 36 + 7 * target]
    inv = rotation(a[3:]).inv()
    return inv.apply(b[:3] - a[:3]), inv * rotation(b[3:])


def check(record):
    tag, sid, typ = record
    s = json.loads((STAGE / "scenes" / (tag + ".jsonl")).read_text().splitlines()[sid % 50])
    items = [catalog[str(k)] for k in s["assets"]]
    m, kind = assemble(items, s["bin"], STAGE / "assets/objects", STAGE / "assets/sharpa/right_kp.xml")
    d = mj.MjData(m)
    peaks = []
    axes_tested = 0
    with h5py.File(STAGE / "rollouts" / (tag + ".h5")) as h5:
        g = h5[f"{sid:06d}"]
        codes = g["status"][:]
        ok = g["strict"][:]
        ix = []
        for group in [np.where(ok)[0], np.where((codes == 0) & ~ok)[0], np.where(codes != 0)[0]]:
            if len(group):
                ix.append(int(group[0]))
        for idx in ix:
            z = {
                k: g[k][idx]
                for k in ("target", "ctrl", "entry", "lift", "phase", "metrics", "axes", "status")
            }
            begin, end = g["ptr"][idx : idx + 2]
            q = g["states"][begin:end]
            active = int(z["target"])
            traj = commands(z["ctrl"], z["phase"], z["entry"], z["lift"])
            mj.mj_resetData(m, d)
            d.qpos[:] = np.r_[traj[0], np.ravel(s["settled"])]

            def command(x):
                d.mocap_pos[0] = x[:3]
                d.mocap_quat[0] = x[3:7]
                d.ctrl[:] = x[7:]

            command(traj[0])
            mj.mj_forward(m, d)
            maxerr = float(np.max(abs(q[0] - d.qpos)))
            approach, grasp, squeeze = z["phase"][:3]
            policy = None
            if grasp - approach == 10:
                from playback import Controller
                body = m.body(f"obj{active}").id
                tags = np.select([kind == -2, kind == active + 1], [3, 2], default=0)
                policy = Controller(m, d, traj[0], tags, m.body_subtreemass[body], ticks=20, body=body)
            for k, start in enumerate(traj[1 : len(q)], 1):
                if policy is not None:
                    if k <= approach:
                        start = policy.entry(start)
                    elif k <= squeeze:
                        endpoint = start = policy.step(start)
                    else:
                        start = endpoint.copy()
                        start[2] += traj[k, 2] - traj[squeeze, 2]
                command(start)
                mj.mj_step(m, d, nstep=5)
                maxerr = max(maxerr, float(np.max(abs(q[k] - d.qpos))))
                if k == z["phase"][2]:
                    base = relative(d.qpos, active)
            if maxerr > 2.0e-6:
                raise ValueError((sid, idx, "stored pose error", maxerr))
            peaks.append(maxerr)
            if not ok[idx]:
                continue
            assert len(q) == len(traj)
            mj.mj_forward(m, d)
            obj = m.body("obj" + str(active)).id
            for axis in range(6):
                b = copy.copy(d)
                b.xfrc_applied[obj, :3] = (
                    np.eye(3)[axis // 2] * (-1 if axis % 2 else 1) * 9.8 * m.body_mass[obj]
                )
                for _ in range(100):
                    mj.mj_step(m, b, nstep=5)
                    pose = relative(b.qpos, active)
                    assert np.linalg.norm(pose[0] - base[0]) < 0.05
                    assert (pose[1].inv() * base[1]).magnitude() < np.pi / 12
                mj.mj_forward(m, b)
                fingers = set()
                for c in b.contact:
                    i, j = kind[c.geom]
                    if c.dist <= 0 and c.efc_address >= 0 and {i, j} == {-2, active + 1}:
                        fingers.add(m.geom_bodyid[c.geom[0] if i == -2 else c.geom[1]])
                assert len(fingers) >= 2, (sid, idx, axis, "contacts")
                axes_tested += 1
    return dict(id=sid, category=typ, trials=ix, max_delta=max(peaks), stress_branches=axes_tested)


def main():
    global catalog
    catalog = read(STAGE / "assets/catalog.json")
    select = {}
    for file in sorted((STAGE / "scenes").glob("*.jsonl")):
        if not (WORK / "packed" / (file.stem + ".json")).exists():
            continue
        for line in file.read_text().splitlines():
            s = json.loads(line)
            if s["tally"]["positive"] < 1:
                continue
            group = "matched-" + s["condition"] if "twin" in s else "focus" if "focus" in s else "base"
            for label in (s["bin"]["family"], s["requested"]):
                k = s["split"] + "/" + group + "/" + label
                if k not in select:
                    select[k] = (file.stem, s["id"], k)

    selected = {val[1]: val for val in select.values()}
    with ProcessPoolExecutor(8) as run:
        checks = list(run.map(check, selected.values()))
    source = dict(
        coverage=select,
        checks=checks,
        scenes=len(checks),
        trials=sum(len(x["trials"]) for x in checks),
        max_delta=max(x["max_delta"] for x in checks),
        branches=sum(x["stress_branches"] for x in checks),
    )
    save(OUT / "receipts/independent-replay-v2.json", source)
    print(source["scenes"], source["trials"], source["branches"], source["max_delta"])


if __name__ == "__main__":
    main()
