"""Exhaustive release check. Independent vectorized FK and terminal clearance checks on the stored labels."""

import io
import os
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
from common import STAGE, WORK, read, save, sha
from pack import HAND, HAND_HASH, POSES, WIDTH, A, basename
from playback import LABELS, STRESS
from results import origin
from partitions import part, targets
from scipy.spatial.transform import Rotation
from world import mesh, rotation


def fk_batch(q):
    tr = {HAND.spec["root_link"]: np.broadcast_to(np.eye(4), (len(q), 4, 4))}
    for parent, child, T, axis, kind, k in HAND.edges:
        t = tr[parent] @ T
        if k is not None:
            assert kind == "revolute"
            t[:, :3, :3] = t[:, :3, :3] @ Rotation.from_rotvec(q[:, k, None] * axis).as_matrix()
        tr[child] = t
    return np.stack(
        [tr[p["link"]][:, :3, :] @ np.r_[p["local_xyz_m"], 1.0] for p in HAND.spec["keypoints"]], 1
    )


def check_labels(a):
    obs = a["observations"]
    g = a["grasps"]
    assert (
        a.attrs["hand_spec_sha256"] == HAND_HASH and tuple(json.loads(a.attrs["stage_order"])) == POSES
    )
    for group in (g, obs):
        assert len(set(len(v) for v in group.values())) == 1
    q = g["q"][:]
    t = g["t"][:]
    R = g["R"][:]
    kp = g["keypoints_gt"][:]
    axis = g["grasp_direction_cmd"][:]
    target_idx = g["observation_index"][:]
    assert target_idx.min() >= 0 and target_idx.max() < len(obs["object_id"])
    assert np.isfinite(kp).all() and np.isfinite(q).all()
    assert (q >= HAND.lower - 1e-6).all() and (q <= HAND.upper + 1e-6).all()
    assert np.allclose(R.swapaxes(-2, -1) @ R, np.eye(3), atol=2e-5) and np.allclose(
        np.linalg.det(R), 1.0, atol=2e-5
    )
    assert np.allclose(R[:, 1] @ A.T[:, 2], axis, atol=2e-5)
    assert np.isfinite(g["h32"][:]).all() and (g["h32"][:] >= 0).all()
    assert len(set(g["candidate_id"][:])) == len(q)
    calc = fk_batch(q.reshape(-1, 22).astype(float)).reshape(-1, 3, 21, 3)
    residual = float(np.max(np.abs(calc @ R.swapaxes(-1, -2) + t[:, :, None] - kp)))
    assert residual <= 2e-6
    op = obs["object_points"][:]
    sp = obs["scene_points"][:]
    masks = obs["scene_mask"][:]
    assert op.shape[1:] == (1024, 3) and sp.shape[1:] == (2048, 3) and masks.shape[1:] == (2048,)
    assert np.isfinite(op).all() and np.isfinite(sp).all() and np.min(np.ptp(op, axis=1).max(1)) > 0.004
    assert np.isin(masks, [0, 1]).all() and np.all(masks.sum(1) == 512)
    assert masks.dtype == np.uint8 and target_idx.dtype == np.int64
    return residual


def audit(start):
    tag = basename(start)
    rec = read(WORK / "packed" / (tag + ".json"))
    receipt = WORK / "audit" / (tag + ".json")
    if (
        not os.environ.get("FRESH_AUDIT")
        and receipt.exists()
        and read(receipt)["hashes"] == rec["hashes"]
    ):
        return read(receipt)["totals"]
    for fn, d in rec["hashes"].items():
        if sha(STAGE / fn) != d:
            raise ValueError(("checksum", tag, fn))
    sm = [json.loads(row) for row in (STAGE / "scenes" / (tag + ".jsonl")).read_text().splitlines()]
    assert [s["id"] for s in sm] == list(range(start, start + WIDTH))
    stats = Counter()
    distrib = Counter()
    vis = {}
    origin_count = Counter()
    source_good = Counter()
    peak = 0.0
    minimum = 999.0
    max_delta = 0.0
    empty = []
    with (
        h5py.File(io.BytesIO((STAGE / "shards" / (tag + ".h5")).read_bytes()), "r") as a,
        h5py.File(io.BytesIO((STAGE / "rollouts" / (tag + ".h5")).read_bytes()), "r") as roll,
    ):
        peak = check_labels(a)
        meta = a["observations"]
        oo = meta["object_id"].asstr()[:]
        osid = meta["scene_id"].asstr()[:]
        gp = {k: v[:] for k, v in a["grasps"].items()}
        poses = meta["world_from_object_pose"][:]
        all_rows = []
        for s in sm:
            sid = s["id"]
            n = s["n"]
            begin = s["observation_begin"]
            b = s["bin"]
            r = roll[f"{sid:06d}"]
            z = {k: v[:] for k, v in r.items()}
            assert s["split"] == part(sid).prefix
            status = z["status"]
            valid = z["strict"]
            y = z["metrics"]
            axes = z["axes"]
            assert np.array_equal(valid, (status == 0) & np.all(axes == STRESS, axis=1))
            assert np.all(y[status == 0, 5] >= 0.009999) and np.all(y[status == 0, 9] >= 0.079999)
            assert np.all(y[status == 0, 8] >= 2) and np.all(y[valid, 10] >= 0.009999)
            assert np.all(y[status == 0, 3] < 0.050001) and np.all(y[status == 0, 4] < 15.001)
            assert np.all(y[valid, 0] <= 0.003001) and np.all(y[valid, 1] <= 0.005001)
            assert np.all(axes[status != 0] == -1) and np.all(
                (axes[status == 0] >= 0) & (axes[status == 0] <= STRESS)
            )
            assert not (status == 1).any()
            assert (z["grasp_row"][~valid] == -1).all() and set(z["target"]) == set(targets(s)) == set(
                np.flatnonzero(z["offered"])
            )
            assert (
                np.all(np.diff(z["ptr"]) > 0) and z["ptr"][0] == 0 and z["ptr"][-1] == len(z["states"])
            )
            assert np.isfinite(z["states"]).all() and np.isfinite(z["ctrl"]).all()
            assert np.allclose(
                z["states"][z["ptr"][:-1], 29:].reshape(-1, n, 7), s["settled"], atol=2e-6
            )
            assert np.allclose(z["fall"][-1], s["settled"], atol=2e-6)
            assert np.array_equal(z["screen_target"][z["screen_row"]], z["target"])
            assert np.array_equal(z["bank_source"][z["screen_row"]], z["source"])
            assert len(z["screen"]) == int(z["offered"].sum())
            passed = np.flatnonzero(valid)
            ind = z["grasp_row"][passed]
            all_rows.extend(ind.tolist())
            if not len(passed):
                empty.append(sid)
            if len(passed):
                assert np.array_equal(gp["observation_index"][ind], begin + z["target"][passed])
                assert np.array_equal(gp["attempt_index"][ind], passed)
                assert np.allclose(gp["q"][ind], z["ctrl"][passed, :, 7:], atol=1e-6)
                X = poses[gp["observation_index"][ind]]
                rot = rotation(X[:, 3:]).as_matrix()[:, None]
                ctrl = z["ctrl"][passed]
                assert np.allclose(
                    (rot @ gp["t"][ind, :, :, None])[..., 0] + X[:, None, :3], ctrl[:, :, :3], atol=3e-6
                )
                assert np.allclose(
                    rot @ gp["R"][ind] @ A.T,
                    rotation(ctrl[:, :, 3:7].reshape(-1, 4)).as_matrix().reshape(-1, 3, 3, 3),
                    atol=3e-6,
                )
            for j in range(n):
                item = catalog[str(s["assets"][j])]
                assert (
                    (j not in targets(s) or item["split"] == part(sid).split)
                    and oo[begin + j] == item["oid"]
                    and osid[begin + j] == f"C{sid:06d}"
                )
                use = np.flatnonzero((z["target"] == j) & (status == 0))
                if len(use):
                    obj = z["states"][z["ptr"][use + 1] - 1, 29 + 7 * j : 36 + 7 * j]
                    V = mesh(STAGE / "assets/objects" / (item["sha"] + ".npz"))
                    v = np.concatenate([V["cv"], V["v"]]) * (int(item["scale"]) / 100.0)
                    clear = (
                        (rotation(obj[:, 3:]).as_matrix()[:, 2, :] @ v.T).min(1)
                        + obj[:, 2]
                        - b["height"]
                    )
                    max_delta = max(max_delta, float(abs(clear - y[use, 5]).max()))
                    assert clear.min() > 0.009998
                    minimum = min(minimum, float(clear.min()))
            assert len(passed) == s["tally"]["positive"] and len(status) == s["tally"]["attempts"]
            stats.update(s["tally"])
            if "instances" not in s["tally"]:
                stats["instances"] += n
            stats["scenes"] += 1
            distrib.update(LABELS[x] for x in status)
            origin_count.update(origin(x) for x in z["source"])
            source_good.update(origin(x) for x in z["source"][valid])
            for key in (b["family"], s["requested"], s["recipe"]):
                vis.setdefault(key, Counter()).update(s["tally"])
                vis[key]["scenes"] += 1
        assert sorted(all_rows) == list(range(len(gp["q"])))
        assert stats["instances"] == len(oo)
    assert max_delta < 2.0e-6
    assert stats["positive"] == rec["totals"]["positive"]
    save(
        receipt,
        dict(
            totals=stats,
            hashes=rec["hashes"],
            maximum_fk_error=peak,
            max_clearance_error=max_delta,
            minimum_clearance=minimum,
            no_verified=empty,
            by_category=vis,
            status=distrib,
            source=origin_count,
            source_good=source_good,
        ),
    )
    return stats


def launch(starts, n):
    global catalog
    catalog = read(STAGE / "assets/catalog.json")
    (WORK / "audit").mkdir(exist_ok=True)
    t = time.monotonic()
    with ProcessPoolExecutor(n) as pool:
        jobs = {pool.submit(audit, i): i for i in starts}
        totals = Counter()
        for j, f in enumerate(as_completed(jobs), 1):
            try:
                totals.update(f.result())
            except Exception:
                print("failure", jobs[f], flush=True)
                for g in jobs:
                    g.cancel()
                raise
            if j % 20 == 0 or j == len(jobs) or j == 1:
                print(
                    j,
                    len(jobs),
                    totals["scenes"],
                    totals["positive"],
                    round(time.monotonic() - t, 2),
                    flush=True,
                )


if __name__ == "__main__":
    n = int(sys.argv[1])
    starts = (
        [int(p.stem.split("-")[1]) * WIDTH for p in sorted((WORK / "packed").glob("*.json"))]
        if len(sys.argv) == 2
        else list(range(int(sys.argv[2]), int(sys.argv[3]), WIDTH))
    )
    launch(starts, n)
