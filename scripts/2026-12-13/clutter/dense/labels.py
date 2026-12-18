"""Convert new strict replay outcomes to Data v2. A delta references its sibling's observation table."""

import os, io, json, time
from pathlib import Path
import numpy as np, h5py
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections import Counter
from common import read, save, sha
from engine import W, J, V, load
from playback import mode, require_control
from dataset import NEW, write_column
from pack import A, strings, surface
from audit_h32 import query

PALM = np.array(
    [
        [0.026, -0.025 + (y + 0.5) * 0.0125, 0.025 + (z + 0.5) * 0.00625]
        for y in range(4)
        for z in range(8)
    ],
    dtype="f8",
)


def nearest32(verts, faces, rotation, translation):
    xyz = PALM @ rotation.swapaxes(-1, -2) + translation[:, None, :]
    return query(verts, faces, xyz).reshape((-1, 32)).mean(1)


from partitions import filename
from verify import fk_batch, check_labels
from world import rotation
from basecheck import distinct


def source(idx):
    if idx <= -2000000:
        return "Clutter-J2"
    if idx <= -1000000:
        return "Float-free" if (-idx - 1000000) % 512 < 320 else "Float-dir"
    if idx >= 0:
        return "Tabletop"
    if idx < -2000:
        return "J2-local"
    if idx < -1000:
        return "J2-top"
    return "J2-free" if idx >= -64 else "J2-dir"


def checked(data, stage):
    require_control(data)
    verified = data["strict"]
    assert np.array_equal(verified, (data["status"] == 0) & (data["axes"] == 500).all(1))
    assert len(data["ctrl"]) == verified.sum()
    assert not (data["status"] == 1).any() and np.isfinite(data["metrics"]).all()
    y = data["metrics"][verified]
    assert (
        (y[:, 0] <= 0.003001).all() and (y[:, 1] <= 0.005001).all() and (y[:, 2] <= 0.004001).all()
    )
    assert (y[:, 3] < 0.050001).all() and (y[:, 4] < 15.001).all() and (y[:, 5] >= 0.009999).all()
    assert (y[:, 8] >= 2).all() and (y[:, 9] >= 0.079999).all() and (y[:, 10] >= 0.009999).all()
    assert (y[:, 11] <= 0.009001).all() and (y[:, 12] <= 0.004001).all()
    assert set(data["scene"]) <= keep
    return {
        **{
            k: data[k][verified]
            for k in ["scene", "slot", "source", "quiet", "entry", "lift", "metrics"]
        },
        "ctrl": data["ctrl"],
        "stage": np.full(len(y), stage, "u1"),
        "trial": np.flatnonzero(verified).astype("i4"),
        "native_sha256": np.full(len(y), str(data.get("native_sha256", "")), dtype="S64"),
    }


def collect(a, dirs):
    pieces = []
    for stage, d in enumerate(dirs):
        for q in range(a, a + 50, 10):
            path = d / f"{q:06d}.npz"
            if path.exists():
                pieces.append(checked(load(path), stage))
    assert pieces
    return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


def pack_delta(a, data, limit, target):
    tag = filename(a)
    src = NEW / "shards" / (tag + ".h5")
    dest = target / ("delta-" + tag + ".h5")
    assert len(data["ctrl"]) == limit
    if limit == 0:
        return dict(tag=tag, rows=0)
    with h5py.File(src) as f:
        attributes = dict(f.attrs)
        o = f["observations"]
        g = f["grasps"]
        sid = np.asarray([int(n[1:]) for n in o["scene_id"][:]], "i4")
        j = o["instance"][:]
        assert set(sid) <= keep and set(o["object_id"].asstr()[:]) <= allowed
        lookup = np.full((50, 12), -1, "i8")
        lookup[sid - a, j] = np.arange(len(j))
        oid = lookup[data["scene"] - a, data["slot"]]
        assert min(oid) >= 0 and len(oid) >= limit
        base = {k: g[k][:] for k in ("R", "q", "t", "observation_index")}
        ids = o["object_id"].asstr()[:]
        scales = o["scale_code"].asstr()[:]
        hashes = o["source_mesh_sha256"].asstr()[:]
    # Every strict action is included exactly once. Group by observation for fast H32 queries.
    assert len(oid) == limit
    order = np.argsort(oid, kind="stable")
    oid = oid[order]
    r = {k: v[order] for k, v in data.items()}
    ctrl = r["ctrl"]
    q = ctrl[:, :, 7:]
    t = ctrl[:, :, :3]
    wrist = rotation(ctrl[:, :, 3:7].reshape(-1, 4)).as_matrix().reshape(-1, 3, 3, 3)
    R = (wrist @ A).astype("f4")
    fk = fk_batch(q.reshape(-1, 22).astype(float)).reshape(-1, 3, 21, 3)
    kp = (fk @ R.swapaxes(-1, -2) + t[:, :, None]).astype("f4")
    # Keep the same scaled triangle-surface H32 definition as the original data pipeline.
    h32 = np.empty((len(oid), 1), "f4")
    unique, starts = np.unique(oid, return_index=True)
    for idx, left, right in zip(unique, starts, np.r_[starts[1:], len(oid)]):
        asset = dict(sha=hashes[idx], scale=scales[idx])
        verts, faces = surface(asset)
        h32[left:right, 0] = nearest32(
            verts, faces, wrist[left:right, 1], t[left:right, 1].astype(float)
        )
    names = [f"C{sid[x]:06d}/o{j[x]:02d}/d{k:06d}" for k, x in enumerate(oid)]
    result = dict(
        R=R,
        t=t,
        q=q,
        keypoints_gt=kp,
        grasp_direction_cmd=wrist[:, 1, :, 2].astype("f4"),
        h32=h32,
        observation_index=oid.astype("i8"),
        candidate_id=strings(names),
        source=strings([source(i) for i in r["source"]]),
        quiet=r["quiet"],
        attempt_index=r["trial"].astype("i8"),
    )
    combined = {k: np.concatenate((old, result[k])) for k, old in base.items()}
    assert len(distinct(combined)) == len(oid) + len(base["q"]), ("duplicate action", tag)
    temp = dest.with_suffix(".part")
    with h5py.File(temp, "w", libver="latest", driver="core", backing_store=True) as f:
        f.attrs.update(attributes)
        f.attrs["grasp_control"] = mode()
        native_hashes = sorted({x.decode() for x in r["native_sha256"] if x})
        f.attrs["native_sha256"] = json.dumps(native_hashes)
        f.attrs["physical_replay"] = "full extraction plus 6x500 steps"
        f.attrs["candidate_rule"] = (
            "scene, slot, pass and phase-local trial; absolute source code is in evidence"
        )
        f["observations"] = h5py.ExternalLink(src.name, "/observations")
        grasp = f.create_group("grasps")
        for k, v in result.items():
            write_column(grasp, k, v)
        aux = f.create_group("evidence")
        # Only extra fields needed for physical reconstruction; q and translation are read from grasps.
        for k in ["source", "stage", "entry", "lift", "metrics"]:
            write_column(aux, k, r[k])
        write_column(aux, "wrist_quat", ctrl[:, :, 3:7])
    temp.replace(dest)
    with h5py.File(dest) as f:
        err = check_labels(f)
        assert np.array_equal(f["grasps/observation_index"][:], oid)
        assert np.array_equal(
            f["observations/scene_id"][:][oid], np.array([f"C{x:06d}".encode() for x in r["scene"]])
        )
        assert f.get("observations", getlink=True).filename == src.name
    return dict(
        tag=tag,
        rows=len(oid),
        grasp_control=mode(),
        native_sha256=native_hashes,
        sources=Counter(source(i) for i in r["source"]),
        quiet=int(r["quiet"].sum()),
        fk_error=err,
        sha256=sha(dest),
        size=dest.stat().st_size,
    )


def block(pair):
    a, limit = pair
    if limit == 0:
        return dict(tag=filename(a), rows=0)
    proof = W / "cache" / (filename(a) + ".json")
    if proof.exists():
        rec = read(proof)
        require_control(rec)
        if (
            rec["rows"] == limit
            and sha(NEW / "shards" / ("delta-" + rec["tag"] + ".h5")) == rec["sha256"]
        ):
            return rec
    rec = pack_delta(a, collect(a, folders), limit, NEW / "shards")
    save(proof, rec)
    return rec


def init():
    global keep, allowed
    keep = set(read(W / "train_ids.json"))
    allowed = {r["oid"] for r in read(W / "bank.json")}


def pack(limits, phases, workers):
    global folders
    folders = [W / k for k in phases]
    init()
    tasks = sorted((int(k), v) for k, v in limits.items())
    result = {}
    t = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        for n, r in enumerate(pool.map(block, tasks), 1):
            result[r["tag"]] = r
            if n % 20 == 0 or n == len(tasks):
                print("pack", n, len(tasks), round(time.time() - t, 1), flush=True)
    save(W / "delta-parts.json", result)
    return result
