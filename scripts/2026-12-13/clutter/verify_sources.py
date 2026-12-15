"""Check candidate identities, world transforms and sampled training clouds directly from release files."""

import io
import json
import os
from partitions import targets
import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import trimesh
from common import OUT, STAGE, WORK, read, save
from pack import WIDTH, A, basename, observation, observation_meshes, surface
from scipy.spatial.transform import Rotation


def load(path):
    with h5py.File(path) as f:
        keys = f["key"][:]
        ix = f["offset"][:]
        c = f["ctrl"][:]
        source = f["source"][:]
    assert len(ix) == len(keys) + 1 and ix[0] == 0 and ix[-1] == len(c) == len(source)
    result = {}
    for j, k in enumerate(keys):
        a, b = ix[j : j + 2]
        key = int(k) if keys.ndim == 1 else tuple(map(int, k))
        assert key not in result and len(np.unique(source[a:b])) == b - a
        result[key] = (c[a:b], source[a:b])
    return result


def group(first):
    tag = basename(first)
    rec = read(WORK / "audit" / (tag + ".json"))
    layouts = [json.loads(x) for x in (STAGE / "scenes" / (tag + ".jsonl")).read_text().splitlines()]
    max_t = 0.0
    max_q = 0.0
    count = 0
    ctls = 0
    max_h = 0.0
    stage = 0
    with h5py.File(io.BytesIO((STAGE / "rollouts" / (tag + ".h5")).read_bytes())) as f:
        for s in layouts:
            i = s["id"]
            g = f[f"{i:06d}"]
            z = {k: g[k][:] for k in ("ctrl", "target", "source", "bank_source", "screen_target")}
            lookup = []
            for j, asset in enumerate(s["assets"]):
                local = (i, j)
                if j not in targets(s):
                    assert j not in z["screen_target"] and local not in extra and local not in ref
                    lookup.append({})
                    continue
                pool = [table[asset]]
                if local in extra:
                    pool.append(extra[local])
                if local in ref:
                    pool.append(ref[local])
                source = np.concatenate([p[1] for p in pool])
                assert np.array_equal(source, z["bank_source"][z["screen_target"] == j]), (
                    i,
                    j,
                    "screen set",
                )
                count += len(source)
                lookup.append({k: v for c, ids in pool for k, v in zip(ids, c)})
            commands = np.stack([lookup[j][src] for j, src in zip(z["target"], z["source"])]).astype(
                float
            )
            ctls += len(commands)
            object_pose = np.asarray(s["settled"])[z["target"]]
            R = Rotation.from_quat(object_pose[:, 3:], scalar_first=True).as_matrix()
            t = commands[:, :, :3] @ R.swapaxes(1, 2) + object_pose[:, None, :3]
            max_t = max(max_t, float(abs(t - z["ctrl"][:, :, :3]).max()))
            max_q = max(max_q, float(abs(commands[:, :, 7:] - z["ctrl"][:, :, 7:]).max()))
            grip = (
                Rotation.from_quat(commands[:, :, 3:7].reshape(-1, 4), scalar_first=True)
                .as_matrix()
                .reshape(-1, 3, 3, 3)
            )
            rc = (
                Rotation.from_quat(z["ctrl"][:, :, 3:7].reshape(-1, 4), scalar_first=True)
                .as_matrix()
                .reshape(-1, 3, 3, 3)
            )
            max_q = max(max_q, float(abs(R[:, None] @ grip - rc).max()))
    assert ctls == rec["totals"]["attempts"] and count == rec["totals"]["candidates"]
    assert max(max_t, max_q) < 2e-6, (tag, max_t, max_q)
    # For each shard regenerate one complete scene view using the unchanged project sampler.
    with h5py.File(io.BytesIO((STAGE / "shards" / (tag + ".h5")).read_bytes())) as a:
        rec = layouts[(first // WIDTH * 31) % WIDTH]
        shapes = observation_meshes(rec, [catalog[str(i)] for i in rec["assets"]])
        for j in range(rec["n"]):
            x = observation(rec, j, shapes)
            for k in ("object_points", "scene_points", "scene_mask"):
                assert np.array_equal(x[k], a["observations"][k][rec["observation_begin"] + j])
            stage += 1
        # Check official h32 against a brute-force point-to-triangle query without an R-tree.
        g = a["grasps"]
        ix = (first * 13 + 12) % len(g["q"])
        ob = g["observation_index"][ix]
        m = a["observations"]
        j = int(m["instance"][ob])
        s = layouts[int(m["scene_id"][ob][1:]) - first]
        geo = surface(catalog[str(s["assets"][j])])
        coords = np.array(
            [
                [0.026, -0.025 + (a + 0.5) * 0.0125, 0.025 + (b + 0.5) * 0.00625]
                for a in range(4)
                for b in range(8)
            ]
        )
        pts = coords @ (g["R"][ix, 1].astype(float) @ A.T).T + g["t"][ix, 1]
        _, ds, _ = trimesh.proximity.closest_point_naive(trimesh.Trimesh(*geo, process=False), pts)
        max_h = abs(float(ds.mean()) - float(g["h32"][ix, 0]))
        assert max_h < 1e-6, (tag, max_h)
    return count, ctls, stage, max_t, max_q, max_h


if __name__ == "__main__":
    catalog = read(STAGE / "assets/catalog.json")
    table, extra, ref = (
        load(STAGE / "assets" / p) for p in ("proposals.h5", "directed.h5", "refinements.h5")
    )
    print("bank keys", len(table), len(extra), len(ref), flush=True)
    rows = []
    t0 = time.monotonic()
    with ProcessPoolExecutor(15) as pool:
        for j, r in enumerate(
            pool.map(group, range(0, read(STAGE / "manifest.json")["scene_count"], WIDTH)), 1
        ):
            rows.append(r)
            if j % 40 == 0 or j == 1:
                print(j, r, round(time.monotonic() - t0, 2), flush=True)
    x = np.array(rows)
    totals = x[:, :3].sum(0).astype(int)
    result = dict(
        offers=int(totals[0]),
        attempts=int(totals[1]),
        observations_identical=int(totals[2]),
        h32_checked=len(rows),
        max_t_error=float(x[:, 3].max()),
        max_rot_or_joint_error=float(x[:, 4].max()),
        max_h32_error=float(x[:, 5].max()),
    )
    save(
        OUT
        / (
            "receipts/proposals-verified-v2.json"
            if os.getenv("COVERAGE") == "1"
            else "receipts/proposals-verified.json"
        ),
        result,
    )
    print(result, flush=True)
