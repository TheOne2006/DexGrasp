"""Write one copy of each screened local three-frame control, indexed by asset or by scene and target."""

import io
import json
import os
import sys
import time

import h5py
import numpy as np
from batch import controls
from common import OUT, STAGE, WORK, read, save, sha
from results import trials
from scenes import read_scene


def write_table(dst, rows, count, kind):
    tmp = dst.with_suffix(".tmp")
    offsets = [0]
    key = []
    n = 0
    # Buffer sizable sequential writes instead of tiny random updates on the shared filesystem.
    poses = np.empty((count, 3, 29), "f4")
    refs = np.empty(count, "i4")
    score = np.empty(count, "f4")
    with h5py.File(tmp, "w", driver="core", backing_store=True, libver="latest") as f:
        f.attrs.update(
            schema="clutter-proposals/v1",
            frame="scaled object, MJCF wrist, metres, wxyz, radians",
            key_order=kind,
            stage_order=json.dumps(["pregrasp", "grasp", "squeeze"]),
        )
        for index, c, s, r in rows:
            key.append(index)
            a = n
            n += len(c)
            offsets.append(n)
            assert np.isfinite(c).all() and np.isfinite(s).all() and len(s) == len(r) == len(c)
            poses[a:n] = c
            score[a:n] = s
            refs[a:n] = r
        f.create_dataset("key", data=np.asarray(key, dtype="i4"))
        f.create_dataset("offset", data=np.asarray(offsets, dtype="i8"))
        f.create_dataset("ctrl", data=poses[:n], shuffle=True, compression="lzf")
        f.create_dataset("source", data=refs[:n])
        f.create_dataset("priority", data=score[:n])
    tmp.replace(dst)
    print(
        dst.name,
        "keys",
        len(key),
        "rows",
        n,
        "seconds",
        round(time.monotonic() - started, 2),
        flush=True,
    )
    return dict(keys=len(key), rows=n, sha256=sha(dst))


def read_only_catalog(k):
    return not os.environ.get("COVERAGE") or int(k) in foreground


def primary():
    keys = sorted(int(k) for k in read(STAGE / "assets/catalog.json") if read_only_catalog(k))
    ctr, points, scores, refs, offset = controls()

    def iterator():
        for k in keys:
            x = slice(offset[k], offset[k + 1])
            yield k, ctr[x], scores[x], refs[x]

    return write_table(
        STAGE / "assets/proposals.h5", iterator(), int(np.diff(offset)[keys].sum()), "asset"
    )


def directional():
    paths = sorted((WORK / "extra").glob("top*/jobs.json"))
    requests = sum(sum(1 + int("twin" in item) for item in read(f)) for f in paths)
    seen = set()

    def iterator():
        for file in paths:
            jobs = read(file)
            for i, o in enumerate(jobs):
                if i % 8 == 0:
                    with np.load(io.BytesIO((file.parent / f"{i // 8:05d}.npz").read_bytes())) as z:
                        ctrl, diag, mask = z["ctrl"], z["diag"], z["mask"]
                j = i % 8
                ok = np.flatnonzero(mask[j])
                key = (o["scene"], o["target"])
                if key in seen:
                    raise ValueError("repeated recovery request")
                seen.add(key)
                row = (ctrl[j, ok], -diag[j, ok, :, 0].max(1) * 1000, -1001 - ok)
                yield key, *row
                if "twin" in o:
                    twin = (o["twin"], o["target"])
                    assert twin not in seen
                    seen.add(twin)
                    yield twin, *row

    return write_table(
        STAGE / "assets/directed.h5", iterator(), requests * 192, "scene_id, zero-based target"
    )


def refined():
    from local_refine import proposals

    ids = sorted(int(p.stem) for p in (WORK / "fallback-rollouts").glob("*/*.npz"))

    def iterator():
        for i in ids:
            s = read_scene(i)
            d = trials(i)
            initial = d["pass_id"] < 2
            z = {k: d[k][initial] for k in ("target", "pass_id", "status", "ctrl")}
            for j in np.unique(z["target"][z["pass_id"] == 1]):
                c, _, score, src = proposals(i, int(j), np.array(s["settled"][j]), z)
                assert np.array_equal(
                    src, d["bank_source"][(d["screen_target"] == j) & (d["bank_source"] <= -2001)]
                )
                yield (i, int(j)), c, score, src

    return write_table(
        STAGE / "assets/refinements.h5", iterator(), len(ids) * 3 * 108, "scene_id, zero-based target"
    )


if __name__ == "__main__":
    started = time.monotonic()
    foreground = set(read(WORK / "additional/primary.json")) if os.getenv("COVERAGE") else set()
    for kind in sys.argv[1:]:
        result = {"primary": primary, "directional": directional, "refined": refined}[kind]()
        save(
            OUT / "receipts" / ("bank-" + kind + ("-v2" if os.getenv("COVERAGE") else "") + ".json"),
            result,
        )
