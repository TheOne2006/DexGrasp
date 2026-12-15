"""Read the immutable lifted export once. Verify identities and the simulator frame before caching."""

import argparse
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from common import OUT, ROOTS, TT, WORK, arrays, banned, read, save, sha, token
from scipy.spatial.transform import Rotation

cache = WORK / "bank"
deny, digest_deny = banned()
align = np.asarray(read(TT / "hand/hand_spec.json")["official_from_grasp_rotation"])


def prepare(path):
    npz = cache / (path.stem + ".npz")
    jf = npz.with_suffix(".json")
    if jf.exists() and npz.exists():
        return read(jf)
    with h5py.File(path, "r") as f:
        g = f["grasps"]
        o = f["observations"]
        ms = o["source_mesh_sha256"].asstr()[:]
        ids = o["object_id"].asstr()[:]
        sc = o["scale_code"].asstr()[:]
        ds = o["scene_id"].asstr()[:]
        world = o["world_from_object_pose"][:]
        index = g["observation_index"][:]
        train = ~g["held_out"][:]
        source = g["source_targets_world"][:].astype(float)
        # Controls are converted once to object-local, keeping the MJCF wrist frame.
        obj = world[index]
        rot = Rotation.from_quat(obj[:, 3:], scalar_first=True).as_matrix()[:, None]
        wrist = (
            Rotation.from_quat(source[:, :, 3:7].reshape(-1, 4), scalar_first=True)
            .as_matrix()
            .reshape(-1, 3, 3, 3)
        )
        M = rot.swapaxes(-1, -2) @ wrist
        t = (rot.swapaxes(-1, -2) @ (source[:, :, :3] - obj[:, None, :3])[..., None])[..., 0]
        assert np.allclose(t, g["t"][:], atol=3e-6)
        assert np.allclose(M @ align, g["R"][:], atol=1e-5)
        assert np.allclose(source[:, :, 7:], g["q"][:], atol=1e-6)
        ctrl = np.concatenate(
            [
                t,
                Rotation.from_matrix(M.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(-1, 3, 4),
                source[:, :, 7:],
            ],
            -1,
        )
        ok = train & ~g["outside_joint_limits"][:].any(1) & np.isfinite(ctrl).all((1, 2))
        score = g["score"][:]
        pts = o["object_points"][:]
        candidates = g["candidate_id"][:]
        pose = o["official_pose_index"][:]
        groups = defaultdict(list)
        for row in np.flatnonzero(train):
            j = index[row]
            groups[(ids[j], sc[j])].append(int(row))
        meta = []
        data = []
        clouds = []
        poses = []
        for (oid, scale), rows in groups.items():
            j = index[rows[0]]
            lib = ds[j].split("/")[0]
            assert lib in ROOTS and oid not in deny and ms[j] not in digest_deny
            observations = np.unique(index[rows])
            assert all(ms[k] == ms[j] for k in observations)
            valid = [r for r in rows if ok[r]]
            valid.sort(key=lambda x: -np.nan_to_num(score[x], nan=-1.0))
            obj_id = token(oid, scale)
            meta.append(
                dict(
                    key=obj_id,
                    dataset=lib,
                    oid=oid,
                    scale=scale,
                    sha=ms[j],
                    n=len(valid),
                    origin=path.name,
                    begin=len(data),
                    p0=len(poses),
                    pn=len(observations),
                    ci=len(clouds),
                    best=round(float(np.nan_to_num(score[valid[0]], nan=0)), 3) if valid else 0.0,
                )
            )
            data.extend(valid)
            clouds.append(pts[j])
            poses.extend(world[observations])
        ix = np.asarray(data, dtype=np.int64)
        arrays(
            npz,
            cloud=np.array(clouds, dtype="f4"),
            world=np.array(poses, dtype="f8"),
            ctrl=ctrl[ix].astype("f4"),
            k=g["keypoints_gt"][:][ix],
            s=score[ix].astype("f4"),
            h=g["h32"][:][ix],
            id=candidates[ix],
            row=ix.astype("i4"),
            pose=pose[index[ix]],
        )
        info = dict(meta=meta, rows=int(train.sum()), valid=len(ix), protected=int((~train).sum()))
        save(jf, info)
        return info


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=10)
    a.add_argument("--sample", action="store_true")
    args = a.parse_args()
    cache.mkdir(exist_ok=True)
    files = sorted((TT / "shards").glob("*.h5"))
    if args.sample:
        files = [files[0], files[len(files) // 2], files[-1]]
    jobs = []
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(prepare, files)):
            jobs.append(r)
            if i % 20 == 0:
                print(
                    i + 1,
                    len(files),
                    r["rows"],
                    r["valid"],
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    meta = [z for t in jobs for z in t["meta"]]
    assert len(set(o["key"] for o in meta)) == len(meta)
    counts = {k: sum(r[k] for r in jobs) for k in ("rows", "valid", "protected")}
    counts.update(pairs=len(meta), objects=len(set(o["oid"] for o in meta)), shards=len(files))
    print(counts)
    if not args.sample:
        assert counts["rows"] == 1720854 and counts["protected"] == 70630 and len(files) == 401
        save(WORK / "bank.json", meta)
        save(
            OUT / "receipts/bank.json",
            dict(
                **counts,
                source=sha(TT / "manifest.json"),
                protected_sha=sha(TT / "provenance/protected.json"),
            ),
        )
