"""Atomic sharded release. Train only with extracted, six-axis passes. Every attempt remains addressable."""

import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import containers
import h5py
import numpy as np
from candidates import bank
from common import STAGE, WORK, read, save, sha
from playback import LABELS, METRICS, STRESS, mode, require_control
from results import origin, stats, trials
from partitions import filename, part, targets
from scenes import read_scene
from world import mesh, rotation, transform

from DexGrasp.geometry.hand import URDFHand
from DexGrasp.geometry.mesh import combine_meshes, sample_observation
from DexGrasp.geometry.palm_depth import PalmSurfaceDepth

WIDTH = 50
HAND = URDFHand(STAGE / "hand/hand_spec.json")
HAND_HASH = sha(STAGE / "hand/hand_spec.json")
A = np.asarray(HAND.spec["official_from_grasp_rotation"])
POSES = ("pregrasp", "grasp", "squeeze")


def surface(item):
    z = mesh(STAGE / "assets/objects" / (item["sha"] + ".npz"))
    return z["v"].astype(float) * (float(item["scale"]) / 100), z["f"]


def observation_meshes(s, items):
    env = [containers.triangles(g) for g in containers.solids(s["bin"])]
    floor = combine_meshes(env)
    local = [surface(o) for o in items]
    world = [(transform(v, q), f) for q, (v, f) in zip(s["settled"], local)]
    return floor, local, world


def observation(scene, j, shapes):
    floor, local, world = shapes
    env = combine_meshes([floor] + [x for k, x in enumerate(world) if k != j])
    pose = np.array(scene["settled"][j])
    E = ((env[0] - pose[:3]) @ rotation(pose[3:]).as_matrix(), env[1])
    rng = np.random.default_rng([1312, scene["id"], j])
    return sample_observation(local[j], E, rng)


def labels(s, j, z, good, geo):
    obj = np.array(s["settled"][j])
    R = rotation(obj[3:]).as_matrix()
    w = z["ctrl"][good]
    wrist = R.T @ rotation(w[:, :, 3:7].reshape(-1, 4)).as_matrix().reshape(-1, 3, 3, 3)
    t = ((w[:, :, :3] - obj[:3]) @ R).astype("f4")
    rot = (wrist @ A).astype("f4")
    q = w[:, :, 7:].astype("f4")
    assert (q >= HAND.lower - 1.0e-6).all() and (q <= HAND.upper + 1.0e-6).all()
    k = np.asarray(
        [[HAND.world_keypoints(a, b, c) for a, b, c in zip(x, y, u)] for x, y, u in zip(rot, t, q)],
        "f4",
    )
    h = PalmSurfaceDepth(geo[0], geo[1], 1.0).measure(wrist[:, 1], t[:, 1].astype(float))
    assert np.isfinite(h).all() and (h >= 0).all()
    return dict(
        R=rot,
        t=t,
        q=q,
        keypoints_gt=k,
        grasp_direction_cmd=wrist[:, 1, :, 2].astype("f4"),
        h32=h[:, None].astype("f4"),
    )


def strings(seq):
    data = np.array([s.encode("utf8") for s in seq], dtype="S")
    return data.view(h5py.string_dtype("utf-8", length=data.dtype.itemsize))


def basename(a):
    return filename(a)


def package(a):
    tag = basename(a)
    report = WORK / "packed" / (tag + ".json")
    if report.exists():
        old = read(report)
        require_control(old)
        if all((STAGE / p).is_file() for p in old["hashes"]):
            return old["totals"]
    tmp = [
        STAGE / k / (tag + ext + ".tmp")
        for k, ext in [("scenes", ".jsonl"), ("rollouts", ".h5"), ("shards", ".h5")]
    ]
    positives = []
    obs = []
    totals = Counter()
    sources = Counter()
    counts = Counter()
    by_kind = Counter()
    verified = Counter()
    native_hashes = set()
    with (
        tmp[0].open("w") as sf,
        h5py.File(tmp[1], "w", libver="latest", driver="core", backing_store=True) as ff,
    ):
        ff.attrs.update(
            schema="clutter-motion/v1",
            grasp_control=mode(),
            status=json.dumps(LABELS),
            metrics=json.dumps(METRICS),
            step_s=0.004,
            hand_frame_s=0.020,
            fall_frame_s=0.040,
            stress_steps=STRESS,
            axes=json.dumps(["+X", "-X", "+Y", "-Y", "+Z", "-Z"]),
        )
        for i in range(a, a + WIDTH):
            s, fall = read_scene(i, True)
            z = trials(i)
            native_hashes.update(z.pop("native_sha256"))
            if "focus" in s:
                s["focus_instance"] = s["targets"][0]
                s["targets"] = targets(s)
            N = s["n"]
            assert len(z["offered"]) == N
            assert set(z["target"]) == set(targets(s)) == set(np.flatnonzero(z["offered"]))
            info = stats(z)
            totals.update(info)
            counts.update(LABELS[code] for code in z["status"])
            by_kind.update([s["requested"]])
            verified[s["requested"]] += int(z["strict"].any())
            s["bin"]["family"] = containers.family(s["bin"])
            s.setdefault("release_mode", "simultaneous")
            s.setdefault("birth", [0] * N)
            s.update(tally=info, observation_begin=len(obs), split=part(i).prefix)
            items = [bank()[x] for x in s["assets"]]
            shapes = observation_meshes(s, items)
            g = ff.create_group(f"{i:06d}")
            g.create_dataset("fall", data=fall, compression="lzf", shuffle=True)
            train_row = np.full(len(z["status"]), -1, "i8")
            for j, o in enumerate(items):
                row = observation(s, j, shapes)
                row.update(
                    scene_id=f"C{i:06d}",
                    object_id=o["oid"],
                    view_id="full_surface",
                    instance=j,
                    scale_code=o["scale"],
                    source_mesh_sha256=o["sha"],
                    world_from_object_pose=s["settled"][j],
                )
                ok = np.flatnonzero(z["strict"] & (z["target"] == j))
                if len(ok):
                    poses = labels(s, j, z, ok, shapes[1][j])
                    for p, attempt in enumerate(ok):
                        train_row[attempt] = len(positives)
                        kind = origin(z["source"][attempt])
                        sources[kind] += 1
                        poses_i = {k: v[p] for k, v in poses.items()}
                        positives.append(
                            dict(
                                **poses_i,
                                observation_index=len(obs),
                                candidate_id=f"C{i:06d}/o{j:02d}/a{attempt:03d}",
                                attempt_index=int(attempt),
                                source=kind,
                                quiet=z["quiet"][attempt],
                            )
                        )
                obs.append(row)
            assert np.array_equal(z["strict"], train_row >= 0)
            z["grasp_row"] = train_row
            for k, v in z.items():
                opts = {"shuffle": True, "compression": "lzf"} if v.nbytes > 20000 else {}
                g.create_dataset(k, data=v, **opts)
            sf.write(json.dumps(s, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        ff.attrs["native_sha256"] = json.dumps(sorted(native_hashes))
    assert len(positives) == totals["positive"] and len(obs) == totals["instances"]
    if not positives:
        raise RuntimeError(f"no passing motions in {tag}")
    with h5py.File(tmp[2], "w", libver="latest", driver="core", backing_store=True) as f:
        f.attrs.update(
            schema_version=2,
            native_sha256=json.dumps(sorted(native_hashes)),
            stage_order=json.dumps(POSES),
            hand_spec_sha256=HAND_HASH,
            coordinate_frame="scaled object, metres",
            source_protocol="clutter-extraction/v1",
            grasp_control=mode(),
            squeeze_target_policy="bounded_control",
            point_sampling="full_mesh_area_uniform",
        )
        for key, rows in [("observations", obs), ("grasps", positives)]:
            g = f.create_group(key)
            for k, val in rows[0].items():
                seq = [r[k] for r in rows]
                value = strings(seq) if isinstance(val, str) else np.asarray(seq)
                if k == "observation_index":
                    value = value.astype("i8")
                assert value.dtype != object
                g.create_dataset(k, data=value)
    hashes = {}
    for p in tmp:
        dst = p.with_suffix("")
        p.replace(dst)
        hashes[str(dst.relative_to(STAGE))] = sha(dst)
    save(
        report,
        dict(
            tag=tag,
            grasp_control=mode(),
            native_sha256=sorted(native_hashes),
            totals=totals,
            hashes=hashes,
            sources=sources,
            status=counts,
            scene_categories=by_kind,
            solved=verified,
        ),
    )
    return dict(totals)


def build(start, end, workers):
    assert start % WIDTH == 0 and end % WIDTH == 0
    (WORK / "packed").mkdir(exist_ok=True)
    bank()
    tasks = list(range(start, end, WIDTH))
    t0 = time.monotonic()
    counts = Counter()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        futures = {ex.submit(package, a): a for a in tasks}
        for pos, f in enumerate(as_completed(futures), 1):
            try:
                counts.update(f.result())
            except Exception:
                print("package error at", futures[f], flush=True)
                for other in futures:
                    other.cancel()
                raise
            if pos % 10 == 0 or pos == len(tasks) or pos <= 2:
                print(
                    pos,
                    len(tasks),
                    counts["targets"],
                    counts["positive"],
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )


if __name__ == "__main__":
    build(*map(int, sys.argv[1:]))
