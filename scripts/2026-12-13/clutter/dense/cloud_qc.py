"""Distinguish point input defects from hand proposal filtering. No held-out trial informs generation."""

import os, io, json, time, csv
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import h5py, numpy as np
from common import read, save, sha
from partitions import filename
from pack import observation_meshes, observation

W, J, V = [Path(os.environ[k]) for k in ("W", "JOB", "V2")]
NAMES = ["floor_proxy", "bin", "neighbour", "precontact", "other", "passed"]


def reasons(screen):
    # Dominant normalized violation. Ties resolved by first column.
    ratio = screen[:, :3] / [0.002, 0.005, 0.003]
    r = ratio.argmax(1) + 1
    r[ratio.max(1) <= 1.0000001] = 5
    r[(screen[:, 3] != 9) & (r == 5)] = 4
    r[screen[:, 3] == -1] = 0
    return r


def check_block(start):
    tag = filename(start)
    s = [json.loads(row) for row in (V / "scenes" / (tag + ".jsonl")).read_text().splitlines()]
    count = Counter()
    seen = np.zeros((6, 4), "i8")
    bad = []
    examples = []
    slices = Counter()
    with h5py.File(io.BytesIO((V / "shards" / (tag + ".h5")).read_bytes())) as h:
        o = h["observations"]
        ids = o["object_id"].asstr()[:]
        arr = {
            k: o[k][:]
            for k in ["object_points", "scene_points", "scene_mask", "world_from_object_pose"]
        }
        assert (
            arr["object_points"].shape == (len(ids), 1024, 3)
            and arr["scene_points"].shape == (len(ids), 2048, 3)
            and arr["scene_mask"].shape == (len(ids), 2048)
        )
        assert (
            arr["object_points"].dtype == arr["scene_points"].dtype == np.float32
            and arr["scene_mask"].dtype == np.uint8
        )
    with h5py.File(io.BytesIO((V / "rollouts" / (tag + ".h5")).read_bytes())) as f:
        for item in s:
            sid = item["id"]
            if sid not in keep:
                continue
            g = f[f"{sid:06d}"]
            screens = g["screen"][:]
            label = reasons(screens)
            ix = g["screen_row"][:]
            suc = g["strict"][:]
            bins = g["survived"][:]
            good = g["target"][:][suc]
            offers = g["screen_target"][:]
            assert (label == 5).sum() == bins.sum(), sid
            for j, regions in enumerate(
                [label, label[ix], label[ix[g["status"][:] == 0]], label[ix[suc]]]
            ):
                seen[:, j] += np.bincount(regions, minlength=6)
            count["scenes"] += 1
            items = [catalog[str(k)] for k in item["assets"]]
            shapes = observation_meshes(item, items)
            for j, k in enumerate(item["assets"]):
                row = item["observation_begin"] + j
                xyz = arr["object_points"][row]
                mixed = arr["scene_points"][row]
                mask = arr["scene_mask"][row]
                problems = []
                if ids[row] != items[j]["oid"] or not np.allclose(
                    arr["world_from_object_pose"][row], item["settled"][j], atol=2e-6, rtol=0
                ):
                    problems.append("pose/id")
                if mask.sum() != 512 or not np.isin(mask, [0, 1]).all():
                    problems.append("mask")
                if not np.isfinite(xyz).all() or not np.isfinite(mixed).all():
                    problems.append("non-finite")
                if np.ptp(xyz, 0).max() <= 0.004:
                    problems.append("degenerate")
                ref = observation(item, j, shapes)
                if any(
                    ref[z].tobytes() != arr[z][row].tobytes()
                    for z in ("object_points", "scene_points", "scene_mask")
                ):
                    problems.append("sampler")
                if problems:
                    bad.append([sid, j, ids[row], problems])
                visible = float(visibility[ptr[sid] + j])
                solved = int(j in good)
                cat = "hidden" if visible == 0 else "partial" if visible < 0.5 else "exposed"
                count.update(
                    targets=1,
                    solved=solved,
                    zero_valid=int(bins[j] == 0),
                    zero_valid_solved=int(bins[j] == 0 and solved),
                    miss_eligible=int(bins[j] == 0 and not solved),
                )
                slices[cat + "_instances"] += 1
                slices[cat + "_solved"] += solved
                if (not solved or bins[j] == 0) and len(examples) < 2:
                    examples.append(
                        [
                            sid,
                            j,
                            items[j]["oid"],
                            round(visible, 5),
                            int(bins[j]),
                            solved,
                            ",".join(problems),
                        ]
                    )
    return count, seen, bad, slices, examples


if __name__ == "__main__":
    keep = set(read(W / "train_ids.json"))
    catalog = read(V / "assets/catalog.json")
    with h5py.File(V / "reports/spatial.h5") as f:
        ptr = f["offset"][:]
        visibility = f["visible_fraction"][:]
    summary = Counter()
    seen = np.zeros((6, 4), "i8")
    errors = []
    slices = Counter()
    examples = []
    t = time.monotonic()
    with ProcessPoolExecutor(17, mp_context=get_context("fork")) as p:
        for n, (count, table, err, by, ex) in enumerate(
            p.map(check_block, sorted({k // 50 * 50 for k in keep})), 1
        ):
            summary.update(count)
            seen += table
            errors += err
            slices.update(by)
            examples += ex
            if n % 75 == 0:
                print(n, summary["targets"], len(errors), time.monotonic() - t, flush=True)
    assert summary["targets"] == read(W / "plan.json")["base"]["targets"]
    result = dict(
        total=summary,
        visibility=slices,
        cloud_errors=errors,
        screen={
            k: dict(zip(("screened", "replayed", "extracted", "six_axis"), r.tolist()))
            for k, r in zip(NAMES, seen)
        },
    )
    save(J / "reports/cloud-and-screen.json", result)
    with (J / "reports/screen-examples.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["scene", "slot", "uid", "top_visible", "passed_geometry", "solved", "cloud_errors"]
        )
        w.writerows(examples)
    print(str(result)[:1600], flush=True)
    assert not errors
