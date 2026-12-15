"""Join verified block receipts and emit splits, readable tables and immutable release metadata."""

import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from common import OUT, STAGE, WORK, read, save
from containers import NAMES
from pack import WIDTH, basename
from playback import LABELS, METRICS, STRESS

WEB = Path(os.environ["WEB"]) / "data"


def textfile(path, text):
    part = path.with_suffix(path.suffix + ".partial")
    part.write_text(text)
    part.replace(path)


def combine(test=False):
    split = "test" if test else "train"
    first, last = (36000, 36600) if test else (0, 36000)
    summary = Counter()
    status = Counter()
    src = Counter()
    src_pass = Counter()
    groups = defaultdict(Counter)
    empty = []
    maxfk = maxgap = 0.0
    minclear = 1.0
    raw = STAGE / "splits" / (split + ".jsonl")
    part = raw.with_suffix(".partial")
    with part.open("w", buffering=2**20) as f:
        for start in range(first, last, WIDTH):
            name = basename(start)
            receipt = read(WORK / "audit" / (name + ".json"))
            assert read(WORK / "packed" / (name + ".json"))["hashes"] == receipt["hashes"]
            count = receipt["totals"]
            summary.update(count)
            status.update(receipt["status"])
            src.update(receipt["source"])
            src_pass.update(receipt["source_good"])
            for k, v in receipt["by_category"].items():
                groups[k].update(v)
            empty.extend(receipt["no_verified"])
            maxfk = max(maxfk, receipt["maximum_fk_error"])
            maxgap = max(maxgap, receipt["max_clearance_error"])
            minclear = min(minclear, receipt["minimum_clearance"])
            assert count["scenes"] == WIDTH
            assert sum(receipt["status"].values()) == count["attempts"]
            assert sum(receipt["source_good"].values()) == count["positive"]
            for i in range(count["positive"]):
                f.write('{"shard":"shards/' + name + '.h5","grasp_index":' + str(i) + "}\n")
    assert summary["scenes"] == last - first
    assert summary["scenes"] == len(empty) + summary["solved_scene"]
    assert summary["targets"] == read(OUT / "receipts/scene-audit.json")[split]["totals"]["objects"]
    assert summary["attempts"] == sum(src.values())
    part.replace(raw)
    return dict(
        totals=summary,
        by_group=groups,
        outcomes=status,
        sources=src,
        verified_by_source=src_pass,
        empty=empty,
        maximum_FK_error_m=maxfk,
        maximum_clearance_recheck_error_m=maxgap,
        min_extraction_clearance_m=minclear,
    )


def csv_indices():
    folders = STAGE / "reports"
    with (folders / "scenes.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "scene_id",
                "split",
                "shape",
                "family",
                "recipe",
                "requested",
                "instances",
                "width_mm",
                "depth_mm",
                "height_mm",
                "release",
                "p",
                "off_floor",
                "peak_mm",
                "median_nearest_mm",
                "screened",
                "dynamic_attempts",
                "extracted",
                "positive",
                "verified_targets",
                "quiet_positive",
                "max_neighbor_shift_after_removal_mm",
                "shard",
                "scene_row",
            ]
        )
        for i in range(0, 36600, WIDTH):
            tag = basename(i)
            for j, line in enumerate((STAGE / "scenes" / (tag + ".jsonl")).read_text().splitlines()):
                s = json.loads(line)
                b = s["bin"]
                u = s["tally"]
                p = s["physics"]
                import statistics

                med = statistics.median(
                    min(z for k, z in enumerate(values) if k != q)
                    for q, values in enumerate(p["neighbor_mm"])
                )
                w.writerow(
                    [
                        s["id"],
                        s["split"],
                        NAMES[b["family"]],
                        b["family"],
                        s["recipe"],
                        s["requested"],
                        s["n"],
                        *[round(b[k] * 1000, 2) for k in ("width", "depth", "height")],
                        s["release_mode"],
                        s["p"],
                        len(p["off"]),
                        round(p["top"] * 1e3, 2),
                        round(med, 3),
                        u["candidates"],
                        u["attempts"],
                        u["extractions"],
                        u["positive"],
                        u["solved"],
                        u["quiet"],
                        max(max(r["shift_mm"]) for r in p["remove"]),
                        tag,
                        j,
                    ]
                )
    with (folders / "groups.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "split",
                "group_by",
                "key",
                "name",
                "scenes",
                "verified_scenes",
                "targets",
                "verified_targets",
                "trials",
                "extractions",
                "strict_positives",
                "low_disturbance_positives",
            ]
        )
        for split in ("train", "test"):
            for name, z in read(folders / "quality.json")[split]["by_group"].items():
                dim = (
                    "container"
                    if name in NAMES
                    else "generator"
                    if name in ("planar", "directed", "natural")
                    else "layout"
                )
                w.writerow(
                    [
                        split,
                        dim,
                        name,
                        NAMES.get(name, name),
                        z["scenes"],
                        z["solved_scene"],
                        z["targets"],
                        z["solved"],
                        z["attempts"],
                        z["extractions"],
                        z["positive"],
                        z["quiet"],
                    ]
                )


def summary():
    stage = STAGE / "reports"
    train = combine()
    test = combine(True)
    all_data = Counter(train["totals"])
    all_data.update(test["totals"])
    layout = read(OUT / "receipts/scene-audit.json")
    assert all_data["targets"] == 229300 and all_data["scenes"] == layout["unique_layouts"] == 36600
    res = dict(train=train, test=test, combined=all_data)
    save(stage / "quality.json", res)
    save(stage / "layouts.json", layout)
    textfile(
        stage / "no_verified_scene_ids.txt",
        "".join(f"{i:06d}\n" for i in sorted(train["empty"] + test["empty"])),
    )
    save(
        STAGE / "data-config.json",
        dict(
            dataset_format="data_v2",
            dataset_root=str(Path(os.environ["RELEASE"])),
            hand_spec=str(Path(os.environ["RELEASE"]) / "hand/hand_spec.json"),
        ),
    )
    csv_indices()
    summary = dict(
        schema="clutter-v1",
        date="2026-12-13",
        state="staging",
        scene_count=36600,
        train_scenes=36000,
        scenes_per_shard=WIDTH,
        shard_count=36600 // WIDTH,
        training_format="data_v2",
        frame="object-local metres for observations and labels, world metres for release poses and trajectories",
        quaternion="wxyz",
        robot="Sharpa right, 22-DoF, floating wrist",
        physics="MuJoCo 4.1.0",
        status=LABELS,
        axis_order=["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
        stress_steps=STRESS,
        summary=all_data,
        train=train["totals"],
        test=test["totals"],
        container_types=NAMES,
        metrics=METRICS,
        labels="extraction + six independent world loads, 2 s each",
        metadata="reports/quality.json",
        viewer="https://5090-train-kingsoft-galbot.tail1b49e4.ts.net:8443/clutter/",
    )
    print(json.dumps(summary["summary"]), flush=True)
    save(STAGE / "manifest.json", summary)


if __name__ == "__main__":
    summary()
