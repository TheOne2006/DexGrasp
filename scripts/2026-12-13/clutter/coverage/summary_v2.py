"""Assemble verified Clutter v2 data_v2 splits and scenario-level statistics."""

import csv
import json
import os
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import asdict
from common import OUT, STAGE, WORK, read, save
from partitions import part, blocks, filename, END, PARTS, targets
from playback import LABELS, STRESS, METRICS
from containers import NAMES
from release_index import textfile

OUTPUT = STAGE / "reports"
SPLITS = ("train", "internal", "test")
VIEWER = "https://5090-train-kingsoft-galbot.tail1b49e4.ts.net:8443/clutter/"


def combine(split, layout):
    file = (
        STAGE / "splits" / (split + ".jsonl")
        if split != "internal"
        else OUTPUT / "internal-holdout.jsonl"
    )
    tmp = file.with_suffix(".partial")
    summary = Counter()
    outcomes = Counter()
    sources = Counter()
    verified = Counter()
    groups = defaultdict(Counter)
    empty = []
    fk = err = 0.0
    clearance = 2.0
    with tmp.open("w", buffering=2**20) as dest:
        for i in blocks(split):
            tag = filename(i)
            receipt = read(WORK / "audit" / (tag + ".json"))
            assert receipt["hashes"] == read(WORK / "packed" / (tag + ".json"))["hashes"]
            t = receipt["totals"]
            if "instances" not in t:
                t["instances"] = t["targets"]
            assert (
                t["scenes"] == 50
                and sum(receipt["status"].values()) == t["attempts"]
                and sum(receipt["source_good"].values()) == t["positive"]
            )
            summary.update(t)
            outcomes.update(receipt["status"])
            sources.update(receipt["source"])
            verified.update(receipt["source_good"])
            fk = max(fk, receipt["maximum_fk_error"])
            err = max(err, receipt["max_clearance_error"])
            clearance = min(clearance, receipt["minimum_clearance"])
            empty.extend(receipt["no_verified"])
            for key, g in receipt["by_category"].items():
                if "instances" not in g:
                    g["instances"] = g["targets"]
                groups[key].update(g)
            groups["cohort_" + part(i).source].update(t)
            for j in range(t["positive"]):
                dest.write('{"shard":"shards/' + tag + '.h5","grasp_index":' + str(j) + "}\n")
    assert summary["scenes"] == len(empty) + summary["solved_scene"]
    assert all(summary[k] == layout[split]["totals"][k] for k in ["scenes", "instances", "targets"])
    assert sum(sources.values()) == summary["attempts"]
    tmp.replace(file)
    return dict(
        totals=summary,
        by_group=groups,
        empty=empty,
        outcomes=outcomes,
        sources=sources,
        verified_by_source=verified,
        maximum_FK_error_m=fk,
        maximum_clearance_recheck_error_m=err,
        min_extraction_clearance_m=clearance,
    )


def csvs(result):
    with (OUTPUT / "scenes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "scene_id split cohort container name recipe structure instances targets positive_instances positive_grasps attempts extracted quiet has_strict bottom_width_mm bottom_depth_mm height_mm elevated control_p gap_median_mm max_removal_mm focus_slot pair_id twin gap_to_distractor_mm shard local_row".split()
        )
        for a in blocks():
            tag = filename(a)
            for j, line in enumerate((STAGE / "scenes" / (tag + ".jsonl")).read_text().splitlines()):
                s = json.loads(line)
                b = s["bin"]
                p = s["physics"]
                t = s["tally"]
                sid = s["id"]
                n = s["n"]
                role = part(sid)
                assert s["split"] == role.split and a + j == sid and len(targets(s)) == t["targets"]
                import numpy as np

                gap = (np.asarray(p["neighbor_mm"]) + np.eye(n) * 10000).min(1)
                w.writerow(
                    [
                        sid,
                        role.split,
                        role.source,
                        b["family"],
                        NAMES[b["family"]],
                        s["recipe"],
                        s["requested"],
                        n,
                        t["targets"],
                        t["solved"],
                        t["positive"],
                        t["attempts"],
                        t["extractions"],
                        t["quiet"],
                        t["solved_scene"],
                        *[round(b[k] * 1e3, 2) for k in ("width", "depth", "height")],
                        len(p["off"]),
                        s["p"],
                        round(float(np.median(gap)), 3),
                        max(max(data["shift_mm"]) for data in p["remove"]),
                        s.get("focus_instance", ""),
                        s.get("pair", ""),
                        s.get("twin", ""),
                        s.get("pair_gap_mm", ""),
                        tag,
                        j,
                    ]
                )
    with (OUTPUT / "groups.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        fields = (
            "scenes solved_scene instances targets solved attempts extractions positive quiet".split()
        )
        w.writerow(["split", "dimension", "key", "label", *fields])
        for split in SPLITS:
            for k, ct in result[split]["by_group"].items():
                level = (
                    "cohort"
                    if k.startswith("cohort_")
                    else "container"
                    if k in NAMES
                    else "generator"
                    if k in ("planar", "natural", "directed")
                    else "structure"
                )
                w.writerow([split, level, k, NAMES.get(k, k), *[ct[v] for v in fields]])


def main():
    assert len(list((STAGE / "scenes").glob("*.jsonl"))) == END // 50
    layout = read(OUT / "receipts/scene-audit-v2.json")
    result = {k: combine(k, layout) for k in SPLITS}
    combined = sum((Counter(z["totals"]) for z in result.values()), Counter())
    assert combined["scenes"] == END and combined["instances"] - combined["targets"] == 7789
    assert combined["targets"] >= 320584 and combined["positive"] >= 408677
    result["combined"] = combined
    save(OUTPUT / "quality.json", result)
    save(OUTPUT / "layouts.json", layout)
    textfile(
        OUTPUT / "no_verified_scene_ids.txt",
        "".join(
            f"{sid:06d}\n" for sid in sorted(k for split in SPLITS for k in result[split]["empty"])
        ),
    )
    root = Path(os.environ["RELEASE"])
    save(
        STAGE / "data-config.json",
        dict(
            dataset_format="data_v2",
            dataset_root=str(root),
            hand_spec=str(root / "hand/hand_spec.json"),
        ),
    )
    m = dict(
        schema="clutter-v2",
        date="2026-12-13",
        state="staging",
        scene_count=END,
        core_layouts=60000,
        matched_pairs=6000,
        composition_groups=66000,
        train_scenes=combined["scenes"] - 3000,
        partitions=[asdict(p) for p in PARTS],
        scenes_per_shard=50,
        shard_count=END // 50,
        indexed_shard_count=sum(1 for p in blocks() if part(p).split != "internal"),
        training_format="data_v2",
        frame="object frame for observations and labels; world frame for simulations; metres",
        quaternion="wxyz",
        robot="Sharpa right, 22 joints, floating wrist",
        physics="MuJoCo 4.1.0",
        status=LABELS,
        axis_order=["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
        stress_steps=STRESS,
        summary=combined,
        **{k: result[k]["totals"] for k in SPLITS},
        container_types=NAMES,
        metrics=METRICS,
        labels="extraction + 6 independent loads of 1mg for 2s each",
        object_ids=27975,
        target_ids=27933,
        unique_meshes=27841,
        metadata="reports/quality.json",
        test_definition="New synthetic layouts with Dexonomy official test target IDs. Internal holdout is separately indexed.",
        viewer=VIEWER,
        atlas=VIEWER + "objects.html",
    )
    assert m["train_scenes"] == result["train"]["totals"]["scenes"]
    save(STAGE / "manifest.json", m)
    print(json.dumps({k: m[k] for k in ("summary", "train", "test", "internal")}), flush=True)
    csvs(result)


if __name__ == "__main__":
    main()
