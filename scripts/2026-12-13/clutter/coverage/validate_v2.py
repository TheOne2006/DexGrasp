"""Assemble the measured validation evidence, without relying on a training loss or a referral count."""

from pathlib import Path
import os
import re
import csv
import h5py
import numpy as np
from common import STAGE, OUT, WORK, read, sha, save
from partitions import END


def checks():
    reports = STAGE / "reports"
    ui = reports / "viewer"

    def rec(stem):
        return read(OUT / "receipts" / (stem + ".json"))

    def log(stem):
        return (OUT / "logs" / (stem + ".log")).read_text()

    m = read(STAGE / "manifest.json")
    total = m["summary"]
    layout = read(reports / "layouts.json")
    roles = read(reports / "target-isolation.json")
    # Some removal trajectories were already present in the calibration cache. Verify actual persisted branches.
    rm = []
    falls = []
    for i in (0, 12000, 27500, 36600, 60000):
        q = rec("falls-" + str(i))
        assert q["start"] == (falls[-1]["end"] if falls else 0)
        assert q["completed"] == q["end"] - q["start"] and not q["errors"] and q["peak"] < 2e-6
        falls.append(q)
    for i in (0, 36600, 57850, 60000, 65600):
        q = rec("removal-" + str(i))
        assert not q["errors"] and q["completed"] == q["end"] - q["start"]
        assert q["start"] == (rm[-1]["end"] if rm else 0)
        rm.append(q)
    assert rm[-1]["end"] == falls[-1]["end"] == END
    assert sum(q["frames"] for q in falls) == sum(
        layout[k]["totals"]["fall_frames"] for k in ("train", "test", "internal")
    )
    point = rec("all-clouds-v2")
    assert point["scenes"] == END and point["verified_blocks"] == m["shard_count"]
    assert (
        point["instances"] == point["matching_masks"] == total["instances"]
        and not point["byte_mismatches"]
    )
    assert sha(STAGE / "code/pipeline/DexGrasp/geometry/mesh.py") == point["sampler_sha256"]
    depth = rec("checked-depth-v2")
    assert (
        depth["verified"] == total["positive"]
        and depth["nearest_surface_queries"] == 32 * total["positive"]
    )
    assert depth["over_1um"] == depth["reproduced_canonical"] == len(depth["reviewed_rows"])
    assert all(v["project_recomputed_m"] == v["label_m"] for v in depth["reviewed_rows"])
    save(reports / "palm-depth.json", depth)
    inputs = rec("proposals-verified-v2")
    assert (
        inputs["offers"] == total["candidates"]
        and inputs["attempts"] == total["attempts"]
        and inputs["h32_checked"] == m["shard_count"]
    )
    assert max(inputs[k] for k in ["max_rot_or_joint_error", "max_t_error", "max_h32_error"]) < 2.0e-6
    independent = rec("independent-replay-v2")
    assert (
        independent["scenes"] >= 120
        and independent["trials"] >= 300
        and independent["max_delta"] < 2e-6
    )
    replay = read(WORK / "rerun-v2/summary.json")
    assert replay["assets"] == layout["target_pairs"] and not replay["failed_blocks"]
    assert (
        replay["total"]["scenes"] == END and replay["total"]["solved_scenes"] == total["solved_scene"]
    )
    for k, v in replay["inputs"].items():
        assert sha(STAGE / k) == v, (k, "reference drift")
    for key in ["test", "internal"]:
        a = replay["by_split"][key]
        b = m[key]
        assert (
            a["trials"] == b["attempts"]
            and a["extracted"] == b["extractions"]
            and a["positive"] == b["positive"]
        )
    for label in ["official_reference", "cross_split_target_overlap", "context_only_alias_ids"]:
        assert label in roles
    assert not any(roles["cross_split_target_overlap"].values()) and not any(
        roles["splits"]["train"]["proposed"]["official_overlap"].values()
    )
    assert (
        roles["official_reference"]["oid"]
        == roles["splits"]["test"]["proposed"]["distinct"]["oid"]
        == 2139
    )
    assert len(roles["context_only_alias_ids"]) == 42
    minimal = read(OUT / "qa/standalone/checks.json")
    assert len(minimal["checks"]) == 5 and "passed autonomous CPU reader" in log("v2-standalone")
    assert "PASS all documented generator and subset examples" in log("docs-batch-examples")
    factory = rec("factory-smoke-v2")
    controls = rec("factory-roles-v2")
    assert len({v["container"] for v in factory}) == 17 and len({v["structure"] for v in factory}) == 13
    assert [v["blocked"] for v in controls] == [True, True, False, False, False]
    assert controls[2]["candidate_targets"] == controls[3]["candidate_targets"] == 3
    batch = rec("portable-batch")
    # New attempt records also carry the control mode and loaded rollout hash.
    expected_fields = batch.get("individual_fields", 256)
    assert batch["batch_workers_1"]["equal_fields"] == batch["batch_workers_4"]["equal_fields"] == expected_fields > 0
    readers = rec("reader-v2")
    assert {r["split"]: r["count"] for r in readers["readers"]} == {
        k: m[k]["positive"] for k in ("train", "test")
    }
    assert readers["forward"]["shape"] == [1, 2, 3, 21, 3]
    web = rec("web-audit-v2")
    asset = rec("web-assets-v2")
    objects = rec("objects-web")
    catalog = rec("object-index-72000")
    assert web == dict(scenes=END, attempts=total["attempts"])
    assert asset["verified"] == objects["verified"] == 27841 and not objects["errors"]
    assert (
        catalog["used"] == 27975
        and catalog["active"] == 27933
        and catalog["targets"] == total["targets"]
    )
    assert catalog["solved_ids"] == sum(
        roles["splits"][k]["positive"]["distinct"]["oid"] for k in ["train", "internal", "test"]
    )
    for q in ["web-audit-v2", "object-index-72000", "objects-web", "pairs-72000"]:
        assert rec(q) == rec("rebuilt-v2/" + q)
    assert rec("rebuilt-v2/rig") == read(OUT / "qa/rig.json")
    assert rec("dashboard-v2")["mirror_match"]
    assert rec("pairs-72000")["controller_error"] < 1e-7
    spatial = rec("spatial-72000")
    assert (
        spatial["instances"] == total["instances"] and spatial["total_positives"] == total["positive"]
    )
    projection = rec("projection-reference")
    assert projection["total_pixel_errors"] == 0
    with h5py.File(reports / "spatial.h5") as f:
        off = f["offset"][:]
        assert len(off) == END + 1 and off[-1] == total["instances"]
        assert (f["visible_fraction"][:] >= 0).all() and (f["visible_fraction"][:] <= 1).all()
        assert np.array_equal(f["trials"][:] > 0, f["as_target"][:])
        assert np.all(f["positives"][:] <= f["trials"][:])
        assert int(f["trials"][:].sum()) == total["attempts"]
    summary = read(ui / "verification-v2.json")
    suite = read(ui / "shape-qa-v2.json")
    rolecheck = read(ui / "role-verification.json")
    assert len(summary["observations"]) == 17 and not summary["err"] and not suite["errs"]
    assert not any(r["failed"] or r["overflow"] for r in summary["observations"])
    assert len(suite["rows"]) == 30 and rolecheck["passed"] and rolecheck["emptyIntersection"]
    assert not rolecheck["errors"]
    for k in ("objects-qa", "annotations-qa", "pairs-qa"):
        q = read(ui / (k + ".json"))
        assert q["passed"] and not q["errors"]
    browser = dict(
        passed=True,
        channel="Google Chrome",
        containers=17,
        structures=13,
        viewports_px=[320, 1536],
        split_and_background=rolecheck["passed"],
        scene_checks=len(summary["observations"]),
        object_checks=len(read(ui / "objects-qa.json")["evidence"]),
        pair_checks=len(read(ui / "pairs-qa.json")["evidence"]),
        details=len(read(ui / "annotations-qa.json")["checks"]),
    )
    assert rec("verified-roles-v2") == roles
    roles_log = log("final-role-proof")
    assert "Ran 4 tests" in roles_log and "verbatim proof comparison passed" in roles_log
    tests = log("v2-project-regression-b")
    count = int(re.search(r"Ran (\d+) tests", tests).group(1))
    assert count == 66 and tests.rstrip().endswith("OK")
    root = Path(os.environ["WEB"])
    current = read(root / "data/catalog.json")
    assert (
        len(current["rows"]) == m["scene_count"]
        and current["final"]
        and current["trials"] == total["attempts"]
    )
    combinations = {(r[1], r[2]) for r in current["rows"]}
    assert len(combinations) == 197
    for i, r in enumerate(current["rows"]):
        assert (
            i == r[0]
            and r[12] in ("train", "internal", "test")
            and r[13] == (1 if 57600 <= i < 60000 else r[3])
        )
    from collections import Counter

    dc = Counter()
    with (reports / "objects.csv").open(encoding="utf-8-sig") as file:
        for item in csv.DictReader(file):
            dc.update(
                ids=1,
                active=int(int(item["attempts"]) > 0),
                solved=int(int(item["strict_positives"]) > 0),
                attempts=int(item["attempts"]),
                positive=int(item["strict_positives"]),
            )
    assert (
        dc["ids"] == m["object_ids"]
        and dc["active"] == m["target_ids"]
        and dc["solved"] == catalog["solved_ids"]
    )
    assert dc["attempts"] == total["attempts"] and dc["positive"] == total["positive"]
    out = dict(
        schema="clutter-verification/v2",
        layout_replay=falls,
        drop_frames=sum(q["frames"] for q in falls),
        removed_instances=total["instances"],
        verified_blocks=m["shard_count"],
        regenerated_observations=point,
        depth_crosscheck={k: v for k, v in depth.items() if k != "reviewed_rows"},
        candidate_checks=inputs,
        native_reexecution=replay,
        python_reexecution=independent,
        official_test=roles["official_reference"],
        cross_split_overlap=roles["cross_split_target_overlap"],
        projection_reference=projection,
        spatial=spatial,
        web=web,
        mesh=objects,
        atlas=catalog,
        rig=rec("rebuilt-v2/rig"),
        portable_reader=minimal,
        readers=readers,
        browser=browser,
        project_tests_passed=count,
        role_tests_passed=4,
        role_identity_verified_twice=True,
        generator=factory,
        generator_roles=controls,
        generator_batch=batch,
        pair_statistics=read(reports / "matched.json")["counts"],
        combinations_used=len(combinations),
        lookup_hashes={
            p: sha(root / p)
            for p in [
                "data/catalog.json",
                "data/objects/catalog.bin",
                "data/pairs.json",
                "data/sharpa.mesh",
                "data/overview.json",
            ]
        },
    )
    save(reports / "validation.json", out)
    print(
        "Verified", out["drop_frames"], "drop frames and", out["removed_instances"], "removal branches"
    )
    print(out["browser"], out["project_tests_passed"], out["native_reexecution"]["total"])


if __name__ == "__main__":
    checks()
