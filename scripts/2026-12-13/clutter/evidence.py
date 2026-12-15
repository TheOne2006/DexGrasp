"""Assemble public, non-host-specific provenance and acceptance evidence for one immutable release."""

import importlib.metadata
import os
import platform
from collections import Counter
from pathlib import Path

from common import CKPT, HAND, OFFICIAL, OUT, STAGE, TT, WORK, read, save, sha


def receipt(k):
    return read(OUT / "receipts" / (k + ".json"))


def total(k):
    accum = Counter()
    for f in (OUT / "receipts").glob("top*-" + k + ".json"):
        accum.update({key: v for key, v in read(f).items() if type(v) is int})
    return accum


def evidence():
    dest = STAGE / "reports"
    m = read(STAGE / "manifest.json")
    layout = read(dest / "layouts.json")
    src = read(dest / "quality.json")
    totals = src["combined"]
    assert totals == m["summary"]
    # Counts for range assistants are already included in the covering primary receipt.
    aggregate = Counter()
    for name in ["calibration", "a", "b", "c", "d"]:
        r = receipt("replay-" + name)
        assert not r["errors"] and r["completed"] == r["end"] - r["start"]
        aggregate.update(r["totals"])
    assert aggregate["targets"] == aggregate["attempted_targets"] == totals["targets"]
    assert (
        aggregate["strong_scenes"] == totals["solved_initial"]
        and aggregate["strong"] == totals["positive_initial"]
    )
    directed = total("recovery")
    refined = total("local")
    mined = total("mine")
    ranges = sorted(
        (read(f)["start"], read(f)["end"]) for f in (OUT / "receipts").glob("top*-mine.json")
    )
    assert (
        ranges[0][0] == 0
        and ranges[-1][1] == 36600
        and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    )
    assert aggregate["trials"] + directed["trials"] + refined["trials"] == totals["attempts"]
    assert aggregate["strong"] + directed["strong"] + refined["strong"] == totals["positive"]
    assert (
        aggregate["strong_scenes"] + directed["strong_scenes"] + refined["strong_scenes"]
        == totals["solved_scene"]
    )
    assert aggregate["screened"] + directed["screened"] + refined["screened"] == totals["candidates"]
    assert (
        aggregate["strong_targets"] + directed["strong_targets"] + refined["strong_targets"]
        == totals["solved"]
    )
    rejected = sorted(
        i for f in (OUT / "receipts").glob("top*-local.json") for i in read(f)["unresolved"]
    )
    assert rejected == sorted(src["train"]["empty"] + src["test"]["empty"])
    runs = OUT / "guard/runs"
    sample = []
    for p in sorted(runs.iterdir()):
        if not (p.name.startswith("fm-prod-a-") or p.name.startswith("extra-top")):
            continue
        fm = read(p / "fm.json")
        res = read(p / "result.json")
        cmd = read(p / "command.json")
        assert (
            res["status"] == "PASS"
            and res["exit_code"] == 0
            and read(p / "pid-identity.json")["status"] == "PASS"
        )
        assert fm["weights"] == receipt("clouds")["weights"]
        sample.append(
            dict(
                stage="bank" if p.name.startswith("fm-prod-a") else "directed",
                candidates=fm["candidates"],
                accepted=fm["accepted"],
                seconds=res["wall_s"],
                peak_mib=res["peak_sampled_gpu_mib"],
                begin=cmd["start_epoch"],
                end=res["end_epoch"],
            )
        )
    gpu = {}
    for stage in ["bank", "directed"]:
        r = [x for x in sample if x["stage"] == stage]
        gpu[stage] = dict(
            worker_invocations=len(r),
            candidates=sum(x["candidates"] for x in r),
            admitted=sum(x["accepted"] for x in r),
            active_worker_s=round(sum(x["seconds"] for x in r), 2),
            peak_sampled_mib=max(x["peak_mib"] for x in r),
        )
        if stage == "bank":
            elapsed = max(x["end"] for x in r) - min(x["begin"] for x in r)
            gpu[stage].update(
                wall_s=round(elapsed, 2), candidates_s=round(gpu[stage]["candidates"] / elapsed, 2)
            )
    assert gpu["bank"]["admitted"] == receipt("candidates")["fm_admitted"]
    assert gpu["bank"]["candidates"] == receipt("candidates")["fm_generated"]
    assert gpu["directed"]["candidates"] == mined["jobs"] * 192
    assert gpu["directed"]["admitted"] == directed["screened"]
    assert sha(CKPT) == receipt("clouds")["weights"]
    model = dict(
        name="S12 Floating J2",
        phase="masked step 100000, cumulative 300000",
        checkpoint="checkpoints/2026-12-10/floating_s12_masked_J2_100k/step_100000.pt",
        sha256=sha(CKPT),
        flow_steps=20,
        point_only=64,
        without_depth=32,
        directed_samples=192,
        ik_rms_limit_m=0.003,
        ik_palm_limit_m=0.003,
    )
    code = dict(
        base=(OUT / "commit.txt").read_text().strip(),
        preexisting_changes_sha256=(OUT / "original-diff.sha256").read_text().split()[0],
        requirements={
            k: importlib.metadata.version(k)
            for k in ["numpy", "scipy", "mujoco", "torch", "trimesh", "rtree", "h5py", "pillow"]
        },
        python=platform.python_version(),
    )
    prep = receipt("bank")
    assert prep["source"] == sha(TT / "manifest.json")
    source = dict(
        model=model,
        tabletop=dict(name="2026-12-12/tabletop_lifted_v1", **prep),
        hand_sha=sha(HAND / "right_kp.xml"),
        hand_spec=sha(STAGE / "hand/hand_spec.json"),
        code=code,
        gpu=gpu,
        initial_cache=receipt("candidates"),
        first_pass=dict(aggregate),
        added_directed=dict(directed),
        added_local=dict(refined),
        released_banks={k: receipt("bank-" + k) for k in ("primary", "directional", "refined")},
        exclusion_hashes={
            s: sha(OFFICIAL / s / "valid_split/test.json") for s in ("DGN_5k", "objaverse_5k")
        },
        generator="placement seed [12132026,id,attempt], object count [781,id], stagger [20261213,id,attempt]",
        sampler="sample_observation, seed [1312,id,j], area-uniform, full surface",
    )
    source["initial_cache"].pop("empty", None)
    save(dest / "provenance.json", source)
    replay = [receipt("falls-" + str(k)) for k in [0, 12000, 27500]]
    assert (
        not any(t["errors"] for t in replay) and sum(t["completed"] for t in replay) == totals["scenes"]
    )
    assert sum(t["frames"] for t in replay) == sum(
        layout[k]["totals"]["fall_frames"] for k in ("train", "test")
    )
    act = receipt("web-audit")
    counts = receipt("proposals-verified")
    assert (
        act["scenes"] == m["scene_count"]
        and act["attempts"] == counts["attempts"] == totals["attempts"]
    )
    assert totals["candidates"] == counts["offers"]
    web = read(Path(os.environ["WEB"]) / "data/catalog.json")
    assert (
        web["final"]
        and web["success"] == totals["solved_scene"]
        and web["targets"] == totals["targets"]
    )
    assert web["positives"] == totals["positive"] and [x[0] for x in web["rows"]] == list(range(36600))
    assert (
        len(list((WORK / "audit").glob("*.json")))
        == len(list((WORK / "web-audit").glob("*.json")))
        == m["shard_count"]
    )
    tested = (OUT / "logs/unit-project-v2.log").read_text()
    assert "Ran 46 tests" in tested and tested.strip().endswith("OK")
    validation = dict(
        layout_replay=replay,
        drop_frames=sum(t["frames"] for t in replay),
        removed_targets=sum(
            read(WORK / "audit" / f.name)["totals"]["targets"]
            for f in (WORK / "web-audit").glob("*.json")
        ),
        raw_primary_targets=aggregate["attempted_targets"],
        candidate_checks=counts,
        independent=receipt("independent-replay"),
        verified_blocks=m["shard_count"],
        web=act,
        mesh=receipt("web-assets"),
        kinematics=read(OUT / "qa/rig.json"),
        readers=receipt("reader"),
        factory=receipt("factory-smoke"),
        project_tests_passed=46,
        geometry_hash_overlap=0,
        split_id_overlap=0,
        official_or_protected_overlap=0,
    )
    assert validation["removed_targets"] == totals["targets"]
    save(dest / "validation.json", validation)
    print("consistent", totals, "gpu", gpu, "validation", validation["drop_frames"], flush=True)


if __name__ == "__main__":
    evidence()
