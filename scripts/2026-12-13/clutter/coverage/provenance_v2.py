"""Cross-check release counts against original model fingerprints, GPU guard receipts and physical records."""

from collections import Counter, defaultdict
from pathlib import Path
import os
from common import CKPT, OUT, WORK, STAGE, read, save, sha
from inventory import V, X


def rec(name):
    return read(OUT / "receipts" / (name + ".json"))


def gpu():
    gp = Path(os.environ["FOUT"])
    summary = defaultdict(list)
    ids = set()
    for parent in [OUT, gp, gp / "long", gp / "combined"]:
        for run in sorted((parent / "guard/runs").iterdir()):
            name = run.name
            groups = [
                ("fm-prod-a-", "bank_core"),
                ("extra-top", "rescue_core"),
                ("fm-coverage-", "bank_expansion"),
                ("fm-long-b-", "bank_long"),
                ("rescue-top", "rescue_expansion"),
                ("paired-top", "rescue_pairs"),
            ]
            stage = next((label for key, label in groups if name.startswith(key)), None)
            if stage is None:
                continue
            result = read(run / "result.json")
            id_check = read(run / "pid-identity.json")
            assert (
                result["status"] == "PASS" and result["exit_code"] == 0 and id_check["status"] == "PASS"
            )
            fm = read(run / "fm.json")
            cmd = read(run / "command.json")
            assert fm["weights"] == sha_model
            if "requests" in fm:
                n = name.split("top")[1].split("-")[0]
                assert fm["requests"] == sha(WORK / "extra" / ("top" + n) / "jobs.json")
            ids.add(cmd["config"]["gpu_uuid"])
            summary[stage].append(
                dict(
                    proposed=fm["candidates"],
                    admitted=fm["accepted"],
                    wall_s=result["wall_s"],
                    peak_mib=result["peak_sampled_gpu_mib"],
                )
            )
    assert len(ids) == 8
    out = {
        k: dict(
            worker_jobs=len(t),
            generated=sum(r["proposed"] for r in t),
            admitted=sum(r["admitted"] for r in t),
            worker_seconds=round(sum(r["wall_s"] for r in t), 3),
            peak_device_mib=max(r["peak_mib"] for r in t),
        )
        for k, t in summary.items()
    }
    assert out["bank_core"]["generated"] == rec("candidates")["fm_generated"]
    assert (
        out["bank_expansion"]["generated"] + out["bank_long"]["generated"]
        == rec("candidates-v2")["fm_generated"]
    )
    assert (
        out["bank_expansion"]["admitted"] + out["bank_long"]["admitted"]
        == rec("candidates-v2")["fm_admitted"]
    )
    for group, ids in [
        ("rescue_core", range(35)),
        ("rescue_expansion", range(40, 50)),
        ("rescue_pairs", [50, 51]),
    ]:
        assert out[group]["generated"] == sum(rec(f"top{n:02d}-mine")["jobs"] * 192 for n in ids)
    assert (
        out["rescue_core"]["admitted"]
        + out["rescue_expansion"]["admitted"]
        + 2 * out["rescue_pairs"]["admitted"]
        == rec("bank-directional-v2")["rows"]
    )
    return dict(
        stages=out,
        kingsoft_train_devices=8,
        physical_job_checks="exit code, GPU UUID, PID, point input, weights and direction request hash",
        generated=sum(q["generated"] for q in out.values()),
        admitted=sum(q["admitted"] for q in out.values()),
        worker_seconds=round(sum(q["worker_seconds"] for q in out.values()), 3),
    )


def lineage():
    global sha_model
    sha_model = sha(CKPT)
    old = read(V / "reports/provenance.json")
    assert old["model"]["sha256"] == sha_model and old["hand_spec"] == sha(
        STAGE / "hand/hand_spec.json"
    )
    m = read(STAGE / "manifest.json")
    full = read(STAGE / "reports/quality.json")
    parts = read(STAGE / "reports/target-isolation.json")
    assert parts["official_test_sha256"] == old["exclusion_hashes"]
    assert m["summary"] == full["combined"]
    first = Counter(old["first_pass"])
    for label in [
        "x-baseline-d",
        "x-baseline-e",
        "x-baseline-t",
        "pair-main-d",
        "pair-main-e",
        "pair-main-t",
        "pair-later-d",
        "pair-later-e",
        "pair-later-t",
    ]:
        v = rec(label)
        assert not v["errors"] and v["totals"]["attempted_targets"] == v["totals"]["targets"]
        first.update(v["totals"])
    directed = Counter(old["added_directed"])
    refined = Counter(old["added_local"])
    for i in range(40, 50):
        for key, ctr in [("recovery", directed), ("local", refined)]:
            ctr.update({k: n for k, n in rec(f"top{i}-{key}").items() if type(n) is int})
    for i in [50, 51]:
        directed.update(rec("pair-secondary" + str(i))["totals"])
    stats = first + directed + refined
    z = m["summary"]
    for a, b in [
        ("strong", "positive"),
        ("trials", "attempts"),
        ("screened", "candidates"),
        ("lifted", "extractions"),
        ("clean", "quiet"),
        ("feasible", "survivors"),
    ]:
        assert stats[a] == z[b], (a, stats[a], b, z[b])
    assert first["targets"] == z["targets"] and first["scenes"] == z["scenes"]
    assert first["strong"] == z["positive_initial"] and first["strong_scenes"] == z["solved_initial"]

    def row(p):
        return {
            k: p[k]
            for k in [
                "screened",
                "trials",
                "lifted",
                "strong",
                "clean",
                "attempted_targets",
                "feasible",
            ]
        }

    prop = {k: rec("bank-" + k + "-v2") for k in ("primary", "directional", "refined")}
    assert (
        prop["directional"]["rows"] == directed["screened"]
        and prop["refined"]["rows"] == refined["screened"]
    )
    batches = gpu()
    atlas = rec("object-index-72000")
    names = rec("title-registry")
    origins = {
        k: old[k]
        for k in ("tabletop", "model", "hand_sha", "hand_spec", "code", "sampler", "exclusion_hashes")
    }
    origins.update(
        schema="clutter-provenance/v2",
        retained_v1=rec("released"),
        gpu=batches,
        first_pass=row(first),
        extra_directions=row(directed),
        local_refinement=row(refined),
        released_banks=prop,
        base_cache=old["initial_cache"],
        new_cache=rec("candidates-v2"),
        inventory=dict(
            object_ids=atlas["ids"],
            raw_meshes=atlas["mesh_count"],
            title_registry=names["source_revision"],
            objaverse=names["count"],
            retrieval=Counter(r.get("format", "missing") for r in read(X / "retrieval.json")),
            rebuilt=sum(bool(q.get("repaired")) for q in read(STAGE / "assets/inventory.json")),
        ),
        sampling=dict(
            core=old["generator"],
            coverage="placement [12132026,id,attempt]; choice [5173,id]",
            matched="choice [4008,pair,source+100000]",
            profile_order="stable contact patch and size; source poses and oriented convex-hull facets",
            twins="shared local control bank, same ordered matched candidates on both arms",
        ),
        paired_selection=rec("paired-selection-6000"),
        backends=dict(
            simulation="MuJoCo CPU 4.1.0",
            proposal="Floating J2 + bounded IK on Kingsoft Train",
            replay="Kingsoft Train, Dev and Eval CPU",
        ),
    )
    save(STAGE / "reports/provenance.json", origins)
    print("GPU", batches)
    print("PHASES", row(first), row(directed), row(refined))


if __name__ == "__main__":
    lineage()
