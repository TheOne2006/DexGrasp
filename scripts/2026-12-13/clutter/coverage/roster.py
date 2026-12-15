"""Normalize the full roster and assign roles before selecting any new target."""

import os
import json
import gzip
import hashlib
import re
from pathlib import Path
from collections import Counter
from common import OUT, WORK, read, save
from inventory import X, geometry_sig, official_test
from profile_objects import profile
from mesh_bank import convert

F = Path(os.environ["FWORK"])


def title(o):
    name = o["oid"]
    label = o.get("category", "")
    if o["dataset"] == "DGN_5k":
        name = re.sub(r"(_[a-f0-9]{24,40})$", "", name)
        parts = name.split("_")
        if parts[0] in ("mujoco", "core", "ddg", "sem"):
            parts = parts[1:]
        name = " ".join(parts).strip() or "DGN"
    else:
        name = o.get("title") or label.replace("_", " ") or "Objaverse " + o["oid"][:8]
    return name[:92]


def resolve():
    rows = read(X / "roster.json")
    fixes = {r["oid"]: r for r in read(X / "corrected.json")}
    byuid = {o["uid"]: o for o in read(X / "retrieval.json")}
    bad = {r[0] for r in read(X / "conversion.json") if not r[2]}
    geom_id = {r[0]: r[1] for r in read(X / "conversion.json") if r[2]}
    profiles = {}
    for name in ["official", "extra"]:
        profiles.update(
            {v["oid"]: v for v in json.load(gzip.open(X / "profiles" / (name + ".json.gz")))}
        )
    for r in rows:
        oid = r["oid"]
        if oid in bad:
            directory = X / "corrected" / oid
            z = fixes.get(oid, {})
            if (
                oid.startswith("b06cbd9")
                and not (directory / "urdf/meshes").exists()
                and (X / "alternative-collision.json").exists()
            ):
                z = read(X / "alternative-collision.json")
                directory = Path(z["root"])
            p = directory / "mesh/simplified.obj"
            if not p.exists():
                raise RuntimeError((oid, "no original visual"))
            raw = p.read_bytes()
            r.update(sha=hashlib.sha256(raw).hexdigest(), geom=geometry_sig(raw), root=str(directory))
            r.pop("reason", None)
            if oid in byuid:
                r.update(
                    {
                        k: v
                        for k, v in byuid[oid].items()
                        if k in ("title", "source", "digest", "author", "license")
                    }
                )
            if not (WORK / "meshes" / (r["sha"] + ".npz")).exists():
                if not list((directory / "urdf/meshes").glob("*.obj")):
                    raise RuntimeError((oid, "decomposition pending"))
                result = convert(r)
                if result.get("error"):
                    raise RuntimeError((oid, result))
            q = z.get("profile") or profile(r)
            if q.get("options"):
                profiles[oid] = q
            r["repaired"] = True
        else:
            assert r["sha"] == geom_id[oid]
        r["title"] = title(r)
    test_sets = {k: {r[k] for r in rows if r["official"] == "test"} for k in ["sha", "geom"]}
    old_sets = {
        k: {
            r[k]
            for r in rows
            if r["v1"] == "test" or ("protected" in r["exclude"] and r["official"] != "test")
        }
        for k in ["sha", "geom"]
    }
    old_sets["ids"] = {r["oid"] for r in rows if r["v1"] == "test" or "protected" in r["exclude"]}
    new = {}
    for j, r in enumerate(rows):
        oid = r["oid"]
        overlap = any(r[k] in test_sets[k] for k in ("sha", "geom"))
        if oid in official_test:
            role = "official"
        elif overlap:
            role = "context"
        elif oid in old_sets["ids"] or any(r[k] in old_sets[k] for k in ("sha", "geom")):
            role = "internal"
        else:
            role = "train"
        if r["v1"]:
            assert role == ("train" if r["v1"] == "train" else "internal")
        if role == "train":
            assert not overlap and oid not in official_test
        if role == "official":
            assert oid in official_test
        r.update(index=j, role=role, have_profile=(oid in profiles))
        if not r["v1"] and oid in profiles:
            new[oid] = profiles[oid]
    assert len(rows) == len({o["oid"] for o in rows}) == 27975
    save(X / "all.json", rows)
    save(
        OUT / "receipts/atlas-roles.json",
        dict(
            roster=len(rows),
            meshes=len(set(r["sha"] for r in rows)),
            classes=Counter(r["role"] for r in rows),
            official=Counter(r["official"] for r in rows),
            approved_new=Counter(r["role"] for r in rows if not r["v1"] and r["have_profile"]),
            only_geometry=[r["oid"] for r in rows if not r["v1"] and not r["have_profile"]],
        ),
    )
    with gzip.open(X / "profiles/complete.json.gz", "wt", compresslevel=3) as f:
        json.dump(new, f, separators=(",", ":"))
    print(read(OUT / "receipts/atlas-roles.json"))


if __name__ == "__main__":
    resolve()
