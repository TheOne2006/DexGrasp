"""Verify release identity, create the complete checksum ledger, then expose one atomic data directory."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import OFFICIAL, OUT, STAGE, WORK, read, save, sha


def files(root):
    result = []
    for p in root.rglob("*"):
        if (
            p.is_symlink()
            or p.name.startswith(".")
            or p.suffix in (".tmp", ".partial", ".log", ".pyc", ".so")
        ):
            raise RuntimeError(f"unexpected release entry {p.relative_to(root)}")
        if p.is_file() and p.name != "SHA256SUMS":
            result.append(str(p.relative_to(root)))
    return sorted(result)


def ledger(root, paths, saved=None):
    saved = saved or {}

    def one(rel):
        p = root / rel
        st = p.stat()
        if rel in saved and saved[rel][0:2] == [st.st_size, st.st_mtime_ns]:
            return saved[rel]
        return [st.st_size, st.st_mtime_ns, sha(p)]

    with ThreadPoolExecutor(12) as pool:
        return dict(zip(paths, pool.map(one, paths), strict=True))


def validate(root, d):
    coverage = read(root / "reports/quality.json")["combined"]
    manifest = read(root / "manifest.json")
    labels = 0
    for phase in ("train", "test"):
        n = sum(1 for row in (root / "splits" / (phase + ".jsonl")).open() if row.strip())
        assert n == manifest[phase]["positive"]
        labels += n
    assert coverage["positive"] == labels and labels == manifest["summary"]["positive"]
    for folder in ("rollouts", "scenes", "shards", "interventions"):
        assert len(list((root / folder).iterdir())) == 732
    for i in range(732):
        stem = ("train" if i < 720 else "test") + f"-{i:04d}"
        audit = read(WORK / "audit" / (stem + ".json"))
        for path, digest in audit["hashes"].items():
            assert d[path][2] == digest, path
        assert (
            d["interventions/" + stem + ".h5"][2]
            == read(WORK / "web-audit" / (stem + ".json"))["sha256"]
        )
    for m in read(root / "assets/geometry.json"):
        assert d["assets/objects/" + m["sha"] + ".npz"][2] == m["bundle_sha256"]
    for k, file in [("primary", "proposals"), ("directional", "directed"), ("refined", "refinements")]:
        assert d["assets/" + file + ".h5"][2] == read(OUT / "receipts" / f"bank-{k}.json")["sha256"]
    for p in (
        "code/inspect_scene.py",
        "code/make_scene.py",
        "code/viewer/app.jsx",
        "code/pipeline/batch.py",
        "README.md",
        "SCHEMA.md",
        "reports/validation.json",
        "reports/provenance.json",
    ):
        assert d[p][0] > 0, p
    print(
        "all blocks and mesh identities pass",
        len(d),
        "files",
        sum(v[0] for v in d.values()),
        "bytes",
        flush=True,
    )


def main(mode):
    root = Path(os.environ["RELEASE"])
    receipt = OUT / "receipts/seal-stage.json"
    if mode == "prepare":
        d = ledger(STAGE, files(STAGE))
        validate(STAGE, d)
        save(receipt, d)
    elif mode == "publish":
        from release_index import textfile

        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        assert root.parent == STAGE.parent and STAGE.is_dir()
        from DexGrasp.data.audit_receipt import verified_identity

        ident = verified_identity(
            STAGE,
            0.2,
            STAGE / "reports/training-audit.json",
            dataset_format="data_v2",
            official_test_root=OFFICIAL,
        )
        m = read(STAGE / "manifest.json")
        assert all(ident["samples"][s] == m[s]["positive"] for s in ("train", "test"))
        m.update(state="ready", training_receipt="reports/training-audit.json", sha256="SHA256SUMS")
        save(STAGE / "manifest.json", m)
        d = ledger(STAGE, files(STAGE), read(receipt))
        validate(STAGE, d)
        textfile(STAGE / "SHA256SUMS", "".join(v[2] + "  " + k + "\n" for k, v in d.items()))
        STAGE.rename(root)
        print("published", root, flush=True)
    elif mode == "verify":
        ref = {v[66:]: v[:64] for v in (root / "SHA256SUMS").read_text().splitlines()}
        paths = files(root)
        assert sorted(ref) == paths
        d = ledger(root, paths)
        for name, item in d.items():
            if item[2] != ref[name]:
                raise ValueError(f"changed {name}")
        validate(root, d)
        rec = dict(
            bytes=sum(x[0] for x in d.values()) + (root / "SHA256SUMS").stat().st_size,
            files=len(d) + 1,
            verified=len(d),
            index_hash=sha(root / "SHA256SUMS"),
            manifest_hash=sha(root / "manifest.json"),
        )
        save(OUT / "receipts/released.json", rec)
        print(json.dumps(rec), flush=True)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main(sys.argv[1])
