"""Resolve object titles and attributions in bulk from the pinned Objaverse 1.0 registry."""

import csv
import gzip
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from common import OUT, STAGE, read, save, sha

PIN = "d77892b9b88fbd7967754d6f022fe8fe2bec15a9"
BASE = "https://huggingface.co/datasets/allenai/objaverse/resolve/" + PIN + "/"
TREE = "https://huggingface.co/api/datasets/allenai/objaverse/tree/" + PIN + "/metadata"
cache = Path(os.environ["X"]) / "public-meta"


def request(url, tmp):
    proc = subprocess.run(
        [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "10",
            "--max-time",
            "75",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--max-filesize",
            "10485760",
            "-o",
            str(tmp),
            url,
        ],
        capture_output=True,
    )
    if proc.returncode:
        raise RuntimeError(("download", tmp.name, proc.returncode))


def clean(text, limit=160):
    return " ".join(
        "".join(c for c in str(text or "") if not unicodedata.category(c).startswith("C")).split()
    )[:limit]


def load_chunk(row):
    name = row["path"]
    if not re.fullmatch(r"metadata/\d{3}-\d{3}\.json\.gz", name):
        raise ValueError(name)
    dest = cache / Path(name).name
    if not dest.is_file():
        tmp = dest.with_suffix(".part")
        request(BASE + name, tmp)
        assert sha(tmp) == row["lfs"]["oid"]
        tmp.replace(dest)
    assert dest.stat().st_size == row["size"] and sha(dest) == row["lfs"]["oid"]
    with gzip.open(dest, "rt") as handle:
        lookup = json.load(handle)
    result = {}
    for u in set(lookup) & requested:
        r = lookup[u]
        assert r["uid"] == u
        user = r.get("user") or {}
        license_code = r.get("license")
        if isinstance(license_code, dict):
            license_code = license_code.get("slug")
        categories = [
            clean(a.get("name"), 64) for a in (r.get("categories") or []) if isinstance(a, dict)
        ]
        result[u] = dict(
            source_name=clean(r.get("name"), 128) if not r.get("isAgeRestricted") else "",
            author=clean(user.get("displayName") or user.get("username"), 96),
            license=clean(license_code, 50),
            source_categories=categories,
            annotation_file=dest.name,
        )
    return result


def collect():
    global requested
    cache.mkdir(exist_ok=True)
    if not (cache / "tree.json").exists():
        request(TREE, cache / "tree.json")
    rows = read(cache / "tree.json")
    assert len(rows) == 160
    requested = {
        r["oid"] for r in read(STAGE / "assets/inventory.json") if r["dataset"].startswith("objaverse")
    }
    t = time.monotonic()
    out = {}
    errors = []
    with ThreadPoolExecutor(7) as ex:
        tasks = {ex.submit(load_chunk, r): r["path"] for r in rows}
        for j, f in enumerate(as_completed(tasks), 1):
            try:
                out.update(f.result())
            except Exception as e:
                errors.append((tasks[f], repr(e)))
            if j % 10 == 0:
                print(j, len(out), len(errors), round(time.monotonic() - t, 2), flush=True)
    save(cache / "names.json", out)
    info = dict(
        source_revision=PIN,
        registry=TREE,
        requested=len(requested),
        count=len(out),
        errors=errors,
        missing=sorted(requested - set(out)),
        named=sum(bool(q["source_name"]) for q in out.values()),
        author=sum(bool(q["author"]) for q in out.values()),
        license=Counter(q["license"] for q in out.values()),
    )
    save(OUT / "receipts/title-registry.json", info)
    print(str(info)[:520], flush=True)
    if errors:
        raise RuntimeError(errors[:3])


def csv_text(value):
    x = str(value)
    return "'" + x if x[:1] in ("@", "+", "-", "=") else x


def enrich():
    mapping = read(cache / "names.json")
    orig = read(STAGE / "assets/inventory.json")
    index = read(OUT / "receipts/title-registry.json")
    assert not index["errors"] and len(mapping) == index["count"]
    before = 0
    after = 0
    for r in orig:
        uid = r["oid"]
        if uid not in mapping:
            continue
        m = mapping[uid]
        for k, v in m.items():
            if v:
                r[k] = v
        if r["title"].startswith("Objaverse "):
            before += 1
            if r.get("source_name"):
                r["title"] = r["source_name"]
        if r["title"].startswith("Objaverse "):
            after += 1
    raw = STAGE / "assets"
    save(raw / "inventory.json", orig)
    tmp = raw / "sources.next"
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "object_id",
                "source",
                "official_split",
                "mesh_sha256",
                "object_url",
                "author",
                "license_code",
                "reconstructed",
                "source_title",
                "source_categories",
                "annotation_chunk",
            ]
        )
        for r in orig:
            address = (
                "https://sketchfab.com/3d-models/" + r["oid"]
                if r["dataset"].startswith("objaverse")
                else "https://huggingface.co/datasets/JiayiChenPKU/Dexonomy"
            )
            w.writerow(
                [
                    r["oid"],
                    r["dataset"],
                    r["official"],
                    r["sha"],
                    address,
                    csv_text(r.get("author", "")),
                    r.get("license", ""),
                    int(r.get("repaired", False)),
                    csv_text(r.get("source_name", r["title"])),
                    ",".join(r.get("source_categories", [])),
                    r.get("annotation_file", ""),
                ]
            )
    tmp.replace(raw / "sources.csv")
    record = {k: v for k, v in index.items() if k != "errors"}
    record["metadata_sha256"] = {r["path"]: r["lfs"]["oid"] for r in read(cache / "tree.json")}
    record["unnamed_ids"] = [r["oid"] for r in orig if r["title"].startswith("Objaverse ")]
    save(raw / "source-registry.json", record)
    print("fallback titles before / after", before, after)


if __name__ == "__main__":
    {"collect": collect, "enrich": enrich}[sys.argv[1]]()
