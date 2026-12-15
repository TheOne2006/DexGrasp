"""Recover only roster GLBs without a local simplified mesh. Do not substitute IDs."""

from inventory import X, read, objv, csv, save
import hashlib
import subprocess
import io
import struct
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import trimesh

dest = X / "original"
dest.mkdir(exist_ok=True)
idx = {x["uid"]: x for x in csv.DictReader(objv.open())}
base = "https://huggingface.co/datasets/allenai/objaverse/resolve/d77892b9b88fbd7967754d6f022fe8fe2bec15a9/"


def get(o):
    uid = o["oid"]
    item = dest / (uid + ".glb")
    r = idx[uid]
    rel = r["original_path"]
    if rel and (not rel.startswith("glbs/") or not rel.endswith("/" + uid + ".glb") or ".." in rel):
        raise ValueError(uid)
    v = Path(o["root"]) / "mesh/normalized.obj"
    if v.exists():
        return dict(uid=uid, format="normalized", file=str(v))
    if not rel:
        return dict(uid=uid, failed="missing path")
    if not item.exists():
        tmp = item.with_suffix(".part")
        rc = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-filesize",
                "157286400",
                "--connect-timeout",
                "10",
                "--max-time",
                "140",
                "--retry",
                "2",
                "-o",
                str(tmp),
                base + rel,
            ],
            capture_output=True,
        )
        if rc.returncode:
            return dict(uid=uid, failed="GLB unavailable", code=rc.returncode)
        tmp.rename(item)
    data = item.read_bytes()
    if data[:4] != b"glTF" or len(data) != struct.unpack_from("<I", data, 8)[0]:
        return dict(uid=uid, failed="GLB header")
    try:
        scene = trimesh.load(io.BytesIO(data), file_type="glb", force="scene", process=False)
        v = scene.to_geometry()
        if not np.isfinite(v.vertices).all() or len(v.faces) < 4:
            raise ValueError()
    except Exception as exc:
        return dict(uid=uid, failed="mesh " + type(exc).__name__)
    meta = dest / (uid + ".json")
    if not meta.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "7",
                "--max-time",
                "18",
                "-o",
                str(meta),
                "https://api.sketchfab.com/v3/models/" + uid,
            ],
            capture_output=True,
        )
    try:
        m = read(meta)
        if m["uid"] != uid:
            raise ValueError()
        personal = dict(
            title=str(m.get("name", ""))[:100],
            author=m.get("user", {}).get("displayName", ""),
            license=m.get("license", {}).get("slug", ""),
        )
    except Exception:
        personal = {}
    return dict(
        uid=uid,
        format="glb",
        file=str(item),
        source=base + rel,
        faces=len(v.faces),
        digest=hashlib.sha256(data).hexdigest(),
        **personal,
    )


all_missing = [o for o in read(X / "roster.json") if o.get("reason")]
with ThreadPoolExecutor(4) as workers:
    out = []
    for r in workers.map(get, all_missing):
        out.append(r)
        print(r["uid"], r.get("faces"), r.get("failed"), r.get("code"), flush=True)
        save(X / "retrieval.json", out)
