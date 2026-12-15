"""Paths and atomic output for the private Clutter build. No shared state in the workers."""

import hashlib
import json
import os
import socket
import subprocess
from pathlib import Path

import numpy as np

WORK = Path(os.environ["WORK"])
OUT = Path(os.environ["OUT"])
STAGE = Path(os.environ["STAGE"])
TEAM = Path(os.environ.get("CLUTTER_TEAM", WORK.parent.parent))
TT = TEAM / "2026-12-12/tabletop_lifted_v1"
OFFICIAL = TEAM / "2026-11-18/dexonomy_official_test"
HAND = TEAM / "2026-11-13/simulation_assets/hand/sharpa_v2"
CKPT = TEAM.parent / "checkpoints/2026-12-10/floating_s12_masked_J2_100k/step_100000.pt"
_hosts = Path(__file__).resolve().parents[3] / ".local/experiments/clutter_al3_20261213/hosts.json"
_local = json.loads(_hosts.read_text()) if _hosts.is_file() else {}
MESH_ROOT = Path(os.environ.get("CLUTTER_MESH_ROOT", _local.get("mesh_root", TEAM / "assets/v1/tree")))
ROOTS = {
    "DGN_5k": MESH_ROOT / "Dexonomy-assets/dgn5k-floating-v1/DGN_5k/processed_data",
    "objaverse_5k": MESH_ROOT
    / "objaverse-production-20261119/official-aa432b9.staging-v2/objaverse_5k/processed_data",
}


def verify_host(role):
    if role not in _local:
        raise RuntimeError(f"Configure {role} in {_hosts} before launching GPU workers")
    expected = _local[role]
    address = subprocess.check_output(["tailscale", "ip", "-4"], text=True).strip()
    if socket.gethostname() != expected["hostname"] or address != expected["tailscale_ip"]:
        raise RuntimeError(f"Unexpected Clutter {role} host")
    return expected


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, data):
    tmp = p.with_suffix(p.suffix + ".part." + str(os.getpid()))
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    tmp.replace(p)


def arrays(p, **kw):
    tmp = p.with_suffix(p.suffix + ".part." + str(os.getpid()))
    with tmp.open("wb") as f:
        np.savez(f, **kw)
    tmp.replace(p)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def banned():
    a = read(TT / "provenance/protected.json")
    ids = set(a["legacy_ids"])
    for name in ROOTS:
        ids.update(read(OFFICIAL / name / "valid_split/test.json"))
    return ids, set(a["mesh_sha256"])


def token(oid, sc):
    return hashlib.sha256(f"{oid}/{sc}".encode()).hexdigest()[:20]
