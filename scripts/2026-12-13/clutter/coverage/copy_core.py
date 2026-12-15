"""Link immutable geometry and sealed motion shards only; mutable V2 metadata is independent."""

import os
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from common import read, sha, OUT

old = Path(os.environ["V1"])
new = Path(os.environ["VOL"])
assert not Path(os.environ["V2"]).exists()


def copy(p):
    rel = p.relative_to(old)
    dest = new / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if os.path.samefile(p, dest) or sha(p) == sha(dest):
            return 0
        raise RuntimeError(str(dest))
    try:
        os.link(p, dest)
        return 1
    except OSError:
        shutil.copy2(p, dest)
        return 2


if __name__ == "__main__":
    for folder in (
        "code",
        "reports",
        "assets",
        "splits",
        "hand",
        "scenes",
        "shards",
        "interventions",
        "rollouts",
    ):
        (new / folder).mkdir(exist_ok=True)
    for rep in ("hand", "code"):
        shutil.copytree(old / rep, new / rep, dirs_exist_ok=True)
    paths = [
        p
        for k in ["scenes", "rollouts", "shards", "interventions", "assets/objects", "assets/sharpa"]
        for p in (old / k).rglob("*")
        if p.is_file()
    ]
    paths.extend(old / "assets" / name for name in ["directed.h5", "refinements.h5"])
    with ThreadPoolExecutor(10) as pool:
        r = list(pool.map(copy, paths))
    print(len(r), r.count(1), "immutable links, copied", r.count(2))
    assert sha(old / "manifest.json") == read(OUT / "receipts/released.json")["manifest_hash"]
