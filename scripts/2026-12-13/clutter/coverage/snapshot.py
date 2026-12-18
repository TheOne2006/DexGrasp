"""Write the exact standalone CPU tools, production sources and offline viewer; exclude all build caches."""

import os
import shutil
from pathlib import Path
from common import STAGE, OUT, save, sha
from portable import bundle


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha(src) == sha(dest):
        return
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.copyfile(src, tmp)
    tmp.chmod(0o755 if src.suffix == ".sh" else 0o644)
    tmp.replace(dest)


def main():
    assert STAGE == Path(os.environ["VOL"]) and not Path(os.environ["V2"]).exists()
    src = Path(os.environ["SRC"])
    site = Path(os.environ["VIEW"])
    code = STAGE / "code"
    visible = {
        "inspect_scene.py",
        "make_scene.py",
        "check_split.py",
        "query.py",
        "subset.py",
        "replay_audit.py",
        "containers.py",
        "playback.py",
        "world.py",
        "replay.cpp",
        "build_native.sh",
    }
    for file in src.rglob("*"):
        if not file.is_file() or file.suffix not in (".cpp", ".py", ".sh", ".md"):
            continue
        sub = file.relative_to(src)
        if any(p.startswith(".") or p == "__pycache__" for p in sub.parts):
            continue
        copy(file, (code if str(sub) in visible else code / "pipeline") / sub)
    bundle(code)
    for f in ("clutter_worker.py", "clutter_extra_worker.py"):
        copy(Path("DexGrasp/data/generation/jobs") / f, code / "pipeline/jobs" / f)
    for filename in ("hand.py", "mesh.py", "palm_depth.py", "direction.py"):
        copy(Path("DexGrasp/geometry") / filename, code / "pipeline/DexGrasp/geometry" / filename)
    # Only the four geometry primitives are needed. The project module initializer imports unrelated training dependencies.
    for rel in ("DexGrasp/__init__.py", "DexGrasp/geometry/__init__.py"):
        (code / "pipeline" / rel).write_text('"""Standalone inference-free geometry subset."""\n')
    for t in (site / "tests").glob("*.cjs"):
        copy(t, code / "viewer/tests" / t.name)
    for f in site.iterdir():
        if f.is_file() and f.suffix in (
            ".css",
            ".js",
            ".jsx",
            ".html",
            ".mjs",
            ".py",
            ".sh",
            ".cpp",
            ".json",
            ".md",
        ):
            copy(f, code / "viewer" / f.name)
    copy(site / "public/mark.svg", code / "viewer/public/mark.svg")
    index = {str(p.relative_to(code)): sha(p) for p in code.rglob("*") if p.is_file()}
    save(OUT / "receipts/source-bundle-v2.json", index)
    print("bundled", len(index), "sources")


if __name__ == "__main__":
    main()
