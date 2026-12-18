"""Export CPU replay from the producing checkout, without a training installation."""
from importlib.metadata import version
from pathlib import Path
import shutil

from DexGrasp.envs import closed_loop


def bundle(code, *, requirements=None):
    """Write a relocatable, source-only CPU package to a fresh release directory."""
    def copy(src, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Some staging trees use hard links to older releases. Replace the
        # destination atomically, never overwrite the archived inode.
        temp = dest.with_name(dest.name + ".new")
        shutil.copyfile(src, temp)
        temp.chmod(0o755 if src.suffix == ".sh" else 0o644)
        temp.replace(dest)

    src = Path(__file__).resolve().parent
    for name in ("world.py", "containers.py", "playback.py", "replay.cpp", "build_native.sh"):
        copy(src / name, code / name)
    package = Path(closed_loop.__file__).resolve().parent
    local = code / "_clutter_cpu"
    copy(package.parent / "sharpa_control.py", local / "sharpa_control.py")
    for name in ("__init__.py", "cpu.py", "_native.py", "_conic.py", "parameters.py",
                 "feedback.cpp", "ip.cpp", "cone.h"):
        copy(package / name, local / "closed_loop" / name)
    target = code / "requirements.txt"
    source = requirements if requirements is not None else target
    deps = source.read_text().splitlines() if source.exists() else ["rtree==1.4.1", "Pillow==12.3.0"]
    # The producing environment determines versions used to reproduce controls.
    runtime = ("numpy", "scipy", "mujoco", "h5py", "trimesh", "clarabel")
    deps = [line for line in deps if line.partition("==")[0] not in runtime]
    deps.extend(f"{key}=={version(key)}" for key in runtime)
    temp = target.with_name("requirements.txt.new")
    temp.write_text("\n".join([*deps, ""]))
    temp.replace(target)
