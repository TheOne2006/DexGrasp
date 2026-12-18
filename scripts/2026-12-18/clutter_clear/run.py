"""Configure a caller-owned Clear60 run, then execute the four-policy benchmark."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configuration(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())

    def resolve(value):
        return str((path.parent / value).resolve())

    for key in ("dataset_root", "scenes", "output", "runtime_source", "native_dir"):
        cfg[key] = resolve(cfg[key])
    for group, fields in (("g2", ("path",)), ("e2", ("api", "weight", "fixture"))):
        for field in fields:
            cfg[group][field] = resolve(cfg[group][field])
    for group, names in (("g2", ("path",)), ("e2", ("api", "weight", "fixture"))):
        for name in names:
            entry = cfg[group]
            key = "sha256" if group == "g2" else name + "_sha256"
            if digest(entry[name]) != entry[key]:
                raise ValueError(f"SHA256 mismatch for {group}.{name}")
    if cfg["g2"]["step"] != 60000:
        raise ValueError("Clear60 baseline uses G2 step 60000")
    devices = cfg["gpu_devices"]
    if not devices or len(set(devices)) != len(devices) or any(not isinstance(d, str) or not d for d in devices):
        raise ValueError("Supply distinct CUDA device indices or UUID strings")
    if type(cfg["cpu_workers"]) is not int or cfg["cpu_workers"] < 1:
        raise ValueError("cpu_workers must be a positive integer")
    source = Path(cfg["runtime_source"])
    scripts = source / "scripts/2026-12-13"
    required = [
        source / "DexGrasp/evaluation/tiny_ik_nodh.py",
        scripts / "al3/solve_c.py",
        scripts / "clutter/replay_c.cpp",
        scripts / "clutter/torque_audit.h",
        Path(cfg["dataset_root"]) / "assets/catalog.json",
        Path(cfg["dataset_root"]) / "hand/hand_spec.json",
    ]
    required += [Path(cfg["native_dir"]) / k for k in ("replay.so", "clear_kernel.so", "projection27.so")]
    if not all(p.is_file() for p in required):
        raise FileNotFoundError([str(p) for p in required if not p.is_file()])
    # Capture the runtime prerequisites that affect the benchmark's input or dynamics.
    runtime_files = list((source / "DexGrasp").rglob("*.py"))
    runtime_files.extend(scripts / "clutter" / name for name in (
        "common.py", "containers.py", "world.py", "playback.py", "pack.py",
        "partitions.py", "projection.cpp", "dense/engine.py"))
    runtime_files.extend(HERE.glob("*.py"))
    cfg["fingerprints"] = {str(p): digest(p) for p in (*required, *sorted(runtime_files))}
    cfg["fingerprints"][cfg["scenes"]] = digest(cfg["scenes"])
    return cfg


def prepare(cfg):
    root = Path(cfg["output"])
    root.mkdir(parents=True, exist_ok=True)
    state = root / ".clear60"
    state.mkdir(exist_ok=True)
    pin = state / "config.json"
    if pin.exists():
        if json.loads(pin.read_text()) != cfg:
            raise ValueError("Resume configuration or input identity differs; choose a new output directory")
    else:
        temporary = pin.with_suffix(".tmp")
        temporary.write_text(json.dumps(cfg, indent=2))
        temporary.replace(pin)

    dataset, source = Path(cfg["dataset_root"]), Path(cfg["runtime_source"])
    scripts = source / "scripts/2026-12-13"
    # The supplied original runtime includes the E2 geometry implementation and
    # no-direction IK. The Clear60 entry and native kernel come from this release.
    paths = [HERE, source, scripts / "clutter", scripts / "clutter/dense", scripts / "al3", REPO]
    sys.path[:0] = list(map(str, paths))
    os.environ.update(
        CLEAR30=str(state), CLEAR_NATIVE=cfg["native_dir"],
        V2=str(dataset), STAGE=str(dataset), O=str(root), OUT=str(root),
        WORK=str(state), W=str(state), JOB=str(state), NATIVE_LIB=str(Path(cfg["native_dir"]) / "replay.so"),
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
    )
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="validate external inputs without starting GPU workers")
    args = parser.parse_args(argv)
    cfg = configuration(args.config)
    if args.check:
        print("Clear60 configuration and dependency hashes verified.")
        return
    # Lock the output directory across all four arms and resume operations.
    root = Path(cfg["output"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".clear60.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(cfg)
        from engine60 import main as run
        run()


if __name__ == "__main__":
    main()
