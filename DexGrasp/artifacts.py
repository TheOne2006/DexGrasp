"""Artifact checksums, atomic output and paths embedded in archived experiment records."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
OLD_WORKSPACE = Path('/mnt/home') / WORKSPACE.relative_to('/home') if WORKSPACE.is_relative_to('/home') else WORKSPACE


@lru_cache(maxsize=1)
def _moved_paths():
    records = WORKSPACE / 'outputs/2026-11-30/layout-migration'
    moved = {}
    for filename in ('paths.json', 'team-paths.json'):
        path = records / filename
        if path.is_file():
            entries = json.loads(path.read_text())
            moved.update({'outputs': entries} if filename == 'paths.json' else entries)
    return moved


def recorded_path(value):
    """Translate paths under this project's known storage roots; preserve other paths."""
    path = Path(value)
    if path.is_relative_to(OLD_WORKSPACE):
        path = WORKSPACE / path.relative_to(OLD_WORKSPACE)
    for name, entries in _moved_paths().items():
        root = WORKSPACE / name
        for prefix in (root, root.resolve()):
            if path.is_relative_to(prefix):
                parts = path.relative_to(prefix).parts
                if parts and parts[0] in entries:
                    return root / entries[parts[0]] / Path(*parts[1:])
                return path
    return path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def new_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    partial.touch(exist_ok=False)
    try:
        if path.exists():
            raise FileExistsError(path)
        yield partial
        partial.rename(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
