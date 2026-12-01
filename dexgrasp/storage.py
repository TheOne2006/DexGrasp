"""Locate local artifacts named in frozen, pre-migration experiment records."""
from functools import lru_cache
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
