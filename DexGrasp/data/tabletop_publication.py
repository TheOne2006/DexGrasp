"""Reuse the pinned, independently sampled Tabletop publication; never claim full FK audit."""
import json
from pathlib import Path
from DexGrasp.artifacts import sha256

PINNED_MANIFESTS = frozenset({
    '7964404011552f15ec64ede585794e1bc665563a27b1410e2304fd9098d767a8',  # T1 original publication
    '57c606238623c8873e68c6c4cc7c9952e4ec4b0d8185b0f8d9e3e5823815a6f6',  # T2 private29 READY dc709af8, frozen 2026-12-13
    'efde9264f677c0a38ef9e8acbe3d32b9073dcf4c57fe5f21202308ce89d1a3f5',  # T3 frozen publication
})

def verified_tabletop_publication(root, scale, receipt):
    root=Path(root)
    if scale != .2 or receipt['manifest_sha256'] not in PINNED_MANIFESTS:
        raise ValueError('unsupported Tabletop publication')
    for relative, saved in receipt['files'].items():
        path=root/relative;stat=path.stat()
        # CPU preflight froze all content hashes. Recheck size/mtime at every launch;
        # a changed file requires repeating the affected-scope acceptance.
        if stat.st_size != saved['bytes'] or stat.st_mtime_ns != saved['mtime_ns']:
            raise ValueError('published Tabletop artifact changed: '+relative)
    if sha256(root/'manifest.json') != receipt['manifest_sha256']:
        raise ValueError('published Tabletop manifest changed')
    return receipt['identity']
