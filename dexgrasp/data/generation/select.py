"""Read only committed scene records and publish a deterministic selection."""
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile

from .records import read_scene, scene_path


def select(run, output, min_score=None, top=None):
    run = Path(run).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(run) or output.exists():
        raise ValueError("Selection needs a new destination outside the input run")
    if top is not None and top < 1:
        raise ValueError("top must be positive")
    if min_score is not None and not math.isfinite(min_score):
        raise ValueError("min-score must be finite")
    manifest = json.loads((run/'manifest.json').read_text())
    complete = json.loads((run/'complete.json').read_text())
    if complete['identity'] != manifest['identity']:
        raise ValueError("Incomplete or inconsistent publication")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        db = sqlite3.connect(Path(staging)/'ranking.db')
        try:
            db.execute('create table scores (id text primary key, score real not null, scene text)')
            for scene in manifest['scenes']:
                key = str(scene_path(run, scene).relative_to(run))
                result = read_scene(run,scene)
                if result['run_identity'] != manifest['identity']:
                    raise ValueError("Scene belongs to another run")
                rows = result['candidates']
                batch = []
                for row in rows:
                    score = (row.get('eval') or {}).get('score')
                    if score is not None and (min_score is None or score >= min_score):
                        batch.append((row['id'], score, key))
                db.executemany('insert into scores values (?, ?, ?)', batch)
            count = 0
            dest = Path(staging)/'selection.jsonl'
            with dest.open('w') as stream:
                for identity, score, scene in db.execute(
                        'select id, score, scene from scores order by score desc, id limit ?',
                        (top if top is not None else -1,)):
                    stream.write(json.dumps(dict(id=identity, score=score, scene=scene))+'\n')
                    count += 1
                stream.flush()
                os.fsync(stream.fileno())
            os.link(dest, output)
            parent = os.open(output.parent, os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        finally:
            db.close()
    return dict(status='complete', selected=count, output=str(output))
