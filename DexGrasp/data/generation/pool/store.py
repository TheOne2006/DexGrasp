"""Persistent round-robin scheduling. A process holds its scene lock through publication."""
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import random
import sqlite3

from ..floating.records import encode, scene_key
from ..floating.run import lock

SCHEMA = """
CREATE TABLE IF NOT EXISTS scenes(key TEXT PRIMARY KEY, binding TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS generations(id TEXT PRIMARY KEY, config TEXT NOT NULL, recipe TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY CHECK(id=1), seed INTEGER NOT NULL,
    round INTEGER NOT NULL, active TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tasks(round INTEGER NOT NULL, scene TEXT NOT NULL, rank INTEGER NOT NULL,
    generation TEXT, state TEXT NOT NULL, publication TEXT, PRIMARY KEY(round,scene));
CREATE INDEX IF NOT EXISTS queue ON tasks(state,round,rank);
CREATE UNIQUE INDEX IF NOT EXISTS outstanding ON tasks(scene) WHERE state='running';
"""


class Pool:
    def __init__(self, directory, mode):
        if mode not in ('floating', 'tabletop'):
            raise ValueError('unknown production mode')
        self.root = Path(directory).resolve() / mode
        self.mode = mode
        self.locks = self.root / 'locks'

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.root / 'pool.sqlite', timeout=60)) as db:
            db.row_factory = sqlite3.Row
            db.execute('BEGIN IMMEDIATE')
            with db:
                yield db

    def activate(self, cfg, scenes, recipe, seed):
        self.locks.mkdir(parents=True, exist_ok=True)
        semantic = {k:v for k,v in cfg.items() if k not in ('execution', 'output', 'status')}
        generation = hashlib.sha256(encode([semantic, recipe])).hexdigest()
        bindings = {scene_key(s): json.dumps(s, sort_keys=True) for s in scenes}
        if not bindings or len(bindings) != len(scenes):
            raise ValueError('pool requires a nonempty, unique roster')
        with self.transaction() as db:
            for statement in SCHEMA.split(';'):
                if statement.strip():
                    db.execute(statement)
            settings = db.execute('SELECT * FROM settings').fetchone()
            if settings is None:
                db.executemany('INSERT INTO scenes VALUES (?,?)', bindings.items())
                db.execute('INSERT INTO settings VALUES(1,?,0,?)', (seed, generation))
            elif settings['seed'] != seed or dict(db.execute('SELECT key,binding FROM scenes')) != bindings:
                raise ValueError('pool seed, roster or bound scene assets changed')
            db.execute('INSERT OR IGNORE INTO generations VALUES(?,?,?)',
                       (generation, json.dumps(semantic), json.dumps(recipe)))
            db.execute('UPDATE settings SET active=?', (generation,))
        return generation

    def _new_round(self, db, settings):
        number = settings['round'] + 1
        keys = [r[0] for r in db.execute('SELECT key FROM scenes ORDER BY key')]
        random.Random(f"{self.mode}/{settings['seed']}/{number}").shuffle(keys)
        db.executemany("INSERT INTO tasks VALUES(?,?,?,NULL,'queued',NULL)",
                       ((number, key, rank) for rank,key in enumerate(keys)))
        db.execute('UPDATE settings SET round=?', (number,))

    @contextmanager
    def claim(self):
        held = task = None
        try:
            with self.transaction() as db:
                settings = db.execute('SELECT * FROM settings').fetchone()
                alarmed = set()
                for row in db.execute("SELECT * FROM tasks WHERE state='running' ORDER BY round,rank"):
                    output = self.root/'runs'/str(row['round'])/row['scene']
                    if (output/'alarm.json').is_file():
                        alarmed.add(row['scene'])
                        continue
                    # A live lease owner may still be about to acquire its run lock.
                    try:
                        held = lock(self.locks / row['scene'], True)
                    except BlockingIOError:
                        continue
                    # An orphaned worker can keep writing after its scene lease is free.
                    if (output/'run.lock').exists():
                        try:
                            lock(output/'run.lock', True).close()
                        except BlockingIOError:
                            held.close()
                            held = None
                            continue
                    task = dict(row)
                    break
                if task is None:
                    if not db.execute("SELECT 1 FROM tasks WHERE state='queued' LIMIT 1").fetchone():
                        self._new_round(db, settings)
                    row = db.execute("""SELECT t.* FROM tasks t WHERE state='queued' AND NOT EXISTS
                        (SELECT 1 FROM tasks r WHERE r.scene=t.scene AND r.state='running')
                        ORDER BY round,rank LIMIT 1""").fetchone()
                    if row:
                        held = lock(self.locks / row['scene'])
                        task = dict(row, generation=settings['active'])
                        db.execute("UPDATE tasks SET state='running',generation=? WHERE round=? AND scene=?",
                                   (task['generation'],task['round'],task['scene']))
                if task is None and alarmed and len(alarmed)==db.execute('SELECT count(*) FROM scenes').fetchone()[0]:
                    raise RuntimeError('All pool scenes have run alarms; inspect the guard receipts')
                if task:
                    config, recipe = db.execute('SELECT config,recipe FROM generations WHERE id=?',
                                                (task['generation'],)).fetchone()
                    binding, = db.execute('SELECT binding FROM scenes WHERE key=?', (task['scene'],)).fetchone()
                    task.update(config=json.loads(config), recipe=json.loads(recipe), binding=json.loads(binding))
                    task['config']['sampling']['pool_mode'] = self.mode
                    task['config']['sampling']['pool_round'] = task['round']
            yield task
        finally:
            if held:
                held.close()

    def finish(self, task, publication):
        with self.transaction() as db:
            changed = db.execute("""UPDATE tasks SET state='done',publication=? WHERE
                round=? AND scene=? AND generation=? AND state='running'""",
                (json.dumps(publication), task['round'], task['scene'], task['generation']))
            if changed.rowcount != 1:
                raise RuntimeError('stale task acknowledgement')

    def status(self):
        with self.transaction() as db:
            return dict(settings=dict(db.execute('SELECT * FROM settings').fetchone()),
                        rounds=[dict(row) for row in db.execute('SELECT round,state,count(*) AS count FROM tasks GROUP BY round,state')])
