"""Persist completed CPU outcomes in transactional, scene-local SQLite files."""
import hashlib
import json
from pathlib import Path
import sqlite3


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class ReplayCache:
    def __init__(self, directory, scene_sha):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / (scene_sha + '.sqlite3'), timeout=60)
        self.db.execute('CREATE TABLE IF NOT EXISTS outcomes (key TEXT PRIMARY KEY, payload TEXT, digest TEXT)')

    def get(self, key):
        record = self.db.execute('SELECT payload, digest FROM outcomes WHERE key=?', (key,)).fetchone()
        if record is None:
            return None
        payload, digest = record
        if hashlib.sha256((key + payload).encode()).hexdigest() != digest:
            raise ValueError('Replay cache checksum mismatch for ' + key)
        return json.loads(payload)

    def put(self, key, outcome):
        from DexGrasp.envs.tabletop.protocol import serial
        payload = json.dumps(outcome, default=serial, separators=(',', ':'), allow_nan=False)
        digest = hashlib.sha256((key + payload).encode()).hexdigest()
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO outcomes VALUES (?, ?, ?)', (key, payload, digest))

    def close(self):
        self.db.close()
