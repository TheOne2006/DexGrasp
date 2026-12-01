"""Shard paths, text identifiers and compact train/test row indices."""
from array import array
import json
from pathlib import Path
import numpy as np


SPLITS = ('train', 'test')


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def contained(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('dataset paths must stay inside dataset_root')
    return path


def read_split(root, split):
    if split not in SPLITS:
        raise ValueError('split must be train or test')
    path = Path(root) / 'splits' / f'{split}.jsonl'
    rows = []
    seen = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if set(row) != {'shard', 'grasp_index'} or type(row['grasp_index']) is not int or row['grasp_index'] < 0:
            raise ValueError(f'invalid split row in {path}')
        key = (str(contained(root, row['shard'])), row['grasp_index'])
        if key in seen:
            raise ValueError('duplicate grasp in split')
        seen.add(key)
        rows.append(row)
    if not rows:
        raise ValueError(f'empty {split} split')
    return rows


class TrainingRows:
    """Compact index for audited splits; no millions of dicts copied to workers."""
    def __init__(self, root, split):
        if split not in SPLITS:
            raise ValueError('split must be train or test')
        shards, shard_ids, indices = {}, array('I'), array('q')
        with (Path(root)/'splits'/f'{split}.jsonl').open() as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if (set(row) != {'shard', 'grasp_index'} or type(row['grasp_index']) is not int
                        or row['grasp_index'] < 0):
                    raise ValueError('invalid training split row')
                shard = row['shard']
                if shard not in shards:
                    contained(root, shard)
                    shards[shard] = len(shards)
                shard_ids.append(shards[shard]); indices.append(row['grasp_index'])
        if not indices:
            raise ValueError('empty training split')
        self.shards = tuple(shards)
        self.shard_ids = np.asarray(shard_ids)
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return dict(shard=self.shards[self.shard_ids[index]], grasp_index=int(self.indices[index]))
