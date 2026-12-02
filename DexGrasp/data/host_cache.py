"""Host-resident training tensors for HDF5 shards with repeated observations."""
import numpy as np
import torch


class HostTrainingDataset:
    """Preserve split positions and store each referenced observation once per shard."""

    def __init__(self, dataset):
        self.observation_rows = np.empty(len(dataset), dtype=np.int64)
        self.grasps = {}
        clouds = {}
        observation_count = 0
        order = np.argsort(dataset.rows.shard_ids, kind='stable')
        boundaries = np.flatnonzero(np.diff(dataset.rows.shard_ids[order])) + 1
        try:
            for positions in np.split(order, boundaries):
                shard = dataset.rows.shards[dataset.rows.shard_ids[positions[0]]]
                indices = dataset.rows.indices[positions]
                source = dataset._file(shard)
                observations = source['grasps/observation_index'][:][indices]
                distinct, first, inverse = np.unique(observations, return_index=True, return_inverse=True)
                self.observation_rows[positions] = observation_count + inverse
                observation_count += len(distinct)

                # Bound transient expanded point clouds even when a shard contains many grasps.
                for start in range(0, len(positions), 256):
                    stop = min(start + 256, len(positions))
                    batch = dataset.__getitems__(positions[start:stop])
                    fields = dict(batch['condition'], keypoints_gt=batch['keypoints_gt'])
                    for name, tensor in fields.items():
                        values = tensor.numpy()
                        if name in ('object_points', 'scene_points', 'scene_mask'):
                            if start == 0:
                                clouds.setdefault(name, []).append(np.empty(
                                    (len(distinct), *values.shape[1:]), dtype=values.dtype))
                            store = (first >= start) & (first < stop)
                            clouds[name][-1][store] = values[first[store] - start]
                        else:
                            if name not in self.grasps:
                                self.grasps[name] = np.empty(
                                    (len(dataset), *values.shape[1:]), dtype=values.dtype)
                            self.grasps[name][positions[start:stop]] = values
        finally:
            dataset.close()
        self.clouds = {name: np.concatenate(parts) for name, parts in clouds.items()}

    def __len__(self):
        return len(self.observation_rows)

    def __getitems__(self, indices):
        return self.training_rows(indices, self.clouds.keys() | self.grasps.keys())

    def training_rows(self, indices, keys):
        rows = np.asarray(indices, dtype=np.int64)
        observations = self.observation_rows[rows]
        condition = {name: torch.from_numpy(values[observations]) for name, values in self.clouds.items() if name in keys}
        condition.update({name: torch.from_numpy(values[rows]) for name, values in self.grasps.items()
                          if name != 'keypoints_gt' and name in keys})
        return dict(condition=condition, keypoints_gt=torch.from_numpy(self.grasps['keypoints_gt'][rows]))

    def __getitem__(self, index):
        batch = self.__getitems__([index])
        return dict(condition={k: v[0] for k, v in batch['condition'].items()}, keypoints_gt=batch['keypoints_gt'][0])

    def close(self):
        self.clouds.clear()
        self.grasps.clear()
