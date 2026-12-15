"""Deterministic sample streams, rank sharding and training batch assembly."""
import torch
from torch.utils.data import Sampler
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
from DexGrasp.data.hdf5 import hdf5_dataset
from DexGrasp.data.host_cache import HostTrainingDataset


class ResumeBatchSampler(Sampler):
    """Stateless epoch permutations; checkpoint cursor ignores DataLoader prefetch."""
    def __init__(self, size, batch_size, seed, start_batch, batches):
        if min(size, batch_size, batches) < 1 or start_batch < 0:
            raise ValueError('invalid batch sampler settings')
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.start, self.batches = start_batch, batches

    def __iter__(self):
        per_epoch = (self.size+self.batch_size-1)//self.batch_size
        previous, order = None, None
        for cursor in range(self.start, self.start+self.batches):
            epoch, index = divmod(cursor, per_epoch)
            if epoch != previous:
                generator = torch.Generator().manual_seed(self.seed+epoch)
                order = torch.randperm(self.size, generator=generator).tolist()
                previous = epoch
            yield order[index*self.batch_size:(index+1)*self.batch_size]

    def __len__(self):
        return self.batches


class GlobalBatchStream:
    """Shard positions in a common infinite stream of shuffled training epochs.

    A global batch larger than the dataset necessarily repeats examples. Rank
    shards never share stream positions; repeats come only from cycling epochs.
    """
    def __init__(self, size, local_batch, world_size, rank, seed, *, start_sample=0):
        if min(size, local_batch, world_size) < 1 or not 0 <= rank < world_size or start_sample < 0:
            raise ValueError('invalid global batch stream')
        self.size, self.local_batch, self.world_size = size, local_batch, world_size
        self.rank, self.seed, self.orders = rank, seed, {}
        self.start_sample = start_sample

    def indices(self, step):
        if step < 0:
            raise ValueError('negative sampler step')
        start = self.start_sample + step*self.local_batch*self.world_size + self.rank*self.local_batch
        end = start+self.local_batch
        values = []
        while start < end:
            epoch, offset = divmod(start, self.size)
            if epoch not in self.orders:
                self.orders[epoch] = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed+epoch))
            count = min(end-start, self.size-offset)
            values.extend(self.orders[epoch][offset:offset+count].tolist())
            start += count
        self.orders = {k: v for k, v in self.orders.items() if k >= (end-self.local_batch)//self.size}
        return values


class StreamBatchSampler:
    """Resume from consumed microbatches, independent of worker prefetch."""
    def __init__(self, stream, start, stop):
        self.stream, self.start, self.stop = stream, start, stop

    def __iter__(self):
        for cursor in range(self.start, self.stop):
            yield self.stream.indices(cursor)

    def __len__(self):
        return self.stop - self.start


def training_collate(samples):
    if isinstance(samples, dict):
        return samples  # Already batched tensors from packed table gathers.
    # Metadata strings are useful for evaluation, but waste worker IPC in training.
    return default_collate([{k: sample[k] for k in ('condition', 'keypoints_gt')} for sample in samples])


def streaming_loader(cfg, model, world, rank, start, stop, *, start_sample=None):
    dataset_format = cfg.get('dataset_format', 'data_v1')
    if start_sample is None:
        start_sample = start*cfg['accumulation']*world*cfg['batch_size']
    if cfg.get('clutter_cache'):
        from DexGrasp.data.clutter_cache import ClutterTrainingDataset
        dataset = ClutterTrainingDataset(cfg, rank, world, start_sample)
    elif dataset_format in ('data_v1', 'data_v2'):
        dataset = hdf5_dataset(dataset_format)(cfg['dataset_root'], 'train', model.cfg.coord_scale_m,
                               observation_cache_size=cfg['observation_cache_size'],
                               max_open_shards=cfg['max_open_shards'], condition_keys=model.cfg.condition_keys,
                               environment_only=getattr(model.cfg, 'optional_environment', False),
                               training_only=True, batched_tensors=True)
    else:
        from DexGrasp.data.packed import PackedTrainingDataset
        from DexGrasp.data.object_corpus import ObjectCorpusDataset
        factory = PackedTrainingDataset if cfg['dataset_format'] in ('packed', 'packed_v2') else ObjectCorpusDataset
        dataset = factory(cfg['dataset_root'], 'train', model.cfg.coord_scale_m, condition_keys=model.cfg.condition_keys)
    if cfg.get('data_loading') == 'host_cache' and not cfg.get('clutter_cache'):
        dataset = HostTrainingDataset(dataset)
    if cfg.get('observation_geometry', 'online') != 'online' and not cfg.get('clutter_cache'):
        from DexGrasp.data.observation_geometry import GeometryTrainingDataset
        dataset = GeometryTrainingDataset(dataset, model, cfg)
    stream = GlobalBatchStream(len(dataset), cfg['batch_size'], world, rank, cfg['seed'], start_sample=start_sample)
    sampler = StreamBatchSampler(stream, 0, (stop-start)*cfg['accumulation'])
    options = dict(num_workers=cfg['num_workers'], pin_memory=True, collate_fn=training_collate,
                   generator=torch.Generator().manual_seed(cfg['seed']+rank))
    if cfg['num_workers']:
        options.update(prefetch_factor=cfg['prefetch_factor'], persistent_workers=True,
                       multiprocessing_context='spawn')
    return DataLoader(dataset, batch_sampler=sampler, **options)


def cache_training_data(cfg, model):
    # This optimization is valid for this fixed, precomputed dataset: no online augmentation.
    device = next(model.parameters()).device
    dataset = hdf5_dataset(cfg.get('dataset_format', 'data_v1'))(cfg['dataset_root'], 'train', model.cfg.coord_scale_m,
                           observation_cache_size=cfg['observation_cache_size'],
                           max_open_shards=cfg['max_open_shards'], condition_keys=model.cfg.condition_keys,
                           environment_only=getattr(model.cfg, 'optional_environment', False),
                           training_only=True, batched_tensors=True)
    chunks, targets = {}, []
    try:
        for batch in DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0, collate_fn=training_collate):
            for key, tensor in batch['condition'].items():
                chunks.setdefault(key, []).append(tensor)
            targets.append(batch['keypoints_gt'])
    finally:
        dataset.close()
    condition = {key: torch.cat(values).to(device) for key, values in chunks.items()}
    if hasattr(model, 'cache_condition_indices'):
        model.cache_condition_indices(condition)
    return dict(condition=condition, keypoints_gt=torch.cat(targets).to(device))


def cached_batch(cache, indices):
    index = torch.tensor(indices, dtype=torch.long, device=cache['keypoints_gt'].device)
    return dict(condition={k: v.index_select(0, index) for k, v in cache['condition'].items()},
                keypoints_gt=cache['keypoints_gt'].index_select(0, index))
