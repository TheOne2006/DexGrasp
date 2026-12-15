"""Join the Clutter train index to per-observation, scene-on/off AL3 geometry."""
import json
import fcntl
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch

from DexGrasp.artifacts import sha256


def _shared_tables(folder, parts):
    """Stage one verified copy per host in anonymous RAM to avoid random network reads."""
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size()==1 or int(os.environ.get('LOCAL_WORLD_SIZE',0)) != dist.get_world_size():
        return folder, {}
    index = json.loads((folder/'index.json').read_text())
    hashes = {k:v for k,v in index['cache'].items() if k != 'clouds.npy'}
    for i, part in enumerate(parts):
        hashes.update({f'geom{i}/{k}.npy':v for k,v in part['hashes'].items()})

    def load(name):
        digest = hashlib.sha256()
        fd = os.memfd_create('clutter-al3', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        with (folder/name).open('rb') as src, os.fdopen(fd,'wb',closefd=False) as dst:
            while chunk := src.read(4*1024**2):
                digest.update(chunk)
                dst.write(chunk)
        if digest.hexdigest() != hashes[name]:
            raise ValueError(f'Clutter cache digest mismatch: {name}')
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS,
                    fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        return str(Path('/proc')/str(os.getpid())/'fd'/str(fd))

    shared = [None]
    if dist.get_rank()==0:
        try:
            with ThreadPoolExecutor(6) as pool:
                shared[0] = dict(zip(hashes, pool.map(load, hashes)))
        except Exception as exc:
            shared[0] = repr(exc)
    dist.broadcast_object_list(shared,src=0)
    if not isinstance(shared[0],dict):
        raise RuntimeError(shared[0])
    return folder,shared[0]


def verified_clutter_identity(cfg):
    root = Path(cfg['dataset_root'])
    folder = Path(cfg['clutter_cache'])
    index = json.loads((folder/'index.json').read_text())
    if (index['root'] != str(root.resolve()) or index['scale'] != cfg['model']['coord_scale_m']
            or sha256(root/'SHA256SUMS') != index['sha256sums']
            or any(sha256(root/name) != digest for name, digest in index['sources'].items())):
        raise ValueError('Clutter source manifest or train split changed')
    verification = json.loads((root/'reports/verification.json').read_text())
    n = verification['splits']['train']
    if (n['labels'] != index['train_rows'] or n['solved_targets'] != index['observations']
            or any(verification[k] for k in ('test_id_overlap', 'test_sha_overlap', 'test_geom_overlap',
                                             'duplicate_grasps_per_slot'))):
        raise ValueError('Clutter split, coverage or separation mismatch')
    index_sha = sha256(folder/'index.json')
    parts = json.loads((folder/'geometry.json').read_text())
    cursor = 0
    for part in parts:
        if part['index'] != index_sha or part['start'] != cursor:
            raise ValueError('geometry not aligned with the verified Clutter cache')
        cursor = part['end']
    if cursor != index['observations']:
        raise ValueError('missing Clutter geometry')
    return dict(index, geometry_sha256=sha256(folder/'geometry.json'),
                samples=dict(train=index['train_rows']), stage_order=['pregrasp','grasp','squeeze'])


class ClutterTrainingDataset:
    """Fixed shuffled row order, scene visibility keyed to the consumed sample cursor."""
    def __init__(self, cfg, rank, world, start_sample):
        folder = Path(cfg['clutter_cache'])
        self.seed = cfg['seed']
        self.cursor = start_sample + rank * cfg['batch_size']
        self.stride = world * cfg['batch_size']
        self.drop = cfg['scene_dropout']
        parts = json.loads((folder/'geometry.json').read_text())
        folder,shared = _shared_tables(folder, parts)
        def array(name):
            return np.load(shared.get(name,folder/name), mmap_mode='r')
        self.labels = array('labels.npy')
        self.obs = array('obs.npy')
        self.tables = []
        for i, part in enumerate(parts):
            arrays = {k: array(f'geom{i}/{k}.npy') for k in part['hashes']}
            for mode in ('joint_', 'solo_'):
                for field in ('count', 'changes'):
                    arrays[mode+field] = np.r_[0, arrays[mode+field].cumsum()]
            self.tables.append(arrays)
        self.starts = np.array([p['start'] for p in parts])
        if shared:
            torch.distributed.barrier()
            if rank == 0:
                for location in shared.values():
                    os.close(int(Path(location).name))

    def __len__(self):
        return len(self.labels)

    def __getitems__(self, indices):
        rng = np.random.default_rng([self.seed, self.cursor, 0x5CE])
        visible = np.ones(len(indices), dtype=np.bool_)
        visible[rng.choice(len(indices), round(self.drop*len(indices)), replace=False)] = False
        self.cursor += self.stride
        return self.batch(indices, visible)

    def batch(self, indices, visible):
        n = len(indices)
        y = self.labels[indices]
        ids = self.obs[indices]
        tables = np.searchsorted(self.starts, ids, side='right')-1
        positions = ids-self.starts[tables]
        lengths = np.empty(n, dtype='i4')
        centers = np.empty((n,256,3), dtype='f4')
        rows = np.empty((n,256), dtype='i4')
        extent = np.empty((n,3), dtype='i4')
        values, offsets, voxels = [], [], []
        base = 0
        for j, (table, p, use_scene) in enumerate(zip(tables, positions, visible)):
            data = self.tables[table]
            key = 'joint_' if use_scene else 'solo_'
            a, b = data[key+'count'][p:p+2]
            length = b-a
            lengths[j] = length
            voxels.append(data[key+'vox'][a:b])
            centers[j] = data[key+'center'][p]
            rows[j] = data[key+'token'][p]+base
            extent[j] = data[key+'extent'][p]
            start, end = data[key+'changes'][p:p+2]
            if start != end:
                offsets.append(data[key+'idx'][start:end]+128*base)
                values.append(data[key+'val'][start:end])
            base += length
        compact = np.concatenate(voxels)
        coords = np.empty((base,4),dtype='i4')
        coords[:,0] = np.repeat(np.arange(n),lengths)
        coords[:,1:] = compact[:,:6].view('u2')
        condition = dict(voxel_coordinates=coords, voxel_features=compact[:,6:8].view('f2').astype('f4'),
                         token_centers=centers, token_voxel_rows=rows.astype('i8'),
                         voxel_stencil=compact[:,8:].copy(),
                         stencil_index=np.concatenate(offsets) if offsets else np.empty(0,dtype='i4'),
                         stencil_value=np.concatenate(values) if values else np.empty(0,dtype='f2'),
                         scene_visible=visible, grasp_direction_cmd=y[:,189:192].copy(), h32=y[:,192:].copy())
        result = {k:torch.from_numpy(v) for k,v in condition.items()}
        result['spconv_shape'] = extent.max(0).tolist()
        return dict(condition=result, keypoints_gt=torch.from_numpy(y[:,:189].copy().reshape(n,3,21,3)))

    def close(self):
        self.tables.clear()
