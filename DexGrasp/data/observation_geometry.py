"""Fixed geometry prepared once per training observation. Learned features stay online."""
import numpy as np
import torch

from DexGrasp.models.shared.conditioning import scene_inputs
from DexGrasp.models.shared.geometry_encoder import farthest_point_indices


class ObservationGeometry:
    def __init__(self, clouds, cfg, *, mode, device, fps_backend, observation_ids=None, first_stencil=False, spconv_layout=False):
        self.mode = mode
        self.spconv_layout = spconv_layout
        shape_chunks = []
        if first_stencil and (mode != 'voxels' or cfg.use_scene):
            raise ValueError('the occupancy stencil requires floating object-only unit voxel features')
        self.stencils = [] if first_stencil else None
        self.fps = {}
        coordinates, features, centers, token_rows, sizes = [], [], [], [], []
        observation_ids = (np.arange(len(clouds['object_points'])) if observation_ids is None
                           else observation_ids)
        use_scene = cfg.use_scene and ('scene_points' in clouds or not cfg.optional_environment)
        prefixes = ('object', 'scene') if use_scene else ('object',)
        fps = farthest_point_indices
        if fps_backend == 'triton':
            from DexGrasp.models.backends.fps_triton import farthest_point_indices_triton
            fps = farthest_point_indices_triton
        if mode == 'voxels':
            import MinkowskiEngine as ME
        for start in range(0, len(observation_ids), 128):
            part = observation_ids[start:start + 128]
            raw = {k: torch.from_numpy(v[part]).to(device) for k, v in clouds.items()}
            obj = raw['object_points']
            if obj.shape[1:] != (1024, 3) or not torch.isfinite(obj).all():
                raise ValueError('invalid object points in observation cache')
            if use_scene:
                _, scene_mask = scene_inputs(raw, len(obj), environment_only=cfg.optional_environment)
            indices = {p: fps(raw[p+'_points'], cfg.tokens) for p in prefixes}
            if mode == 'fps':
                for p, ids in indices.items():
                    self.fps.setdefault(p+'_fps_indices', []).append(ids.cpu().numpy())
            if mode == 'voxels':
                points = torch.cat([raw[p+'_points'] for p in prefixes], dim=1)
                mask = torch.ones_like(obj[..., 0])
                selected = indices['object']
                if use_scene:
                    mask = torch.cat((mask, scene_mask), 1)
                    selected = torch.cat((selected, indices['scene'] + obj.shape[1]), 1)
                batch = torch.arange(len(obj), device=device)[:, None].expand_as(mask)
                coords = torch.cat((batch[..., None], points.float() / (cfg.voxel_size_m/cfg.coord_scale_m)), -1)
                field = ME.TensorField(features=mask.reshape(-1, 1).float(), coordinates=coords.reshape(-1, 4),
                    quantization_mode=ME.SparseTensorQuantizationMode.UNWEIGHTED_AVERAGE, device=device)
                sparse = field.sparse()
                # Group voxel rows by observation. Convert FPS mappings to offsets within each group.
                order = sparse.C[:, 0].argsort(stable=True)
                grouped = sparse.C[order]
                if first_stencil:
                    # Input to the first convolution is the constant 1 on every occupied voxel.
                    # Each output row therefore needs one bit per spatial kernel offset.
                    key = sparse.coordinate_map_key
                    mapping = sparse.coordinate_manager.kernel_map(key, key, kernel_size=5)
                    occupancy = torch.zeros((128, len(sparse.F)), dtype=torch.uint8, device=device)
                    for offset, pairs in mapping.items():
                        occupancy[offset, pairs[1].long()] = 1
                    bits = np.packbits(occupancy[:, order].T.contiguous().cpu().numpy(),
                                       axis=1, bitorder='little')
                    self.stencils.append(bits)
                counts = grouped[:, 0].long().bincount(minlength=len(obj))
                inverse = field.inverse_mapping(sparse.coordinate_map_key).reshape(len(obj), -1)
                local = order.argsort()[inverse.gather(1, selected).long()] - (counts.cumsum(0)-counts)[:, None]
                sizes.append(counts.cpu().numpy())
                xyz = grouped[:, 1:].contiguous().cpu().numpy()
                if spconv_layout:
                    # Different examples never share convolution neighbors. Align each
                    # origin to stride 16, preserving all encoder and inverse-conv pairs.
                    count = sizes[-1]
                    starts = np.r_[0, np.cumsum(count[:-1])]
                    origin = (np.minimum.reduceat(xyz, starts, axis=0) // 16) * 16
                    xyz -= np.repeat(origin, count, axis=0)
                    extent = ((np.maximum.reduceat(xyz, starts, axis=0) // 16) + 1) * 16
                    shape_chunks.append(extent[:, ::-1].copy())
                    xyz = xyz[:, ::-1].copy()
                coordinates.append(xyz)
                features.append(sparse.F[order].cpu().numpy())
                centers.append(points[torch.arange(len(obj), device=device)[:, None], selected].cpu().numpy())
                token_rows.append(local.int().cpu().numpy())
        self.fps = {k: np.concatenate(v) for k, v in self.fps.items()}
        if mode == 'voxels':
            self.offsets = np.r_[0, np.cumsum(np.concatenate(sizes))]
            self.coordinates = np.concatenate(coordinates)
            if spconv_layout:
                self.spatial_shapes = np.concatenate(shape_chunks)
            if first_stencil:
                self.stencils = np.concatenate(self.stencils)
            self.features = np.concatenate(features)
            self.centers = np.concatenate(centers)
            self.token_rows = np.concatenate(token_rows)

    def batch(self, observations):
        if self.mode == 'fps':
            return {k: torch.from_numpy(v[observations]) for k, v in self.fps.items()}
        starts = self.offsets[observations]
        ends = self.offsets[observations + 1]
        sizes = ends - starts
        slices = [slice(start, end) for start, end in zip(starts, ends)]
        coords = np.empty((sizes.sum(), 4), dtype=np.int32)
        coords[:, 0] = np.repeat(np.arange(len(sizes)), sizes)
        np.concatenate([self.coordinates[s] for s in slices], out=coords[:, 1:])
        result = {'voxel_coordinates': torch.from_numpy(coords),
                'voxel_features': torch.from_numpy(np.concatenate([self.features[s] for s in slices])),
                'token_centers': torch.from_numpy(self.centers[observations]),
                'token_voxel_rows': torch.from_numpy(self.token_rows[observations] + (sizes.cumsum()-sizes)[:, None])}


        if self.spconv_layout:
            result['spconv_shape'] = self.spatial_shapes[observations].max(axis=0).tolist()
        if self.stencils is not None:
            result['voxel_stencil'] = torch.from_numpy(np.concatenate([self.stencils[s] for s in slices]))
        return result


class GeometryTrainingDataset:
    """Join fixed geometry to the shuffled grasp stream through observation indices."""
    def __init__(self, dataset, model, cfg):
        from DexGrasp.data.packed import PackedTrainingDataset
        self.dataset = dataset
        self.keys = model.cfg.condition_keys
        ids = None
        if isinstance(dataset, PackedTrainingDataset):
            specs = dataset.manifest['condition']
            keys = [k for k in self.keys if k in ('object_points', 'scene_points', 'scene_mask')]
            join = specs['object_points'].get('index')
            if not join or any(specs[k].get('index') != join for k in keys):
                raise ValueError('geometry cache requires one shared observation index for point inputs')
            rows = dataset.array(dataset.manifest['splits'][dataset.split]['array'])
            ids, self.observations = np.unique(dataset.array(join)[rows], return_inverse=True)
            clouds = {k: dataset.array(specs[k]['array']) for k in keys}
        else:
            self.observations = dataset.observation_rows
            clouds = dataset.clouds
        self.geometry = ObservationGeometry(clouds, model.cfg, mode=cfg['observation_geometry'],
            device=next(model.parameters()).device, fps_backend=cfg['fps_backend'], observation_ids=ids,
            first_stencil=cfg.get('voxel_backend') == 'spconv_stencil',
            spconv_layout=cfg.get('pack_spatial_layout', False))
        if self.geometry.mode == 'voxels':
            self.keys = tuple(k for k in self.keys if k not in ('object_points', 'scene_points', 'scene_mask'))

    def __len__(self):
        return len(self.dataset)

    def __getitems__(self, indices):
        batch = self.dataset.training_rows(indices, self.keys)
        batch['condition'].update(self.geometry.batch(self.observations[indices]))
        return batch

    def __getitem__(self, index):
        batch = self.__getitems__([index])
        condition = {k: (v if k in ('voxel_coordinates', 'voxel_features', 'voxel_stencil', 'spconv_shape') else v[0])
                     for k, v in batch['condition'].items()}
        return dict(condition=condition, keypoints_gt=batch['keypoints_gt'][0])

    def close(self):
        self.dataset.close()
