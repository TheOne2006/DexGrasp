"""Explicit native init attempts, with no replacement of rejected proposals."""
from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import torch
from omegaconf import OmegaConf

from dexonomy.op.gen_init import operate_init


def native_seeds(scene, attempts, recipe, settings):
    init_cfg = OmegaConf.create(deepcopy(recipe['refine_config']))
    import dexonomy
    op = Path(dexonomy.__file__).parent/'config/op/init.yaml'
    init_cfg.op = OmegaConf.load(op)
    init_cfg.init_gpu = [0]
    init_cfg.skip_done = False
    init_cfg.n_worker = 1
    init_cfg.op.epoch = 1
    init_cfg.op.object.cfg_path = [scene['scene']]
    init_cfg.op.object.n_cfg = 0
    init_cfg.op.object.batch_size = 1
    init_cfg.op.object.n_init_point = settings['surface_samples']
    init_cfg.op.object.n_init_inplane = settings['inplane_samples']
    init_cfg.op.filter.general.n_final = 1
    init_cfg.op.filter.general.strict = True
    seeds, metadata = {}, {}
    for attempt in attempts:
        identity = attempt['id']
        seed = attempt['noise_seed']
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed % 2**32)
        cfg = deepcopy(init_cfg)
        cfg.tmpl_name = recipe['families'][seed % len(recipe['families'])]
        values = []
        operate_init(cfg, persist_results=False,
                     scene_data_callback=lambda _, candidates: values.extend(candidates))
        if len(values) > 1:
            raise ValueError("Native initializer exceeded its attempt budget")
        if values:
            seeds[identity] = values[0]['data']
        metadata[identity] = dict(status='VALID' if values else 'INVALID', family=cfg.tmpl_name)
    return seeds, metadata
