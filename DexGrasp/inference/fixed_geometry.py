"""Freeze the official raw-point encoder's output for a paired Tiny evaluation."""
import hashlib
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch


def cloud_key(points, mask):
    digest=hashlib.sha256()
    for tensor in (points,mask):
        array=tensor.detach().contiguous().cpu().numpy()
        digest.update(array.dtype.str.encode())
        digest.update(np.asarray(array.shape,dtype='<i8').tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


class FixedGeometry:
    def __init__(self, encoder, folder, *, prepare=False):
        self.forward=encoder.forward
        self.folder=Path(folder)
        self.prepare=prepare
        self.last_key=None
        self.last_value=None

    def __call__(self, points,mask,**options):
        if options or torch.is_grad_enabled():
            raise ValueError('expected the frozen raw-point Tiny encoder under no_grad')
        key=cloud_key(points,mask)
        if key==self.last_key:
            return self.last_value
        path=self.folder/f'{key}.pt'
        if self.prepare and not path.exists():
            value=self.forward(points,mask)
            tmp=path.with_suffix(f'.{uuid4().hex}.partial')
            try:
                torch.save(tuple(t.detach().cpu() for t in value),tmp)
                try:
                    os.link(tmp,path)
                except FileExistsError:
                    pass
            finally:
                tmp.unlink(missing_ok=True)
        # Always read the winning snapshot, including on first construction.
        stored=torch.load(path,map_location='cpu',weights_only=True)
        if (len(stored)!=2 or stored[0].shape[:2]!=stored[1].shape[:2] or stored[1].shape[-1]!=3
                or not all(torch.isfinite(t).all() for t in stored)):
            raise ValueError(f'invalid encoded geometry {path}')
        self.last_key=key
        self.last_value=tuple(t.to(points.device) for t in stored)
        return self.last_value
