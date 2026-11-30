"""Predict source-template family from grasp-frame raw keypoints in metres.

Example: python -m scripts.family_classifier.predict --checkpoint MODEL.pt \
    --keypoints grasp_keypoints.npy --output predictions.json
Input is (...,21,3), using the same raw grasp keypoints as G7, before IK.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import hashlib
from torch import nn

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, obj): Path(path).write_text(json.dumps(obj, indent=2)+'\n')

def palm_features(points, indices, template):
    """Kabsch registration using only rigid anchors, returning hand-local metres."""
    points = np.asarray(points, dtype=np.float64)
    if points.shape[-2:] != (21, 3) or not np.isfinite(points).all():
        raise ValueError('Expected finite (...,21,3) keypoints in metres')
    observed = points[..., indices, :]
    centered = observed-observed.mean(-2, keepdims=True)
    a = template-template.mean(0)
    u, s, vh = np.linalg.svd(np.einsum('ki,...kj->...ij', a, centered))
    if np.any(s[..., 1] < 1e-10): raise ValueError('Degenerate palm anchors')
    correction = np.broadcast_to(np.eye(3), u.shape).copy()
    correction[..., 2, 2] = np.linalg.det(np.swapaxes(vh, -1, -2) @ np.swapaxes(u, -1, -2))
    rotation = np.swapaxes(vh, -1, -2) @ correction @ np.swapaxes(u, -1, -2)
    local = (points-observed.mean(-2, keepdims=True)) @ rotation + template.mean(0)
    return local.reshape(*local.shape[:-2], 63).astype(np.float32)

def model():return nn.Sequential(nn.Linear(63,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,35))


def predict(checkpoint, points):
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    spec=payload['preprocessing'];points=np.asarray(points);shape=points.shape[:-2]
    features=palm_features(points,spec['anchor_indices'],np.asarray(spec['anchor_template_m'])).reshape(-1,63)
    net=model();net.load_state_dict(payload['state_dict']);net.eval()
    with torch.inference_mode():prob=torch.softmax(net((torch.from_numpy(features)-payload['mean'])/payload['std']),-1).numpy()
    return prob.reshape(*shape,35),spec['class_names']


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--keypoints',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    points=np.load(args.keypoints,allow_pickle=False);prob,names=predict(args.checkpoint,points)
    result=[]
    for row in prob.reshape(-1,35):
        order=np.argsort(row)[::-1];result.append(dict(family=names[order[0]],top3=[dict(family=names[i],probability=float(row[i])) for i in order[:3]],probabilities=row.tolist()))
    save(args.output,dict(label_semantics='template source family',input_shape=list(points.shape),checkpoint_sha256=sha(args.checkpoint),class_names=names,predictions=result))
if __name__=='__main__':main()
