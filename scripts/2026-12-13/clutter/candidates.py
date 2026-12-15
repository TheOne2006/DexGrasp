"""Candidate reuse, physical screening and adaptive replay. The two source banks use one local frame."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from common import WORK, read
from playback import STRESS
from world import controllers, rotation


@lru_cache(1)
def bank():
    if os.environ.get("COVERAGE") == "1":
        return read(Path(os.environ["X"]) / "allbank.json")
    return read(WORK / "bank.json")


def raw(idx, smoke=False):
    o = bank()[idx]
    origin = WORK / "bank" / Path(o["origin"]).with_suffix(".npz")
    s = slice(o["begin"], o["begin"] + min(o["n"], 32))
    with np.load(origin, allow_pickle=False) as z:
        ctrl = z["ctrl"][s]
        kp = z["k"][s]
        score = np.nan_to_num(z["s"][s], nan=0.0)
        row = z["row"][s]
    ref = WORK / "fm" / f"{idx // 64:04d}.npz"
    if ref.is_file():
        with np.load(ref) as z:
            r = idx - int(z["offset"])
            assert 0 <= r < len(z["mask"])
            inds = np.flatnonzero(z["mask"][r])
            ctrl = np.concatenate((ctrl, z["ctrl"][r, inds]))
            kp = np.concatenate((kp, z["fit"][r, inds]))
            score = np.r_[score, -z["diag"][r, inds, :, 0].max(1) * 1000]
            row = np.r_[row, -1 - inds].astype("i4")
    elif not smoke:
        raise FileNotFoundError(ref)
    return ctrl, kp, score, row


def screen(sim, j, data):
    ctrl, keys, score, src = data
    world = controllers(ctrl, sim.obj[j])
    k = keys @ rotation(sim.obj[j, 3:]).as_matrix().T + sim.obj[j, :3]
    entry = np.maximum(
        0.08, max(sim.rim, sim.scene["physics"]["top"]) + 0.088 - k[:, 0, :, 2].min(axis=1)
    )
    lift = max(0.115, sim.rim + 0.052 - sim.scene["physics"]["min_z"][j])
    # Minimize redundant contact calls on candidates that place a palm through the floor.
    coarse = np.min(k[:, :, :, 2], axis=(1, 2))
    idx = np.where(coarse > -0.005)[0]
    if len(idx) < 8:
        idx = np.argsort(-coarse)[:8]
    actual = sim.screen(j, world[idx], entry[idx])
    status = np.full((len(src), 4), np.nan)
    status[idx] = actual
    valid = (
        np.isfinite(status[:, 0])
        & (status[:, 0] <= 0.002)
        & (status[:, 1] <= 0.005)
        & (status[:, 2] <= 0.003)
        & (status[:, 3] == 9)
    )
    return world, entry, lift, status, valid


def order(screened, score, source):
    world, entry, lift, status, valid = screened
    if len(world) == 0:
        return np.array([], int)
    forward = rotation(world[:, 1, 3:7]).as_matrix()[:, :, 2]
    quality = np.where(
        source >= 0,
        0.28 + np.minimum(score / 16, 1.0) * 0.38,
        0.54 - np.minimum(np.abs(score) * 0.1, 0.28),
    )
    # A kinematic collision with a compressible object is a reason to lower priority, not a positive label.
    pen = np.nan_to_num(status[:, :3], nan=1.0).dot(np.array([360.0, 180.0, 300.0]))
    loss = pen + np.where(valid, 0, 5.0) + np.nan_to_num(9.0 - status[:, 3], nan=18.0) * 0.2
    gain = quality - 0.18 * forward[:, 2] - loss
    ix = []
    cover = np.ones(len(world))
    for step in range(min(16, len(world))):
        trial = gain.copy() + 0.36 * cover
        if step == 1:
            trial += 0.4 * ((source[ix[0]] >= 0) != (source >= 0))
        pick = int(trial.argmax())
        if ix and not valid[pick] and len(ix) >= max(4, int(valid.sum())):
            break
        ix.append(pick)
        gain[pick] = -1e9
        cover = np.minimum(
            cover,
            1
            - forward @ forward[pick]
            + np.linalg.norm(world[:, 1, :3] - world[pick, 1, :3], axis=-1) * 4.0,
        )
    return ix


def attempt(sim, j, data, cap=16, early=True, *, prepared=None, selections=None):
    ctrl, k, score, source = data
    if not len(ctrl):
        return dict(n=0, surviving=0, screen=np.zeros((0, 4)), chosen=[], tries=[], ticks=0)
    selected = screen(sim, j, data) if prepared is None else prepared
    world, entry, lift, status, valid = selected
    seq = order(selected, score, source)[:cap] if selections is None else selections[:cap]
    if selections is not None:
        assert (
            not early
            and len(set(seq)) == len(seq)
            and (not len(seq) or 0 <= min(seq) <= max(seq) < len(ctrl))
        )
    tried = []
    chosen = []
    positives = []
    ticks = 0
    for ix in seq:
        result = sim.execute(j, world[ix], float(entry[ix]), lift)
        code, metrics, axes, timing, trace = result
        strong = code == 0 and np.all(axes == STRESS)
        if strong:
            p = world[ix, 1]
            if all(
                np.linalg.norm(p[:3] - o[:3]) > 0.015
                or abs(p[3:7] @ o[3:7]) < 0.985
                or np.linalg.norm(p[7:] - o[7:]) > 0.5
                for o in positives
            ):
                positives.append(p)
        ticks += len(trace)
        tried.append(
            dict(
                code=int(code),
                metrics=metrics,
                axes=axes,
                timing=timing,
                trace=trace,
                strong=bool(strong),
                entry=float(entry[ix]),
                lift=lift,
                control=world[ix],
            )
        )
        chosen.append(ix)
        if early and len(tried) % 4 == 0 and len(positives) >= 3:
            break
    return dict(
        n=len(world), surviving=int(valid.sum()), screen=status, chosen=chosen, tries=tried, ticks=ticks
    )
