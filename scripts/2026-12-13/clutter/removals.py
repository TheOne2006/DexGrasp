"""Regenerate removal trajectories and compare every endpoint to the original causal check."""

import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from candidates import bank
from common import OUT, STAGE, WORK, arrays, np, save
from scenes import read_scene
from settle import pose_drift
from world import assemble, mj


def run(i):
    dst = WORK / "removal" / f"{i // 1000:03d}" / f"{i:06d}.npz"
    if dst.is_file():
        return 0
    s = read_scene(i)
    items = [bank()[k] for k in s["assets"]]
    m, _ = assemble(items, s["bin"], STAGE / "assets/objects")
    d = mj.MjData(m)
    N = s["n"]
    q = np.array(s["settled"])
    h = np.empty((N, 26, N, 7), "f4")
    for j in range(-1, N):
        mj.mj_resetData(m, d)
        d.qpos[:] = q.ravel()
        if j < 0:
            mj.mj_step(m, d, nstep=250)
            reference = d.qpos.copy().reshape(-1, 7)
            continue
        h[j, 0] = q
        d.qpos.reshape(-1, 7)[j, :3] = [2.0, 0.0, -2.0]
        for k in range(1, 26):
            mj.mj_step(m, d, nstep=10)
            h[j, k] = d.qpos.reshape(-1, 7)
            h[j, k, j] = q[j]  # this slot is masked as removed
        shift, angle = pose_drift(reference, d.qpos.reshape(-1, 7))
        shift[j] = 0
        angle[j] = 0
        original = s["physics"]["remove"][j]
        if (
            np.max(np.abs(shift * 1e3 - original["shift_mm"])) > 0.0011
            or np.max(np.abs(angle - original["rotation_deg"])) > 0.0011
        ):
            raise ValueError(("inconsistent intervention", i, j))
    assert not d.warning.number.any() and np.isfinite(h).all()
    arrays(dst, poses=h, control=reference)
    return N


if __name__ == "__main__":
    a, b, w = map(int, sys.argv[1:])
    bank()
    for i in range(a // 1000, (b - 1) // 1000 + 1):
        (WORK / "removal" / f"{i:03d}").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    total = 0
    errors = {}
    with ProcessPoolExecutor(w, mp_context=mp.get_context("fork")) as pool:
        futures = {pool.submit(run, k): k for k in range(a, b)}
        from concurrent.futures import as_completed

        for j, f in enumerate(as_completed(futures), 1):
            try:
                total += f.result()
            except Exception as exc:
                errors[str(futures[f])] = str(exc)
                if len(errors) < 5:
                    print("error", futures[f], repr(exc), flush=True)
                if len(errors) > 30:
                    for c in futures:
                        c.cancel()
                    raise
            if j % 500 == 0 or j == b - a:
                print(j, b - a, total, len(errors), round(time.monotonic() - t0, 2), flush=True)
                save(
                    OUT / "receipts" / f"removal-{a}.json",
                    dict(start=a, end=b, completed=j, targets=total, errors=errors),
                )
    if errors:
        raise ValueError(len(errors))
