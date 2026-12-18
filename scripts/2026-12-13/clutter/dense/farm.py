"""Restartable parallel CPU-only replay. Each job has one writer and an atomic, counted result."""

import json, os, sys, time, traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import engine as e
from common import read, save
from engine import W, J
from playback import require_control


def one(start):
    dest = root / f"{start:06d}.npz"
    if dest.exists():
        with e.np.load(dest, allow_pickle=False) as data:
            require_control(data)
            return json.loads(data["counts"].item())
    if (W / (root.name + ".halt")).exists():
        return {"not_needed": 1}
    return handler(start, dest)


def launch(name, phase, workers, role):
    global handler, root
    e.init()
    root = W / phase
    root.mkdir(exist_ok=True)
    if phase == "reuse":
        handler = e.first_pass
    else:
        import wave_replay as rw

        rw.prepare(phase)
        handler = rw.process
    chunks = e.chunks()
    assign = (
        (["train"] * 15 + ["eval"] * 7 + ["dev"] * 3)
        if phase == "reuse"
        else (["train"] * 13 + ["eval"] * 8 + ["dev"] * 4)
    )
    tasks = [t for j, t in enumerate(chunks) if role == "all" or assign[j % 25] == role]
    if phase != "reuse":
        tasks = rw.order_tasks(tasks)
    else:
        tasks = sorted(tasks, key=lambda k: (k * 732451) % 104729)
    total = Counter()
    errors = {}
    done = 0
    begin = time.monotonic()
    status = J / "receipts" / (name + ".json")

    def checkpoint():
        elapsed = time.monotonic() - begin
        stat = dict(
            phase=phase,
            grasp_control=e.mode(),
            role=role,
            done=done,
            jobs=len(tasks),
            workers=workers,
            totals=total,
            errors=errors,
            seconds=round(elapsed, 2),
            modified=time.time(),
        )
        save(status, stat)
        print(
            name,
            done,
            len(tasks),
            "attempts",
            total["attempts"],
            "positive",
            total["positive"],
            "errors",
            len(errors),
            "seconds",
            round(elapsed, 1),
            flush=True,
        )

    checkpoint()
    # Reuse measurements account for host speed. A single wave pool avoids idle cores
    # waiting at repeated process barriers; the worker caches have bounded LRU sizes.
    batch = workers * 12 if phase == "reuse" else max(len(tasks), 1)
    for first in range(0, len(tasks), batch):
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
            fs = {pool.submit(one, t): t for t in tasks[first : first + batch]}
            for f in as_completed(fs):
                try:
                    total.update(f.result())
                except Exception as exc:
                    errors[fs[f]] = repr(exc)[:500]
                    if len(errors) <= 4:
                        traceback.print_exc()
                    if len(errors) > 10:
                        for future in fs:
                            future.cancel()
                        checkpoint()
                        raise
                done += 1
                if done % 10 == 0 or done == 1 or done == len(tasks):
                    checkpoint()
    if errors:
        raise RuntimeError(errors)
    assert done == len(tasks)
    save(J / "receipts" / (name + ".done"), read(status))


if __name__ == "__main__":
    launch(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
