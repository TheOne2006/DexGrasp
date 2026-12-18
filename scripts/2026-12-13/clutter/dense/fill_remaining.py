"""Finish every scheduled layout once. Keep the initial receipts as immutable evidence."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from collections import Counter
import time

import engine as e
from engine import W, J
from common import read, save
from playback import require_control
import wave_replay as rw


def compute(start):
    dest = W / "wave0" / f"{start:06d}.npz"
    if dest.exists():
        import json

        existing = e.load(dest)
        require_control(existing)
        return json.loads(existing["counts"].item())
    return rw.process(start, dest)


def main():
    proofs = J / "receipts"
    path = proofs / "wave0-fill-plan.json"
    e.init()
    rw.prepare("wave0")
    ranks = [proofs / f"wave0-{r}.done" for r in ("train", "dev", "eval")]
    while not all(p.is_file() for p in ranks):
        time.sleep(8)
    for p in ranks:
        r = read(p)
        require_control(r)
        assert r["done"] == r["jobs"] and not r["errors"]
    if not path.exists():
        missing = sorted(set(e.chunks()) - {int(x.stem) for x in (W / "wave0").glob("*.npz")})
        assert len(missing) == sum(read(p)["totals"].get("not_needed", 0) for p in ranks)
        save(path, dict(chunks=missing))
    if (W / "wave0.halt").exists():
        assert not (proofs / "retired-threshold.json").exists()
        save(proofs / "retired-threshold.json", read(W / "wave0.halt"))
        (W / "wave0.halt").replace(W / "job/retired-threshold.json")
    jobs = read(path)["chunks"]
    print("remaining full chunks", len(jobs), flush=True)
    totals = Counter()

    def log(done):
        report = dict(
            totals=totals,
            done=done,
            jobs=len(jobs),
            phase="wave0",
            grasp_control=e.mode(),
            role="fill",
            modified=time.time(),
            errors={},
        )
        save(proofs / "wave0-fill.json", report)
        print("checked", done, len(jobs), totals.get("positive", 0), flush=True)

    log(0)
    if jobs:
        with ProcessPoolExecutor(min(96, len(jobs)), mp_context=get_context("fork")) as pool:
            for n, task in enumerate(as_completed([pool.submit(compute, t) for t in jobs]), 1):
                totals.update(task.result())
                log(n)
    assert set(e.chunks()) == {int(p.stem) for p in (W / "wave0").glob("*.npz")}
    save(proofs / "wave0-fill.done", read(proofs / "wave0-fill.json"))


if __name__ == "__main__":
    main()
