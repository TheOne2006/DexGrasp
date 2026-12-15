"""Re-simulate saved starts with the *delivered* geometry, independent of the procedural placement code."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

from common import OUT, STAGE, read, save
from inspect_scene import replay_fall
from scenes import read_scene


def verify(i):
    s, t = read_scene(i, True)
    try:
        return float(replay_fall(STAGE, s, [assets[str(v)] for v in s["assets"]], t)), len(t), None
    except Exception as e:
        return 0.0, 0, [i, repr(e)]


if __name__ == "__main__":
    assets = read(STAGE / "assets/catalog.json")
    start, end, cores = map(int, sys.argv[1:])
    peak = 0.0
    n = 0
    t0 = time.monotonic()
    errors = []
    with ProcessPoolExecutor(cores) as pool:
        for j, (err, size, failed) in enumerate(pool.map(verify, range(start, end), chunksize=5), 1):
            if failed:
                errors.append(failed)
            n += size
            peak = max(peak, err)
            if j % 1000 == 0 or j == end - start or j == 20:
                print(
                    j,
                    "of",
                    end - start,
                    "peak",
                    peak,
                    "failed",
                    len(errors),
                    "elapsed",
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )
                save(
                    OUT / "receipts" / f"falls-{start}.json",
                    dict(start=start, end=end, completed=j, frames=n, peak=peak, errors=errors),
                )
    if errors:
        raise ValueError(errors[:3])
