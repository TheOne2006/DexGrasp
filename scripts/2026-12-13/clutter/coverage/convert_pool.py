"""Check collision assets independently of whether they will be used as training targets."""

from inventory import get_lists, X, probe
from mesh_bank import convert
from common import save
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor


def go(x):
    r = probe(x)
    if r.get("reason"):
        return [r["oid"], None, 0, r["reason"]]
    z = convert(r)
    return [r["oid"], r["sha"], z.get("n", 0), z.get("error")]


if __name__ == "__main__":
    items = get_lists()
    files = []
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        start = time.monotonic()
        for j, r in enumerate(pool.map(go, items, chunksize=4), 1):
            files.append(r)
            if j % 500 == 0:
                print(
                    j,
                    len(items),
                    sum(x[2] > 0 for x in files),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
                save(X / "conversion-progress.json", files)
    print("errors", Counter(z[3] for z in files if z[3]).most_common(8))
    save(X / "conversion.json", files)
