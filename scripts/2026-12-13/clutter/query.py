"""Search measured scene instances, then open the exact target or background in the private viewer."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
import h5py
import numpy as np

ROLES = ["no_load_edge", "supports", "supported", "intermediate"]


def load(filename):
    return json.loads(filename.read_bytes())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument("--split", choices=("train", "internal", "test"))
    cli.add_argument("--term", help="text in an object ID, source name, category or SHA prefix")
    cli.add_argument("--object", help="exact object ID")
    cli.add_argument("--role", choices=("target", "context"))
    cli.add_argument("--support", choices=ROLES)
    cli.add_argument("--official", choices=("train", "test", "extra"))
    cli.add_argument("--layout", help="one of the thirteen requested structures")
    cli.add_argument("--container", help="container family")
    cli.add_argument("--visibility-max", type=float)
    cli.add_argument("--removal-min-mm", type=float)
    cli.add_argument("--wall-max-mm", type=float)
    cli.add_argument("--outcome", choices=("solved", "missed"))
    cli.add_argument("--paired", action="store_true")
    cli.add_argument("--sort", choices=["index", "removal", "visibility", "positive"], default="index")
    cli.add_argument("--limit", type=int, default=8)
    args = cli.parse_args()
    if args.limit < 0:
        cli.error("--limit must be non-negative")
    if args.visibility_max is not None and not 0 <= args.visibility_max <= 1:
        cli.error("visibility must be in [0,1]")
    base = args.root
    m = load(base / "manifest.json")
    inventory = {x["oid"]: x for x in load(base / "assets/inventory.json")}
    assets = {int(k): v for k, v in load(base / "assets/catalog.json").items()}
    allowed = set()
    for k, item in assets.items():
        uid = item["oid"]
        r = inventory[uid]
        if args.object and uid != args.object:
            continue
        if args.official and r["official"] != args.official:
            continue
        if args.term:
            text = " ".join(
                [
                    uid,
                    r["title"],
                    r["category"],
                    r["sha"],
                    r.get("source_name", ""),
                    *r.get("source_categories", []),
                ]
            ).casefold()
            if not all(token in text for token in args.term.casefold().split()):
                continue
        allowed.add(k)
    seg = {}
    for p in m["partitions"]:
        for i in range(p["start"], p["end"], 50):
            seg[i // 50] = p["split"]
    with h5py.File(base / "reports/spatial.h5") as h:
        field = {
            k: h[k][:]
            for k in (
                "scene_id",
                "instance",
                "asset_id",
                "as_target",
                "trials",
                "positives",
                "visible_fraction",
                "support_role",
                "wall_mm",
                "max_removal_mm",
            )
        }
    sid = field["scene_id"]
    idx = field["asset_id"]
    keep = np.isin(idx, sorted(allowed))
    if args.split:
        keep &= np.isin(sid // 50, [k for k, v in seg.items() if v == args.split])
    if args.paired:
        keep &= sid >= m["core_layouts"]
    if args.role:
        keep &= field["as_target"] == (args.role == "target")
    if args.support:
        keep &= field["support_role"] == ROLES.index(args.support)
    if args.outcome:
        keep &= field["as_target"] & ((field["positives"] > 0) == (args.outcome == "solved"))
    if args.visibility_max is not None:
        keep &= field["visible_fraction"] <= args.visibility_max
    if args.wall_max_mm is not None:
        keep &= field["wall_mm"] <= args.wall_max_mm
    if args.removal_min_mm is not None:
        keep &= field["max_removal_mm"] >= args.removal_min_mm
    if args.layout or args.container:
        import csv

        with (base / "reports/scenes.csv").open(encoding="utf-8-sig") as f:
            scenes = [
                int(s["scene_id"])
                for s in csv.DictReader(f)
                if (not args.container or s["container"] == args.container)
                and (not args.layout or s["structure"] == args.layout)
            ]
        keep &= np.isin(sid, scenes)
    use = np.flatnonzero(keep)
    if args.sort != "index":
        field_name = {
            "removal": "max_removal_mm",
            "visibility": "visible_fraction",
            "positive": "positives",
        }[args.sort]
        v = field[field_name][use]
        use = use[np.argsort(v if args.sort == "visibility" else -v, kind="stable")]
    print(
        json.dumps(
            dict(
                instances=len(use),
                distinct_scene_ids=int(len(np.unique(sid[use]))),
                object_ids=len({assets[k]["oid"] for k in set(idx[use])}),
                positives=int(field["positives"][use].sum()),
            )
        )
    )
    for u in use[: args.limit]:
        s = int(sid[u])
        j = int(field["instance"][u])
        item = assets[idx[u]]
        oid = item["oid"]
        tag = f"{seg[s // 50]}-{s // 50:04d}"
        url = dict(scene=f"{s:06d}")
        if field["as_target"][u]:
            with h5py.File(base / "rollouts" / (tag + ".h5")) as f:
                q = f[f"{s:06d}"]
                matching = q["target"][:] == j
                best = (q["strict"][:] * 4 + q["quiet"][:] * 2 + (q["status"][:] == 0)).astype(int)
                chosen = int(np.argmax(np.where(matching, best, -1)))
                assert matching[chosen]
                url.update(attempt=chosen, mode="grasp")
        else:
            url.update(item=j, mode="drop")
        r = {
            k: field[k][u].item() for k in ("scene_id", "instance", "as_target", "trials", "positives")
        }
        r.update(
            split=seg[s // 50],
            object_id=oid,
            title=inventory[oid]["title"],
            official=inventory[oid]["official"],
            scale_code=item["scale"],
            support=ROLES[field["support_role"][u]],
            visible_fraction=round(float(field["visible_fraction"][u]), 5),
            wall_mm=round(float(field["wall_mm"][u]), 3),
            removal_mm=round(float(field["max_removal_mm"][u]), 3),
            link=m["viewer"] + "#" + urlencode(url),
        )
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
