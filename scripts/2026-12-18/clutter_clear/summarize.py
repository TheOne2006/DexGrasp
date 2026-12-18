"""Summarize completed Clear60 attempts at the original four budgets."""
import argparse
import json
from pathlib import Path


ARMS = ("Random", "Visibility", "E2-Max", "E2-Mean10")
BUDGETS = ("N", "1.5N", "2N", "3N")


def case_rows(done):
    case, steps = done["case"], done["steps"]
    n = case["n"]
    if not 1 <= n <= 12 or not 1 <= len(steps) <= 3 * n or len(steps) != case["attempts"]:
        raise ValueError("Invalid case budget")
    active = set(range(n))
    for i, step in enumerate(steps):
        if step["step"] != i or step["status"] not in ("success", "failure", "unknown"):
            raise ValueError("Invalid attempt identity")
        removed = step["removed"]
        if (step["status"] == "success") != (removed is not None):
            raise ValueError("Inconsistent success")
        if removed is not None:
            active.remove(removed)
        for slot in step["fallen"]:
            active.remove(slot)
        if len(active) != step["remaining"] or (step["status"] == "unknown" and i != len(steps) - 1):
            raise ValueError("Inconsistent active-set transition")
    if active and not case["unknown"] and len(steps) != 3 * n:
        raise ValueError("Case is incomplete")
    for label, budget in zip(BUDGETS, (n, (3*n+1)//2, 2*n, 3*n)):
        prefix = steps[:budget]
        ok = sum(s["status"] == "success" for s in prefix)
        yield dict(scene_id=case["scene_id"], recipe=case["recipe"], arm=case["arm"],
                   budget=label, scenes=1, n=n, attempts=len(prefix),
                   first_ok=int(prefix[0]["status"] == "success"),
                   first_unknown=int(prefix[0]["status"] == "unknown"),
                   ok=ok, cleared=int(ok == n), wrong=sum(s["wrong"] for s in prefix),
                   multi=sum(s["multi"] for s in prefix),
                   fallen=sum(len(s["fallen"]) for s in prefix),
                   unknown=sum(s["status"] == "unknown" for s in prefix),
                   candidates=sum(s["targets"]*100 for s in prefix))


def summarize(cases):
    rows = [r for case in cases for r in case_rows(case)]
    identities = [(case["case"]["scene_id"], case["case"]["arm"]) for case in cases]
    scene_ids = {s for s, _ in identities}
    if set(identities) != {(s, a) for s in scene_ids for a in ARMS} or len(identities) != len(set(identities)):
        raise ValueError("Need exactly four completed arms per original scene")
    totals = []
    for group in ("all", *sorted({r["recipe"] for r in rows})):
        for budget in BUDGETS:
            for arm in ARMS:
                selected = [r for r in rows if r["budget"] == budget and r["arm"] == arm
                            and group in ("all", r["recipe"])]
                keys = ("scenes", "n", "attempts", "first_ok", "first_unknown", "ok", "cleared",
                        "wrong", "multi", "fallen", "unknown", "candidates")
                total = {k: sum(r[k] for r in selected) for k in keys}
                pct = lambda num, den: 100. * num / den if den else None
                total.update(first=pct(total["first_ok"], total["scenes"]),
                             gsr=pct(total["ok"], total["attempts"]),
                             removed=pct(total["ok"], total["n"]),
                             clear=pct(total["cleared"], total["scenes"]),
                             wrong_share=pct(total["wrong"], max(total["ok"], 1)))
                totals.append(dict(group=group, budget=budget, arm=arm, **total))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Clear60 result directory")
    args = parser.parse_args()
    index = json.loads((args.output / ".clear60/REPLAY.json").read_text())
    cases = []
    for item in index["cases"]:
        path = args.output / str(item["scene_id"]) / item["arm"] / "DONE.json"
        done = json.loads(path.read_text())
        if done["case"] != item:
            raise ValueError("Case receipt differs from result index")
        cases.append(done)
    config = json.loads((args.output / ".clear60/config.json").read_text())
    roster = json.loads(Path(config["scenes"]).read_text())
    if {x["case"]["scene_id"] for x in cases} != {x["scene_id"] for x in roster}:
        raise ValueError("Incomplete original scene roster")
    print(json.dumps(summarize(cases), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
