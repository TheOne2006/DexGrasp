"""Complete scheduled passes, then publish every verified production positive without a global cap."""

from pathlib import Path
import time, os, json, sys, traceback, subprocess, hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from common import read, save, sha
from engine import V, W, J
from playback import mode, require_control

roles = ["train", "eval", "dev"]
GEN = Path(__file__).resolve().parent
AUX = J / "aux"


def count_phase(phase):
    totals = Counter()
    progress = {}
    finished = True
    active = roles.copy()
    if phase == "wave0" and (J / "receipts/wave0-fill.json").exists():
        active.append("fill")
    for role in active:
        filename = J / "receipts" / (phase + "-" + role)
        if (W / f"error-{phase}-{role}.json").exists():
            raise RuntimeError(("rank failed", phase, role))
        marker = filename.with_suffix(".done")
        if not marker.exists():
            finished = False
        record = marker if marker.exists() else filename.with_suffix(".json")
        if record.exists():
            v = read(record)
            require_control(v)
            totals.update(v["totals"])
            progress[role] = [v["done"], v["jobs"], v["totals"].get("positive", 0), v["modified"]]
            if record == marker:
                assert not v["errors"] and v["done"] == v["jobs"]
    pending = totals.pop("not_needed", 0)
    if pending:
        filled = progress.get("fill", [0])[0]
        assert filled <= pending
        if pending > filled:
            totals["remaining_chunks"] = pending - filled
            finished = False
    return totals, progress, finished


def status(state, **extra):
    data = dict(
        time=time.time(),
        state=state,
        selection="all_verified",
        goal=plan["target"],
        base=plan["base"]["positive"],
        physical_new=total,
        eligible_for_training=plan["base"]["positive"] + total,
        phases=phases,
        **extra,
    )
    save(J / "status.json", data)
    print(
        time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        state,
        data["eligible_for_training"],
        flush=True,
    )


def wait_replay(phase):
    global total
    while True:
        agg, done, ok = count_phase(phase)
        phases[phase] = dict(counts=agg, nodes=done, complete=ok)
        total = sum(v["counts"]["positive"] for v in phases.values())
        status("replay " + phase)
        if ok:
            assert (
                agg["scenes"] == plan["base"]["scenes"]
                and agg["instances"] == plan["base"]["targets"]
            )
            if phase == "reuse":
                assert (
                    agg["scenes"] == plan["base"]["scenes"]
                    and agg["available"] == read(W / "spares.json")["spare"]
                )
            return
        time.sleep(45)


def wait_gpu(root, count):
    while True:
        paths = [root / f"bank-0-a-{k}/result.json" for k in range(count)]
        if all(x.exists() for x in paths):
            assert all(read(x)["status"] == "PASS" for x in paths)
            return
        status("waiting bank0", completed_cards=sum(x.exists() for x in paths))
        time.sleep(50)


def assist_ready():
    while True:
        if (AUX / "decision.json").exists():
            decision = read(AUX / "decision.json")
            if not decision["enable"]:
                return False
            done = AUX / "guard/runs/assist-hard/result.json"
            if done.exists():
                assert read(done)["status"] == "PASS"
                assert (
                    read(AUX / "assist-candidates.json")["models"]["clutter"]["generated"]
                    == 32768 * 16
                )
                return True
        status("waiting for internal comparison and supplemental generation")
        time.sleep(35)


def wave_config(n):
    stage = f"wave{n}"
    path = W / (stage + ".json")
    if path.exists():
        return
    if n == 0:
        wait_gpu(J / "guard/runs", 8)
        blocks = (plan["pairs"] + 31) // 32
        source = "bank-0-a"
        assisted = assist_ready()
    else:
        # Cover the most recurring scales first. Fresh seeds prevent replaying identical local controls.
        blocks = min((plan["pairs"] + 31) // 32, 128 if n == 1 else 256 if n == 2 else 512)
        assisted = False
        source = f"bank-{n}-a"
        while True:
            lines = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                text=True,
            )
            cards = [
                line.split(",")[0].strip()
                for line in lines.splitlines()
                if int(line.split(",")[1]) < 128
            ]
            if cards:
                break
            status("waiting for idle Kingsoft Train GPU")
            time.sleep(60)
        status("generating " + stage, cards=cards, blocks=blocks)
        cmd = [
            sys.executable,
            "-B",
            "-u",
            str(GEN / "generate.py"),
            source,
            "--wave",
            str(n),
            "--limit",
            str(blocks),
            "--gpus",
            *cards,
        ]
        subprocess.run(cmd, env={**os.environ, "OUT": str(J), "WORK": str(W)}, check=True)
    finger = read(J / "receipts" / (source + ".json"))["fingerprint"]
    assert all((W / f"bank-{n}" / f"{k:05d}.npz").exists() for k in range(blocks))
    conf = dict(
        wave=n,
        blocks=blocks,
        fingerprint=finger,
        limits=dict(per_target=min(128, 32 + n * 16), attempts=64 if not n else 48),
        assist=assisted,
    )
    save(path, conf)


def all_rows(ordered):
    import numpy as np
    import engine as e

    e.init()
    starts = e.chunks()

    def amount(start):
        total = 0
        for k in ordered:
            p = W / k / f"{start:06d}.npz"
            if not p.is_file():
                raise FileNotFoundError(p)
            with np.load(p, allow_pickle=False) as x:
                require_control(x)
                stats = json.loads(x["counts"].item())
                assert int(x["strict"].sum()) == stats.get("positive", 0)
                total += stats.get("positive", 0)
        return start // 50 * 50, total

    by = Counter()
    with ThreadPoolExecutor(16) as pool:
        for i, n in pool.map(amount, starts):
            by[i] += n
    assert sum(by.values()) == total
    return dict(sorted(by.items()))


def main():
    global plan, phases, total
    plan = read(W / "plan.json")
    phases = {}
    total = 0
    assert read(W / "base-unique.json")["unique"] == plan["base"]["positive"]
    assert not read(J / "reports/cloud-and-screen.json")["cloud_errors"]
    assert read(J / "reports/storage-test.json")["excluded"]
    assert read(W / "border.json")["base"] == plan["base"]["positive"]
    if not (W / "sealed-plan.json").exists():
        wait_replay("reuse")
        wave_config(0)
        wait_replay("wave0")
        status("cross-checking all completed chunks")
        rows = all_rows(list(phases))
        save(
            W / "sealed-plan.json",
            dict(
                phases=phases,
                grasp_control=mode(),
                rows=rows,
                total=total,
                selection="all_verified",
                target_scale=plan["target"],
                training_rows=total + plan["base"]["positive"],
            ),
        )
    bundle = read(W / "sealed-plan.json")
    require_control(bundle)
    phases = bundle["phases"]
    total = bundle["total"]
    assert bundle["selection"] == "all_verified" and sum(bundle["rows"].values()) == total
    status("writing compact data_v2 shards")
    import labels

    labels.pack(bundle["rows"], list(phases), 48)
    status("auditing final training references")
    from release_dense import finish

    finish()
    status("ready", dataset=os.environ["REL"], published=bundle["training_rows"])


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        save(
            J / "blocked.json",
            dict(error=repr(err), detail=traceback.format_exc()[-2000:], timestamp=time.time()),
        )
        raise
