"""Per-host CPU dispatcher. Only manifests committed by the coordinator can trigger a new pass."""

import os, sys, time, subprocess, json
from pathlib import Path
from common import save, read
from engine import W, J

role = sys.argv[1]
cores = int(sys.argv[2])


def alive(pid):
    try:
        st = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
        return st != "Z" and "farm.py" in Path(f"/proc/{pid}/cmdline").read_bytes().decode()
    except (OSError, ValueError):
        return False


def run(phase):
    name = phase + "-" + role
    receipt = J / "receipts" / (name + ".done")
    if receipt.exists():
        return
    if phase == "reuse":
        pid = int((J / "logs" / (name + ".pid")).read_text())
        while not receipt.exists() and alive(pid):
            time.sleep(20)
        if receipt.exists():
            return
    for attempt in range(3):
        log = J / "logs" / (name + f"-pass-{attempt}.log")
        cmd = [sys.executable, "-B", "-u"]
        if sys.flags.no_site:
            cmd.append("-S")
        cmd.extend([str(Path(__file__).parent / "farm.py"), name, phase, str(cores), role])
        with log.open("a") as f:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode == 0 and receipt.is_file():
            return
        print("failed pass", name, attempt, result.returncode, flush=True)
        time.sleep(20)
    save(W / ("error-" + name + ".json"), dict(phase=phase, host=role))
    raise RuntimeError(name)


print(role, cores, "joining reuse jobs", flush=True)
run("reuse")
for i in range(8):
    phase = "wave" + str(i)
    while not (W / (phase + ".json")).is_file():
        if (W / "sealed-plan.json").exists():
            sys.exit(0)
        time.sleep(20)
    print(role, "entering", phase, flush=True)
    run(phase)
    print(role, "finished", phase, flush=True)
