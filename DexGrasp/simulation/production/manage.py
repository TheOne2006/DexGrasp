"""Run a guarded generation attempt or inspect its recorded results."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from DexGrasp.simulation.production import module_environment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run")
    run.add_argument("config", type=Path)
    run.add_argument("--name", required=True)
    for action in ("stats", "verify"):
        commands.add_parser(action).add_argument("run", type=Path)
    args = parser.parse_args(argv)

    if args.action == "run":
        command = [sys.executable, "-m", "DexGrasp.simulation.production.run",
                   str(args.config), "--name", args.name]
    else:
        config = json.loads((args.run / "command.json").read_text())["config"]
        if config.get("worker") != "night_worker.py":
            parser.error("This entry supports night_worker.py runs only")
        command = [config["python"], "-B", "-m"]
        if args.action == "verify":
            command.extend(["DexGrasp.simulation.production.night_verify", config["checkpoint_root"],
                            "--output", str(args.run / "verification.json"),
                            "--family-capacity", str(config.get("family_capacity", 512))])
        else:
            command.extend(["DexGrasp.simulation.production.vnext_stats", str(args.run)])
    raise SystemExit(subprocess.call(command, env=module_environment()))


if __name__ == "__main__":
    main()
