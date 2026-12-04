"""Run guarded grasp generation or inspect a saved attempt."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from DexGrasp.data.generation.jobs import module_environment
from DexGrasp.data.generation.jobs.settings import validate_worker_mode
from DexGrasp.data.generation.jobs.inventory import validate_inventory
from DexGrasp.data.generation.jobs.schedule import validate_schedule


def validate(config):
    root = Path(config["source"]).resolve()
    installed = Path(__file__).resolve().parents[3]
    if root != installed:
        from DexGrasp.data.generation.provenance import runtime_hashes
        if runtime_hashes(root) != runtime_hashes(installed):
            raise ValueError("source must contain the same simulation code and configuration as this installation")
    if config.get('world_size') != 1 or config.get('rank') != 0:
        raise ValueError('this entry supports one local GPU')
    if config.get('execution_mode') != 'sequential' or config.get('worker') != 'worker.py':
        raise ValueError('requires sequential worker.py')
    if config.get('deployment_template_only'):
        raise ValueError('provide an executable config')
    validate_execution_window(config)
    locks = [Path(p).resolve() for p in config['locks']]
    if len(set(locks)) < 3 or not all(p.is_file() for p in locks):
        raise ValueError('three distinct existing compatibility locks required')
    if config.get('eval_noslip_iterations') != 0:
        raise ValueError('production protocol uses explicit noslip0')
    from DexGrasp.envs.runtime import inspect_runtime, require_mixed_warp
    inspect_runtime()
    require_mixed_warp()
    mode = validate_worker_mode(config)
    validate_schedule(config)
    cases = []
    for group in config['groups']:
        p = Path(group['index'])
        if hashlib.sha256(p.read_bytes()).hexdigest() != config['group_index_sha256'][str(p)]:
            raise ValueError('group index hash changed')
        cases.extend(json.loads(p.read_text())['cases'])
    validate_inventory(cases, mode)
    return root



def validate_execution_window(config, now=None):
    """Product scheduling policy, separate from any task's experimental budget."""
    now = time.time() if now is None else now
    if type(config.get('continuous', False)) is not bool:
        raise ValueError('continuous must be an explicit boolean')
    if config.get('continuous', False):
        if any(config.get(k) is not None for k in ('case_limit_s','hard_deadline_epoch','stop_new_init_epoch','tours','max_group_visits')):
            raise ValueError('continuous mode must not inherit bounded deadlines/tours')
    else:
        deadline = config.get('hard_deadline_epoch')
        if not isinstance(deadline, (int,float)) or not math.isfinite(deadline) or deadline <= now:
            raise ValueError('bounded mode requires an explicit future deadline')
        limit = config.get('case_limit_s')
        if limit is not None and (not isinstance(limit, (int,float)) or not math.isfinite(limit) or limit <= 0):
            raise ValueError('case_limit_s must be positive when supplied')

def attempt_checkpoint(attempt, config):
    if "checkpoint_root" not in config:
        return attempt / "data"
    source = Path(config.get("source", "."))
    checkpoint = source / config["checkpoint_root"]
    if "output_root" in config and attempt.parent.name == "runs":
        # A copied rank directory keeps runs/<attempt> and its shared checkpoint together.
        output_root = source / config["output_root"]
        if checkpoint.is_relative_to(output_root):
            local = attempt.parent.parent / checkpoint.relative_to(output_root)
            if (local / "state.npy").is_file():
                return local
    return checkpoint


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["pool"]:
        from .pool.cli import main as pool_main
        return pool_main(args[1:])
    if args[:1] == ["floating"]:
        from .floating.cli import main as floating_main
        return floating_main(args[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("pool", help="activate and run rotating production pools")
    commands.add_parser("floating", help="model-guided floating production and evaluation")
    for action in ("check", "run", "resume", "read"):
        command = commands.add_parser(action)
        command.add_argument("config", type=Path)
        if action in ("run", "resume"):
            command.add_argument("--name", required=True)
    for action in ("stats", "verify"):
        commands.add_parser(action).add_argument("attempt", type=Path)
    args = parser.parse_args(argv)

    if args.action in ("stats", "verify"):
        config = json.loads((args.attempt / "command.json").read_text())["config"]
        if config.get("worker", "worker.py") not in ("worker.py", "night_worker.py"):
            parser.error("stats and verify require a grouped generation attempt")
        checkpoint = attempt_checkpoint(args.attempt.resolve(), config)
        if args.action == "stats":
            from DexGrasp.data.generation.jobs.stats import progress

            report = json.dumps(progress(checkpoint), indent=2)
            (args.attempt / "progress-stats.json").write_text(report)
            print(report)
        else:
            from DexGrasp.data.generation.jobs.verify import verify

            report = verify(checkpoint, args.attempt / "verification.json", config.get("family_capacity", 512))
            print(json.dumps(report, indent=2))
            if report["status"] != "PASS":
                raise SystemExit(1)
        return

    config = json.loads(args.config.read_text())
    if args.action == "read":
        print((Path(config["checkpoint_root"]) / "summary.json").read_text())
        return
    root = validate(config)
    if args.action == "check":
        print(json.dumps(dict(valid=True, resource_admission="NOT_RUN", physics="NOT_RUN")))
        return
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("run/resume requires a simple unique --name")
    checkpoint = Path(config["checkpoint_root"])
    if args.action == "run" and checkpoint.exists():
        raise ValueError("existing checkpoint requires explicit resume")
    if args.action == "resume":
        import numpy as np
        from DexGrasp.data.generation.jobs.identity import token

        state = np.load(checkpoint / "state.npy", allow_pickle=True).item()
        if state["config_hash"] != token(config, root / "DexGrasp/data/generation/jobs/worker.py"):
            raise ValueError("resume source/config identity changed")
    command = [sys.executable, "-m", "DexGrasp.data.generation.jobs.run",
               str(args.config.resolve()), "--name", args.name]
    raise SystemExit(subprocess.call(command, env=module_environment(root)))


if __name__ == "__main__":
    main()
