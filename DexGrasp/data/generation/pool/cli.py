"""Activate an immutable producer generation or lease work across successive rounds."""
import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import count
import json
import os
from pathlib import Path
import time

from ..floating.config import load_config, verify
from ..floating.run import generate_resolved
from .store import Pool


def run(pool, execution, limit=None):
    if limit is not None and limit < 1:
        raise ValueError('tasks must be positive')
    devices = execution['devices']
    cpus = sorted(os.sched_getaffinity(0))
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.exists():
        amount, period = quota.read_text().split()
        if amount != 'max':
            cpus = cpus[:max(1,int(amount)//int(period))]
    width = min(len(cpus)//len(devices), execution['cpu_threads_per_worker'])
    if width < execution.get('ik_processes_per_worker', 1):
        raise ValueError('insufficient CPUs for configured workers')
    tickets = count()
    def worker(rank, gpu):
        finished = 0
        with ExitStack() as stack:
            resident = None
            if execution.get('resident_worker'):
                from .resident import Resident
                resident = Resident()
                stack.callback(resident.close)
            while limit is None or next(tickets) < limit:
                while True:
                    with pool.claim() as task:
                        if task is not None:
                            cfg = task['config']
                            cfg['execution'] = dict(execution, devices=[gpu], worker_cpus=cpus[rank*width:(rank+1)*width])
                            output = pool.root/'runs'/str(task['round'])/task['scene']
                            launcher = resident.for_generation(task['generation']) if resident else None
                            publication = generate_resolved(cfg, [task['binding']], task['recipe'], output,
                                                            scene_launcher=launcher)
                            pool.finish(task, publication)
                            finished += 1
                            break
                    if resident:
                        resident.close()
                    time.sleep(1)
        return finished
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        jobs = [executor.submit(worker, rank, gpu) for rank,gpu in enumerate(devices)]
        return sum(job.result() for job in as_completed(jobs))


def main(argv):
    parser = argparse.ArgumentParser(prog='python -m DexGrasp.data.generation pool')
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('activate', 'run', 'status'):
        command = commands.add_parser(action)
        command.add_argument('directory', type=Path)
        command.add_argument('--mode', required=True, choices=('floating','tabletop'))
        if action != 'status':
            command.add_argument('config', type=Path)
        if action == 'activate':
            command.add_argument('--seed', type=int, default=42)
        if action == 'run':
            command.add_argument('--tasks', type=int, help='total tasks across this launch')
    args = parser.parse_args(argv)
    pool = Pool(args.directory, args.mode)
    if args.action == 'status':
        result = pool.status()
    else:
        cfg, scenes, recipe = load_config(args.config)
        if cfg['task'].get('environment', 'floating') != args.mode:
            raise ValueError('configuration environment differs from pool')
        if args.action == 'activate':
            checkpoint = cfg['pipeline']['init']['checkpoint']
            verify(checkpoint['path'], checkpoint['sha256'])
            result = dict(generation=pool.activate(cfg, scenes, recipe, args.seed), scenes=len(scenes))
        else:
            result = dict(finished=run(pool, cfg['execution'], args.tasks))
    print(json.dumps(result), flush=True)
