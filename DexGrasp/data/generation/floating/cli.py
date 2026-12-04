"""Public entry points for model-guided production and independent six-axis replay."""
import argparse
import json

from .config import load_config
from .run import generate


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m DexGrasp.data.generation floating')
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('check', 'run', 'resume', 'eval'):
        command = commands.add_parser(name)
        command.add_argument('config')
        command.add_argument('--objects')
        if name != 'check':
            command.add_argument('--output', required=name == 'eval')
        if name == 'eval':
            command.add_argument('--source', required=True)
    args = parser.parse_args(argv)
    if args.action == 'check':
        _, scenes, _ = load_config(args.config, args.objects)
        result = dict(scenes=len(scenes), candidates=200 * len(scenes))
    else:
        result = generate(args.config, args.output, args.objects, getattr(args, 'source', None))
    print(json.dumps(result), flush=True)
    return 0
