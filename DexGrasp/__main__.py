"""DexGrasp v1 command line: data, train and test, without legacy model entries."""
import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare-data')
    prepare.add_argument('--root', required=True)
    prepare.add_argument('--seed', type=int, default=0)
    prepare.add_argument('--grasps-per-shard', type=int, default=4096)
    audit = sub.add_parser('audit-data')
    audit.add_argument('--root', required=True)
    audit.add_argument('--coord-scale-m', type=float, default=0.2)
    audit.add_argument('--dataset-format', choices=('data_v1', 'data_v2'), default='data_v1')
    audit.add_argument('--official-test-root')
    for name in ('plan', 'train'):
        p = sub.add_parser(name)
        p.add_argument('--config', required=True)
        if name == 'train':
            p.add_argument('--execute', action='store_true', help='Start optimizer updates (default only prints plan)')
            p.add_argument('--resume')
            p.add_argument('--stop-after', type=int, help='Save and exit after this optimizer step; resume with unchanged config')
    sample = sub.add_parser('sample')
    sample.add_argument('--checkpoint', required=True)
    sample.add_argument('--dataset-root', required=True)
    sample.add_argument('--output', required=True)
    sample.add_argument('--split', choices=('train', 'test'), default='test')
    sample.add_argument('--steps', type=int)
    sample.add_argument('--candidates', type=int, default=8)
    sample.add_argument('--batch-size', type=int, default=8)
    sample.add_argument('--device', default='cpu')
    sample.add_argument('--seed', type=int, default=0)
    sample.add_argument('--palm-gap-m', '--h32-m', type=float)
    sample.add_argument('--direction', type=float, nargs=3)
    decode = sub.add_parser('decode')
    decode.add_argument('--samples', required=True)
    decode.add_argument('--output', required=True)
    decode.add_argument('--tolerance-m', type=float, default=0.003)
    decode.add_argument('--max-nfev', type=int, default=100)
    evaluate = sub.add_parser('test')
    evaluate.add_argument('--decoded', required=True)
    evaluate.add_argument('--verdicts')
    evaluate.add_argument('--gap-tolerance-m', type=float, default=0.005)
    evaluate.add_argument('--direction-tolerance-deg', type=float, default=10.)
    conditions = sub.add_parser('test-final-plan', help='Draw paired Floating/Tabletop conditions')
    conditions.add_argument('--official-root', required=True, help='Dexonomy test asset root')
    conditions.add_argument('--output', required=True, help='New NPZ plan path')
    conditions.add_argument('--seed', type=int, required=True)
    conditions.add_argument('--subset', choices=('full', 'tiny'), default='full',
                            help='Use the full official Test or the fixed 200-object Tiny Test')
    conditions.add_argument('--config', help='Override the three H32 intervals in mm')
    select = sub.add_parser('test-final-select')
    select.add_argument('--plan', required=True)
    select.add_argument('--scores', required=True, help='CNF log likelihoods as [objects,36,100] NPY')
    select.add_argument('--output', required=True)
    summary = sub.add_parser('test-final-summary')
    summary.add_argument('--selection', required=True)
    summary.add_argument('--reports', nargs='+', required=True, help='Physics result JSONs for one protocol')
    physical = sub.add_parser('test-physics')
    physical.add_argument('--decoded', required=True)
    physical.add_argument('--report', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare-data':
            from DexGrasp.data.prepare import prepare_dataset
            result = prepare_dataset(args.root, seed=args.seed, grasps_per_shard=args.grasps_per_shard)
        elif args.command == 'audit-data':
            from DexGrasp.data.audit import audit_dataset
            result = audit_dataset(args.root, args.coord_scale_m, dataset_format=args.dataset_format,
                                   official_test_root=args.official_test_root)
        elif args.command in ('plan', 'train'):
            from DexGrasp.train.config import load_config
            from DexGrasp.train.runner import plan, run
            cfg = load_config(args.config)
            result = plan(cfg)
            if args.command == 'train' and args.execute:
                if result['blockers']:
                    raise ValueError('; '.join(result['blockers']))
                result = run(cfg, resume=args.resume, stop_after=args.stop_after)
        elif args.command == 'sample':
            from DexGrasp.inference.generate import generate
            options = vars(args).copy()
            options.pop('command')
            result = generate(**options)
        elif args.command == 'decode':
            from DexGrasp.inference.decode import decode_file
            result = decode_file(args.samples, args.output, tolerance_m=args.tolerance_m, max_nfev=args.max_nfev)
        elif args.command == 'test-final-plan':
            from DexGrasp.evaluation.final_conditions import write_plan
            result = write_plan(args.official_root, args.output, seed=args.seed, config=args.config, subset=args.subset)
        elif args.command == 'test-final-select':
            from DexGrasp.evaluation.final_conditions import select_candidates
            result = select_candidates(args.plan, args.scores, args.output)
        elif args.command == 'test-final-summary':
            from DexGrasp.evaluation.final_conditions import summarize_candidates
            result = summarize_candidates(args.selection, args.reports)
        elif args.command == 'test-physics':
            from DexGrasp.evaluation.physics_report import summarize
            result = summarize(args.decoded, args.report)
        else:
            from DexGrasp.evaluation.outcomes import evaluate
            result = evaluate(args.decoded, verdicts=args.verdicts, gap_tolerance_m=args.gap_tolerance_m,
                              direction_tolerance_deg=args.direction_tolerance_deg)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 2 if result.get('status') == 'blocked' else 0
    except (ValueError, OSError, ImportError, KeyError, TypeError, RuntimeError, IndexError) as exc:
        print(json.dumps(dict(status='error', type=type(exc).__name__, message=str(exc)), ensure_ascii=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
