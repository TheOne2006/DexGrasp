"""Create the weights-only Tabletop initialization from a permanent Floating checkpoint."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from DexGrasp.artifacts import new_output, sha256
from DexGrasp.models.keypoint_flow.config import ModelConfig
from DexGrasp.models.keypoint_flow.tabletop import initialize_tabletop
from DexGrasp.models.registry import build_model, config_from_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    recipe = Path(__file__).resolve().parents[2] / 'config/models/loop/Tabletop_J2_1024.json'
    src = torch.load(args.source, map_location='cpu', mmap=True, weights_only=False)
    if src['schema'] != 'dexgrasp-v2' or src['method'] != 'fm' or src['step'] < 1:
        raise ValueError('expected trained three-frame Floating FM weights')
    parent = build_model(config_from_settings(src['model_config']), 'fm')
    parent.load_state_dict(src['model'], strict=True)
    cfg = ModelConfig.from_file(recipe, hand_reference_length_m=parent.cfg.hand_reference_length_m)
    target = build_model(cfg, 'fm')
    initialize_tabletop(target, parent)
    transfer = dict(kind='floating_to_tabletop', source_sha256=sha256(args.source),
                    source_step=src['step'], source_global_step=src.get('global_step', src['step']),
                    source_name='/'.join(args.source.parts[-3:]), recipe_sha256=sha256(recipe))
    state = dict(schema=cfg.checkpoint_schema, method='fm', step=0, global_step=0,
                 model_config=asdict(cfg), model=target.state_dict(), transfer=transfer,
                 hand_spec_sha256=src['hand_spec_sha256'], data_identity=src['data_identity'])
    with new_output(args.output) as temp, temp.open('wb') as stream:
        torch.save(state, stream)
    print(transfer)
    print(sha256(args.output), args.output)


if __name__ == '__main__':
    main()
