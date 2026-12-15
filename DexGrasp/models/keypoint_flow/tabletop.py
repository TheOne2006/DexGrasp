"""Expand a Floating FM state into alternating shared-backbone Tabletop blocks."""
from dataclasses import replace

import torch


def initialize_tabletop(model, floating):
    """Copy all parent state, including BatchNorm buffers, without aliasing the new branch."""
    cfg = model.cfg
    if (model.method != 'fm' or floating.method != 'fm' or floating.cfg.use_scene
            or cfg != replace(floating.cfg, scene_conditioning=True, shared_scene_backbone=True,
                              alternate_scene_attention=True, optional_grasp_conditions=True,
                              optional_environment=True)):
        raise ValueError('incompatible Floating and Tabletop architectures')
    state = dict(floating.state_dict())
    for index, block in enumerate(model.blocks):
        if len(block.cross) == 1:
            continue
        prefix = f'blocks.{index}.'
        # Inserting the scene residual before FFN shifts only its per-sublayer state.
        for group in ('norms', 'modulations'):
            old = prefix + group + '.2.'
            for key in list(state):
                if key.startswith(old):
                    state[prefix + group + '.3.' + key[len(old):]] = state.pop(key)
        for suffix in block.state_dict():
            group, slot, rest = suffix.split('.', 2)
            if ((group in ('norms', 'modulations') and slot == '2')
                    or (group in ('cross', 'context_norms', 'biases') and slot == '1')):
                tensor = state[f'{prefix}{group}.{int(slot)-1}.{rest}']
                state[prefix + suffix] = torch.zeros_like(tensor) if suffix.startswith('cross.1.output.') else tensor
    model.load_state_dict(state, strict=True)
