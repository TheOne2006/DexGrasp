"""Combine repeated projections of the same normalized object-token matrix."""
import torch
from torch.nn import functional as F


def prepare_object_kv(blocks, tokens, group_size):
    """Fold each learned LayerNorm affine into that block's K/V weight."""
    width = tokens.shape[-1]
    normalized = F.layer_norm(tokens.float(), (width,), eps=blocks[0].context_norms[0].eps)
    results = []
    for start in range(0, len(blocks), group_size):
        group = blocks[start:start + group_size]
        weights, biases = [], []
        for block in group:
            norm = block.context_norms[0]
            layer = block.cross[0].key_value
            weights.append(layer.weight * norm.weight)
            biases.append(layer.bias + (layer.weight * norm.bias).sum(1))
        # One GEMM backpropagates directly to the common normalized input.
        output = F.linear(normalized, torch.cat(weights), torch.cat(biases))
        packed = output.unflatten(-1, (len(group), 2*width)).movedim(-2, 0).contiguous()
        for block, memory in zip(group, packed.unbind(0)):
            k, v = memory.chunk(2, dim=-1)
            results.append(((block.cross[0].split(k), block.cross[0].split(v)),))
    return results
