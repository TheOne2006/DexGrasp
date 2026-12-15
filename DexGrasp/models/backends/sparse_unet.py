"""Run the existing MinkUNet14 weights through an optional indexed sparse backend.

Input rows in cached batches are unique. Submanifold convolutions keep their
order, and inverse convolutions reuse the exact encoder indice pairs. The
coarsest lattice is stride 16; translating by multiples of 16 preserves every
strided neighborhood including those with negative object coordinates.
"""
from functools import lru_cache

import torch


@lru_cache(maxsize=128)
def _plan(cin, cout, width, stride, inverse, indice_key, implicit):
    from spconv.core import ConvAlgo
    from spconv.pytorch.conv import SparseConvolutionBase
    subm = stride == 1 and not inverse
    return SparseConvolutionBase(3, cin, cout, kernel_size=width, stride=stride,
                                 padding=width // 2 if subm else 0, inverse=inverse,
                                 subm=subm, indice_key=indice_key, bias=False,
                                 algo=ConvAlgo.MaskImplicitGemm if implicit else ConvAlgo.Native,
                                 fp32_accum=True)


def _conv(sparse, layer, width, level, dtype, *, down=False, up=False):
    cin, cout = layer.in_channels, layer.out_channels
    if width == 1:
        # Kernel size one has no spatial reindexing.
        if getattr(layer, 'sparse_half_features', False):
            return sparse.replace_feature(sparse.features.half() @ layer.kernel.reshape(cin, cout).half())
        return sparse.replace_feature(sparse.features.float() @ layer.kernel.reshape(cin, cout))
    key = f'stride_{level}' if down or up else f'subm_{level}_{width}'
    # The original kernel numbers x offsets fastest. Coordinates are supplied
    # in z,y,x order, making spconv's last contiguous dimension the x offset.
    weight = layer.kernel.reshape(width, width, width, cin, cout).permute(4, 0, 1, 2, 3)
    # The first conv has only one channel and kernel volume 125.
    implicit = width <= 3
    output_range = getattr(layer, 'sparse_output_range', 'default')
    kernel_dtype = dtype if implicit and output_range != 'fp32' else torch.float32
    if output_range in ('scale16', 'scale16_bn'):
        weight = weight * (1. / 16.)
    op = _plan(cin, cout, width, 2 if down else 1, up, key, implicit)
    sparse = sparse.replace_feature(sparse.features.to(kernel_dtype))
    result = op._conv_forward(layer.training, sparse, weight.to(kernel_dtype).contiguous(), None)
    if output_range == 'scale16' or (output_range == 'scale16_bn' and not layer.training):
        # Restore the scale only after widening: real convolution is linear in W.
        result = result.replace_feature(result.features.float().mul_(16.))
    return result


def _norm(sparse, layer, relu=False):
    from .sparse_sync_bn import apply_sparse_norm
    use_half = getattr(layer.bn, 'sparse_half_features', False) and not getattr(layer.bn, 'keep_sparse_range', False)
    if not layer.bn.training and getattr(layer.bn, 'preactivation_scale', 1.) != 1.:
        use_half = False
    x = sparse.features.half() if use_half else sparse.features.float()
    features = apply_sparse_norm(layer.bn, x)
    return sparse.replace_feature(features.relu() if relu else features)


def _residual(sparse, stage, level, dtype):
    for block in stage:
        first = _conv(sparse, block.conv1, 3, level, dtype)
        first = _norm(first, block.norm1, relu=True)
        second = _norm(_conv(first, block.conv2, 3, level, dtype), block.norm2)
        residual = sparse
        if block.downsample is not None:
            residual = _norm(_conv(sparse, block.downsample[0], 1, level, dtype), block.downsample[1])
        sparse = second.replace_feature((second.features + residual.features).relu())
    return sparse


def selected_features(backbone, condition, mode):
    from spconv.pytorch import SparseConvTensor
    import spconv.constants
    # Only applies to spconv kernels. PyTorch self-attention stays in IEEE FP32.
    spconv.constants.SPCONV_ALLOW_TF32 = mode == 'spconv_tf32'
    dtype = torch.float32 if mode == 'spconv_tf32' else torch.float16
    coords = condition['voxel_coordinates']
    if 'spconv_shape' in condition:
        indices, shape = coords, condition['spconv_shape']
    else:
        xyz = coords[:, (3, 2, 1)]
        xyz = xyz - (xyz.amin(0) // 16) * 16
        shape = (((xyz.amax(0) // 16) + 1) * 16).tolist()
        indices = torch.cat((coords[:, :1], xyz), dim=1).contiguous()
    sparse = SparseConvTensor(condition['voxel_features'], indices, shape, len(condition['token_centers']))
    if mode == 'spconv_stencil':
        from .voxel_stencil import unpack_stencil
        bits = unpack_stencil(condition['voxel_stencil'])
        if 'stencil_index' in condition:
            # Joint target/environment voxels may contain fractional averaged features.
            bits.view(-1).index_copy_(0, condition['stencil_index'].long(), condition['stencil_value'])
        kernel = backbone.conv0p1s1.kernel.reshape(125, -1)
        aligned_kernel = torch.nn.functional.pad(kernel.half(), (0, 0, 0, 3))
        if torch.backends.cuda.matmul.allow_fp16_accumulation:
            first = sparse.replace_feature(bits.bfloat16() @ aligned_kernel.bfloat16())
        else:
            first = sparse.replace_feature(bits @ aligned_kernel)
    else:
        first = _conv(sparse, backbone.conv0p1s1, 5, 0, dtype)
    trunk = _norm(first, backbone.bn0, relu=True)
    skips = []
    for level, stride in enumerate((1, 2, 4, 8)):
        skips.append(trunk)
        down = getattr(backbone, f'conv{level+1}p{stride}s2')
        trunk = _norm(_conv(trunk, down, 2, level, dtype, down=True),
                      getattr(backbone, f'bn{level+1}'), relu=True)
        trunk = _residual(trunk, getattr(backbone, f'block{level+1}'), level+1, dtype)
    for index, skip in enumerate(reversed(skips)):
        level = 3-index
        up = getattr(backbone, f'convtr{4+index}p{2**(level+1)}s2')
        trunk = _norm(_conv(trunk, up, 2, level, dtype, up=True),
                      getattr(backbone, f'bntr{4+index}'), relu=True)
        trunk = trunk.replace_feature(torch.cat((trunk.features, skip.features), dim=1))
        trunk = _residual(trunk, getattr(backbone, f'block{5+index}'), level, dtype)
    selected = trunk.features[condition['token_voxel_rows']]
    final = backbone.final
    return selected.float() @ final.kernel.reshape(final.in_channels, final.out_channels) + final.bias.reshape(-1)
