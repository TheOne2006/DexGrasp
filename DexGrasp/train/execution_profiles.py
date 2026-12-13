"""Execution settings used by the matched S12 experiments."""
RAW = dict(checkpoint_transformer_blocks=8)
J2 = dict(checkpoint_transformer_blocks=5, host_prefetch=True, loss_scale=128,
          voxel_backend='spconv_stencil', reuse_block_condition='kv_bias',
          fused_centered_attention=True, fused_bias_mlp=True, bf16_residual=True,
          pack_self_qkv=True, pack_spatial_layout=True, nonempty_sync_bn=True,
          tune_transformer_gemm=True)
AL3 = dict(J2, checkpoint_transformer_blocks=0, deferred_sparse_bn=True,
           block_scaled_linear=True, sparse_half_features=True, compact_cross_attention=True,
           projection_recipe='nvfp4_row_adaptive', fused_fp4_ffn=True, device_input_checks=True,
           bf16_last_ffn=True, async_sparse_bn_counts=True, split_weight_gradient=True,
           sparse_decoder_output_range='scale16_bn')
PROFILES = {'raw': RAW, 'J2': J2, 'AL3': AL3}

# Experimental switches outside these measured profiles can select a different
# kernel even when all profile fields match. Reset them to the runner defaults.
OTHER_KERNEL_OPTIONS = {
    'activation_memory_budget', 'bf16_gradient_buckets', 'checkpoint_ffn',
    'consumer_linear', 'cudagraph_blocks', 'ddp_bucket_mb', 'bf16_last_self_qkv', 'fused_ffn_grad_amax',
    'float8_ffn', 'fp4_forward_only_ffn', 'joint_kv_group', 'pack_saved_activations',
    'sparse_convolution_mode',
}
PROFILE_FIELDS = frozenset(OTHER_KERNEL_OPTIONS).union(*PROFILES.values())


def apply_profile(settings, name):
    if name not in PROFILES:
        raise ValueError(f'unknown execution profile: {name}')
    result = {k: v for k, v in settings.items() if k not in PROFILE_FIELDS}
    result.update(PROFILES[name])
    return result


# Reuse J2 through the same resolver as the CLI. Keep its floating stencil unchanged.
# The scene feature is a fractional occupancy average, even on occupied voxels.
PROFILES['TabletopJ2FP32_12'] = dict(
    apply_profile({}, 'J2'), voxel_backend='spconv_fp32', checkpoint_transformer_blocks=12)
