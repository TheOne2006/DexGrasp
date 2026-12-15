"""Opt-in execution optimizations without changing checkpoint parameter names."""
import torch


def configure_attention_precision(model):
    if model.cfg.self_attention_backend == 'centered_fp32':
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False


def configure_keypoint_execution(model, cfg=None, *, extra_encoders=()):
    configure_attention_precision(model)
    if cfg is None:
        return
    count = cfg.get('checkpoint_transformer_blocks', 0)
    order = model.cfg.block_order
    if type(count) is not int or not 0 <= count <= len(order):
        raise ValueError('checkpoint_transformer_blocks must be between zero and the model depth')
    model.checkpoint_transformer_blocks = count
    model.joint_kv_group = cfg.get('joint_kv_group', 0)
    model.device_input_checks = cfg.get('device_input_checks', False)
    model.pack_saved_activations = cfg.get('pack_saved_activations', False)
    model.bf16_residual = cfg.get('bf16_residual', False)
    model.reuse_block_condition = cfg.get('reuse_block_condition', 'none')
    if 'activation_memory_budget' in cfg:
        import torch._functorch.config as aot_config
        aot_config.activation_memory_budget = cfg['activation_memory_budget']
    if cfg.get('consumer_linear'):
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
    if cfg.get('projection_recipe') == 'fp8':
        from . import dual_fp8
    if cfg.get('compact_cross_attention'):
        from . import compact_cross
    if cfg.get('block_scaled_linear') or cfg.get('fp4_forward_only_ffn') or cfg.get('fused_fp4_ffn'):
        from . import block_scaled_linear
    if cfg.get('fused_bias_mlp'):
        from .bias_mlp import bias_mlp
    if cfg.get('fused_centered_attention'):
        from .short_attention import attention  # Register operators before tracing a block.
    if cfg.get('fused_ffn_grad_amax'):
        from . import gelu_grad_amax
    split_wgrad = False
    if cfg.get('split_weight_gradient'):
        device = next(model.parameters()).device
        split_wgrad = device.type == 'cuda' and torch.cuda.get_device_capability(device) == (12, 0)
        if split_wgrad:
            from . import split_wgrad as _registered_split_wgrad
    for i, block in enumerate(model.blocks):
        block.fused_ffn_grad_amax = cfg.get('fused_ffn_grad_amax', False)
        block.split_weight_gradient = split_wgrad
        block.bf16_ffn = cfg.get('bf16_last_ffn', False) and i == order[-1]
        block.projection_recipe = cfg.get('projection_recipe','nvfp4')
        block.fp4_forward_only_ffn = cfg.get('fp4_forward_only_ffn',False)
        block.fused_fp4_ffn = cfg.get('fused_fp4_ffn', False)
        block.block_scaled_linear = cfg.get('block_scaled_linear', False)
        block.consumer_linear = cfg.get('consumer_linear', False)
        for attn in (block.self_attention, *block.cross):
            attn.split_weight_gradient = split_wgrad
            attn.projection_recipe = block.projection_recipe
            attn.consumer_linear = block.consumer_linear
            attn.block_scaled_linear = block.block_scaled_linear
            attn.compact_cross_attention = cfg.get('compact_cross_attention', False)
        block.checkpoint_ffn = cfg.get('checkpoint_ffn', False) and i in order[count:]
        block.float8_ffn = cfg.get('float8_ffn', False)
        block.fused_bias_mlp = cfg.get('fused_bias_mlp', False)
        block.self_attention.bf16_packed_qkv = cfg.get('bf16_last_self_qkv', False) and i == order[-1]
        block.self_attention.pack_self_qkv = cfg.get('pack_self_qkv', False)
        block.self_attention.fused_centered_attention = cfg.get('fused_centered_attention', False)
        block.checkpoint_direction_bias = i in order[count:] and cfg['checkpoint_direction_bias']
    for encoder in (model.object_encoder, model.scene_encoder, *extra_encoders):
        if encoder is not None:
            encoder.fps_backend = cfg['fps_backend']
            encoder.voxel_backend = cfg.get('voxel_backend', 'minkowski')
            policy = cfg.get('sparse_decoder_output_range', 'default')
            if hasattr(encoder, 'backbone') and hasattr(encoder.backbone, 'block8'):
                final_residual = encoder.backbone.block8[0]
                final_residual.conv1.sparse_output_range = policy
                final_residual.norm1.bn.keep_sparse_range = policy in ('fp32', 'scale16')
                final_residual.norm1.bn.preactivation_scale = 16. if policy == 'scale16_bn' else 1.
                if cfg.get('clutter_cache') and policy == 'scale16_bn':
                    # Environment-only neighborhoods change the distribution entering
                    # the decoder. Use the same AL3 scaling and original-unit BN moments
                    # on both convolutions of each decoder residual.
                    for stage in (5, 6, 7, 8):
                        residual = getattr(encoder.backbone, f'block{stage}')[0]
                        for conv, norm in ((residual.conv1, residual.norm1), (residual.conv2, residual.norm2)):
                            conv.sparse_output_range = policy
                            norm.bn.keep_sparse_range = True
                            norm.bn.preactivation_scale = 16.
            elif policy != 'default':
                raise ValueError('sparse decoder output range requires MinkUNet block8')
            if cfg.get('sparse_half_features'):
                for op in encoder.modules():
                    if isinstance(op, torch.nn.SyncBatchNorm) or getattr(op, 'use_mm', False):
                        op.sparse_half_features = True
            if cfg.get('nonempty_sync_bn'):
                for norm in encoder.modules():
                    if isinstance(norm, torch.nn.SyncBatchNorm):
                        norm.nonempty_sparse = True
            encoder.select_tokens_before_slice = cfg['select_tokens_before_slice']
            if cfg['sparse_convolution_mode'] != 'default':
                from MinkowskiEngineBackend._C import ConvolutionMode
                mode = (ConvolutionMode.COPY_GEMM if cfg['sparse_convolution_mode'].startswith('copy')
                        else ConvolutionMode.DIRECT_GEMM)
                for module in encoder.modules():
                    if hasattr(module, 'convolution_mode'):
                        if cfg['sparse_convolution_mode'] != 'copy_hidden' or min(module.in_channels, module.out_channels) >= 64:
                            module.convolution_mode = mode
    if cfg['compile_transformer']:
        # Leave dynamic sparse coordinates and input validation outside Dynamo.
        # Module.compile mutates only the call path, preserving state_dict keys.
        # Capture only fixed-shape Transformer blocks. Sparse topology, prefetch
        # and distributed collectives keep their normal stream dependencies.
        for index, block in enumerate(model.blocks):
            options = {}
            if index < cfg.get('cudagraph_blocks', 0):
                options["triton.cudagraphs"] = True
            if cfg.get('tune_transformer_gemm'):
                options["max_autotune_gemm"] = True
                options["max_autotune_gemm_backends"] = "ATEN,TRITON"
            block.compile(fullgraph=True, dynamic=False, options=options or None)


def configure_residual_execution(model, cfg):
    configure_keypoint_execution(model.grasp, cfg, extra_encoders=(model.scene_encoder,))
    if model.cfg.residual_self_attention_backend == 'centered_fp32':
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
    if cfg and cfg['compile_transformer']:
        for flow in (model.pregrasp, model.squeeze):
            for block in flow.blocks:
                block.compile(fullgraph=True, dynamic=False)
