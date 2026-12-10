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
    model.bf16_residual = cfg.get('bf16_residual', False)
    model.reuse_block_condition = cfg.get('reuse_block_condition', 'none')
    if cfg.get('consumer_linear'):
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
    if cfg.get('fused_bias_mlp'):
        from .bias_mlp import bias_mlp
    if cfg.get('fused_centered_attention'):
        from .short_attention import attention  # Register operators before tracing a block.
    for i, block in enumerate(model.blocks):
        block.consumer_linear = cfg.get('consumer_linear', False)
        for attn in (block.self_attention, *block.cross):
            attn.consumer_linear = block.consumer_linear
        block.checkpoint_ffn = cfg.get('checkpoint_ffn', False) and i in order[count:]
        block.float8_ffn = cfg.get('float8_ffn', False)
        block.fused_bias_mlp = cfg.get('fused_bias_mlp', False)
        block.self_attention.pack_self_qkv = cfg.get('pack_self_qkv', False)
        block.self_attention.fused_centered_attention = cfg.get('fused_centered_attention', False)
        block.checkpoint_direction_bias = i in order[count:] and cfg['checkpoint_direction_bias']
    for encoder in (model.object_encoder, model.scene_encoder, *extra_encoders):
        if encoder is not None:
            encoder.fps_backend = cfg['fps_backend']
            encoder.voxel_backend = cfg.get('voxel_backend', 'minkowski')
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
