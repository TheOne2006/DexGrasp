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
    for i, block in enumerate(model.blocks):
        block.checkpoint_direction_bias = i in order[count:] and cfg['checkpoint_direction_bias']
    for encoder in (model.object_encoder, model.scene_encoder, *extra_encoders):
        if encoder is not None:
            encoder.fps_backend = cfg['fps_backend']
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
        # No CUDA graphs: MinkowskiEngine manages separate dynamic allocations.
        for block in model.blocks:
            block.compile(fullgraph=True, dynamic=False)


def configure_residual_execution(model, cfg):
    configure_keypoint_execution(model.grasp, cfg, extra_encoders=(model.scene_encoder,))
    if model.cfg.residual_self_attention_backend == 'centered_fp32':
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
    if cfg and cfg['compile_transformer']:
        for flow in (model.pregrasp, model.squeeze):
            for block in flow.blocks:
                block.compile(fullgraph=True, dynamic=False)
