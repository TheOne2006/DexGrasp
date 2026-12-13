"""Initialize trainable branches, frozen teachers and warm starts."""
from dataclasses import replace

import torch
from DexGrasp.artifacts import sha256
from DexGrasp.models.checkpoint import load_model
from DexGrasp.models.registry import config_from_settings


def load_teacher(cfg, data_identity, hand_hash, device, encoder_factory):
    teacher, state = load_model(cfg['teacher_checkpoint'], device, encoder_factory=encoder_factory)
    if state['method'] != 'fm' or state.get('step', 0) < 1:
        raise ValueError('teacher must be an FM checkpoint with recorded optimizer steps')
    if state['data_identity'] != data_identity or state['hand_spec_sha256'] != hand_hash:
        raise ValueError('teacher and student must use the same dataset, split and hand calibration')
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


def initialize_student(student, teacher):
    """Copy FM parameters; initialize the new end-time input to zero, without sharing storage."""
    if student.method != 'flowmap' or teacher.method != 'fm':
        raise ValueError('expected FlowMap student and FM teacher')
    state = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    weight = state['time.0.weight']
    state['time.0.weight'] = torch.cat((weight, torch.zeros_like(weight)), dim=1)
    student.load_state_dict(state, strict=True)


def initialize_checkpoint(model, path, identity, hand_hash, *, pretrained=False):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if model.cfg.family == 'frozen_grasp_residual':
        if (state.get('method') != 'fm' or state.get('step', 0) < 1 or state.get('schema') != 'dexgrasp-v1'
                or config_from_settings(state['model_config']) != model.cfg.parent
                or state.get('hand_spec_sha256') != hand_hash):
            raise ValueError('frozen grasp checkpoint architecture, hand calibration or training step mismatch')
        model.grasp.load_state_dict(state['model'])
        return sha256(path)
    settings = dict(state['model_config'])
    transfer_init = pretrained and state.get('step') == 0
    if transfer_init:
        transfer = state.get('transfer', {})
        if (transfer.get('source_sha256') != '0ebb5184824e331d1f13f0e934b9dda598ebde564cef74628e6e1c9b14f3212d'
                or settings.pop('optional_environment', None) is not True
                or not model.cfg.use_scene or not model.cfg.shared_scene_backbone
                or not model.cfg.alternate_scene_attention or not model.cfg.optional_grasp_conditions):
            raise ValueError('unverified Tabletop J2 transfer initialization')
        from pathlib import Path
        source = Path(path).parents[2] / transfer['source_name']
        if sha256(source) != transfer['source_sha256']:
            raise ValueError('Tabletop J2 transfer source fingerprint changed')
    parent_config = config_from_settings(settings)
    if pretrained and getattr(model.cfg, 'optional_grasp_conditions', False) and type(parent_config) is type(model.cfg):
        parent_config = replace(parent_config, optional_grasp_conditions=True)
    if (state.get('schema') != model.cfg.checkpoint_schema or state.get('method') != model.method
            or (state.get('step', 0) < 1 and not transfer_init) or parent_config != model.cfg):
        raise ValueError('initial checkpoint method/variant/dimensions mismatch or no training steps')
    if pretrained:
        if (state['hand_spec_sha256'] != hand_hash or not identity.get('hand_urdf_sha256')
                or state['data_identity'].get('hand_urdf_sha256') != identity['hand_urdf_sha256']):
            raise ValueError('pretrained model hand calibration or URDF mismatch')
    elif state['data_identity'] != identity or state['hand_spec_sha256'] != hand_hash:
        raise ValueError('initial checkpoint must use the same dataset and hand calibration')
    if not all(torch.isfinite(value).all() for value in state['model'].values()):
        raise ValueError('nonfinite initial checkpoint')
    model.load_state_dict(state['model'], strict=True)
    return sha256(path)


def train_mode(model, cfg):
    model.train()
    if cfg.get('freeze_encoders', False):
        # Freezing parameters also freezes BatchNorm running statistics.
        for encoder in model.feature_encoders():
            encoder.eval()
