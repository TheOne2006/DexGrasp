"""Compose Hydra stage configurations for native Dexonomy generation."""

from __future__ import annotations

from hydra import compose, initialize_config_module

from DexGrasp.simulation.acceptance_audit import event as audit_event


def _compose_cfg(overrides: list[str]):
    with initialize_config_module(
        config_module="config.simulation", version_base=None
    ):
        cfg = compose(config_name="base", overrides=overrides)
        from omegaconf import OmegaConf
        audit_event("resolved_config",overrides=overrides,config=OmegaConf.to_container(cfg,resolve=True))
        return cfg


def _common_overrides(args, op: str, exp_name: str) -> list[str]:
    return [
        f"op={op}",
        f"hand={args.hand}",
        f"op_name={op}",
        f"hand_name={args.hand}",
        f"exp_name={exp_name}",
        f"asset_root={args.asset_root}",
        f"save_root={args.save_root}",
        f"n_worker={args.workers}",
        "skip_done=False",
        "debug_render=False",
        "debug_view=False",
    ]


def _grasp_overrides(args):
    return [f'op.pregrasp.cdist={args.pregrasp_cdist}',
            f'op.pregrasp.filter.collision.ho_thre={args.pregrasp_ho_thre}',
            '+refinement_backend=mujoco_warp_mixed', f'+warp_device={args.warp_device}',
            'physics_profile=native', f'+warp_world_batch_size={args.warp_world_batch_size}',
            '+warp_model_cache=preloaded']
