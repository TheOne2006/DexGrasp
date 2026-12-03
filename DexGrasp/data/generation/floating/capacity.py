"""Size physical batches against a free-device-memory budget."""


def stage_limits(execution, free_bytes):
    limits = execution['batch_size'].copy()
    profile = execution.get('memory_profile')
    if profile is None:
        return limits
    available = free_bytes - profile['reserve_mib'] * 1024**2
    for field, unit in [('refine_candidates_max','refine_mib_per_candidate'),
                        ('eval_direction_worlds_max','eval_mib_per_world')]:
        cap = int(available // (profile[unit] * 1024**2))
        if cap < 1:
            raise RuntimeError(f"Insufficient free device memory for {field}")
        limits[field] = min(limits[field], cap)
    return limits
