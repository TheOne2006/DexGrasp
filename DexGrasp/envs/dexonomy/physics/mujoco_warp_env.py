"""Optional Warp physics adapter for the unchanged grasp-refinement algorithm.

The optimizer, force mapping, filters, QP, and stopping rules remain the native
ones.  Only forward dynamics, collision detection and integration run in Warp.
The host MjData is an exported view of Warp's state, including the *pre-integration*
derived quantities left by the final step; it is never refreshed by mj_forward.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

# Public Contact.type buffer layout in MJWarp 4.1: include constraint and
# passive contacts, exclude sensor-only records, matching get_data_into().
PHYSICAL_CONTACT_MASK = (1 << 0) | (1 << 2)


class MuJoCoWarpAllocationError(RuntimeError):
    """A checked buffer overflow, retaining the observations needed to resize."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics

    def __reduce__(self):
        # Exceptions cross multiprocessing Pool pipes in the streaming runner.
        return type(self), (str(self), self.diagnostics)


def mixed_world_buffer_sizes(nv: int, allocation_scale: int = 1, *, refinement: bool = False) -> dict[str, int]:
    """Initial mixed-batch capacities, independent of pooled mesh geometry.

    Contact and convex-pair storage are shared across worlds. Mesh pooling can
    have many geoms and large polygons without having that many simultaneous
    collisions. Allocating the CCD polygon workspace for every potential
    contact wastes gigabytes at 640 worlds. Checked overflow causes a complete
    replay with doubled storage; no contact, physics option or world is dropped.
    """
    if int(nv) != nv or nv < 1:
        raise ValueError("nv must be a positive integer")
    if int(allocation_scale) != allocation_scale or allocation_scale < 1:
        raise ValueError("allocation_scale must be a positive integer")
    scale = int(allocation_scale)
    # Refinement includes unfiltered initial poses and 45 mm margin queries;
    # these need more convex pairs than already refined stability candidates.
    contacts, ccd_pairs, constraints = (1024, 512, 4096) if refinement else (512, 128, 2048)
    return {"nconmax": contacts * scale, "nccdmax": ccd_pairs * scale,
            "njmax": max(constraints, int(nv) * 32) * scale}


def check_warp_allocation(data, overflow_type, *, context="simulation") -> dict:
    """Reject truncated buffers, while retaining native solver-budget semantics.

    Warp reports reaching the configured solver / line-search iteration budget
    in the same bitmask as buffer overflows.  Native MuJoCo returns that finite
    iterate normally; treating these two bits as fatal would change filtering.
    No iteration count, tolerance or collision parameter is changed here.
    """
    flags = np.asarray(data.overflow.numpy(), dtype=np.int64)
    solver_mask = int(overflow_type.ITERATIONS | overflow_type.LS_ITERATIONS)
    fatal_flags = flags & ~solver_mask
    nacon = int(data.nacon.numpy()[0])
    nefc = int(np.max(data.nefc.numpy()))
    ncollision = int(data.ncollision.numpy()[0])
    diagnostics = {
        "overflow_flags": flags.tolist(),
        "overflow_names": [
            [flag.name for flag in overflow_type if int(flag) and int(value) & int(flag)]
            for value in flags
        ],
        "allocation_overflow_flags": fatal_flags.tolist(),
        "solver_limit_flags": (flags & solver_mask).tolist(),
        "solver_limit_worlds": int(np.count_nonzero(flags & solver_mask)),
        "nacon": nacon,
        "nacon_capacity": int(data.naconmax),
        "nefc": nefc,
        "nefc_capacity": int(data.njmax),
        "ncollision": ncollision,
        "ccd_capacity": int(data.naccdmax),
        "constraint_nnz_capacity": int(data.njmax_nnz),
    }
    if np.any(fatal_flags):
        raise MuJoCoWarpAllocationError(
            f"MuJoCo Warp {context} allocation overflow: "
            + json.dumps(diagnostics, sort_keys=True),
            diagnostics,
        )
    return diagnostics


def put_physics_model(model):
    """Upload a native model using contact mixing rules implemented by MJWarp 4.1."""
    import mujoco_warp as mjw

    if (model.opt.fricmix != mujoco.mjtFricMix.mjFRICMIX_MAX or
            model.opt.solmix != mujoco.mjtSolMix.mjSOLMIX_AVERAGE):
        raise ValueError("MJWarp 4.1 requires fricmix=max and solmix=average")
    return mjw.put_model(model)


def preserve_model_options(model, warp_model) -> None:
    """Undo MJWarp's implicit tolerance change and reject lost solver options."""
    # put_model raises the native tolerance to 1e-6 for float32.  That changes an
    # experimental parameter, so explicitly retain the requested native value.
    warp_model.opt.tolerance.fill_(float(model.opt.tolerance))
    for name in (
        "integrator", "cone", "solver", "iterations", "ls_iterations",
        "noslip_iterations", "ccd_iterations", "disableflags", "enableflags",
    ):
        if int(getattr(warp_model.opt, name)) != int(
            getattr(model.opt, name)
        ):
            raise RuntimeError(f"MuJoCo Warp did not preserve solver option {name}")
    for name in (
        "timestep", "tolerance", "ls_tolerance", "noslip_tolerance", "ccd_tolerance",
    ):
        value = getattr(warp_model.opt, name)
        if not np.allclose(
            value.numpy(), float(getattr(model.opt, name)), rtol=2e-7, atol=0
        ):
            raise RuntimeError(f"MuJoCo Warp did not preserve solver option {name}")


def release_warp_scene_memory(device="cuda:0") -> None:
    """Return unused CUDA graph allocations to the driver at scene boundaries."""
    from cuda.bindings import runtime
    import warp as wp

    device = wp.get_device(device)
    wp.synchronize_device(device)
    (status,) = runtime.cudaDeviceGraphMemTrim(device.ordinal)
    if status != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA graph memory trim failed on {device}: {status}")
