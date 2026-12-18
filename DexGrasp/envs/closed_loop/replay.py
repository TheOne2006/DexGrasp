"""Bind the 50 Hz feedback policy to a native MuJoCo replay."""
import numpy as np

from DexGrasp.envs.closed_loop import enabled


def controller(model, data, start, body, ticks, *, closed_loop=None):
    """Create one policy per preamble. The load trials use the final actuator targets."""
    if not (enabled() if closed_loop is None else closed_loop):
        return None
    from DexGrasp.envs.closed_loop.cpu import Controller

    roots = model.body_rootid[model.geom_bodyid]
    # The free wrist is joint 0. Static geoms, including the table, are obstacles.
    categories = np.zeros(model.ngeom, np.int32)
    categories[roots == model.jnt_bodyid[0]] = 3
    categories[roots == body] = 2
    if not np.any(categories == 2) or not np.any(categories == 3):
        raise ValueError("Missing hand or target in the grasp geometry")
    return Controller(model, data, start, categories, model.body_subtreemass[body],
                      ticks=ticks, body=body)


def for_host(host, start, ticks, *, closed_loop=None):
    return controller(host._model, host._data, start, host._obj_active_bodyid, ticks,
                      closed_loop=closed_loop)
