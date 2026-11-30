"""GPU observations for the six-axis floating quality protocol."""
import warp as wp


@wp.kernel
def apply_load(clock: wp.array[int], active: wp.array[int], body: wp.array[int],
               vectors: wp.array[wp.vec3], com: wp.array2d[wp.vec3],
               xipos: wp.array2d[wp.vec3], applied: wp.array2d[wp.spatial_vector]):
    w = wp.tid()
    if active[w] != 0:
        b = body[w]
        force = vectors[w] * (float(clock[0]) * 0.004 / 0.25)
        applied[w,b] = wp.spatial_vector(force, wp.cross(com[w,b]-xipos[w,b], force))


@wp.kernel
def observe(clock: wp.array[int], active: wp.array[int], retired: wp.array[int],
            errors: wp.array[int], starts: wp.array[int], refs: wp.array2d[float],
            qpos: wp.array2d[float], end: wp.array[int], reason: wp.array[int]):
    w = wp.tid()
    if active[w] == 0:
        return
    step = clock[0]
    status = int(0)
    if errors[w] != 0:
        status = -1
    elif step % 5 == 0:
        start = starts[w]
        distance_sq = wp.float64(0.)
        for j in range(3):
            delta = wp.float64(qpos[w,start+j]) - wp.float64(refs[w,j])
            distance_sq += delta * delta
        dot = wp.float64(0.)
        norm = wp.float64(0.)
        refnorm = wp.float64(0.)
        for j in range(4):
            a = wp.float64(qpos[w,start+3+j])
            b = wp.float64(refs[w,3+j])
            dot += a*b
            norm += a*a
            refnorm += b*b
        if norm < wp.float64(1.e-12) or refnorm < wp.float64(1.e-12) or not wp.isfinite(dot+norm+refnorm+distance_sq):
            status = -1
        else:
            if distance_sq >= wp.float64(0.0004):
                status = 1
            if dot*dot <= wp.float64(0.9924038765061041) * norm * refnorm:
                status += 2
            if step == 1000 and status == 0:
                status = 4
    if status != 0:
        active[w] = 0
        retired[w] = 1
        end[w] = step
        reason[w] = status
