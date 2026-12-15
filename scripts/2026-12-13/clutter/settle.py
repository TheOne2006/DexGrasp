"""Measure support on the final dynamic state, not at initialization."""

import mujoco as mj
import numpy as np
from clearance import measure, tighten
from common import WORK
from containers import outline
from placement import PLANES, Reject, load
from world import assemble, rotation, transform, vertices


def pose_drift(a, b):
    d = np.linalg.norm(a[:, :3] - b[:, :3], axis=1)
    dot = np.abs((a[:, 3:] * b[:, 3:]).sum(axis=1)).clip(0, 1)
    return d, np.degrees(2 * np.arccos(dot))


def contact_stats(m, d, kind):
    # 0=floor, 1..n=objects, n+1=side walls
    size = int(kind.max()) + 2
    forces = np.zeros((size, size, 3))
    contacts = np.zeros((size, size), int)
    depth = 0.0
    wrench = np.empty(6)
    for k, c in enumerate(d.contact):
        i, j = kind[c.geom]
        if c.dist > 0 or c.efc_address < 0:
            continue
        depth = max(depth, -float(c.dist))
        if i == j:
            continue
        mj.mj_contactForce(m, d, k, wrench)
        F = np.dot(wrench[:3], c.frame.reshape(3, 3))
        forces[i, j] += F
        forces[j, i] -= F
        contacts[i, j] += 1
        contacts[j, i] += 1
    return contacts, forces, depth


def stable_window(m, d, kind, ns=6):
    qs = []
    acc = []
    speed = []
    for _ in range(ns):
        mj.mj_step(m, d, nstep=20)
        mj.mj_forward(m, d)
        q = d.qpos.copy().reshape(-1, 7)
        qs.append(q)
        v = d.qvel.reshape(-1, 6)
        speed.append([np.linalg.norm(v[:, :3], axis=1).max(), np.linalg.norm(v[:, 3:], axis=1).max()])
        acc.append(contact_stats(m, d, kind))
    shift, angle = pose_drift(qs[0], qs[-1])
    speed = np.max(speed, axis=0)
    drift = float(shift.max())
    tilt = float(angle.max())
    valid = speed[0] < 0.012 and speed[1] < 0.24 and drift < 0.0018 and tilt < 1.5
    return (
        valid,
        qs,
        acc,
        dict(linear=float(speed[0]), angular=float(speed[1]), drift=drift, angle=tilt),
    )


def check_bounds(bin, clouds, tol):
    w, d, h, n = (bin[k] for k in ("width", "depth", "height", "sides"))
    verts = np.concatenate(clouds)
    if verts[:, 2].min() < -tol:
        raise Reject("below floor")
    for v in clouds:
        if v[:, 2].min() > h + 0.22:
            raise Reject("escaped")
        if abs(v.mean(0)[0]) > w * 0.5 or abs(v.mean(0)[1]) > d * 0.5:
            raise Reject("out of bin")
    # Above the rim an overhang is possible; all physical surfaces below the rim stay inside.
    low = verts[verts[:, 2] < h - 0.001]
    if not len(low):
        raise Reject("no floor")
    poly = outline(bin)
    delta = np.roll(poly, -1, axis=0) - poly
    normal = np.stack([delta[:, 1], -delta[:, 0]], 1)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    bounds = (poly * normal).sum(1)
    margin = 1 + np.clip(low[:, 2:3] / h, 0, 1) * bin.get("flare", 0.0)
    if (low[:, :2] @ normal.T - margin * bounds).max() > tol:
        raise Reject("through wall")


def describe(acc, clouds):
    c, f, z = zip(*acc)
    presence = (np.array(c) > 0).mean(0)
    force = np.mean(f, axis=0)
    G = force[:, :, 2]
    # A directed edge means repeated upward load greater than 10% of the nominal 100g weight.
    strong = (G > 0.098) & (presence >= 0.8) & ((np.array(f)[:, :, :, 2] > 0.049).mean(0) >= 0.66)
    edges = []
    contacts = []
    for a, b in zip(*np.where(presence > 0.0)):
        if a >= b:
            continue
        contacts.append(
            [
                int(a),
                int(b),
                round(float(presence[a, b]), 3),
                *[round(float(x), 5) for x in force[a, b]],
            ]
        )
    for a, b in zip(*np.where(strong)):
        if 1 <= b <= len(clouds):
            edges.append([int(a), int(b), round(float(G[a, b]), 5)])
    heights = np.array([[v[:, 2].min(), v[:, 2].max()] for v in clouds])
    off = np.where(heights[:, 0] > 0.005)[0] + 1
    support = strong[1:-1, 1:-1]
    motifs = set()
    if any(support[:, j - 1].sum() == 1 for j in off):
        motifs.add("single")
    if any(support[:, j - 1].sum() >= 2 for j in off):
        motifs.add("bridge")
    if np.any(support.sum(1) >= 2):
        motifs.add("fan")
    if np.any((support.sum(0) >= 1) & (support.sum(1) >= 1)):
        motifs.add("chain")
    return (
        dict(
            edges=edges,
            contacts=contacts,
            off=off.tolist(),
            top=float(heights[:, 1].max()),
            min_z=heights[:, 0].tolist(),
            max_overlap=float(max(z)),
            motifs=sorted(motifs),
        ),
        strong,
        force,
        presence,
        heights,
    )


def match(scene, S, F, C, heights):
    kind = scene["requested"]
    df = scene["physics"]
    if kind == "pile":
        return len(df["off"]) > 0 and any(1 <= a <= len(heights) for a, b, _ in df["edges"])
    if kind in PLANES:
        return np.all(S[0, 1:-1]) and not df["off"]
    if kind == "single":
        return S[1, 2] and 2 in df["off"] and S[0, 1]
    if kind == "fan":
        return S[1, 2] and S[1, 3] and 2 in df["off"] and 3 in df["off"]
    if kind == "chain":
        return S[1, 2] and S[2, 3] and 2 in df["off"] and 3 in df["off"]
    if kind == "bridge":
        return S[1, 3] and S[2, 3] and 3 in df["off"] and S[0, 1] and S[0, 2]
    if kind == "lean":
        # The long axis must actually remain inclined after settling.
        # Longitudinal axis from the principal direction of the settled collision points.
        v = df["inclination"]
        return S[0, 2] and C[1, 2] > 0.79 and 12.0 < v < 77.0 and np.linalg.norm(F[1, 2]) > 0.045
    if kind == "wedge":
        return (
            S[1, 3]
            and S[2, 3]
            and 3 in df["off"]
            and F[1, 3, :2] @ F[2, 3, :2] < -0.001
            and heights[2, 0] < min(heights[0, 1], heights[1, 1]) - 0.002
        )
    return False


def intervene(m, d, scene):
    # Compare a removal branch to an unperturbed branch with identical starting velocities.
    base = d.qpos.copy()

    def advance(idx):
        mj.mj_resetData(m, d)
        d.qpos[:] = base
        if idx is not None:
            d.qpos.reshape(-1, 7)[idx, :3] = [2.0, 0.0, -2.0]
        mj.mj_step(m, d, nstep=250)
        if not np.isfinite(d.qpos).all() or max(d.warning.number) > 0:
            raise Reject("removal fault")
        return d.qpos.copy().reshape(-1, 7)

    control = advance(None)
    shift, angle = pose_drift(base.reshape(-1, 7), control)
    if shift.max() > 0.003 or angle.max() > 3:
        raise Reject("control drift")
    scene["physics"]["control_drift"] = float(shift.max())
    scene["physics"]["control_angle"] = float(angle.max())
    rows = []
    for i in range(scene["n"]):
        dist, rot = pose_drift(control, advance(i))
        dist[i] = 0
        rot[i] = 0
        rows.append(
            dict(shift_mm=np.round(dist * 1000, 3).tolist(), rotation_deg=np.round(rot, 3).tolist())
        )
    scene["physics"]["remove"] = rows
    if (
        scene["requested"] == "lean"
        and rows[0]["shift_mm"][1] < 5.0
        and rows[0]["rotation_deg"][1] < 5.0
    ):
        raise Reject("lean not dependent")
    if scene["requested"] == "wedge" and max(rows[i]["shift_mm"][2] for i in [0, 1]) < 4.0:
        raise Reject("not wedged")


def staged_drop(scene, m, d, points):
    """Release into the live, moving pile. Park not-yet-released bodies away from the bin."""
    rng = np.random.default_rng([20261213, scene["id"], scene["attempt"]])
    plans = np.array(scene["release"], float)
    n = len(plans)
    q = d.qpos.reshape(n, 7)
    q[:] = plans
    track = []
    birth = []
    for j in range(n):

        def park():
            q[j + 1 :, :3] = [5.0, 0.0, -4.0]
            q[j + 1 :, 0] += np.arange(n - j - 1)
            d.qvel.reshape(n, 6)[j + 1 :] = 0

        # Lower from above the highest surface reached so far. Keep a positive initial clearance.
        park()
        local = rotation(plans[j, 3:]).apply(points[j])
        high = max((transform(points[k], q[k])[:, 2].max() for k in range(j)), default=0.0)
        z = max(high, scene["bin"]["height"] if rng.uniform() < 0.5 else 0)
        plans[j, 2] = z - local[:, 2].min() + rng.uniform(0.021, 0.078)
        q[j] = plans[j]
        d.qvel.reshape(n, 6)[j] = 0.0
        d.qacc_warmstart.reshape(n, 6)[j] = 0.0
        mj.mj_forward(m, d)
        if any(
            j + 1 in (int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])) and c.dist < -0.0001
            for c in d.contact
        ):
            raise Reject("release contact")
        birth.append(len(track))
        if j + 1 == n:
            break
        for _ in range(int(rng.integers(5, 10))):
            park()
            track.append(q.copy())
            mj.mj_step(m, d, nstep=20)
            if np.max(abs(q[: j + 1, :3])) > 1.5:
                raise Reject("escaped")
    # Inactive objects are explicitly masked in storage and during display.
    for j, f in enumerate(birth):
        for row in track[:f]:
            row[j] = plans[j]
    scene.update(release=plans.tolist(), birth=birth)
    return track


def settle(scene, strict=True, check_removal=True, *, catalog=None, geometry_dir=None):
    catalog = load()[0] if catalog is None else catalog
    geometry_dir = geometry_dir if geometry_dir is not None else WORK.joinpath("meshes")
    items = [catalog[i] for i in scene["assets"]]
    try:
        m, kind = assemble(items, scene["bin"], geometry_dir)
    except ValueError as e:
        raise Reject("model: " + str(e).splitlines()[0][:90]) from e
    d = mj.MjData(m)
    d.qpos[:] = np.ravel(scene["release"])
    mj.mj_forward(m, d)
    tighten(scene, m, d, kind)
    if min((x.dist for x in d.contact), default=1) < -0.0001:
        raise Reject("initial penetration")
    points = vertices(items, geometry_dir)
    sequential = scene["recipe"] == "natural" and (
        scene["n"] >= 7
        or scene["id"] % 2 == 1
        or scene["attempt"] >= 6
        or scene["bin"].get("family") == "scoop"
    )
    if sequential:
        track = staged_drop(scene, m, d, points)
        scene["release_mode"] = "sequential"
    else:
        track = []
        scene["release_mode"] = "simultaneous"
    track.append(d.qpos.copy().reshape(-1, 7))
    for _ in range(18):
        mj.mj_step(m, d, nstep=20)
        track.append(d.qpos.copy().reshape(-1, 7))
    for _ in range(13):
        ok, qs, acc, stats = stable_window(m, d, kind)
        track.extend(qs)
        if ok:
            break
        if np.abs(d.qpos).max() > 2:
            raise Reject("escaped")
    if not ok:
        raise Reject("unsettled")
    if max(d.warning.number) > 0 or not np.isfinite(d.qpos).all():
        raise Reject("simulation fault")
    q = qs[-1]
    clouds = [transform(v, x) for v, x in zip(points, q)]
    check_bounds(scene["bin"], clouds, 0.0025)
    vis = [transform(v, x) for v, x in zip(vertices(items, geometry_dir, True), q)]
    check_bounds(scene["bin"], vis, 0.004)
    df, S, F, C, heights = describe(acc, clouds)
    if df["max_overlap"] > 0.0025:
        raise Reject("penetration")
    if not np.allclose(F.sum(axis=0)[1:-1, 2], 0.98, rtol=0.13, atol=0.02):
        raise Reject("unbalanced")
    scene.update(physics=df, settled=q.tolist(), settle_s=round(float(d.time), 4))
    df.update(stats)
    if scene["requested"] == "lean":
        v = clouds[1]
        axis = np.linalg.eigh(np.cov(v.T))[1][:, -1]
        df["inclination"] = float(np.degrees(np.arcsin(abs(axis[2]))))
    scene["matched"] = bool(match(scene, S, F, C, heights))
    if strict and not scene["matched"]:
        raise Reject("structure changed")
    df.update(measure(m, d, kind, scene["n"]))
    if check_removal:
        intervene(m, d, scene)
    if scene["matched"] and scene["requested"] in ("lean", "wedge"):
        df["motifs"].append(scene["requested"])
    return scene, np.array(track, dtype="f4")
