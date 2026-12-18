"""Flatten independent replay passes without losing source candidate IDs or attempt order."""

import io

import numpy as np
from batch import path
from playback import STRESS, require_control


def trials(sid, pending=False):
    def read(p):
        with np.load(io.BytesIO(p.read_bytes()), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    a = read(path(sid))
    all_parts = [a]
    for sub in ("extra-rollouts", "fallback-rollouts"):
        p = path(sid, sub)
        if p.is_file():
            all_parts.append(read(p))

    def strong(d):
        return (d["status"] == 0) & np.all(d["axes"] == STRESS, axis=1)

    if not strong(a).any() and not pending and len(all_parts) == 1:
        raise RuntimeError(f"missing secondary pass for {sid}")
    for z in all_parts:
        require_control(z)
        assert int(z["id"]) == sid and np.array_equal(a["asset"], z["asset"])
        assert np.all(np.diff(z["ptr"]) > 0) and int(z["ptr"][-1]) == len(z["states"])
        assert z["states"].shape[1] == 29 + 7 * int(z["n"]) and np.isfinite(z["states"]).all()
        assert not np.any(z["status"] == 1)
        assert np.isfinite(z["ctrl"]).all() and np.isfinite(z["metrics"]).all()
    expected = np.flatnonzero(a["offered"])
    assert np.array_equal(np.unique(a["target"]), expected)
    assert all(set(u["target"]) <= set(expected) for u in all_parts[1:])
    z = {
        "pass_id": np.concatenate([np.full(len(u["status"]), j, "u1") for j, u in enumerate(all_parts)])
    }
    for k in (
        "target",
        "source",
        "priority",
        "status",
        "metrics",
        "axes",
        "phase",
        "entry",
        "lift",
        "ctrl",
        "states",
    ):
        z[k] = np.concatenate([u[k] for u in all_parts])
    z["ptr"] = np.r_[0, np.cumsum(np.concatenate([np.diff(u["ptr"]) for u in all_parts]))].astype("i8")
    z["offered"] = sum(u["offered"] for u in all_parts)
    z["survived"] = sum(u["survived"] for u in all_parts)
    z["screen"] = np.concatenate([u["screen"] for u in all_parts])
    z["bank_source"] = np.concatenate([u["bank_source"] for u in all_parts])
    z["screen_target"] = np.concatenate(
        [np.repeat(np.arange(u["n"], dtype="i2"), u["offered"]) for u in all_parts]
    )
    z["screen_row"] = np.concatenate(
        [
            u["bank_offset"][u["target"]] + u["chosen"] + b
            for u, b in zip(all_parts, np.cumsum([0] + [len(x["screen"]) for x in all_parts[:-1]]))
        ]
    ).astype("i4")
    assert np.array_equal(z["bank_source"][z["screen_row"]], z["source"])
    assert np.array_equal(z["screen_target"][z["screen_row"]], z["target"])
    z["native_sha256"] = sorted({str(u["native_sha256"]) for u in all_parts if "native_sha256" in u})
    z["strict"] = strong(z)
    z["quiet"] = z["strict"] & (z["metrics"][:, 6] <= 0.020) & (z["metrics"][:, 7] <= 15)
    return z


def origin(src):
    return (
        "Tabletop"
        if src >= 0
        else "J2-free"
        if src >= -64
        else "J2-dir"
        if src >= -96
        else "J2-top"
        if src >= -1192
        else "J2-local"
    )


def stats(z):
    good = z["strict"]
    primary = z["pass_id"] == 0
    return dict(
        instances=len(z["offered"]),
        targets=int(np.count_nonzero(z["offered"])),
        candidates=int(z["offered"].sum()),
        survivors=int(z["survived"].sum()),
        attempts=len(good),
        extractions=int((z["status"] == 0).sum()),
        positive=int(good.sum()),
        solved=int(np.unique(z["target"][good]).size),
        quiet=int(z["quiet"].sum()),
        solved_scene=int(good.any()),
        positive_initial=int((primary & good).sum()),
        solved_initial=int((primary & good).any()),
    )
