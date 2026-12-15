"""Single split map for generation and release clients. The final split is a role of the target."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Partition:
    start: int
    end: int
    split: str
    prefix: str
    source: str


# Relabel the legacy internal holdout; test is reserved for designated official targets.
PARTS = (
    Partition(0, 36000, "train", "train", "multi"),
    Partition(36000, 36600, "internal", "internal", "multi"),
    Partition(36600, 57600, "train", "train", "focus"),
    Partition(57600, 57850, "internal", "internal", "focus"),
    Partition(57850, 60000, "test", "test", "focus"),
    Partition(60000, 72000, "train", "train", "contrast"),
)
END = PARTS[-1].end


def part(sid):
    for p in PARTS:
        if p.start <= sid < p.end:
            return p
    raise ValueError(f"unknown scene {sid}")


def filename(sid):
    return f"{part(sid).prefix}-{sid // 50:04d}"


def blocks(split=None):
    for p in PARTS:
        if split is None or split == p.split:
            yield from range(p.start, p.end, 50)


def targets(s):
    n = s["n"]
    if "context_only" in s:
        active = [j for j in range(n) if j not in s["context_only"]]
        if not active or set(s["targets"]) != set(active):
            raise ValueError("context and targets disagree")
        return active
    p = part(s["id"])
    if p.source == "multi":
        return list(range(n))
    focus = s.get("focus_instance", s["targets"][0])
    assert 0 <= focus < n
    assert s["focus_split"] == ("official" if p.split == "test" else p.split)
    if p.split == "train":
        return list(range(n))
    return [focus]
