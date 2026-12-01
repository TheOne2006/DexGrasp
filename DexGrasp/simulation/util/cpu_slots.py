"""Determine CPU capacity from process affinity and Linux cgroup limits."""

from __future__ import annotations

import math
import os
from pathlib import Path


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


def _parse_cpuset(raw: str | None) -> int | None:
    """Return the number of CPUs in Linux's ``0-3,8`` cpuset syntax."""

    if not raw:
        return None
    cpus: set[int] = set()
    try:
        for item in raw.split(","):
            item = item.strip()
            if not item:
                return None
            if "-" in item:
                start_raw, end_raw = item.split("-", 1)
                start, end = int(start_raw), int(end_raw)
                if start < 0 or end < start:
                    return None
                cpus.update(range(start, end + 1))
            else:
                cpu = int(item)
                if cpu < 0:
                    return None
                cpus.add(cpu)
    except (TypeError, ValueError):
        return None
    return len(cpus) or None


def _quota_capacity(cgroup_root: Path) -> int | None:
    """Read a conservative integer CPU quota from cgroup v2 or v1."""

    cpu_max = _read_text(cgroup_root / "cpu.max")
    if cpu_max:
        fields = cpu_max.split()
        if len(fields) == 2 and fields[0] != "max":
            try:
                quota, period = int(fields[0]), int(fields[1])
            except ValueError:
                pass
            else:
                if quota > 0 and period > 0:
                    return max(1, math.floor(quota / period))

    # Common cgroup-v1 layouts are either rooted in ``cpu/`` or presented
    # directly in the supplied controller directory.
    for directory in (cgroup_root / "cpu", cgroup_root):
        quota_raw = _read_text(directory / "cpu.cfs_quota_us")
        period_raw = _read_text(directory / "cpu.cfs_period_us")
        if quota_raw is None or period_raw is None:
            continue
        try:
            quota, period = int(quota_raw), int(period_raw)
        except ValueError:
            continue
        if quota > 0 and period > 0:
            return max(1, math.floor(quota / period))
    return None


def detect_available_cpu_slots(
    cgroup_root: str | os.PathLike[str] = "/sys/fs/cgroup",
    *,
    affinity_count: int | None = None,
    fallback_cpu_count: int | None = None,
) -> int:
    """Return the effective integer CPU capacity visible to this process.

    The result is the minimum positive limit from process affinity, cgroup
    cpuset, and cgroup CPU quota.  Fractional quotas are rounded down so the
    returned value is a safe hard worker count.  At least one slot is returned.

    ``affinity_count`` and ``fallback_cpu_count`` are injectable primarily for
    deterministic tests; normal callers should leave both unset.
    """

    root = Path(cgroup_root)
    limits: list[int] = []

    if affinity_count is not None:
        if (
            isinstance(affinity_count, bool)
            or not isinstance(affinity_count, int)
            or affinity_count <= 0
        ):
            raise ValueError("affinity_count must be a positive integer")
        limits.append(affinity_count)
    else:
        try:
            affinity = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            affinity = None
        if affinity:
            limits.append(int(affinity))

    cpuset_count = None
    for relative in (
        "cpuset.cpus.effective",
        "cpuset/cpuset.cpus.effective",
        "cpuset.cpus",
        "cpuset/cpuset.cpus",
    ):
        cpuset_count = _parse_cpuset(_read_text(root / relative))
        if cpuset_count is not None:
            break
    if cpuset_count is not None:
        limits.append(cpuset_count)

    quota_count = _quota_capacity(root)
    if quota_count is not None:
        limits.append(quota_count)

    if not limits:
        cpu_count = fallback_cpu_count
        if cpu_count is None:
            cpu_count = os.cpu_count()
        if isinstance(cpu_count, bool) or not isinstance(cpu_count, int) or cpu_count <= 0:
            cpu_count = 1
        limits.append(cpu_count)
    return max(1, min(limits))


__all__ = ["detect_available_cpu_slots"]
