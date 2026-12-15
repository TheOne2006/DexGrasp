"""Compare identical scene slots before and after augmentation, including the original geometric rejects."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import io
import csv
import gzip
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from common import read, save
from engine import J, V, W
from partitions import filename


def prior_block(tag):
    result = []
    with h5py.File(io.BytesIO((V / "rollouts" / (tag + ".h5")).read_bytes())) as f:
        for key in f:
            if int(key) in keep:
                result.append((int(key), f[key]["survived"][:] == 0))
    return result


def old_groups():
    global keep
    keep = set(read(W / "train_ids.json"))
    parts = sorted({filename(s) for s in keep})
    empty = np.zeros((72000, 12), bool)
    done = set()
    with ProcessPoolExecutor(16, mp_context=get_context("fork")) as pool:
        for block in pool.map(prior_block, parts):
            for sid, mask in block:
                assert sid not in done
                done.add(sid)
                empty[sid, : len(mask)] = mask
    assert done == keep and int(empty.sum()) == 153817
    np.save(W / "zero-screen.npy", empty)
    print("geometric rejects", int(empty.sum()), len(done), flush=True)


def audit_block(tag):
    with h5py.File(root / "shards" / (tag + ".h5"), "r") as f:
        obs = f["observations"]
        sid = np.array([int(x[1:]) for x in obs["scene_id"][:]])
        slot = obs["instance"][:]
        original = np.bincount(f["grasps/observation_index"][:], minlength=len(sid))
    extra = np.zeros(len(sid), "i8")
    via = np.zeros(len(sid), "i8")
    path = root / "shards" / ("delta-" + tag + ".h5")
    if path.is_file():
        with h5py.File(path, "r") as f:
            ref = f["grasps/observation_index"][:]
            flag = f["grasps/source"][:] == b"Clutter-J2"
            extra = np.bincount(ref, minlength=len(sid))
            via = np.bincount(ref[flag], minlength=len(sid))
    records = {
        r["id"]: r
        for r in map(json.loads, (root / "scenes" / (tag + ".jsonl")).read_text().splitlines())
    }
    assert np.array_equal(positive[offset[sid] + slot], original)
    assert np.all((original == 0) | (via == 0))
    result = defaultdict(Counter)
    details = []
    for i, (s, j) in enumerate(zip(sid, slot)):
        row = records[s]
        visible = vis[offset[s] + j]
        names = [
            "all",
            row["recipe"],
            "bin_" + row["bin"]["family"],
            "zero" if no_valid[s, j] else "screened",
            "hidden" if visible == 0 else "partial" if visible < 0.5 else "exposed",
        ]
        if no_valid[s, j] and original[i] == 0:
            names.append("zero_missed")
        if original[i] == 0:
            names.append("missed")
        labels = int(original[i] + extra[i])
        counts = dict(
            slots=1,
            base=int(original[i] > 0),
            final=int(labels > 0),
            gained=int(original[i] == 0 and labels > 0),
            assisted=int(via[i] > 0),
            exclusive=int(via[i] > 0 and via[i] == labels),
            labels=labels,
            aux_labels=int(via[i]),
        )
        for name in names:
            result[name].update(counts)
        details.append(
            (
                int(s),
                int(j),
                row["assets"][j],
                int(no_valid[s, j]),
                int(original[i]),
                int(extra[i]),
                int(via[i]),
                labels,
            )
        )
    return dict(result), details


def compare(directory, dest, proof):
    global root, offset, vis, positive, no_valid
    root = directory
    no_valid = np.load(W / "zero-screen.npy")
    with h5py.File(V / "reports/spatial.h5", "r") as f:
        offset = f["offset"][:]
        vis = f["visible_fraction"][:]
        positive = f["positives"][:]
    tally = defaultdict(Counter)
    parts = sorted(p.stem for p in (root / "scenes").glob("train-*.jsonl"))
    with ProcessPoolExecutor(14, mp_context=get_context("fork")) as pool:
        with gzip.open(dest / "target-counts.csv.gz", "wt", newline="", compresslevel=5) as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "scene",
                    "slot",
                    "asset",
                    "zero_base_geometry",
                    "base_positive",
                    "new_positive",
                    "clutter_positive",
                    "total_positive",
                ]
            )
            for chunk, details in pool.map(audit_block, parts, chunksize=3):
                for k, v in chunk.items():
                    tally[k].update(v)
                writer.writerows(details)
    total = tally["all"]
    counts = proof["splits"]["train"]
    assert (
        total["slots"] == 365260 and total["base"] == 240125 and total["labels"] == counts["labels"]
    )
    assert total["final"] == counts["solved_targets"] and total["assisted"] == counts["aid_slots"]
    assert total["exclusive"] == counts["aid_only"]
    assert total["aux_labels"] == proof["new_sources"]["Clutter-J2"]
    assert tally["zero"]["slots"] == 153817 and tally["zero_missed"]["slots"] == 111595
    save(dest / "target-coverage.json", dict(tally))
    md = [
        "# 同一批场景中可以抓取的目标",
        "",
        f"在 67,614 个训练布局中按场景和实例下标配对。扩容前有 {total['base']:,} 个场景目标通过，扩容后有 {total['final']:,} 个，新增 {total['gained']:,} 个。最终索引包含 {total['aux_labels']:,} 条 Clutter J2 抓姿，覆盖 {total['assisted']:,} 个场景目标，其中 {total['exclusive']:,} 个仅有这一来源通过并被保留。",
        "",
        "| 分组 | 目标数 | 原有成功 | 最终成功 | 新增覆盖 | 有场景模型成功 | 仅场景模型成功 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups = dict(
        all="全部",
        planar="平面排布",
        directed="定向堆叠",
        natural="自然落堆",
        zero="原几何预筛全拒绝",
        screened="原预筛至少通过一条",
        missed="原无成功抓姿",
        zero_missed="原预筛全拒绝且零成功",
        exposed="可见比例至少一半",
        partial="可见但不足一半",
        hidden="完全遮挡",
    )
    for key, name in groups.items():
        row = tally[key]
        md.append(
            "| "
            + name
            + " | "
            + " | ".join(
                f"{row[c]:,}" for c in ("slots", "base", "final", "gained", "assisted", "exclusive")
            )
            + " |"
        )
    md.extend(
        [
            "",
            "每个场景目标至少有一条通过的抓姿就算成功。生成方式、原筛查结果和可见程度为不同的分组维度，不能跨维度累加。辅助模型只给原先零成功的实例补候选。仅场景模型成功按最终保留结果统计。可见性沿用原版几何指标，输入仍按原版完整网格采样。",
            "",
            "[容器及各组统计](target-coverage.json) · [原始点云复核](POINTS.md) · [独立留出对照](MODEL.md)",
        ]
    )
    md += [
        "",
        "[逐实例计数](target-counts.csv.gz) 记录全部 365,260 个场景目标，含零成功实例。asset 可关联 assets/catalog.json 中的物体 ID 和尺度。zero_base_geometry 为旧版几何预筛全部被拒绝的标记。clutter_positive 包含在 new_positive 内，最终数量等于 base_positive 与 new_positive 之和。",
    ]
    (dest / "COVERAGE.md").write_text("\n".join(md) + "\n")
    print("verified coverage", total, tally["zero_missed"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        old_groups()
    else:
        compare(
            Path(sys.argv[1]), J / "reports", read(Path(sys.argv[1]) / "reports/verification.json")
        )
