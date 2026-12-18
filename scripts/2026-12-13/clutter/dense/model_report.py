"""Paired results on distinct internal targets. Interval units are targets, never candidate rows."""

from collections import Counter, defaultdict
from pathlib import Path
import csv, json
import numpy as np
from common import read, save
from engine import W, V, J
from playback import LABELS, mode, require_control

A = J / "aux"
models = ["floating", "unadapted", "clutter"]


def role(scene, j):
    node = j + 1
    under = any(a == node and 1 <= b <= scene["n"] for a, b, _ in scene["physics"]["edges"])
    above = node in scene["physics"]["off"]
    if under:
        return "承托其他物体"
    if above:
        return "离底且不承托其他物体"
    return "近底且不承托其他物体"


def main():
    rows = {
        r["id"]: r
        for p in (V / "scenes").glob("internal-*.jsonl")
        for r in map(json.loads, p.read_text().splitlines())
    }
    decision = read(A / "decision.json")
    require_control(decision)
    jobs = read(W / "aid-internal.json")
    assert len(set(i for i, j, k in jobs)) == len(set(k for i, j, k in jobs)) == len(jobs) == 384
    assert not set(k for i, j, k in jobs) & {
        o["oid"] for o in read(V / "reports/official-objects.json")["records"]
    }
    groups = defaultdict(list)
    reasons = {m: Counter() for m in models}
    table = []
    for i, (sid, j, oid) in enumerate(jobs):
        r = rows[sid]
        rec = read(A / "benchmark" / f"trial-{i:04d}.json")
        require_control(rec)
        for m in models:
            for code, passed in zip(rec[m]["status"], rec[m]["passed"], strict=True):
                outcome = (
                    "success"
                    if passed
                    else "ik"
                    if code < 0
                    else "stress"
                    if code == 0
                    else LABELS[code]
                )
                reasons[m][outcome] += 1
        counts = [sum(rec[m]["passed"]) for m in models]
        recipe = dict(planar="平面排布", directed="定向堆叠", natural="自然落堆")[r["recipe"]]
        action = role(r, j)
        for name in ["合计", recipe, action]:
            groups[name].append(counts)
        table.append(
            dict(
                scene=sid,
                slot=j,
                object_id=oid,
                layout=r["recipe"],
                shape=r["bin"]["family"],
                support_role=action,
                **dict(zip(models, counts)),
            )
        )
    with (J / "reports/paired.csv").open("w", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(table[0]))
        out.writeheader()
        out.writerows(table)
    for m in models:
        assert sum(reasons[m].values()) == 4608
        assert reasons[m]["success"] == decision["scores"][m]["positive"]
    n = np.array(groups["合计"])
    d = (n[:, 2] > 0).astype(int) - (n[:, 0] > 0).astype(int)
    rng = np.random.default_rng(90014)
    diff = rng.choice(d, (10000, len(d))).mean(axis=1) * 100
    lo, hi = np.percentile(diff, [2.5, 97.5])
    results = {}
    for name, data in groups.items():
        x = np.array(data)
        results[name] = dict(
            targets=len(x), solved=(x > 0).sum(0).tolist(), strict=x.sum(0).tolist()
        )
    save(
        J / "reports/model-groups.json",
        dict(
            groups=results,
            grasp_control=mode(),
            order=models,
            counts=reasons,
            delta_pp=d.mean() * 100,
            paired_bootstrap_95=[lo, hi],
        ),
    )
    both, only_floating, only_clutter, neither = (
        decision["cross"].get(key, 0) for key in ("both", "only_floating", "only_clutter", "neither")
    )
    md = [
        "# Clutter J2 辅助生成验证",
        "",
        f"在 384 个独立的内部留出场景中各选一个不同的目标，每件生成 12 个抓姿。采用 {mode()} 控制，Floating J2 和 Clutter J2 分别有 {int((n[:, 0] > 0).sum())} 个和 {int((n[:, 2] > 0).sum())} 个目标至少有一个合格抓姿，差值为 {100 * d.mean():+.1f} 个百分点。按目标配对重采样 10,000 次，95% 区间为 {lo:.1f} 到 {hi:.1f} 个百分点。",
        "",
        f"两种模型都通过的目标有 {both} 个，只有 Clutter J2 通过的有 {only_clutter} 个，只有 Floating 通过的有 {only_floating} 个，均未通过的有 {neither} 个。",
        "",
        "## 每类至少成功一次的目标数",
        "",
        "| 组别 | 目标数 | Floating J2 | 未微调场景分支 | Clutter J2 | 覆盖率变化 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in [
        "合计",
        "平面排布",
        "定向堆叠",
        "自然落堆",
        "承托其他物体",
        "离底且不承托其他物体",
        "近底且不承托其他物体",
    ]:
        g = results[name]
        a, b, c = g["solved"]
        total = g["targets"]
        md.append(f"| {name} | {total} | {a} | {b} | {c} | {100 * (c - a) / total:+.1f} 个百分点 |")
    md += [
        "",
        "前三个分组按场景生成方式划分，后三个分组按静置后的支撑关系划分。离底指目标最低点比底面高 5 mm 以上。两种分法各自覆盖全部目标。",
        "",
        "## 每个模型 4,608 条候选的最终去向",
        "",
        "| 结果 | Floating J2 | 未微调场景分支 | Clutter J2 |",
        "|---|---:|---:|---:|",
    ]
    mapping = dict(
        ik="逆解未通过",
        blocked_entry="进入受阻",
        container_contact="接触容器超限",
        neighbor_contact="接触邻物超限",
        no_grip="未抓稳",
        relative_slip="相对滑移",
        not_clear="未移出",
        multiple_pick="夹带邻物",
        lost_grip="丢失目标",
        deep_contact="目标穿透过深",
        self_collision="自碰",
        stress="取出后加载未通过",
        success="六向全部通过",
    )
    for key, name in mapping.items():
        md.append("| " + name + " | " + " | ".join(str(reasons[m][key]) for m in models) + " |")
    assert not any(set(c) - mapping.keys() for c in reasons.values())
    md += [
        "",
        "所有模型均用相同噪声和 20 步采样，不给定参考抓取方向和掌距。逐件比较使用相同目标点。场景分支额外读取 1,024 个环境点。所有逆解合格候选均实际执行取出与加载测试，成功率以原始生成数为分母。此结果描述内部提议能力，未在 Dexonomy 官方测试物体上选模型。",
        "",
        "[逐目标结果](paired.csv) · [分组数据](model-groups.json) · [Train 动态对照](https://5090-train-kingsoft-galbot.tail1b49e4.ts.net:8443/clutter/diagnostics.html#case=66&view=mesh)",
    ]
    (J / "reports/MODEL.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
