"""Render the frozen Floating C quality and diversity report."""
import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_floating_c_quality import read
from summarize_floating_c_quality import POOLS, THRESHOLDS, csv_rows


LABELS = ("All scored", "Global top half", "Scene top half")
COLORS = ("#153e5c", "#dd8c43", "#418e82")


def save_figure(output, name, fig):
    for suffix in ("svg", "png"):
        fig.savefig(output / f"{name}.{suffix}", dpi=170)
    plt.close(fig)


def draw_score(output, stats):
    fig, (ax, second) = plt.subplots(1, 2, figsize=(11.2, 4.2), layout="constrained")
    edges, counts = (np.asarray(stats["histogram"][k]) for k in ("edges", "counts"))
    ax.stairs(counts / stats["scored"] * 100, edges, fill=True, alpha=.63, color=COLORS[0])
    ax.set(xlabel="Six-direction soft minimum S (mg)", ylabel="Scored attempts per bin (%)",
           title="S distribution", xlim=(0, edges[-1]))
    for t in THRESHOLDS:
        ax.axvline(t, ls="--", lw=1, color=COLORS[1])
    ax.text(.98, .95, f"n = {stats['scored']:,}\nExact S = 0: {stats['zero']:,}",
            transform=ax.transAxes, ha="right", va="top")
    retained = [100 * stats["selection"][f"S_ge_{t}"]["attempts"] / stats["scored"] for t in THRESHOLDS]
    bars = second.bar([str(t) for t in THRESHOLDS], retained, color=COLORS[2])
    second.bar_label(bars, [f"{p:.2f}%" for p in retained], padding=3)
    second.set(xlabel="Minimum S (mg)", ylabel="Retained scored attempts (%)",
               title="Retention by threshold", ylim=(0, max(max(retained) * 1.18, 1)))
    save_figure(output, "score-distribution", fig)


def draw_families(output, stats, samples):
    distributions = [
        [stats["templates"][p]["proportions"] for p in POOLS],
        [samples[p]["classifier_distribution"]["proportions"] for p in POOLS],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.4), layout="constrained")
    headings = ("Production template", "Classifier top-1 · FK-reconstructed keypoints")
    for ax, heading, proportions in zip(axes, headings, distributions):
        families = sorted(set().union(*proportions), key=lambda f: (-proportions[0].get(f, 0), f))
        y = np.arange(len(families))
        for i, (name, shares) in enumerate(zip(LABELS, proportions)):
            ax.barh(y + (i - 1) * .24, [100 * shares.get(f, 0) for f in families], height=.22,
                    color=COLORS[i], label=name)
        ax.set_yticks(y, [f.replace("_", " ") if f else "Unknown" for f in families], fontsize=8)
        ax.invert_yaxis()
        ax.set(xlabel="Share of selected attempts (%)", title=heading)
        ax.grid(axis="x", alpha=.2)
        ax.legend(loc="lower right", fontsize=8)
    save_figure(output, "grasp-family-distribution", fig)


def pct(n, d):
    return f"{100 * n / d:.2f}%" if d else "—"


def interval(result):
    lo, hi = result["interval_95"]
    return f"{result['estimate']:.4f} [{lo:.4f}, {hi:.4f}]"


def report(output, code_root, classifier_root, checkpoint, sampling_python):
    frozen, digest = read(output / "freeze.json")
    quality, _ = read(output / "statistics.json")
    diversity, _ = read(output / "diversity.json")
    if quality["freeze_sha256"] != digest or diversity["freeze_sha256"] != digest:
        raise ValueError("Analysis outputs refer to different freezes")
    groups, samples = quality["groups"], diversity["pools"]
    total = groups["all"]
    all_template = total["templates"]["all_attempts"]
    known_templates = all_template["total"] - all_template["unknown"]
    family_rows = []
    for source, pools in (("production_template", total["templates"]),
                          ("classifier_FK", {p: samples[p]["classifier_distribution"] for p in POOLS})):
        for pool, distribution in pools.items():
            for family, share in distribution["proportions"].items():
                family_rows.append(dict(source=source, pool=pool, family=family or "UNKNOWN",
                                        proportion=share))
    csv_rows(output / "grasp-family-shares.csv", family_rows)
    draw_score(output, total)
    draw_families(output, total, samples)
    cutoff = datetime.fromisoformat(frozen["cutoff_utc"]).astimezone(ZoneInfo("Asia/Shanghai"))
    lines = [
        "# Floating C 质量与多样性",
        "",
        f"分析截点为北京时间 **{cutoff:%Y-%m-%d %H:%M:%S}**。共纳入 **{total['scenes']:,}** 个已封场景、"
        f"**{total['attempts']:,}** 次尝试，其中 **{total['scored']:,}** 次可评分"
        f"（{pct(total['scored'], total['attempts'])}），**{total['unscored']:,}** 次失评分。"
        f"实测 S=0 有 **{total['zero']:,}** 次，占可评分候选的 {pct(total['zero'], total['scored'])}。",
        "",
        "## 覆盖和版本",
        "",
        "| 数据集 / split | 计划场景 | 已封场景 | 完成率 | 计划物体 | 已封物体 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    planned_objects = {(r["dataset"], r["split"]): r["objects"] for r in frozen["planned_objects"]}
    for row in frozen["planned_coverage"]:
        d, s, n = (row[key] for key in ("dataset", "split", "scenes"))
        seen = [r for r in frozen["scenes"] if (r["dataset"], r["split"]) == (d, s)]
        objects = len({r["object_id"] for r in seen})
        lines.append(f"| {d} / {s} | {n:,} | {len(seen):,} | {pct(len(seen), n)} | "
                     f"{planned_objects[d,s]:,} | {objects:,} |")
    lines.extend(["", "| 数据集 / split / 版本 | 场景 | 尝试 | 可评分 | 可评分率 | S 中位数 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for group, stats in groups.items():
        if "/" in group:
            median = stats["quantiles"]["0.5"]
            value = f"{median:.3f}" if median is not None else "—"
            lines.append(f"| {group} | {stats['scenes']:,} | {stats['attempts']:,} | {stats['scored']:,} | "
                         f"{pct(stats['scored'], stats['attempts'])} | {value} |")
    absent = sorted({r["dataset"] for r in frozen["planned_coverage"]} -
                    {r["dataset"] for r in frozen["scenes"]})
    scope = (f"冻结时未覆盖 {'、'.join(absent)}。当前结果描述已封前缀，无法外推到两个完整资产库。"
             if absent else "已封场景的完成顺序和覆盖限制了对完整资产库的外推。")
    lines.extend(["", scope, "版本统计为各自已封场景的描述，场景构成随版本变化。",
                  "", "## S 分布与保留", "",
                  "S 使用固定物体坐标的六个轴向载荷，温度为 2 mg，并在 16 mg 截尾。"
                  "失评分的分母为已封场景的全部尝试，分位数与阈值保留率的分母为可评分候选。",
                  "", "![S 分布与阈值保留](score-distribution.svg)", "",
                  "| 分位 | " + " | ".join(total["quantiles"]) + " |",
                  "|---|" + "---:|" * len(total["quantiles"]),
                  "| S（mg） | " + " | ".join(f"{x:.3f}" for x in total["quantiles"].values()) + " |",
                  "", "| 失评分归因 | 次数 | 占全部尝试 |", "|---|---:|---:|"])
    lines.extend(f"| {reason} | {n:,} | {pct(n, total['attempts'])} |"
                 for reason, n in sorted(total["missing"].items(), key=lambda item: -item[1]))
    lines.extend(["", "| 筛选 | 保留尝试 | 占可评分 | 覆盖场景 | 覆盖物体 | S 中位数 |", "|---|---:|---:|---:|---:|---:|"])
    rows = []
    for name in (*POOLS, *(f"S_ge_{t}" for t in THRESHOLDS)):
        entry = total["selection"][name]
        n = entry["attempts"]
        median = entry.get("S_quantiles", {}).get("0.5")
        value = f"{median:.3f}" if median is not None else "—"
        rows.append(dict(filter=name, attempts=n, scenes=entry["scenes"], objects=entry["objects"],
                         fraction_of_scored=n / total["scored"],
                         fraction_of_attempts=n / total["attempts"], S_median=median))
        lines.append(f"| {name} | {n:,} | {pct(n, total['scored'])} | {entry['scenes']:,} | "
                     f"{entry['objects']:,} | {value} |")
    csv_rows(output / "selection-comparison.csv", rows)
    boundary = quality["global_boundary"]
    lines.extend(["",
        "两个前半均按 S 降序，分数相同时按完整候选 ID 升序，奇数向上取整。"
        f"全局边界 S 为 {boundary['score']:.9g} mg，同分 {boundary['tied']:,} 次，"
        f"从同分组取 {boundary['retained_at_tie']:,} 次。ABCD 的 six_pass_upper_half 以六向通过的候选为分母。",
        "", "## hand50 Q 与抓型", "",
        "| 筛选 | 总体 Q [95% 区间] | 总体抽样对 | 场景等权 Q [95% 区间] | 场景抽取次数 / 唯一场景 |"
        " 模板熵 / 有效抓型数 | 分类器熵 / 有效抓型数 | 分类器抽取次数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name in POOLS:
        q = samples[name]
        within = q["mean_within_scene_Q"]
        template = total["templates"][name]
        classifier = q["classifier_distribution"]
        lines.append(f"| {name} | {interval(q['overall_Q'])} | {q['overall_Q']['draws']:,} | "
                     f"{interval(within)} | {within['draws']:,} / {q['within_scene_unique']:,} | "
                     f"{template['entropy_nats']:.3f} / {template['effective_types']:.2f} | "
                     f"{classifier['entropy_nats']:.3f} / {classifier['effective_types']:.2f} | "
                     f"{q['classifier_draws']:,} |")
    lines.extend(["",
        "Q 用保存的精修 grasp 控制、初始物体坐标和缩放后的网格几何，沿用 ABCD 的 hand50 配置与 Sharpa 21 点特征。"
        "总体按数据集、split、代码版本的层对分层，按候选对总数加权。同一候选对内两个 ID 互异。"
        "场景内 Q 对至少有两个候选的场景等权，先分层有放回抽场景，再在每次场景抽取中有放回抽候选对。"
        "全局筛选下的场景均值基于该筛选后的可配对场景。"
        "区间反映冻结集合上的蒙特卡洛误差。三个筛选集合独立抽样。",
        "",
        f"固定种子 {diversity['seed']}。每层对抽取 {diversity['global_draws_per_stratum_pair']} 对，"
        f"场景内每层抽 {diversity['scene_draws_per_stratum']} 次、每次抽 {diversity['pairs_per_scene_draw']} 对。"
        f"分类器每层有放回抽 {diversity['classifier_draws_per_stratum']:,} 个候选，按各层候选数加权。",
        "",
        "生产模板为全量统计。分类器使用 ABCD 的 35 类权重，输入为 **IK 后精修 grasp 控制经 FK 重建的 21×3 关键点**。"
        "ABCD 历史预测使用 IK 前原始 grasp 关键点。类别表示模型预测的模板来源。"
        "模板统计使用分片的最终 template 字段。熵用自然对数，有效抓型数为 exp(H)。"
        "模板缺失保留在占比分母中，熵基于已知模板。"
        f"全量 {total['attempts']:,} 次尝试中，{known_templates:,} 次有最终模板，"
        f"{all_template['unknown']:,} 次缺失。已知模板的有效抓型数为 {all_template['effective_types']:.2f}。",
        "", "![抓型分布](grasp-family-distribution.svg)", "", "## 解读", ""])
    def q_change(pool, metric):
        delta = diversity["differences"][pool][metric]
        lo, hi = delta["interval_95"]
        return f"{delta['estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}]"

    glob_objects, local_objects = (total["selection"][p]["objects"] for p in POOLS[1:])
    glob_scenes, local_scenes = (total["selection"][p]["scenes"] for p in POOLS[1:])
    limits = [f"S≥{t} 保留 {total['selection'][f'S_ge_{t}']['attempts']:,} 次"
              f"并覆盖 {total['selection'][f'S_ge_{t}']['objects']:,} 个物体" for t in THRESHOLDS]
    lines.extend([
        f"- {'，'.join(limits)}。",
        f"- 全局前半覆盖 {glob_objects:,} 个物体、{glob_scenes:,} 个场景。"
        f"场景内前半覆盖 {local_objects:,} 个物体、{local_scenes:,} 个场景。"
        f"相对全部可评分集合，总体 Q 的变化分别为 {q_change('global_top_half', 'overall_Q')}、"
        f"{q_change('scene_top_half', 'overall_Q')}。"
        f"场景等权 Q 的变化分别为 {q_change('global_top_half', 'mean_within_scene_Q')}、"
        f"{q_change('scene_top_half', 'mean_within_scene_Q')}，方括号内为 95% 抽样区间。",
        "", "## 冻结依据与复跑", "",
        f"- 联合入口 {frozen['source']}，SHA256 {frozen['joint_sha256']}。",
        f"- 冻结清单 SHA256 {digest}。旧封存索引 {frozen['old_index_sha256']}。"
        f"两版原始清单分别为 {frozen['old_manifest_sha256']}、{frozen['new_manifest_sha256']}。",
        "- classifier-provenance.json 保存推理源码和权重校验值，以及 16 条历史样本的完整概率复核结果。",
        "- 旧版按冻结索引纳入，新版按计划名单中截点前已原子发布的分片纳入。"
        "freeze.json 保存场景身份、版本、资产引用和路径，verified-shards.json 保存实际读取分片的 SHA256。",
        f"- hand50 抽样核对了 {diversity['verified_scene_assets']:,} 份初始场景资产"
        f"和 {diversity['verified_mesh_assets']:,} 份网格资产的 SHA256。",
        "- statistics.json 含逐层 S、失评分与模板统计。diversity.json 含抽样参数、Q 区间和类别占比。"
        "grasp-family-shares.csv 列出全量模板和抽样分类器的类别占比。"
        "by-object-and-scale.csv 含每场景分位数与筛选计数，另附物体及尺度汇总。",
        "", "保留现有冻结清单，运行以下命令。", "",
        chr(96) * 3 + "bash",
        f"cd '{code_root}'",
        f"analysis_output='{output}'",
        'export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1',
        'nice -n 15 python scripts/analyze_floating_c_quality.py scan --output "$analysis_output"',
        'nice -n 15 python scripts/summarize_floating_c_quality.py --output "$analysis_output"',
        f"PYTHONPATH='{code_root / 'simulation'}:{classifier_root}' nice -n 15 '{sampling_python}' "
        'scripts/sample_floating_c_diversity.py --output "$analysis_output" '
        f"--checkpoint '{checkpoint}'",
        'python scripts/report_floating_c_quality.py --output "$analysis_output" '
        f"--classifier-root '{classifier_root}' --checkpoint '{checkpoint}' --sampling-python '{sampling_python}'",
        chr(96) * 3, "",
    ])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--classifier-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sampling-python", required=True, type=Path)
    args = parser.parse_args()
    report(args.output.resolve(), Path(__file__).resolve().parents[1], args.classifier_root,
           args.checkpoint, args.sampling_python)
