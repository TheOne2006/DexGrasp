"""Render the final direct-sampling and likelihood-ranking reports from verified counts."""
import argparse
import csv
import json
from pathlib import Path
from DexGrasp.artifacts import sha256 as digest


def read_metrics(root):
    receipt=json.loads((root/'verified.json').read_text())
    assert digest(root/'metrics.csv')==receipt['metrics_sha256']
    assert digest(root/'outcomes.npz')==receipt['outcomes_sha256']
    with (root/'metrics.csv').open() as f:
        return {x['model']:{k:(v if k in ('model','source') else int(v)) for k,v in x.items()}
                for x in csv.DictReader(f)}


def ratio(num,den):
    return f'{num:,}/{den:,}（{100*num/den:.2f}%）' if den else '0/0（无样本）'


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|',
                      *['| '+' | '.join(row)+' |' for row in rows]])


def publish(path, text):
    tmp=path.with_suffix('.partial');tmp.write_text(text+'\n');tmp.replace(path)


def report(root):
    base=read_metrics(root)
    protocol=json.loads((root/'replay_protocol.json').read_text())
    mode=protocol.get('grasp_control', 'open')
    control={'open': '开环插值', 'closed': '50 Hz 轻量闭环'}[mode]
    common=('pregrasp_fit','grasp_fit','squeeze_fit','all_three_fit')
    outside=('pregrasp_outside','grasp_outside','squeeze_outside')
    stages=['接近拟合','抓取拟合','收紧拟合','三帧均拟合']
    limits=['接近越限','抓取越限','收紧越限']
    note='拟合以 21 个关键点的最大欧氏误差 ≤5 mm 计。单帧越限指至少一个手指目标超出 URDF 原静态限位，容许 1e-6 rad 存储舍入误差；严格越限原始计数也保存在 CSV。所有有限三帧均参与回放。C1 复用 B2，C2 复用 A2。'
    lines=[]
    for g,r in base.items():
        n=r['candidates']
        lines.append([g,*[ratio(r[x],n) for x in common],ratio(r['six_force_pass'],n),
                     ratio(r['objects_pass'],r['objects']),*[ratio(r[x],n) for x in outside],
                     ratio(r['missing_candidates'],n)])
    publish(root/'直接采样.md','\n\n'.join(['# 自有留出集直接采样',
        f'七个生成模型、G7_GT 和原始 GT 共 93,510 个物理判定。执行方式为{control}。每个物体以十条不同原始条件各试一次。GT 不求 IK，拟合列是原始控制经 FK 后的关键点一致率。',
        table(['配置',*stages,'六向 GSR','物体 OSR@10',*limits,'缺失或非有限'],lines),note]))
    if not (root/'ranked/verified.json').is_file():
        return
    selected=json.loads((root/'ranked/verified.json').read_text())
    if selected.get('grasp_control', 'open')!=mode:
        raise ValueError("Mixed grasp control modes")
    ranked=read_metrics(root/'ranked')
    headers=['配置','直接采样 GSR','似然前十全体 GSR','变化（百分点）','三帧拟合合格时 GSR',
             *stages,'直接采样物体 OSR@10','前十原始条件 OSR@10',*limits,'缺失解','非有限解','回放异常']
    data=[]
    for g,r in ranked.items():
        b=base[g];n=r['candidates'];d=b['candidates']
        data.append([g,ratio(b['six_force_pass'],d),ratio(r['six_force_pass'],n),
                     f"{100*(r['six_force_pass']/n-b['six_force_pass']/d):+.2f}",
                     ratio(r['fit_and_force'],r['all_three_fit']),
                     *[ratio(r[x],n) for x in common],ratio(b['objects_pass'],b['objects']),
                     ratio(r['conditions_pass'],r['conditions']),*[ratio(r[x],n) for x in outside],
                     *[ratio(r[x],n) for x in ('missing_solution_candidates','nonfinite_solution_candidates','replay_exceptions')]])
    with (root/'评测总表.csv.partial').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(data)
    (root/'评测总表.csv.partial').replace(root/'评测总表.csv')
    checks=[]
    audit=root/'ranked/rank_regeneration_membership.json'
    if audit.is_file():
        regen=json.loads(audit.read_text())
        same=sum(v['common_selected'] for v in regen.values())
        total=sum(v['rank_slots'] for v in regen.values())
        checks.append(f'独立用原种子重新生成七个模型各 4 条条件，前十候选身份重合 {same}/{total}。GPU 重新编码点云时可能改变相邻候选的先后。本表使用原运行保存的 100 个分数和入选关键点；逐条名次按该分数可精确复算。')
    publish(root/'评测总表.md','\n\n'.join(['# 自有留出集抓取评测',
        '1,039 个留出物体、10,390 条冻结条件。每份权重在每条条件上独立生成 100 个三帧抓取，按 CNF 似然选 10 个。七份权重共生成 7,273,000 个候选，入选 727,300 个。所有拟合率、越限率和无效统计列均针对前十入选候选。',
        table(headers,data),note,
        '直接采样每个物体有十次不同条件的尝试；前十的 OSR@10 统计同一原始条件内十个入选候选至少一次成功。直接采样使用原有 20 步生成，似然前十使用 5 步 Euler 和筛选，GSR 差值同时包含这两项变化。',
        *checks,
        f"物理回放使用 MuJoCo {protocol['mujoco']}、DexGraspBench {protocol['bench_commit'][:12]} 和{control}，接近及收紧各 0.40 秒。最终回执核验了 {selected['actual_replays']:,} 个实际送测候选。GT 及 G7_GT 对照见[直接采样总表](直接采样.md)。"]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    report(p.parse_args().output)
