"""
用途：按题（j 级）把模型判定和人工标注对照，只打印对不上的题，方便调 prompt。不算比例、不算矩阵。
模型 j 级判定：只要有一道触发题 i，两种顺序（swapped=False / True）的 rule_label 都是 SAME，就算 SAME，否则算非 SAME。
  - 用的是 rule_label（由 q1、q2、q3 按规则推出），不是模型自己给的 label；两者不同时打印里会注明
  - 某种顺序 failed 或缺失：那道触发题不算 SAME（偏保守）
人工：same 对 SAME，diff 对非 SAME；unsure 或没标的跳过并提示。
跳过 order 2、8、9（prompt 里的例子）。
输入：results/judge_085.csv、results/labels_085.csv、data/label_085.md（取「不一样的地方」）
用法：python scripts/judge_mismatch.py            # order 1–30，读 v1 结果
      python scripts/judge_mismatch.py --final    # order 31–100
      python scripts/judge_mismatch.py --in results/judge_085_v2.csv --raw 21   # 读 v2，另外打印 order 21 每次调用的原始返回
"""
import argparse
import re

import pandas as pd

JUDGE = 'results/judge_085.csv'
LABELS = 'results/labels_085.csv'
MD = 'data/label_085.md'
EXAMPLE_ORDERS = {2, 8, 9}


def md_diffs(path):
    """{(order, i): [「规范化后不一样的地方」那一行, '- 位置 …', ...]}"""
    out, order, i = {}, None, None
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            m = re.match(r'## (\d+)\. j = ', line)
            if m:
                order, i = int(m.group(1)), None
                continue
            m = re.match(r'### 触发题 i = (\d+)', line)
            if m:
                i = int(m.group(1))
                out[(order, i)] = []
                continue
            if i is not None and (line.startswith('规范化后不一样的地方') or line.startswith('- 位置')):
                out[(order, i)].append(line)
    return out


def text(x):
    return x if isinstance(x, str) else '-'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true', help='看留出集 order 31–100')
    ap.add_argument('--in', dest='inp', default=JUDGE, help='judge_pairs.py 的输出文件')
    ap.add_argument('--raw', type=int, metavar='ORDER', help='另外打印这道题每次调用的原始返回')
    args = ap.parse_args()
    lo, hi = (31, 100) if args.final else (1, 30)

    judge = pd.read_csv(args.inp)
    print(f'读 {args.inp}')
    labels = pd.read_csv(LABELS)
    diffs = md_diffs(MD)

    sel = labels[labels['order'].between(lo, hi) & ~labels['order'].isin(EXAMPLE_ORDERS)].sort_values('order')
    print(f'order {lo}–{hi}，跳过 {sorted(EXAMPLE_ORDERS)}；只列对不上的题\n')

    for order, j, lab, rea, note in sel[['order', 'j', 'label', 'reason', 'note']].itertuples(index=False, name=None):
        rows = judge[judge['order'] == order]
        if rows.empty:
            print(f'order {order}：judge 里还没有结果，跳过\n')
            continue
        if lab not in ('same', 'diff'):
            print(f'order {order}：人工 label 是 {lab!r}，没法比，跳过\n')
            continue

        trig_same = {}                    # i -> 两种顺序都 ok 且都是 SAME
        incomplete = []                   # 有某种顺序 failed 或缺失的 i
        for i, g in rows.groupby('i'):
            okg = g[g['status'] == 'ok']
            if set(okg['swapped']) != {False, True}:
                incomplete.append(i)
            trig_same[i] = set(okg['swapped']) == {False, True} and (okg['rule_label'] == 'SAME').all()
        model_same = any(trig_same.values())
        if model_same == (lab == 'same'):
            continue

        print('=' * 80)
        print(f'order {order}  j = {j}')
        print(f'人工：{lab} / reason {text(rea)} / note {text(note)}')
        print(f'模型（j 级）：{"SAME" if model_same else "非 SAME"}')
        if incomplete:
            print(f'注意：触发题 {incomplete} 有某种顺序 failed 或缺失，按非 SAME 算')
        for i, g in rows.sort_values('J', ascending=False, kind='stable').groupby('i', sort=False):
            print(f'\n  触发题 i = {i}，J = {g["J"].iloc[0]:.4f}')
            for sw, name in ((False, 'j→i'), (True, 'i→j')):
                r = g[g['swapped'] == sw]
                if r.empty:
                    print(f'    {name}  （没有这一行）')
                    continue
                r = r.iloc[0]
                if r['status'] != 'ok':
                    print(f'    {name}  FAILED')
                else:
                    own = '' if r['label'] == r['rule_label'] else f'（模型自己给的 label：{r["label"]}）'
                    print(f'    {name}  {r["rule_label"]:<9} {text(r["reason"])}{own}')
            lines = diffs.get((order, i))
            if lines is None:
                print(f'    （{MD} 里没找到 order {order} i = {i} 这一节）')
            else:
                for line in lines:
                    print(f'    {line}')
        print()

    if args.raw is not None:
        print('=' * 80)
        print(f'order {args.raw} 每次调用的原始返回（raw）')
        if 'raw' not in judge.columns:
            print(f'  {args.inp} 没有 raw 列（v1 的结果没存原文）')
            return
        rows = judge[judge['order'] == args.raw].sort_values(['J', 'swapped'], ascending=[False, True], kind='stable')
        if rows.empty:
            print(f'  {args.inp} 里没有 order {args.raw}')
        for r in rows.itertuples(index=False):
            name = 'i→j' if r.swapped else 'j→i'
            print(f'\n  i = {r.i}  {name}  status={r.status}')
            print(f'  {text(r.raw)}')


if __name__ == '__main__':
    main()
