"""
LLM judge 和人工标注比一致（t = 0.85 抽样的 100 道被删题）。
二分类（结论用）：每道题 人工 same？ vs 模型有没有一对两种顺序都判 SAME。
三分类（诊断用）：人工 SAME / VARIANT / DIFFERENT vs 模型对 J 最高那一对的判断；
  去掉「多道触发、人工 same」的题：人工看到第一道 same 就停，J 最高那对没有三分类答案。
用法（仓库根目录）：python scripts/judge_agreement.py --judge results/judge_085_v3.csv
"""
import argparse

import pandas as pd

from error_rate import wilson

LABELS = 'results/labels_085.csv'
HUMAN3 = {'number': 'VARIANT', 'condition': 'DIFFERENT', 'number_condition': 'DIFFERENT'}
EXAMPLE_ORDERS = {2, 8, 9}   # prompt 里当例子用的题，不计入


def pair_label(rows):
    """rows：同一对 (j, i) 在 judge csv 里的所有行，正常是两行（两种顺序）。
    不是正好两行，或者有一行 status 不是 'ok' → 'FAILED'
    两行 rule_label 不一样 → 'INCONSISTENT'
    否则返回这个 rule_label"""
    if len(rows) != 2 or (rows['status'] != 'ok').any():
        return 'FAILED'
    if rows['rule_label'].nunique() != 1:
        return 'INCONSISTENT'
    return rows['rule_label'].iloc[0]


def model_same(labels):
    """一道题所有触发对的 label → 模型算不算它 same：有一对是 'SAME' 就算。
    labels 可以是 list 或 Series；不用 `'SAME' in labels`，因为对 Series 它查的是索引不是值。"""
    return any(label == 'SAME' for label in labels)


def top_label(pairs):
    """pairs：一道题的所有触发对（每行一对，有 i、J、label 三列）
    返回 J 最高那一对的 label；J 一样时取 i 小的那对"""
    top = pairs.sort_values(['J', 'i'], ascending=[False, True]).iloc[0]
    return top['label']


def human3(row):
    """labels_085.csv 的一行 → 'SAME' / 'VARIANT' / 'DIFFERENT'"""
    if row['label'] == 'same':
        return 'SAME'
    if row['label'] != 'diff' or row['reason'] not in HUMAN3:
        raise ValueError(f"order {row.get('order')}：label={row['label']!r}、reason={row['reason']!r}，"
                         f"没法映射到三分类")
    return HUMAN3[row['reason']]


def to_pairs(judge):
    """judge csv（每次调用一行）→ 每对一行：order, i, J, label"""
    return pd.DataFrame([{'order': order, 'i': i, 'J': rows['J'].iloc[0], 'label': pair_label(rows)}
                         for (order, i), rows in judge.groupby(['order', 'i'])],
                        columns=['order', 'i', 'J', 'label'])


def check_complete(labels, pairs):
    """labels 里每道题的触发对，pairs 里都得有，而且对数等于 n_triggers；不对就 raise，不能悄悄少算。
    （只缺一种顺序的对，pair_label 已经记成 FAILED，这里查的是整对都没有的情况。）"""
    want = labels.set_index('order')['n_triggers']
    got = pairs.groupby('order').size().reindex(want.index, fill_value=0)
    bad = got[got != want]
    if len(bad):
        detail = '；'.join(f'order {o} 应有 {want[o]} 对、实有 {got[o]} 对' for o in bad.index)
        raise ValueError(f'judge 里触发对不全：{detail}')


def binary(labels, pairs):
    """二分类：每道题一行 order, human_same, model_same"""
    m = pairs.groupby('order')['label'].apply(model_same)
    return pd.DataFrame({'order': labels['order'].values,
                         'human_same': (labels['label'] == 'same').values,
                         'model_same': m.reindex(labels['order']).values})


def three_class(labels, pairs):
    """三分类：去掉多道触发且人工 same 的题。返回 (每道题一行 order, human, model 的表, 去掉的道数)"""
    multi_same = (labels['n_triggers'] > 1) & (labels['label'] == 'same')
    sub = labels[~multi_same]
    top = pairs.groupby('order')[['i', 'J', 'label']].apply(top_label)
    t = pd.DataFrame({'order': sub['order'].values,
                      'human': [human3(r) for _, r in sub.iterrows()],
                      'model': top.reindex(sub['order']).values})
    return t, int(multi_same.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge', required=True)
    ap.add_argument('--min_order', type=int, default=31)
    ap.add_argument('--max_order', type=int, default=100)
    args = ap.parse_args()

    labels = pd.read_csv(LABELS)
    keep = labels['order'].between(args.min_order, args.max_order) & ~labels['order'].isin(EXAMPLE_ORDERS)
    labels = labels[keep]
    if labels.empty:
        raise SystemExit(f'order {args.min_order}–{args.max_order} 里没有要算的题')
    pairs = to_pairs(pd.read_csv(args.judge))
    pairs = pairs[pairs['order'].isin(labels['order'])]
    check_complete(labels, pairs)
    print(len(labels), '道题，', len(pairs), '对')

    # 二分类（结论用）：一致题数 / 总数，加 Wilson 区间；两种错分开列
    res = binary(labels, pairs)
    n, k = len(res), int((res['human_same'] == res['model_same']).sum())
    lo, hi = wilson(k, n)
    print(f'二分类一致 {k}/{n} = {k/n:.1%}，Wilson 95% {lo:.1%}–{hi:.1%}')
    print('照样删错（人工 diff、模型 SAME）：', res[~res['human_same'] & res['model_same']]['order'].tolist())
    print('漏删（人工 same、模型不是 SAME）：', res[res['human_same'] & ~res['model_same']]['order'].tolist())

    # 三分类（诊断用）
    t, n_excluded = three_class(labels, pairs)
    k3 = int((t['human'] == t['model']).sum())
    print(f'\n三分类：{len(t)} 道（去掉了多道触发且人工 same 的 {n_excluded} 道），一致 {k3}/{len(t)}')
    print(pd.crosstab(t['human'].rename('人工'), t['model'].rename('模型')))
    print('三分类对不上的题：', t[t['human'] != t['model']]['order'].tolist())

    # 两种顺序判得一样的比例（分母不含 FAILED）
    valid = pairs[pairs['label'] != 'FAILED']
    cons = int((valid['label'] != 'INCONSISTENT').sum())
    print(f'\n两种顺序判得一样：{cons}/{len(valid)} 对；FAILED {len(pairs) - len(valid)} 对')


if __name__ == '__main__':
    main()
