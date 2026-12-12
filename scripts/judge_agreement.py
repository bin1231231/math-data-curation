import argparse
import pandas as pd
from error_rate import wilson

HUMAN3 = {'number': 'VARIANT', 'condition': 'DIFFERENT', 'number_condition': 'DIFFERENT'}
EXAMPLE_ORDERS = {2, 8, 9}   # prompt 里当例子用的题，不计入


def pair_label(rows):
    """rows：同一对 (j, i) 在 judge csv 里的所有行，正常是两行（两种顺序）。
    不是正好两行，或者有一行 status 不是 'ok' → 'FAILED'
    两行 rule_label 不一样 → 'INCONSISTENT'
    否则返回这个 rule_label"""
    if len(rows) != 2:
        return 'FAILED'
    if (rows['status'] != 'ok').any():
        return 'FAILED'
    if rows['rule_label'].nunique() != 1:
        return 'INCONSISTENT'
    return rows.iloc[0]['rule_label']
        

def model_same(labels):
    """一道题所有触发对的 label 列表 → 模型算不算它 same：有一对是 'SAME' 就算"""
    for label in labels:
        if label == 'SAME':
            return True
    return False


def top_label(pairs):
    """pairs：一道题的所有触发对（DataFrame，每行一对，有 i、J、label 三列）
    返回 J 最高那一对的 label；J 一样时取 i 小的那对"""
    pairs = pairs.sort_values(by=['J','i'], ascending=[False,True]).iloc[0]
    return pairs['label']

def human3(row):
    """labels_085.csv 的一行 → 'SAME' / 'VARIANT' / 'DIFFERENT'"""
    label = row['label']
    if label == 'same':
            return 'SAME'
    reason = row['reason']
    return HUMAN3[reason]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge', required=True)
    ap.add_argument('--min_order', type=int, default=31)
    ap.add_argument('--max_order', type=int, default=100)
    args = ap.parse_args()
    labels = pd.read_csv('results/labels_085.csv')
    judge = pd.read_csv(args.judge)
    
    # 1. judge 按 (order, j, i) 分组，每组调 pair_label → 每对一行：order, i, J, label
    pairs = []
    for (order, j, i), rows in judge.groupby(['order', 'j', 'i']):
        pairs.append({'order': order, 'i': i, 'J': rows.iloc[0]['J'], 'label':pair_label(rows)})
    pairs = pd.DataFrame(pairs)
    
    # 2. 只留 order >= min_order、而且不在 EXAMPLE_ORDERS 里的题
    #    labels 里要算的每道题，在 judge 里都得有；缺了就 raise，不能悄悄跳过
    keep = (labels['order'] >= args.min_order) & (labels['order'] <= args.max_order) & (~labels['order'].isin(EXAMPLE_ORDERS))
    labels = labels[keep]
    missing = set(labels['order']) - set(pairs['order'])
    if missing:
        raise ValueError(f'judge 里缺这些题：{sorted(missing)}')
    pairs = pairs[pairs['order'].isin(labels['order'])]
    print(len(labels), '道题，', len(pairs), '对')
    
    # 3. 二分类（结论用这个）：每道题 人工 same？ vs model_same(...)
    #    打印：一致题数 / 总数，加 wilson 区间
    #    分开打印两种错的题号：人工 diff、模型 SAME（照样删错）；人工 same、模型不是 SAME（漏删）
    res = []
    for _, row in labels.iterrows():
        p = pairs[pairs['order'] == row['order']]
        res.append({'order': row['order'],
                    'human_same': row['label']=='same',
                    'model_same': model_same(list(p['label']))})
    res = pd.DataFrame(res)
    n = len(res)
    k = (res['human_same'] == res['model_same']).sum()
    lo, hi = wilson(k, n)
    print(f'二分类一致 {k}/{n} = {k/n:.1%}，Wilson 95% {lo:.1%}–{hi:.1%}')
    print('照样删错（人工 diff、模型 SAME）：', res[(~res['human_same'])&(res['model_same'])]['order'].tolist())
    print('漏删（人工 same、模型不是 SAME）：', res[(res['human_same'])&(~res['model_same'])]['order'].tolist())
    
    # 4. 三分类（诊断用）：去掉「多道触发、而且人工 same」的题
    multi_same = (labels['n_triggers'] > 1) & (labels['label'] == 'same')
    sub = labels[~multi_same]
    h3, m3 = [], []
    for _, row in sub.iterrows():
        h3.append(human3(row))
        m3.append(top_label(pairs[pairs['order'] == row['order']]))
    k3 = sum(a == b for a, b in zip(h3, m3))
    print(f'\n三分类：{len(sub)} 道（去掉了多道触发且人工 same 的 {multi_same.sum()} 道），一致 {k3}/{len(sub)}')
    print(pd.crosstab(pd.Series(h3, name='人工'), pd.Series(m3, name='模型')))
    wrong = [int(o) for o, a, b in zip(sub['order'], h3, m3) if a != b]
    print('三分类对不上的题：', wrong)

    # 5. 两种顺序判得一样的比例（分母不含 FAILED）
    valid = pairs[pairs['label'] != 'FAILED']
    cons = (valid['label'] != 'INCONSISTENT').sum()
    print(f'\n两种顺序判得一样：{cons}/{len(valid)} 对；FAILED {len(pairs) - len(valid)} 对')



if __name__ == '__main__':
    main()
