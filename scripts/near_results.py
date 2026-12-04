"""
用途：用 lsh_pairs.py 存下的近似重复对（data/near_pairs.parquet），出两张结果表。
  表 1：不同阈值 t 下，近似去重会删掉多少道（用你写的 keep_first_near），以及「有近似重复」的有多少道
  表 2：选定一个阈值（--t），按 source 拆开
两种口径和 dedup-02 一样：
  有近似重复：这道题和至少一道别的题 J ≥ t（不受顺序影响）
  删掉      ：keep first 规则下被删（取决于文件顺序）
输出：results/near_dedup_by_threshold.csv、results/near_dedup_by_source.csv
用法：python scripts/near_results.py --t 0.85
"""
import argparse

import pandas as pd

from lsh_pairs import load_docs
from near_dedup import keep_first_near

TS = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
EXACT_DELETED = 12075          # dedup-01：精确去重删掉的
TOTAL = 896214                 # dedup-01：删空题后的总题数


def has_near(n, pairs, t):
    """长度 n 的列表：这道题和至少一道别的题 J ≥ t 就是 True。"""
    flag = [False] * n
    for i, j, J in pairs:
        if J >= t:
            flag[i] = flag[j] = True
    return flag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--t', type=float, default=0.85)
    args = ap.parse_args()

    docs = load_docs()
    n = len(docs)
    pairs = list(pd.read_parquet('data/near_pairs.parquet').itertuples(index=False, name=None))
    print(f'精确去重后 {n} 道题，J ≥ 0.7 的对 {len(pairs)} 个\n')

    rows = []
    for t in TS:
        deleted = keep_first_near(n, pairs, t)
        d = sum(deleted)
        rows.append({'阈值': t,
                     '有近似重复的题': sum(has_near(n, pairs, t)),
                     '近似去重删掉': d,
                     '占精确去重后 %': round(100 * d / n, 2),
                     '精确 + 近似一共删 %': round(100 * (EXACT_DELETED + d) / TOTAL, 2)})
    tab1 = pd.DataFrame(rows)
    print('表 1：不同阈值')
    print(tab1.to_string(index=False))
    tab1.to_csv('results/near_dedup_by_threshold.csv', index=False)

    t = args.t
    docs['有近似重复'] = has_near(n, pairs, t)
    docs['删掉'] = keep_first_near(n, pairs, t)
    tab2 = docs.groupby('source').agg(题数=('norm', 'size'),
                                      有近似重复=('有近似重复', 'sum'),
                                      删掉=('删掉', 'sum'))
    tab2['有近似重复 %'] = (100 * tab2['有近似重复'] / tab2['题数']).round(2)
    tab2['删掉 %'] = (100 * tab2['删掉'] / tab2['题数']).round(2)
    tab2 = tab2.sort_values('有近似重复 %', ascending=False)
    print(f'\n表 2：阈值 {t}，按 source')
    print(tab2.to_string())
    tab2.to_csv('results/near_dedup_by_source.csv')
    print('\n已写入 results/near_dedup_by_threshold.csv、results/near_dedup_by_source.csv')


if __name__ == '__main__':
    main()
