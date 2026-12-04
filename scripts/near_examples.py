"""
用途：从 data/near_pairs.parquet 里按真实 J 分档，每档随机抽几对，打印出来给人看「是不是同一道题」。
每对打印：编号、J、两道题的 source 和 answer、两段规范化文本里不一样的地方（最多 6 处）、两道原题（各截前 300 字符）
输出：终端；抽到的对另存 results/near_examples.csv（label 一列空着，标完填 same / diff / unsure）
用法：python scripts/near_examples.py --per_bin 2
"""
import argparse
import difflib
import random

import pandas as pd

from lsh_pairs import load_docs

BINS = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0001]


def diffs(a, b, ctx=12, max_show=6):
    """两段文本里不一样的地方：返回 ['...前文[A 的片段 → B 的片段]后文...', ...]"""
    out = []
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            continue
        out.append(f'...{a[max(0, i1 - ctx):i1]}[{a[i1:i2]} → {b[j1:j2]}]{a[i2:i2 + ctx]}...')
    return out[:max_show], len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per_bin', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    docs = load_docs()
    pairs = pd.read_parquet('data/near_pairs.parquet')
    rng = random.Random(args.seed)
    picked = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        rows = pairs[(pairs['J'] >= lo) & (pairs['J'] < hi)]
        idx = rng.sample(list(rows.index), min(args.per_bin, len(rows)))
        picked += [(lo, rows.loc[k]) for k in idx]

    out = []
    for no, (lo, p) in enumerate(picked, 1):
        i, j, J = int(p['i']), int(p['j']), p['J']
        a, b = docs.iloc[i], docs.iloc[j]
        shown, total = diffs(a['norm'], b['norm'])
        print(f'===== 第 {no} 对｜J = {J:.3f}（档 {lo}）｜i = {i}, j = {j} =====')
        print(f'source：{a["source"]} / {b["source"]}｜answer：{a["answer"]!r} / {b["answer"]!r}')
        print(f'规范化后不一样的地方（共 {total} 处，列前 {len(shown)} 处）：')
        for s in shown:
            print('  ', s)
        print('A：', a['problem'][:300].replace('\n', ' '))
        print('B：', b['problem'][:300].replace('\n', ' '))
        print()
        out.append({'no': no, 'bin': lo, 'i': i, 'j': j, 'J': round(J, 3), 'label': ''})
    pd.DataFrame(out).to_csv('results/near_examples.csv', index=False)
    print('已写入 results/near_examples.csv')


if __name__ == '__main__':
    main()
