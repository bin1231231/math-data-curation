"""
用途：近似去重第 3 步（LSH）。在精确去重后的题里找出近似重复的对，存成一张表。
      之后选阈值、出结果表、抽例子都从这张表来，换阈值不用重跑这个脚本。
做法：
  1. 读数据 → normalize（默认：NFKC + remove）→ 删空题 → 精确去重 keep first（和 dedup-01 一样）
  2. 每道题切字符 5-gram（dedup-07），用 datasketch 算 128 位 MinHash 签名（dedup-08）
  3. MinHashLSH 分桶：128 位切成 b 段 × r 位（--b、--r 指定）。按顺序一道一道来：
     先 query，拿到「前面的题里至少有一段和我同桶的」候选，再把自己 insert 进去。
     这样每个候选对只出现一次，记成 (i, j)，i < j
  4. 核对：候选里很多其实不像（只是碰巧有一段同桶）。
     先用签名估 J（128 位里相等的比例），估计 < 0.5 的直接丢（真实 J ≥ 0.7 的对被这一步误丢的概率约万分之一以下）；
     剩下的用真实 Jaccard（你的 shingles + jaccard）算准，J ≥ 0.7 的存下来
输出：data/near_pairs.parquet（三列 i、j、J；i、j 是精确去重后第几道题，从 0 数），终端里的统计
用法：先小跑 python scripts/lsh_pairs.py --b 18 --r 7 --limit 20000 看速度；没问题再去掉 --limit 跑全量
"""
import argparse
import time

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH

from exact_dedup import normalize, group_exact
from near_dedup import shingles, jaccard

N = 5            # 字符 5-gram（dedup-07）
K = 128          # 签名位数
MIN_J = 0.7      # 存下来的最低真实 J
PRE = 0.5        # 签名估计低于这个，不算真实 J
BINS = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0001]


def load_docs(limit=None):
    """返回精确去重后（keep first）的题：DataFrame，列 problem、source、answer、norm。之后的脚本也用它，保证 i、j 对得上。"""
    df = pd.read_parquet('data/raw/numinamath15.parquet', columns=['problem', 'source', 'answer'])
    df['norm'] = df['problem'].map(normalize)
    df = df[df['norm'].str.len() > 0].reset_index(drop=True)
    groups = group_exact(list(df['norm']))
    keep = sorted(v[0] for v in groups.values())
    docs = df.loc[keep].reset_index(drop=True)
    if limit:
        docs = docs.iloc[:limit].reset_index(drop=True)
    return docs


def sh(text):
    return shingles(list(text), N)


def signature(shingle_set):
    m = MinHash(num_perm=K)
    # 和 dedup-08 一样：repr(shingle) 编成 bytes，datasketch 默认用 sha1 取 32 位
    m.update_batch([repr(s).encode('utf-8') for s in shingle_set])
    return m


def p_candidate(J, b, r):
    """一对真实相似度为 J 的题，至少一段同桶（成为候选）的概率：1 - (1 - J^r)^b"""
    return 1 - (1 - J ** r) ** b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--b', type=int, required=True)
    ap.add_argument('--r', type=int, required=True)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    b, r = args.b, args.r

    t0 = time.time()
    docs = load_docs(args.limit)
    texts = list(docs['norm'])
    n = len(texts)
    print(f'精确去重后的题数：{n}（读数据 + normalize + 精确去重 {time.time() - t0:.0f} 秒）')
    print(f'分段：b = {b} 段 × r = {r} 位（用了 {b * r} / {K} 位）')
    print('理论上成为候选的概率 1-(1-J^r)^b：',
          '  '.join(f'J={J}: {p_candidate(J, b, r):.3f}' for J in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]))

    H = np.zeros((n, K), dtype=np.uint64)       # 所有签名，估 J 用
    lsh = MinHashLSH(num_perm=K, params=(b, r))
    n_cand = 0                                   # LSH 给出的候选对数
    n_pre = 0                                    # 签名估计 ≥ PRE、要算真实 J 的对数
    max_cand = (0, -1)                           # 候选最多的一道题：(候选数, j)
    pairs = []
    t_sig = t_lsh = t_ver = 0.0
    t_all = time.time()
    for j, text in enumerate(texts):
        t = time.time()
        sh_j = sh(text)
        m = signature(sh_j)
        H[j] = m.hashvalues
        t_sig += time.time() - t

        t = time.time()
        cands = lsh.query(m)                     # 前面的题里，至少一段同桶的
        lsh.insert(j, m)
        t_lsh += time.time() - t

        if cands:
            t = time.time()
            n_cand += len(cands)
            if len(cands) > max_cand[0]:
                max_cand = (len(cands), j)
            cands = np.array(cands)
            est = (H[cands] == H[j]).mean(axis=1)   # 签名估计的 J
            for i in cands[est >= PRE]:
                n_pre += 1
                J = jaccard(sh(texts[i]), sh_j)
                if J >= MIN_J:
                    pairs.append((int(i), j, J))
            t_ver += time.time() - t

        if (j + 1) % 100000 == 0:
            print(f'  已处理 {j + 1} / {n}，用时 {time.time() - t_all:.0f} 秒，目前存下 {len(pairs)} 对')

    print(f'\n用时：签名 {t_sig:.0f} 秒｜LSH 分桶（query + insert）{t_lsh:.0f} 秒｜核对 {t_ver:.0f} 秒')
    print(f'LSH 候选对：{n_cand}（全部两两比是 {n * (n - 1) // 2:.2e} 对）')
    print(f'签名估计 ≥ {PRE}、算了真实 J 的：{n_pre}')
    print(f'真实 J ≥ {MIN_J}、存下来的：{len(pairs)}')
    print(f'候选最多的一道题：第 {max_cand[1]} 道，{max_cand[0]} 个候选（source = {docs["source"].iloc[max_cand[1]] if max_cand[1] >= 0 else "-"}）')

    out = pd.DataFrame(pairs, columns=['i', 'j', 'J'])
    out.to_parquet('data/near_pairs.parquet', index=False)

    # 按真实 J 分档：每档多少对；理论上 LSH 能找到这一档里多少（取档的中点算），表里的数大约要除以它才是真实对数
    print('\n按真实 J 分档（存下来的对）：')
    print(f'{"J 区间":<14}{"对数":>10}{"LSH 理论找到比例（档中点）":>22}')
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        cnt = int(((out['J'] >= lo) & (out['J'] < hi)).sum())
        mid = min((lo + hi) / 2, 1.0)
        label = f'[{lo:.2f}, {min(hi, 1.0):.2f}' + (']' if hi > 1 else ')')
        print(f'{label:<14}{cnt:>10}{p_candidate(mid, b, r):>22.3f}')
    print(f'其中 J = 1（文本不同、shingle 集合完全一样）：{int((out["J"] == 1).sum())}')
    print('\n已写入 data/near_pairs.parquet')


if __name__ == '__main__':
    main()
