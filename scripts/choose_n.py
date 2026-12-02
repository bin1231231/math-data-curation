"""
用途：选近似去重的 shingle 长度 n（按字符切；normalize 用默认的 remove，空白全删）。
打印一张表，每行是一个 n，4 列的意思：
  无关对平均J ：随机抽 2000 对题，按这个 n 算真实 Jaccard，取平均。越接近 0，说明不相干的题越不会被当成相似
  无关对99分位：这 2000 对里，最高的 1% 从多少开始（看「最像的那一小撮」有多像）
  改一处_中位 ：一道中位长度的题，只把中间一个字符换掉（比如逗号换分号），J 是多少（公式算的，不是抽样）
  改一处_短题 ：同上，长度用最短 10% 的分界线
"""
import random
import pandas as pd
from exact_dedup import normalize
from near_dedup import shingles, jaccard

NS = [1, 2, 3, 5, 8, 13, 20, 30]
N_PAIRS = 2000


def one_change_j(L, n):
    """长度 L 的文本只换掉中间一个字符后，和原文的 Jaccard（按字符切、长度 n）。"""
    if L < n:
        return 0.0                      # 整段只有一个片段，换一个字符就对不上了
    total = L - n + 1                   # 每道题的 shingle 个数
    hit = min(n, total)                 # 含有被换字符的 shingle 个数
    return (total - hit) / (total + hit)


df = pd.read_parquet('data/raw/numinamath15.parquet', columns=['problem'])
texts = [t for t in df['problem'].map(normalize) if t]
lengths = pd.Series([len(t) for t in texts])
L_mid = int(lengths.median())
L_short = int(lengths.quantile(0.1))
print('题数', len(texts), '｜去掉空白后的长度：中位数', L_mid, '，最短 10% 的分界', L_short)

rng = random.Random(0)
pairs = [tuple(rng.sample(range(len(texts)), 2)) for _ in range(N_PAIRS)]

rows = []
for n in NS:
    js = pd.Series([jaccard(shingles(list(texts[i]), n), shingles(list(texts[j]), n))
                    for i, j in pairs])
    rows.append({'n': n,
                 '无关对平均J': round(js.mean(), 3),
                 '无关对99分位': round(js.quantile(0.99), 3),
                 '改一处_中位': round(one_change_j(L_mid, n), 3),
                 '改一处_短题': round(one_change_j(L_short, n), 3)})
print(pd.DataFrame(rows).to_string(index=False))
