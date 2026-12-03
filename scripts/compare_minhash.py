"""
用途：全量换用 datasketch 之前，核对两件事：
  1. 你写的 MinHash、datasketch 的 MinHash，估计值各自离真实 Jaccard 有多远，两者是不是差不多
  2. 两个版本各要多久，按这个速度跑全量要多久
造数据：随机挑 4 道题，每道题随机换掉 m 个字符（m = 1、5、10、20）造出「近似重复」；
        再加 4 对随机的不相干题。打印成一张 20 行的表；之后再用 300 对看平均误差。切法和 dedup-07 定的一样：normalize 默认（NFKC + remove），按字符 5-gram。
表里每列的意思：
  改几个字符 ：这对题是「原题」和「换掉 m 个字符的原题」；「无关」= 两道随机的不相干题
  真实J      ：你的 shingles + jaccard 算的准确值
  你的估计   ：你的 minhash_signature + estimate_jaccard，128 位
  datasketch ：datasketch.MinHash，num_perm=128
  你的误差 / ds误差：估计值 − 真实J（正数 = 估高了）
  1个标准误  ：理论上估计值一般偏离真实J多少
"""
import math
import random
import time

import pandas as pd
from datasketch import MinHash

from exact_dedup import normalize
from near_dedup import shingles, jaccard, make_params, minhash_signature, estimate_jaccard

N = 5            # 按字符 5-gram
K = 128          # 签名位数
MS = [1, 5, 10, 20]


def change_chars(text, m, rng):
    """随机挑 m 个不同位置，把那里的字符换成 '#'（原来就是 '#' 的换成 '%'）。"""
    chars = list(text)
    for pos in rng.sample(range(len(chars)), m):
        chars[pos] = '#' if chars[pos] != '#' else '%'
    return ''.join(chars)


def sh(text):
    return shingles(list(text), N)


def ds_minhash(shingle_set):
    m = MinHash(num_perm=K)
    # 和你的 base_hash 一样：repr(shingle) 编成 bytes，再用 sha1 取 32 位
    m.update_batch([repr(s).encode('utf-8') for s in shingle_set])
    return m


df = pd.read_parquet('data/raw/numinamath15.parquet', columns=['problem'])
texts = [t for t in df['problem'].map(normalize) if t]
mid_len = [t for t in texts if 100 <= len(t) <= 400]   # 长度在中位数（约 178）附近的题
rng = random.Random(0)
params = make_params(K)

pairs = []                                   # (改几个字符, 文本 A, 文本 B)
for t in rng.sample(mid_len, 4):
    for m in MS:
        pairs.append((m, t, change_chars(t, m, rng)))
for _ in range(4):
    a, b = rng.sample(texts, 2)
    pairs.append(('无关', a, b))

rows = []
for m, a, b in pairs:
    sa, sb = sh(a), sh(b)
    true_j = jaccard(sa, sb)
    yours = estimate_jaccard(minhash_signature(sa, params), minhash_signature(sb, params))
    ds = ds_minhash(sa).jaccard(ds_minhash(sb))
    rows.append({'题长': len(a), '改几个字符': m, '真实J': round(true_j, 3),
                 '你的估计': round(yours, 3), 'datasketch': round(ds, 3),
                 '你的误差': round(yours - true_j, 3), 'ds误差': round(ds - true_j, 3),
                 '1个标准误': round(math.sqrt(true_j * (1 - true_j) / K), 3)})
res = pd.DataFrame(rows)
print(res.to_string(index=False))

print('\n平均 |误差|：你的', round(res['你的误差'].abs().mean(), 3),
      '｜datasketch', round(res['ds误差'].abs().mean(), 3),
      '｜1个标准误的平均', round(res['1个标准误'].mean(), 3))
print('|误差| 超过 2 个标准误的对数：你的', int((res['你的误差'].abs() > 2 * res['1个标准误']).sum()),
      '｜datasketch', int((res['ds误差'].abs() > 2 * res['1个标准误']).sum()), '｜共', len(res), '对')

# ---------- 多抽一些：300 对（m 随机），看平均下来有没有一直估高或估低 ----------
# 上面 20 对里，同一道原题造出的 4 对共用大部分 shingle，误差会一起偏，所以再看 300 道不同原题
err_y, err_d = [], []
for t in rng.sample(mid_len, 300):
    sa, sb = sh(t), sh(change_chars(t, rng.choice(MS), rng))
    true_j = jaccard(sa, sb)
    err_y.append(estimate_jaccard(minhash_signature(sa, params), minhash_signature(sb, params)) - true_j)
    err_d.append(ds_minhash(sa).jaccard(ds_minhash(sb)) - true_j)
err_y, err_d = pd.Series(err_y), pd.Series(err_d)
print('\n300 对：平均误差（带正负，接近 0 = 没有一直估高或估低）：你的', round(err_y.mean(), 3),
      '｜datasketch', round(err_d.mean(), 3))
print('300 对：平均 |误差|：你的', round(err_y.abs().mean(), 3), '｜datasketch', round(err_d.abs().mean(), 3))

# ---------- 速度：各算 200 道题的签名，按比例推到全量 ----------
sample = [sh(t) for t in rng.sample(texts, 200)]
t0 = time.time()
for s in sample:
    minhash_signature(s, params)
t_yours = (time.time() - t0) / len(sample)
t0 = time.time()
for s in sample:
    ds_minhash(s)
t_ds = (time.time() - t0) / len(sample)
total = len(texts)
print(f'\n每道题算签名：你的 {t_yours * 1000:.1f} 毫秒｜datasketch {t_ds * 1000:.1f} 毫秒')
print(f'全量 {total} 道题（只算签名，不含 LSH）：你的约 {t_yours * total / 60:.0f} 分钟｜datasketch 约 {t_ds * total / 60:.0f} 分钟')
