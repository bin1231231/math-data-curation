"""
A+ 第 2 步要用的三份清单（Claude Code 写，12-20）。只读输入，输出已存在就拒绝写。

1. 训练侧「像 GSM8K」的题组（docs/PROJECT_STATE.md「已定决定」第 1 条：遮数字相同 31 个、J ≥ 0.5 共 36 个、并集 36；
   测试、开发里 0 个）。这几个数仓库里没有产物，这里复算：口径和 v1 切分的「有嫌疑」相同——题组里任何一道题
   （split_input 的全部题）和 GSM8K 训练集某道题遮数字后完全相同，或 Jaccard ≥ 0.5（split_check 的 mask_numbers、
   shingle_set；交集个数用稀疏矩阵精确算，命中的再用 near_dedup.jaccard 逐对复核）。数对不上就退出，不往下做。
2. presample_200：训练侧 5,344 个题组去掉这 36 个，剩 5,308 个；去重、排序后用 random.Random(20261220) 抽 100 个，
   每组用 split_check.pick_pairs(…, seed=20261220) 从 c9 合格对里固定抽一对，j、i 两道都进清单，共 200 道。
3. audit_pilot60：presample_200 的 100 个题组去重、排序后用 random.Random(20261221) 抽 60 个，
   再按排好序的题组依次用同一个 rng 在 j、i 里选一道。

输入（先用 split_check.load_locked 核 sha256、验分配表和锁定清单）：
  data/aplus/split_input_v1.parquet、split_v1.parquet、qualified_pairs_v1.parquet、data/raw/gsm8k_train.parquet
输出：
  data/aplus/gsm8k_like_families_v1.csv   family_id, split, mask_hit, jaccard_hit, max_J, n_hit_problems, example
  data/aplus/presample_200.csv            family_id, j, i, role, pid, source, answer, answer_kind, text
  data/aplus/audit_pilot60.csv            同上
  data/aplus/step2_lists_manifest.json    参数、数量、输入和输出的 sha256
用法（仓库根目录）：python scripts/aplus/step2_lists.py
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_check import (LOCKED_V1, N_DEV, N_FAMILIES_V1, N_TEST, T, load_locked, mask_numbers, pick_pairs,
                         sha256, shingle_set)
from near_dedup import jaccard

SEED_PRESAMPLE = 20261220
SEED_AUDIT = 20261221
N_PRESAMPLE_FAM = 100
N_AUDIT = 60
WANT = {'train': (31, 36, 36), 'dev': (0, 0, 0), 'test': (0, 0, 0)}   # (遮数字, Jaccard, 并集)，用户 12-19 记的数
WANT_POOL = 5308
OUT = {'like': 'data/aplus/gsm8k_like_families_v1.csv', 'presample': 'data/aplus/presample_200.csv',
       'audit': 'data/aplus/audit_pilot60.csv', 'manifest': 'data/aplus/step2_lists_manifest.json'}
COLS = ['family_id', 'j', 'i', 'role', 'pid', 'source', 'answer', 'answer_kind', 'text']


def gsm8k_hits(si, gsm, t):
    """split_input 每道题和 GSM8K 比：返回 DataFrame pid, family_id, mask_hit, max_J, example"""
    g_mask = {}
    for k, m in enumerate(mask_numbers(x) for x in gsm['text']):
        g_mask.setdefault(m, []).append(k)
    g_sh = [shingle_set(x) for x in gsm['text']]
    vocab = {}
    for s in g_sh:
        for x in s:
            vocab.setdefault(x, len(vocab))

    def mat(sets):
        rows, cols = [], []
        for r, s in enumerate(sets):
            c = [vocab[x] for x in s if x in vocab]
            rows += [r] * len(c)
            cols += c
        return sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(len(sets), len(vocab)))

    G = mat(g_sh).T.tocsc()
    g_size = np.array([len(s) for s in g_sh])
    q_sh = [shingle_set(x) for x in si['text']]
    q_size = np.array([len(s) for s in q_sh])
    Q = mat(q_sh)
    max_j = np.zeros(len(si))
    best = [None] * len(si)
    checked = 0
    for a in range(0, len(si), 1000):
        inter = (Q[a:a + 1000] @ G).tocoo()
        r, c, x = inter.row + a, inter.col, inter.data
        union = q_size[r] + g_size[c] - x
        J = x / union
        for rr, cc, jj in zip(r[J >= t], c[J >= t], J[J >= t]):
            jj2 = jaccard(q_sh[rr], g_sh[cc])            # 用第一阶段的 jaccard 逐对复核命中
            assert abs(jj2 - jj) < 1e-12 and jj2 >= t, (rr, cc, jj, jj2)
            checked += 1
        order = np.lexsort((-J, r))                      # 每行取 J 最大的那个
        r_s, c_s, j_s = r[order], c[order], J[order]
        first = np.r_[True, r_s[1:] != r_s[:-1]]
        for rr, cc, jj in zip(r_s[first], c_s[first], j_s[first]):
            max_j[rr], best[rr] = jj, int(cc)
    masks = [g_mask.get(mask_numbers(x), []) for x in si['text']]
    out = pd.DataFrame({'pid': si['pid'].to_numpy(), 'family_id': si['family_id'].to_numpy(),
                        'mask_hit': [len(m) > 0 for m in masks], 'max_J': max_j,
                        'example': [f'mask~gsm{m[0]}' if m else (f'J~gsm{b}:{j:.3f}' if j >= t else '')
                                    for m, b, j in zip(masks, best, max_j)]})
    return out, checked


def main():
    for p in OUT.values():
        if Path(p).exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    t0 = time.time()
    lk = load_locked(LOCKED_V1, N_FAMILIES_V1, N_TEST, N_DEV)
    si, assign, pairs = lk.si, lk.assign, lk.pairs
    print(f'输入校验通过（{time.time() - t0:.0f} 秒）；split_input {len(si)} 道、{si["family_id"].nunique()} 个题组；'
          f'GSM8K {len(lk.gsm)} 道')

    # 1. 像 GSM8K 的题组
    hits, checked = gsm8k_hits(si, lk.gsm, T)
    hits['jaccard_hit'] = hits['max_J'] >= T
    fam = hits.groupby('family_id').agg(mask_hit=('mask_hit', 'any'), jaccard_hit=('jaccard_hit', 'any'),
                                        max_J=('max_J', 'max'),
                                        n_hit_problems=('example', lambda s: int((s != '').sum())),
                                        example=('example', lambda s: next((x for x in s if x), '')))
    fam = fam.join(assign.set_index('family_id')['split']).reset_index()
    like = fam[fam['mask_hit'] | fam['jaccard_hit']].copy()
    print(f'Jaccard 命中逐对复核 {checked} 对，全部一致；用时 {time.time() - t0:.0f} 秒')
    got = {}
    for s in ['train', 'dev', 'test']:
        f = fam[fam['split'] == s]
        got[s] = (int(f['mask_hit'].sum()), int(f['jaccard_hit'].sum()), int((f['mask_hit'] | f['jaccard_hit']).sum()))
        print(f'  {s}：{len(f)} 个题组里，遮数字相同 {got[s][0]}、J ≥ {T} {got[s][1]}、并集 {got[s][2]}（记录 {WANT[s]}）')
    v1_gsm = set(assign.loc[assign['reason'].fillna('').str.contains('gsm8k'), 'family_id'])
    print(f'  v1 切分时因 GSM8K 转入训练的 {len(v1_gsm)} 个题组都在里面：{v1_gsm <= set(like["family_id"])}')
    if got != WANT or not v1_gsm <= set(like['family_id']):
        sys.exit('对不上：和用户记的数不一致，停下，不往下做')

    # 2. presample_200
    pool = sorted(set(assign.loc[assign['split'] == 'train', 'family_id']) - set(like['family_id']))
    if len(pool) != WANT_POOL:
        sys.exit(f'对不上：训练侧剩 {len(pool)} 个题组，应为 {WANT_POOL}')
    chosen = sorted(random.Random(SEED_PRESAMPLE).sample(pool, N_PRESAMPLE_FAM))
    picked = pick_pairs(pairs, chosen, SEED_PRESAMPLE)
    text_of = dict(zip(si['pid'], si['text']))
    rows = []
    for r in picked.itertuples(index=False):
        for role in ['j', 'i']:
            pid = getattr(r, role)
            rows.append((r.family_id, r.j, r.i, role, pid, getattr(r, f'{role}_source'), getattr(r, f'{role}_answer'),
                         getattr(r, f'{role}_answer_kind'), text_of[pid]))
    pre = pd.DataFrame(rows, columns=COLS)
    assert pre['pid'].is_unique and len(pre) == 2 * N_PRESAMPLE_FAM and pre['family_id'].nunique() == N_PRESAMPLE_FAM
    assert not set(pre['family_id']) & (set(lk.test_pairs['family_id']) | set(lk.dev_pairs['family_id']))

    # 3. audit_pilot60
    rng = random.Random(SEED_AUDIT)
    fams60 = sorted(rng.sample(sorted(set(pre['family_id'])), N_AUDIT))
    audit = pd.concat([pre[(pre['family_id'] == f) & (pre['role'] == rng.choice(['j', 'i']))] for f in fams60],
                      ignore_index=True)
    assert len(audit) == N_AUDIT and audit['family_id'].is_unique

    like[['family_id', 'split', 'mask_hit', 'jaccard_hit', 'max_J', 'n_hit_problems', 'example']].sort_values(
        'family_id').to_csv(OUT['like'], index=False)
    pre.to_csv(OUT['presample'], index=False)
    audit.to_csv(OUT['audit'], index=False)
    manifest = {
        'script': 'scripts/aplus/step2_lists.py',
        'inputs_sha256': {path: want for path, want in LOCKED_V1.values()},
        'gsm8k_like': {'rule': f'题组内任一道题和 GSM8K 训练集某道遮数字后相同，或 Jaccard ≥ {T}', 'counts': got,
                       'jaccard_pairs_rechecked': checked},
        'presample': {'seed': SEED_PRESAMPLE, 'pool_families': len(pool), 'families': N_PRESAMPLE_FAM,
                      'problems': len(pre), 'by_source': pre['source'].value_counts().to_dict(),
                      'by_answer_kind': pre['answer_kind'].value_counts().to_dict()},
        'audit': {'seed': SEED_AUDIT, 'families': N_AUDIT, 'roles': audit['role'].value_counts().to_dict(),
                  'by_source': audit['source'].value_counts().to_dict()},
        'outputs_sha256': {p: sha256(p) for k, p in OUT.items() if k != 'manifest'},
    }
    Path(OUT['manifest']).write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f'用时 {time.time() - t0:.0f} 秒')


if __name__ == '__main__':
    main()
