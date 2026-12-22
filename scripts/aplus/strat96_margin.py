"""
A+ 第 3 步 strat96：开发集那条「过线」的余量有多大（Claude Code 写，12-22）。探索性：看过结果之后才加的，没有预注册，不改变判定。
只读存下的回答，不用 GPU、不重新采样；全部按 verifier 3b5c5c49… 重判，和 strat96_report.py 分开写（配对和标准误在这里另算一遍）。

算什么（差 = 第 96 步 − 初始，每题 12 次里答对几次；聚类标准误按题组，和预注册的口径一样）：
  1. 均值、2 × 聚类标准误、两者的差；另列按 80 道算的标准误（预注册用的是聚类的，这个只作参考）。
  2. 改动 1 个回答：把第 96 步的一个对改成错，或把初始模型的一个错改成对（80 道 × 2 种，已经是 0 / 12 次的跳过），看还过不过线。
  3. 去掉任意一个题组（40 种），看还过不过线。
  4. 开发集上 strat96 第 96 步 − diag96 第 96 步（两份题单训练出来的两个模型直接比；两边的初始模型是同一个）。
输出（已存在就拒绝写）：data/aplus/step3_sections/strat96_margin.md（第十部分最后一节）
用法（仓库根目录）：python scripts/aplus/strat96_margin.py
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier  # noqa: E402

E3 = Path('data/aplus/step3_evidence')
OUT = Path('data/aplus/step3_sections/strat96_margin.md')
SEEDS = (20261220, 20261221, 20261222)


def hits(run, tag, gold):
    """一个模型在开发集上每题 12 次答对几次（按当前 verifier 重判）"""
    rows = [json.loads(x) for s in SEEDS for x in open(E3 / run / f'eval_{tag}_s{s}/completions.jsonl', encoding='utf-8')]
    res, bad = verifier.grade_many([dict(response=r['text'], gold=gold[r['pid']], finish_reason='length' if r['truncated'] else 'stop',
                                         pid=r['pid']) for r in rows], procs=6, log=lambda m: None)
    assert not bad and len(rows) == 960
    k = Counter()
    for r, g in zip(rows, res):
        k[r['pid']] += g['score']
    return {p: k[p] for p in gold}


def test(a, b, fam, drop=None):
    """b − a：均值、聚类标准误、按题标准误"""
    by = defaultdict(list)
    for p, f in fam.items():
        if f != drop:
            by[f].append(b[p] - a[p])
    d = [x for v in by.values() for x in v]
    m, fm = sum(d) / len(d), [sum(v) / len(v) for v in by.values()]
    sd = lambda x: math.sqrt(sum((t - sum(x) / len(x)) ** 2 for t in x) / (len(x) - 1) / len(x))
    return m, sd(fm), sd(d)


def main():
    if OUT.exists():
        sys.exit(f'拒绝：{OUT} 已存在，不覆盖')
    dev = pd.read_csv('data/aplus/dev_eval_80.csv', dtype={'answer': str})
    gold, fam = dict(zip(dev['pid'], dev['answer'])), dict(zip(dev['pid'], dev['family_id']))
    k0, k9, kd = hits('diag96', 'init', gold), hits('strat96', '96', gold), hits('diag96', '96', gold)
    m, se, sp = test(k0, k9, fam)
    flips = []
    for p in gold:
        if k9[p] > 0:
            flips.append(test(k0, {**k9, p: k9[p] - 1}, fam))
        if k0[p] < 12:
            flips.append(test({**k0, p: k0[p] + 1}, k9, fam))
    loo = [test(k0, k9, fam, f) for f in sorted(set(fam.values()))]
    ok = lambda r: r[0] > 2 * r[1]
    x, xe, _ = test(kd, k9, fam)
    L = ['### 10.9 开发集那条过线的余量（事后加的，探索性）', '',
         '**看过 10.6 的结果之后才加的，没有预注册，不改变判定。** 脚本 `scripts/aplus/strat96_margin.py`（Claude Code 写），只读存下的回答。', '',
         f'- 均值 {m:+.5f}，2 × 聚类标准误 {2 * se:.5f}，只高出 {m - 2 * se:.5f}（均值 / 标准误 = {m / se:.3f}）。1 个回答的对错会让均值变 1 / 80 = 0.0125。',
         f'- 改动 1 个回答（第 96 步少对一个，或初始模型多对一个）：{len(flips)} 种改法里 {sum(not ok(r) for r in flips)} 种会掉到线下，{sum(ok(r) for r in flips)} 种仍过线。',
         f'- 去掉任意一个题组：40 种里 {sum(ok(r) for r in loo)} 种仍过线，{sum(not ok(r) for r in loo)} 种不过。',
         f'- 如果标准误按 80 道算（不聚类）是 {sp:.4f}，2 倍是 {2 * sp:.4f}，均值没超过。预注册用的是按题组聚类的那个，判定以它为准。',
         f'- 开发集上两个第 96 步模型直接比（strat96 − diag96，都按新 verifier）：答对 {sum(k9.values())} 对 {sum(kd.values())}（分母 960），'
         f'配对差 {x:+.4f} 次 / 12（{x / 12 * 100:+.2f} 个百分点），聚类标准误 {xe:.4f}，2 倍是 {2 * xe:.4f}。', '']
    OUT.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
