"""
A+ 第 3 步：「答案不完整」初筛（Claude Code 写，12-21；做法用户 12-21 定）。只出清单，不删题、不改任何清单、不调 API、不用 GPU。
背景：题组 509576 的题问「路径面积和修路费用」两个量，标准答案只给了面积；verifier 只看最后一个 boxed，模型两问都答对、
最后写的是费用，也记 0。这里用规则找「题面要求不止一个量」的题，是低成本初筛：肯定有漏判（换种说法问两个量的）
和误判（and、respectively、问号出现在已知条件里的），命中不等于答案不完整，要人工看。

范围：只看训练侧候选 = split_v1 里 split = train 的题组（5,344 个）在 c9 合格题对里出现过的题（有标准答案的只有这些，
  24,792 道；含 36 个像 GSM8K 的题组和题组 509576，命中数里另外拆出来）。测试、开发不看（要不要查，12-22 独立审查时定）。
规则（题面先去掉图片链接 https://…、![](…)，再整段匹配，不分大小写；命中任何一条就算命中）：
  R1 and_cost        and (the) (total / final) cost / price / expense / charge(s)
  R2 respectively    respectively
  R3 how_x_and_how   how many / much / long / far / fast / old / tall / big … and how many / much / …（中间没有问号）
  R4 find_and        find / determine / calculate / compute / evaluate … and the / its / their / his / her / also …
                     （中间没有句号、问号、分号、冒号）
  R5 what_and_what   what … and what …（中间没有问号）
  R6 multi_qmark     去掉链接后问号不止一个
  R7 numbered_parts  分问编号：(1) 和 (2)、(I) 和 (II)、① 和 ②、(a) 和 (b) 同时出现
标准答案「只有一个值」：用 verifier 的 clean → normalize → _values 拆值（和判分时一样），拆出来正好一个值。
抽样：rng = random.Random(20261224)；命中的题按 pid 排序后 rng.sample 20 道，没命中的题按 pid 排序后用同一个 rng.sample 10 道。
  抽样只列题面、标准答案和命中的规则，不判断是不是真的不完整（判断由用户做）。
输入（split_check.load_locked 核 sha256、验分配表和锁定清单；不打印、不用测试、开发题的内容）：split_input_v1、split_v1、
  qualified_pairs_v1 等；gsm8k_like_families_v1.csv。
输出（已存在就拒绝写；都不提交）：
  data/aplus/step3_evidence/incomplete_hits.csv       命中的每道题：pid, family_id, source, rules, answer, n_answer_values
  results/aplus/incomplete_sample30_review.csv        30 道抽样，最后一列留给用户填
  data/aplus/step3_sections/incomplete.md             汇报的一节（step3_report.py 会整段放进 step3_pilot_report.md）
用法（仓库根目录）：python scripts/aplus/incomplete_screen.py
"""
import random
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lrpilot_lists import pool_from_pairs  # noqa: E402
from split_check import LOCKED_V1, N_DEV, N_FAMILIES_V1, N_TEST, load_locked, sha256  # noqa: E402
from verifier import _values, clean, normalize  # noqa: E402

SEED = 20261224
N_HIT, N_MISS = 20, 10
LIKE = Path('data/aplus/gsm8k_like_families_v1.csv')
OUT_HITS = Path('data/aplus/step3_evidence/incomplete_hits.csv')
OUT_SAMPLE = Path('results/aplus/incomplete_sample30_review.csv')
OUT_MD = Path('data/aplus/step3_sections/incomplete.md')
URL_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)|https?://\S+')
HOW = r'how\s+(?:many|much|long|far|fast|old|tall|big)'
RULES = {
    'R1 and_cost': re.compile(r'\band\s+(?:the\s+)?(?:total\s+|final\s+)?(?:cost|price|expense|charges?)\b', re.I),
    'R2 respectively': re.compile(r'\brespectively\b', re.I),
    'R3 how_x_and_how': re.compile(r'\b' + HOW + r'\b[^?]*?\band\s+' + HOW + r'\b', re.I),
    'R4 find_and': re.compile(r'\b(?:find|determine|calculate|compute|evaluate)\b[^.?;:]*?\band\s+(?:the|its|their|his|her|also)\b', re.I),
    'R5 what_and_what': re.compile(r'\bwhat\b[^?]*?\band\s+what\b', re.I),
}
PARTS = [(r'\(\s*1\s*\)', r'\(\s*2\s*\)'), (r'\(\s*I\s*\)', r'\(\s*II\s*\)'), ('①', '②'), (r'\(\s*a\s*\)', r'\(\s*b\s*\)')]


def rules_hit(text):
    t = URL_RE.sub(' ', text)
    hit = [k for k, r in RULES.items() if r.search(t)]
    if t.count('?') + t.count('？') >= 2:
        hit.append('R6 multi_qmark')
    if any(re.search(a, t) and re.search(b, t) for a, b in PARTS):
        hit.append('R7 numbered_parts')
    return hit


def n_values(ans):
    a0 = clean(str(ans))
    v, _, _ = _values(normalize(a0) or a0)
    return len(v)


def md_cell(s):
    return str(s).replace('|', '\\|').replace('\n', ' ')


def main():
    for p in (OUT_HITS, OUT_SAMPLE, OUT_MD):
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    lk = load_locked(LOCKED_V1, N_FAMILIES_V1, N_TEST, N_DEV)
    like = set(pd.read_csv(LIKE)['family_id'])
    split = dict(zip(lk.assign['family_id'], lk.assign['split']))
    text = dict(zip(lk.si['pid'], lk.si['text']))
    pool = pool_from_pairs(lk.pairs)
    pool = pool[pool['family_id'].map(split) == 'train'].sort_values('pid').reset_index(drop=True)
    assert len(pool) == 24792 and pool['family_id'].nunique() == 5344, (len(pool), pool['family_id'].nunique())
    pool['text'] = pool['pid'].map(text)
    pool['rules'] = pool['text'].map(rules_hit)
    pool['hit'] = pool['rules'].map(bool)
    pool['n_answer_values'] = pool['answer'].map(n_values)
    pool['gsm8k_like'] = pool['family_id'].isin(like)

    hits = pool[pool['hit']]
    miss = pool[~pool['hit']]
    rng = random.Random(SEED)
    s_hit = pool.set_index('pid').loc[sorted(rng.sample(sorted(hits['pid']), N_HIT))].reset_index()
    s_miss = pool.set_index('pid').loc[sorted(rng.sample(sorted(miss['pid']), N_MISS))].reset_index()

    OUT_HITS.parent.mkdir(parents=True, exist_ok=True)
    hits.assign(rules=hits['rules'].map('；'.join))[['pid', 'family_id', 'source', 'rules', 'answer', 'n_answer_values',
                                                     'gsm8k_like']].to_csv(OUT_HITS, index=False, mode='x')
    smp = pd.concat([s_hit.assign(组='命中'), s_miss.assign(组='没命中')], ignore_index=True)
    smp['序号'] = range(1, len(smp) + 1)
    smp['rules'] = smp['rules'].map(lambda x: '；'.join(x) or '—')
    smp['人工结论（填：要求不止一个量且标准答案缺 / 要求不止一个量但标准答案齐 / 只要求一个量 / 看不出）'] = ''
    smp[['序号', '组', 'pid', 'family_id', 'source', 'rules', 'answer', 'text',
         '人工结论（填：要求不止一个量且标准答案缺 / 要求不止一个量但标准答案齐 / 只要求一个量 / 看不出）']].rename(
        columns={'rules': '命中的规则', 'answer': '标准答案', 'text': '题面全文'}).to_csv(OUT_SAMPLE, index=False, mode='x',
                                                                               encoding='utf-8-sig')

    L = ['## 七、「答案不完整」初筛（训练侧候选，只出清单）', '',
         '脚本 `scripts/aplus/incomplete_screen.py`（规则写在文件开头）。低成本初筛：按题面字面写法找「要求不止一个量」的题，'
         '**肯定有漏判和误判**（换种说法问两个量的会漏；and、respectively、问号出现在已知条件里的会误判），命中不等于答案不完整。'
         '不删题、不改任何清单、不调 API、不用 GPU。测试、开发没看（要不要查，12-22 独立审查时定）。', '',
         f'- 范围：训练侧候选 {len(pool):,} 道题、{pool["family_id"].nunique():,} 个题组（split = train 的题组在 c9 合格对里出现过的题；'
         f'含 36 个像 GSM8K 的题组 {int(pool["gsm8k_like"].sum())} 道、题组 509576 {int((pool["family_id"] == 509576).sum())} 道）。',
         f'- 命中：**{len(hits):,} 道题**（占 {len(hits) / len(pool):.1%}），涉及 **{hits["family_id"].nunique():,} 个题组**'
         f'（占 {hits["family_id"].nunique() / pool["family_id"].nunique():.1%}）；其中在像 GSM8K 的题组里 {int(hits["gsm8k_like"].sum())} 道。',
         f'- 命中的题里，标准答案只有一个值的：**{int((hits["n_answer_values"] == 1).sum()):,} 道**'
         f'（{(hits["n_answer_values"] == 1).mean():.1%}）；多个值 {int((hits["n_answer_values"] > 1).sum())} 道、拆不出值 '
         f'{int((hits["n_answer_values"] == 0).sum())} 道。（拆值用 verifier 判分时同一套 clean → normalize → _values。）']
    f509 = pool[pool['family_id'] == 509576]
    L.append(f'- 题组 509576（用来检验规则）：{len(f509)} 道里命中 {int(f509["hit"].sum())} 道——' + '；'.join(
        f'pid {r.pid} {"命中 " + "、".join(r.rules) if r.hit else "没命中"}（标准答案 `{md_cell(r.answer)}`）' for r in f509.itertuples()) + '。')
    L += ['', '按来源拆：', '', '| 来源 | 候选题数 | 命中题数 | 命中占比 | 命中题组数 | 命中且标准答案一个值 |', '|---|---:|---:|---:|---:|---:|']
    for src, g in pool.groupby('source'):
        h = g[g['hit']]
        L.append(f'| {src} | {len(g):,} | {len(h):,} | {len(h) / len(g):.1%} | {h["family_id"].nunique():,} | {int((h["n_answer_values"] == 1).sum()):,} |')
    L += [f'| 合计 | {len(pool):,} | {len(hits):,} | {len(hits) / len(pool):.1%} | {hits["family_id"].nunique():,} | '
          f'{int((hits["n_answer_values"] == 1).sum()):,} |', '', '按规则拆（一道题可以命中多条）：', '', '| 规则 | 命中题数 |', '|---|---:|']
    for k in list(RULES) + ['R6 multi_qmark', 'R7 numbered_parts']:
        L.append(f'| {k} | {int(pool["rules"].map(lambda x: k in x).sum()):,} |')
    L += ['', f'### 抽样 30 道（种子 {SEED}：命中的抽 {N_HIT} 道、没命中的抽 {N_MISS} 道）', '',
          f'只列题面、标准答案和命中的规则，不判断是不是真的不完整。人工核对表：`{OUT_SAMPLE}`（最后一列留给用户填，不提交）；'
          f'命中的全部题：`{OUT_HITS}`（不提交）。', '',
          '| 序号 | 组 | pid | 题组 | 来源 | 命中的规则 | 标准答案 | 题面全文 |', '|---|---|---|---|---|---|---|---|']
    for r in smp.itertuples():
        L.append(f'| {r.序号} | {r.组} | {r.pid} | {r.family_id} | {r.source} | {r.rules} | `{md_cell(r.answer)}` | {md_cell(URL_RE.sub("[图]", r.text))} |')
    L += ['', f'输出 sha256：`{OUT_HITS}` `{sha256(OUT_HITS)}`；`{OUT_SAMPLE}` `{sha256(OUT_SAMPLE)}`。', '']
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MD, 'x', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L[:30]))


if __name__ == '__main__':
    main()
