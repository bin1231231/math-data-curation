"""
用途：B. 口径核对 + 抽 10 道删错题追溯。只读。
  1. triggers_085.parquet：行数、(j, i) 重复、j 去重数；每道被删题的触发数分布；触发题 i 有没有也被删的。
  2. judge_all_085_fixed.jsonl：第一遍 (j, i) 集合和 triggers 是否完全相等；第二遍行数是否等于第一遍 ok 且 SAME 的对数；
     有没有第二遍的对在第一遍不是 SAME。
  3. 直接 import scripts/full_error_rate.py 的 pair_state、item_state 重算删对 / 删错 / 失败。
  4. 种子 20261219，从删错题（按 j 升序排）里用 numpy default_rng 不放回抽 10 道，写 results/aplus/trace10.md。
期望值来自之前报过的数，对不上就停（common.Checks）。
输出：data/aplus/pair_state.parquet（j, i, J, state, p1_rule_label, p2_rule_label）
      data/aplus/item_state.parquet（j, state, n_triggers）
      results/aplus/trace10.md；data/aplus/sections/b_checks.md
用法：python scripts/aplus/b_checks.py
"""
import numpy as np
import pandas as pd

from common import JUDGE, META, RES, SEED, TRIGGERS, Checks, md_table, write_section

from full_error_rate import item_state, pair_state


def first5(s):
    s = sorted(s)
    return s[:5]


def main():
    ck = Checks('b')
    lines = ['## B. 口径核对（scripts/aplus/b_checks.py）', '']

    # 1. triggers
    trig = pd.read_parquet(TRIGGERS)
    src = TRIGGERS
    ck.expect('triggers 行数', len(trig), 71405, src, '')
    ck.expect('(j, i) 重复的行数', int(trig.duplicated(['j', 'i']).sum()), 0, src, f'{len(trig):,} 行')
    nj = trig['j'].nunique()
    ck.expect('j 去重后道数', nj, 66151, src, f'{len(trig):,} 行')
    cnt = trig.groupby('j').size()
    n1, n2, n3 = int((cnt == 1).sum()), int((cnt == 2).sum()), int((cnt >= 3).sum())
    ck.expect('触发数 = 1 的被删题', n1, 61322, src, f'{nj:,} 道被删题')
    ck.expect('触发数 = 2 的被删题', n2, 4442, src, f'{nj:,} 道被删题')
    ck.expect('触发数 ≥ 3 的被删题', n3, 387, src, f'{nj:,} 道被删题')
    rows3 = int(cnt[cnt >= 3].sum())
    ck.expect('触发数 ≥ 3 那批的行数（71,405 − 61,322 − 2×4,442）', rows3, 1199, src, f'{len(trig):,} 行')
    top = cnt.sort_values(ascending=False, kind='stable')
    i_deleted = int(trig['i'].isin(set(trig['j'])).sum())
    ck.expect('触发题 i 本身也被删的行数', i_deleted, 0, src, f'{len(trig):,} 行')
    dist = cnt.value_counts().sort_index()
    lines += [
        f'### triggers_085.parquet（`{src}`）', '',
        f'- 行数 {len(trig):,}（期望 71,405）；(j, i) 重复 0 行；j 去重 {nj:,} 道（期望 66,151）。',
        f'- 每道被删题的触发数（分母 {nj:,} 道被删题）：1 个 {n1:,}，2 个 {n2:,}，3 个及以上 {n3:,}'
        f'（期望 61,322 / 4,442 / 387）；3 个及以上那批共 {rows3:,} 行（期望 1,199，分母 {len(trig):,} 行）。',
        f'- 触发最多的一道：j = {int(top.index[0])}，{int(top.iloc[0])} 个触发；'
        f'触发数完整分布：' + '，'.join(f'{k} 个 {v:,} 道' for k, v in dist.items()) + '。',
        f'- 触发题 i 本身也是被删题的：0 行（分母 {len(trig):,} 行），即每个 i 都是保留下来的题。', '']

    # 2. judge_all_085_fixed.jsonl
    df = pd.read_json(JUDGE, lines=True)
    src = JUDGE
    ck.expect('(j, i, swapped) 重复的行数', int(df.duplicated(['j', 'i', 'swapped']).sum()), 0, src, f'{len(df):,} 行')
    p1, p2 = df[~df['swapped']], df[df['swapped']]
    s_trig = set(zip(trig['j'], trig['i']))
    s_p1 = set(zip(p1['j'], p1['i']))
    more, less = s_p1 - s_trig, s_trig - s_p1
    ck.expect('第一遍比 triggers 多的对', len(more), 0, src, f'第一遍 {len(p1):,} 行')
    ck.expect('第一遍比 triggers 少的对', len(less), 0, src, f'triggers {len(s_trig):,} 对')
    p1_same = p1[(p1['status'] == 'ok') & (p1['rule_label'] == 'SAME')]
    ck.expect('第二遍行数 = 第一遍 ok 且 rule_label = SAME 的对数', len(p2), len(p1_same), src, '')
    s_p1_same = set(zip(p1_same['j'], p1_same['i']))
    bad2 = set(zip(p2['j'], p2['i'])) - s_p1_same
    ck.expect('第二遍里第一遍不是 SAME 的对', len(bad2), 0, src, f'第二遍 {len(p2):,} 行')
    lines += [
        f'### judge_all_085_fixed.jsonl（`{src}`）', '',
        f'- {len(df):,} 行，(j, i, swapped) 无重复。第一遍（swapped=False）{len(p1):,} 行，(j, i) 集合和 triggers 的 '
        f'{len(s_trig):,} 对完全相等：多 {len(more)} 对 {first5(more)}，少 {len(less)} 对 {first5(less)}。',
        f'- 第二遍（swapped=True）{len(p2):,} 行 = 第一遍 status=ok 且 rule_label=SAME 的 {len(p1_same):,} 对；'
        f'第二遍里第一遍不是 SAME 的 {len(bad2)} 对。',
        f'- 第一遍 status 分布：' + '，'.join(f'{k} {v:,}' for k, v in p1['status'].value_counts().items())
        + '；第一遍 rule_label 分布（ok 行）：'
        + '，'.join(f'{k} {v:,}' for k, v in p1.loc[p1['status'] == 'ok', 'rule_label'].value_counts().items()) + '。', '']

    # 3. 用 full_error_rate 的 pair_state / item_state 重算
    ps = df.groupby(['j', 'i']).apply(pair_state).rename('state').reset_index()
    st = ps.groupby('j')['state'].apply(item_state).rename('state').reset_index()
    vc = st['state'].value_counts()
    ck.expect('题数', len(st), 66151, f'{src} + full_error_rate', '')
    ck.expect('删对（same）', int(vc.get('same', 0)), 28346, f'{src} + full_error_rate.pair_state/item_state', '66,151')
    ck.expect('删错（diff）', int(vc.get('diff', 0)), 37804, f'{src} + full_error_rate.pair_state/item_state', '66,151')
    ck.expect('判定失败（failed）', int(vc.get('failed', 0)), 1, f'{src} + full_error_rate.pair_state/item_state', '66,151')
    lines += [
        '### 用 full_error_rate.py 的 pair_state、item_state 重算', '',
        f'- 分母 {len(st):,} 道被删题：删对 {vc.get("same", 0):,}，删错 {vc.get("diff", 0):,}，判定失败 '
        f'{vc.get("failed", 0):,}（期望 28,346 / 37,804 / 1）。出自 `{src}`；pair_state / item_state 直接 import 自 '
        '`scripts/full_error_rate.py`（工作区版本，含 12-13 未提交的格式修改和 assert，逻辑未变）。',
        f'- 对的层面（分母 {len(ps):,} 对）：' + '，'.join(f'{k} {v:,}' for k, v in ps['state'].value_counts().items()) + '。', '']

    lab1 = p1.set_index(['j', 'i'])
    lab2 = p2.set_index(['j', 'i'])
    ps['J'] = trig.set_index(['j', 'i']).loc[list(zip(ps['j'], ps['i'])), 'J'].to_numpy()
    ps['p1_rule_label'] = lab1.loc[list(zip(ps['j'], ps['i'])), 'rule_label'].to_numpy()
    ps['p2_rule_label'] = [lab2.at[k, 'rule_label'] if k in lab2.index else None for k in zip(ps['j'], ps['i'])]
    ps.to_parquet('data/aplus/pair_state.parquet', index=False)
    st['n_triggers'] = cnt.loc[st['j']].to_numpy()
    st.to_parquet('data/aplus/item_state.parquet', index=False)

    # 4. trace10
    meta = pd.read_parquet(META, columns=['docs_row', 'raw_row', 'source', 'answer', 'problem']).set_index('docs_row')
    diff_j = np.sort(st.loc[st['state'] == 'diff', 'j'].to_numpy())
    pick = np.sort(np.random.default_rng(SEED).choice(diff_j, 10, replace=False))
    md = ['# trace10：从 37,804 道删错题里随机抽 10 道', '',
          f'抽法：删错题（`{src}` + full_error_rate 的 item_state = diff）的 j 按升序排，'
          f'`numpy.random.default_rng({SEED}).choice(diff_j, 10, replace=False)`，再按 j 排序。',
          'i、j 是 load_docs() 行号；raw_row 是 data/raw/numinamath15.parquet 行号（对齐见 data/aplus/docs_meta.parquet）。'
          '第一遍 = A 是 j、B 是 i。题面各取前 300 字。', '']
    for n, j in enumerate(pick, 1):
        sub = ps[ps['j'] == j].sort_values(['J', 'i'], ascending=[False, True])
        md += [f'## {n}. j = {j}（raw_row {meta.at[j, "raw_row"]}，source {meta.at[j, "source"]}，'
               f'{len(sub)} 个触发）', '',
               f'**j 的 answer**：`{meta.at[j, "answer"]}`', '',
               '**j 的题面（前 300 字）**', '', '```', str(meta.at[j, 'problem'])[:300], '```', '']
        for _, r in sub.iterrows():
            i = int(r['i'])
            row1 = lab1.loc[(j, i)]
            p2txt = f'；第二遍 rule_label {r["p2_rule_label"]}' if pd.notna(r['p2_rule_label']) else ''
            md += [f'### 触发题 i = {i}（raw_row {meta.at[i, "raw_row"]}，source {meta.at[i, "source"]}），J = {r["J"]:.4f}',
                   '',
                   f'- 第一遍 rule_label **{row1["rule_label"]}**（模型 label {row1["label"]}）{p2txt}',
                   f'- 第一遍 reason：{row1["reason"]}',
                   f'- i 的 answer：`{meta.at[i, "answer"]}`', '',
                   '**i 的题面（前 300 字）**', '', '```', str(meta.at[i, 'problem'])[:300], '```', '']
    with open(f'{RES}/trace10.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    lines += [f'### trace10', '',
              f'- 种子 {SEED}，从 {len(diff_j):,} 道删错题里抽 10 道，j = {", ".join(map(str, pick))}；'
              f'详细内容在 `{RES}/trace10.md`。']
    write_section('b_checks', '\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
