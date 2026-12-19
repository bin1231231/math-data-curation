"""
用途：A+ 第 1 步（规则 v1）：在 c5 的基础上逐步加 c6–c9，建合格对表、题组表、切分输入；两道 bad case 核对；
      三种判法对照（只用已有的 100 道标注）。只建表、数数，不切分（切分是 split_check.py）。
输入：data/aplus/variant_pairs.parquet（c_funnel.py：c1–c5 和答案解析结果）
      data/aplus/docs_meta.parquet（align.py）、data/aplus/components.parquet（d_components.py）
      data/aplus/pair_state.parquet（b_checks.py）、data/triggers_085.parquet、data/near_pairs.parquet
      results/labels_085.csv、results/judge_085_v3.csv（100 道人工标注和当时的 judge 结果，只读）
条件 v1（在 c5 上逐步累加，每条单独报）：
  c6 ：j、i 的答案类型（c_funnel.kind_of）都是 整数 / 分数 / 有限小数
  c7a：去掉任一侧 answer 原文含 % 的
  c7b：去掉任一侧题面最后一句含 percent / percentage / %（不分大小写）的；最后一句的切法见 sentences()
  c8 ：去掉任一侧 source = metamath 的
  c9 ：留下 d_components.mask(j 题面) == mask(i 题面) 的（遮数后完全相同）
题组 v1：family_id = components.parquet 的 comp_union；变式题组 = 含至少一个 c9 合格对的 family
输出：data/aplus/funnel_v1.parquet            c1 的每一对一行：各条件单独是否满足（cond_*）、累加后是否通过（c1–c9）、在哪一步被去掉
      data/aplus/qualified_pairs_v1.parquet    c9 合格对
      data/aplus/families_v1.parquet           精确去重后 884,139 道，一行一道
      data/aplus/split_input_v1.parquet        变式题组里的题（pid, family_id, text）
      data/aplus/variant_families_v1.parquet   每个变式题组一行（大小、主要 source、合格对数），report1.py 用
      data/aplus/sections/step1_e.md、data/aplus/checks_e.json
用法：python scripts/aplus/e_qualify.py [--procs 12]
"""
import argparse
import multiprocessing as mp
import re
import time
from multiprocessing.connection import wait

import numpy as np
import pandas as pd

from common import META, SEED, TRIGGERS, NEAR, Checks, clip, md_table, write_section
from c_funnel import analyze, init_worker
from d_components import BINS, mask
from split_check import mask_numbers

from exact_dedup import normalize
from near_dedup import jaccard
from lsh_pairs import p_candidate, sh, signature

STEPS = ['c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7a', 'c7b', 'c8', 'c9']
DESC = {
    'c1': '删错题里第一遍 rule_label = VARIANT 的对',
    'c2': '+ 两边 answer 都解析出恰好一个值',
    'c3': '+ 两个方向 verify 都判不相等',
    'c4': '+ 两边都不在答案冲突组',
    'c5': '+ 不是 proof / MCQ，answer 不像多个小问',
    'c6': '+ 两边答案类型都是 整数 / 分数 / 有限小数',
    'c7a': '+ 两边 answer 原文都不含 %',
    'c7b': '+ 两边题面最后一句都不含 percent / percentage / %',
    'c8': '+ 两边 source 都不是 metamath',
    'c9': '+ 遮数后完全相同（d_components.mask）',
}
KEEP_KIND = ['整数', '分数', '有限小数']
KINDS = ['整数', '分数', '有限小数', '含根号或π', '其他']
PCT = re.compile(r'percent|%', re.I)                 # percentage 也含 percent
PER_CENT = re.compile(r'per\s+cent', re.I)
END = re.compile(r'[.?!。？！][\'"”’)\]$]*\s+')       # 句末标点（后面可跟引号、右括号、$）再接空白
ABBR = re.compile(r'(?:^|[^a-z.])(?:mr|mrs|ms|dr|prof|st|mt|jr|sr|vs|rs|approx|e\.g|i\.e)\.$', re.I)
BAD_CASES = [(2, 272054, 269724), (5, 649999, 580291)]   # (trace10 里的序号, j, i)
BLOCK = re.compile(r'\\begin\{|\[asy\]|\\hline')          # 表格、asy 代码块
THOUSANDS = re.compile(r'(?<=\d),(?=\d{3}(?!\d))')         # 千分位逗号（和 c_funnel 的口径一样）
SHOW = '□'
LIMIT = 20                                             # 每个答案判类型的时限（秒）                                             # 报告里把遮数符号 U+E000 显示成 □


def sentences(text):
    """按句末标点 . ? ! 。？！（后面接空白）切句；缩写 Mr. Mrs. Ms. Dr. Prof. St. Mt. Jr. Sr. vs. Rs. approx. e.g. i.e.
    后面的点不切。返回非空句子列表。"""
    s = str(text).strip()
    out, start = [], 0
    for m in END.finditer(s):
        if s[m.start()] == '.' and ABBR.search(s[:m.start() + 1]):
            continue
        out.append(s[start:m.end()].strip())
        start = m.end()
    out.append(s[start:].strip())
    return [x for x in out if x]


def last_sentence(text):
    ss = sentences(text)
    return ss[-1] if ss else ''


def last_question(text):
    """最后一个含 ? 的句子（只用于敏感性对照，不是 c7b 的口径）"""
    qs = [x for x in sentences(text) if '?' in x or '？' in x]
    return qs[-1] if qs else ''


def answer_kind(a):
    """全部答案的类型：解析出一个值 → kind_of 的五类；多个值 → 多个值；缺失 / 占位 / 解析为空 → none"""
    info, _ = analyze(a)
    if info['status'] == 'one':
        return info['kind']
    if info['status'] == 'multi':
        return '多个值'
    return 'none'


def _kind_worker(conn):
    init_worker()
    while True:
        a = conn.recv()
        if a is None:
            break
        try:
            conn.send(('ok', answer_kind(a)))
        except Exception as e:                       # 例：超过 4300 位的整数转字符串时 ValueError
            conn.send(('err', f'{type(e).__name__}: {str(e)[:80]}'))


def kinds_with_limit(items, procs, limit):
    """answer_kind 的多进程版，每个答案限时 limit 秒：sympy 遇到某些答案会在 C 代码里一直算（math-verify 的 signal 超时打断不了，
    第一次跑时有一个进程涨到 20 GB），超时就杀掉那个进程、这个答案记 none、换一个新进程接着做。
    判类型时抛异常的答案也记 none。每个进程一条 Pipe，杀掉一个不影响别的。
    返回 (结果列表, 超时的下标列表, {出错的下标: 异常})。"""
    ctx = mp.get_context('spawn')
    res, timeouts, errors, slots, nxt = [None] * len(items), [], {}, {}, 0
    t0 = time.time()

    def start():
        a, b = ctx.Pipe()
        p = ctx.Process(target=_kind_worker, args=(b,), daemon=True)
        p.start()
        b.close()
        slots[a] = [p, None, None]
        feed(a)

    def feed(c):
        nonlocal nxt
        if nxt < len(items):
            c.send(items[nxt])
            slots[c][1:] = [nxt, time.time()]
            nxt += 1
            if nxt % 20000 == 0:
                print(f'  答案类型：已发出 {nxt:,} / {len(items):,}，超时 {len(timeouts)}，{time.time() - t0:.0f} 秒', flush=True)
        else:
            c.send(None)
            p = slots.pop(c)[0]
            p.join()
            c.close()

    for _ in range(procs):
        start()
    while slots:
        for c in wait(list(slots), timeout=1):
            k = slots[c][1]
            try:
                status, val = c.recv()
            except EOFError:                         # 进程意外退出
                p = slots.pop(c)[0]
                p.join()
                c.close()
                errors[k], res[k] = f'进程退出，exitcode {p.exitcode}', 'none'
                print(f'  进程意外退出：{clip(items[k], 80)!r}', flush=True)
                start()
                continue
            if status == 'ok':
                res[k] = val
            else:
                errors[k], res[k] = val, 'none'
                print(f'  出错（记 none）：{clip(items[k], 60)!r} → {val}', flush=True)
            feed(c)
        now = time.time()
        for c in [c for c, s_ in slots.items() if now - s_[2] > limit]:
            p, k, _ = slots.pop(c)
            p.kill()
            p.join()
            c.close()
            timeouts.append(k)
            res[k] = 'none'
            print(f'  超时 {limit} 秒，杀掉进程：{clip(items[k], 80)!r}', flush=True)
            start()
    return res, timeouts, errors


def diff_ctx(a, b, w=35):
    """两个遮数后的串第一个不同的位置前后各 w 个字"""
    k = next((x for x in range(min(len(a), len(b))) if a[x] != b[x]), min(len(a), len(b)))
    lo = max(0, k - w)
    f = (lambda s: s[lo:k + w].replace('', SHOW))
    return f(a), f(b)


def has(series, rx):
    """逐个字符串用正则 search（不依赖 pandas 对编译过的正则的支持）"""
    return series.map(lambda x: bool(rx.search(str(x))))


def counts(d, fam):
    return (len(d), d['j'].nunique(), d['i'].nunique(), len(set(d['j']) | set(d['i'])), d[fam].nunique())


def pct_of(a, b):
    return f'{a / b:.1%}' if b else '—'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=12)
    args = ap.parse_args()
    ck = Checks('e')
    t0 = time.time()

    meta = pd.read_parquet(META, columns=['docs_row', 'source', 'question_type', 'answer', 'problem'])
    ck.expect('docs_meta 行数', len(meta), 884139, META, '')
    ck.expect('docs_meta 的 docs_row = 0..884138', bool((meta['docs_row'].to_numpy() == np.arange(len(meta))).all()), True, META, '')
    comp = pd.read_parquet('data/aplus/components.parquet')
    ck.expect('components 的 docs_row = 0..884138', bool((comp['docs_row'].to_numpy() == np.arange(len(meta))).all()),
              True, 'data/aplus/components.parquet', '')
    fam_of = comp['comp_union'].to_numpy().astype(np.int64)
    mgroup = comp['mask_group'].to_numpy()
    prob = meta['problem'].to_numpy()
    src = meta['source'].to_numpy()

    # ---------------- c1–c9 ----------------
    v = pd.read_parquet('data/aplus/variant_pairs.parquet')
    for s, want in zip(['c1', 'c5'], [(32818, 30451, 17377), (26097, 24296, 13676)]):
        d = v[v[s]]
        ck.expect(f'variant_pairs 的 {s}（对、j、i）', (len(d), d['j'].nunique(), d['i'].nunique()), want,
                  'data/aplus/variant_pairs.parquet', '第 0 步报过的数')
    v['family_id'] = fam_of[v['j']]
    ck.expect('c1 每一对的 j、i 在同一个 family', bool((fam_of[v['i']] == v['family_id']).all()), True,
              'components.parquet comp_union', f'{len(v):,} 对')
    v['j_problem'] = prob[v['j']]
    v['i_problem'] = prob[v['i']]
    v['j_last'] = v['j_problem'].map(last_sentence)
    v['i_last'] = v['i_problem'].map(last_sentence)
    v['j_mask'] = v['j_problem'].map(mask)
    v['i_mask'] = v['i_problem'].map(mask)
    v['mask_eq'] = v['j_mask'] == v['i_mask']
    ck.expect('重算的遮数相同 = components.parquet 里 mask_group 相同（c1 每一对）',
              bool((v['mask_eq'] == (mgroup[v['j']] == mgroup[v['i']])).all()), True, 'components.parquet mask_group', f'{len(v):,} 对')

    ans_pct = v['j_answer'].fillna('').str.contains('%', regex=False) | v['i_answer'].fillna('').str.contains('%', regex=False)
    last_pct = has(v['j_last'], PCT) | has(v['i_last'], PCT)
    cond = {
        'c1': pd.Series(True, index=v.index),
        'c2': (v['j_status'] == 'one') & (v['i_status'] == 'one'),
        'c3': (v['eq_ji'] == False) & (v['eq_ij'] == False) & (v['verify_error'] == ''),  # noqa: E712
        'c4': ~v['j_in_conflict'] & ~v['i_in_conflict'],
        'c5': ~v['j_qtype'].isin(['proof', 'MCQ']) & ~v['i_qtype'].isin(['proof', 'MCQ'])
              & (v['j_multipart'] == '') & (v['i_multipart'] == ''),
        'c6': v['j_kind'].isin(KEEP_KIND) & v['i_kind'].isin(KEEP_KIND),
        'c7a': ~ans_pct,
        'c7b': ~last_pct,
        'c8': (v['j_source'] != 'metamath') & (v['i_source'] != 'metamath'),
        'c9': v['mask_eq'],
    }
    prev = None
    for s in STEPS:
        v[f'cond_{s}'] = cond[s].astype(bool)
        new = cond[s] if prev is None else (v[prev] & cond[s])
        if s in ('c1', 'c2', 'c3', 'c4', 'c5'):
            ck.expect(f'重算的 {s} = variant_pairs 里存的 {s}', bool((new == v[s]).all()), True, 'variant_pairs.parquet', f'{len(v):,} 对')
        v[s] = new.astype(bool)
        prev = s
    v['removed_at'] = 'kept'
    for s in reversed(STEPS):
        v.loc[~v[s], 'removed_at'] = s
    cnt = {s: counts(v[v[s]], 'family_id') for s in STEPS}

    q = v[v['c9']]
    ck.expect('c9 合格对的 i 和 j 在同一个 family', bool((fam_of[q['i']] == q['family_id']).all()), True,
              'components.parquet comp_union', f'{len(q):,} 对')
    ck.expect('c9 合格对两边的 normalize 文本不同（遮数相同、原文不同 = 只有数不同）',
              bool((q['j_problem'].map(normalize) != q['i_problem'].map(normalize)).all()), True, 'exact_dedup.normalize', f'{len(q):,} 对')

    # ---------------- 全部 884,139 道的答案类型 ----------------
    t1 = time.time()
    uniq = sorted(set(a for a in meta['answer'] if isinstance(a, str)))
    kinds, to_idx, err_idx = kinds_with_limit(uniq, args.procs, LIMIT)
    kind_map = dict(zip(uniq, kinds))
    slow = [uniq[k] for k in sorted(to_idx)]
    errs = [(uniq[k], e) for k, e in sorted(err_idx.items())]
    meta['answer_kind'] = meta['answer'].map(lambda a: kind_map[a] if isinstance(a, str) else 'none')
    t_kind = time.time() - t1
    print(f'全部答案类型：{len(uniq):,} 个不同答案，{t_kind:.0f} 秒', flush=True)
    ak = meta['answer_kind'].to_numpy()
    n_slow = int(meta['answer'].isin(slow).sum())
    n_err = int(meta['answer'].isin([a for a, _ in errs]).sum())
    ck.note('说明', f'全部答案判类型时有 {len(slow)} 个不同答案（{n_slow} 道题）超过 {LIMIT} 秒、'
                    f'{len(errs)} 个不同答案（{n_err} 道题）出错，都记为 none')
    ck.expect('c9 合格对：families 表的 answer_kind = c_funnel 当时算的 kind（两边）',
              bool((ak[q['j'].to_numpy()] == q['j_kind'].to_numpy()).all() and (ak[q['i'].to_numpy()] == q['i_kind'].to_numpy()).all()), True,
              'variant_pairs.parquet j_kind/i_kind', f'{len(q):,} 对')

    # ---------------- 题组 v1 ----------------
    var_fams = np.array(sorted(set(q['family_id'])))
    size = np.bincount(fam_of)
    is_var = np.isin(fam_of, var_fams)
    fams = pd.DataFrame({'pid': meta['docs_row'], 'family_id': fam_of, 'source': meta['source'],
                         'question_type': meta['question_type'], 'answer': meta['answer'],
                         'answer_kind': meta['answer_kind'], 'is_variant_family': is_var, 'text': meta['problem']})
    split_input = fams.loc[is_var, ['pid', 'family_id', 'text']].reset_index(drop=True)
    ck.expect('split_input 题数 = 变式题组大小之和', len(split_input), int(size[var_fams].sum()), 'components.parquet', '')

    mem = fams.loc[is_var, ['family_id', 'source']]
    sc = mem.groupby(['family_id', 'source']).size().reset_index(name='n')
    main_src = sc.sort_values(['family_id', 'n', 'source'], ascending=[True, False, True]).drop_duplicates('family_id').set_index('family_id')
    npairs = q.groupby('family_id').size()
    vf = pd.DataFrame({'family_id': var_fams, 'size': size[var_fams]})
    vf['main_source'] = main_src.loc[var_fams, 'source'].to_numpy()
    vf['main_source_share'] = (main_src.loc[var_fams, 'n'].to_numpy() / vf['size']).round(4)
    vf['n_qualified_pairs'] = npairs.loc[var_fams].to_numpy()
    vf['bucket'] = vf['main_source'].where(vf['main_source'].isin(['orca_math', 'synthetic_math']), '其他')

    # ---------------- 写表 ----------------
    qp = pd.DataFrame({'j': q['j'], 'i': q['i'], 'family_id': q['family_id'], 'j_source': q['j_source'], 'i_source': q['i_source'],
                       'j_answer': q['j_answer'], 'i_answer': q['i_answer'], 'j_answer_kind': q['j_kind'],
                       'i_answer_kind': q['i_kind'], 'J': q['J']}).sort_values(['j', 'i']).reset_index(drop=True)
    qp.to_parquet('data/aplus/qualified_pairs_v1.parquet', index=False)
    fams.to_parquet('data/aplus/families_v1.parquet', index=False)
    split_input.to_parquet('data/aplus/split_input_v1.parquet', index=False)
    vf.to_parquet('data/aplus/variant_families_v1.parquet', index=False)
    keep_cols = ['j', 'i', 'J', 'family_id', 'j_source', 'i_source', 'j_answer', 'i_answer', 'j_kind', 'i_kind',
                 'j_last', 'i_last', 'mask_eq'] + [f'cond_{s}' for s in STEPS] + STEPS + ['removed_at']
    v[keep_cols].to_parquet('data/aplus/funnel_v1.parquet', index=False)

    # ================= 报告 =================
    L = ['## 一、c1–c9 漏斗（scripts/aplus/e_qualify.py）', '',
         '出发点：37,804 道删错题（`data/aplus/item_state.parquet` 的 state = diff）。c1–c5 是第 0 步的口径（`data/aplus/variant_pairs.parquet`，'
         '本脚本重算后逐对一致），c6–c9 是规则 v1。每一步在上一步基础上再加一个条件；单位是 (j, i) 对（j = 被删题，i = 触发它的保留题）。'
         '「题数」= 该步里 j 和 i 合起来不同的题；「题组数」= 该步的对所在的不同 family（family = `components.parquet` 的 comp_union；'
         f'已核对 c1 的 {len(v):,} 对 j、i 都在同一个 family，所以按 j 数和按 i 数一样）。逐对明细在 `data/aplus/funnel_v1.parquet`。', '',
         md_table(['步', '条件', '对数', 'j 数', 'i 数', '题数（j∪i）', '题组数', '这一步去掉的对'],
                  [(s, DESC[s], *cnt[s], (cnt[STEPS[k - 1]][0] - cnt[s][0]) if k else '—') for k, s in enumerate(STEPS)]), '',
         '分母：每一行的对数是上一行的子集；「这一步去掉的对」= 上一行对数 − 本行对数。', '']

    def src_table(metric, title):
        cols = {}
        for s in STEPS:
            d = v[v[s]]
            if metric == 'pairs':
                cols[s] = d['j_source'].value_counts()
            elif metric == 'j':
                cols[s] = d.drop_duplicates('j')['j_source'].value_counts()
            else:
                cols[s] = d.drop_duplicates(['family_id', 'j_source'])['j_source'].value_counts()
        tab = pd.DataFrame(cols).fillna(0).astype(int).sort_values('c1', ascending=False)
        total = [int(tab[s].sum()) for s in STEPS]
        return tab, [f'#### {title}', '', md_table(['j 的 source'] + STEPS, [(k, *map(int, r)) for k, r in tab.iterrows()]
                                                    + [('合计', *total)]), '']

    tab_j, part_j = src_table('j', '按 j 的 source 拆：j 数（每格 = 该步里不同的 j）')
    tab_p, part_p = src_table('pairs', '按 j 的 source 拆：对数')
    tab_f, part_f = src_table('fam', '按 j 的 source 拆：题组数（一个题组里的 j 来自几个 source 时，每个 source 各算一次，所以合计可能大于上表的题组数）')
    for s in STEPS:
        ck.expect(f'source 表 {s}：j 数合计', int(tab_j[s].sum()), cnt[s][1], 'funnel_v1.parquet', '')
        ck.expect(f'source 表 {s}：对数合计', int(tab_p[s].sum()), cnt[s][0], 'funnel_v1.parquet', '')
    L += ['### 按 j 的 source 拆', ''] + part_j + part_p + part_f

    # ---------------- 二、c6–c9 细节 ----------------
    c5, c6, c7a, c7b, c8 = (v[v[s]] for s in ['c5', 'c6', 'c7a', 'c7b', 'c8'])
    xt = pd.crosstab(c5['j_kind'], c5['i_kind']).reindex(index=KINDS, columns=KINDS, fill_value=0)
    L += ['## 二、c6–c9 每一步的细节', '',
          f'### c6 答案类型（分母：c5 的 {len(c5):,} 对）', '',
          '答案类型是第 0 步 `c_funnel.kind_of` 的分类（对 math-verify 解析出的值 doit 后判断：整数 = Integer；分数 = 非整数的 Rational，'
          '百分数按数值归，如 110% → 11/10；有限小数 = Float；含根号或π；其他 = 含变量、等式、区间、对数 / 三角值等）。'
          '坐标、向量在 c2 已经按「多个值」去掉；被解析成开区间的 (a, b) 归在「其他」，在这一步去掉。行 = j 的类型，列 = i 的类型：', '',
          md_table(['j \\ i'] + KINDS, [(r, *[int(x) for x in xt.loc[r]]) for r in KINDS]), '',
          f'- c6 留下 {len(c6):,} 对（两边都在 整数 / 分数 / 有限小数 里），去掉 {len(c5) - len(c6):,} 对。', '']

    jp, ip = (c6[f'{s}_answer'].fillna('').str.contains('%', regex=False) for s in ('j', 'i'))
    L += [f'### c7a answer 含 %（分母：c6 的 {len(c6):,} 对）', '',
          f'- 去掉 {len(c6) - len(c7a):,} 对：j 侧含 % {int(jp.sum()):,}，i 侧含 % {int(ip.sum()):,}，两侧都含 {int((jp & ip).sum()):,}。', '']

    jl, il = (has(c7a[f'{s}_last'], PCT) for s in ('j', 'i'))
    rm7b = c7a[jl | il]
    ex7b = rm7b.sample(min(5, len(rm7b)), random_state=SEED).sort_values(['j', 'i'])
    any_pct = has(c7b['j_problem'], PCT) | has(c7b['i_problem'], PCT)
    lq = c7b['j_problem'].map(last_question), c7b['i_problem'].map(last_question)
    extra_q = c7b[has(lq[0], PCT) | has(lq[1], PCT)]
    per_cent = c7b[has(c7b['j_last'], PER_CENT) | has(c7b['i_last'], PER_CENT)]
    is_block = (lambda x: '?' not in x and bool(BLOCK.search(x)))
    n_block = int(((jl & c7a['j_last'].map(is_block)) | (il & c7a['i_last'].map(is_block)))[jl | il].sum())
    L += [f'### c7b 最后一句问百分数（分母：c7a 的 {len(c7a):,} 对）', '',
          '「最后一句」的切法（`e_qualify.sentences`）：在原始题面上，按句末标点 `.` `?` `!` `。` `？` `！`（后面可以跟引号、右括号、`$`）'
          '再接空白的地方切句，取最后一句；缩写 Mr. Mrs. Ms. Dr. Prof. St. Mt. Jr. Sr. vs. Rs. approx. e.g. i.e. 后面的点不切'
          '（orca_math 里 `Rs. 500` 很常见）。匹配不分大小写的 `percent`（含 percentage、percents）或 `%`。', '',
          f'- 去掉 {len(rm7b):,} 对：j 侧最后一句命中 {int(jl.sum()):,}，i 侧命中 {int(il.sum()):,}，两侧都命中 {int((jl & il).sum()):,}。'
          f'其中命中的那句其实是题末的表格或 asy 代码（含 `\\begin{{`、`[asy]` 或 `\\hline`，且没有 ?）的：{n_block} 对'
          '（这类题问句在表格前面，表格是最后一「句」）。',
          '- 随机 5 个被去掉的对（`DataFrame.sample(random_state=20261219)`），两边的最后一句：', '',
          md_table(['j', 'i', 'j 的最后一句', 'i 的最后一句'],
                   [(int(r.j), int(r.i), clip(r.j_last, 150), clip(r.i_last, 150)) for r in ex7b.itertuples()]), '',
          f'- 对照（不改口径，只报数；分母 c7b 的 {len(c7b):,} 对）：',
          f'  - 题面别处（不在最后一句）出现 percent / % 而被保留的：{int(any_pct.sum()):,} 对（这是你说要保留的那类）。',
          f'  - 如果再查「最后一个含 ? 的句子」（问句后面还跟着别的句子时，最后一句不是问句），会多去掉：{len(extra_q):,} 对。',
          f'  - 最后一句写成 `per cent`（中间有空格、没被匹配到）的：{len(per_cent):,} 对。']
    if len(extra_q):
        exq = extra_q.sample(min(5, len(extra_q)), random_state=SEED).sort_values(['j', 'i'])
        L += ['', '  「最后一个含 ? 的句子」会多去掉的对（随机 5 个）：', '',
              md_table(['j', 'i', 'j 的最后一句', 'j 的最后一个问句'],
                       [(int(r.j), int(r.i), clip(r.j_last, 100), clip(last_question(r.j_problem), 120)) for r in exq.itertuples()])]
    L += ['']

    rm8 = c7b[~c7b['cond_c8']]
    c5_meta_j = int(v[v['c5'] & (v['j_source'] == 'metamath')]['j'].nunique())
    L += [f'### c8 metamath（分母：c7b 的 {len(c7b):,} 对）', '',
          f'- 去掉 {len(rm8):,} 对、{rm8["j"].nunique():,} 道 j：j 是 metamath {int((rm8["j_source"] == "metamath").sum()):,} 对，'
          f'i 是 metamath {int((rm8["i_source"] == "metamath").sum()):,} 对，两边都是 '
          f'{int(((rm8["j_source"] == "metamath") & (rm8["i_source"] == "metamath")).sum()):,} 对。',
          f'- 你说的「约 177 道」是 c5 时 j 为 metamath 的不同 j 数（{c5_meta_j:,}，第 0 步 source 表）；c6–c7b 先去掉了一部分，'
          f'所以到 c8 实际少 {rm8["j"].nunique():,} 道 j。', '']

    # c9 和两份遮数实现的一致性
    c8 = c8.copy()
    c8['mask_eq_split'] = [mask_numbers(a) == mask_numbers(b) for a, b in zip(c8['j_problem'], c8['i_problem'])]
    agree = c8['mask_eq'] == c8['mask_eq_split']
    dis = c8[~agree].sort_values(['j', 'i'])
    rm9 = c8[~c8['mask_eq']]
    ex9 = rm9.sample(min(5, len(rm9)), random_state=SEED).sort_values(['j', 'i'])

    def m2(t, th=False, dollar=False):
        t = THOUSANDS.sub('', t) if th else t
        return mask(t.replace('$', '') if dollar else t)
    sens9 = {k: sum(m2(a, **kw) == m2(b, **kw) for a, b in zip(rm9['j_problem'], rm9['i_problem']))
             for k, kw in [('th', dict(th=True)), ('dollar', dict(dollar=True)), ('both', dict(th=True, dollar=True))]}
    L += [f'### c9 遮数后完全相同（分母：c8 的 {len(c8):,} 对）', '',
          f'- 留下 {int(c8["mask_eq"].sum()):,} 对，去掉 {len(rm9):,} 对（{pct_of(len(rm9), len(c8))}）。遮数规则就是建题组用的 `d_components.mask`'
          '（第 0 步报告 D 节有完整描述）。',
          '- 随机 5 个被去掉的对，遮数后第一个不同的地方前后各 35 字（遮掉的数显示成 □，空白已去掉）：', '',
          md_table(['j', 'i', 'j 遮数后', 'i 遮数后'],
                   [(int(r.j), int(r.i), *diff_ctx(r.j_mask, r.i_mask)) for r in ex9.itertuples()]), '',
          f'- 对照（不改口径，只报数；分母是被 c9 去掉的 {len(rm9):,} 对）：字面规则下，写法差异也会让遮完不同。'
          f'两边先去掉千分位逗号（`1,200` → `1200`，否则算两个数）再遮数就相同的 {sens9["th"]:,} 对；先去掉 `$` 再遮数就相同的 '
          f'{sens9["dollar"]:,} 对；两样都去 {sens9["both"]:,} 对。其余的差异还包括单位写法（km/hr 和 km/h）、多一个词、末尾标点等，没有逐类统计。',
          f'- 另一份独立实现 `split_check.mask_numbers` 在 c8 的 {len(c8):,} 对上：和 `d_components.mask` 判得一致 '
          f'{int(agree.sum()):,} 对（{pct_of(int(agree.sum()), len(c8))}），不一致 {len(dis):,} 对'
          f'（d 判相同、split 判不同 {int((dis["mask_eq"] & ~dis["mask_eq_split"]).sum()):,}；'
          f'd 判不同、split 判相同 {int((~dis["mask_eq"] & dis["mask_eq_split"]).sum()):,}）。']
    if len(dis):
        rows = []
        for r in dis.head(10).itertuples():
            if r.mask_eq:
                a, b = diff_ctx(mask_numbers(r.j_problem), mask_numbers(r.i_problem))
                who = 'split_check'
            else:
                a, b = diff_ctx(r.j_mask, r.i_mask)
                who = 'd_components'
            rows.append((int(r.j), int(r.i), '相同' if r.mask_eq else '不同', '相同' if r.mask_eq_split else '不同', who, a, b))
        L += ['', '不一致的前 10 对（按 j、i 排序；后两列是判「不同」的那份实现遮完后第一个不同的地方）：', '',
              md_table(['j', 'i', 'd_components', 'split_check', '判不同的实现', 'j 遮数后', 'i 遮数后'], rows)]
    L += ['']
    ck.note('说明', f'两份遮数实现在 c8 的 {len(c8):,} 对上判得一致的比例 {pct_of(int(agree.sum()), len(c8))}（不一致 {len(dis):,} 对）；c9 用的是 d_components.mask')

    # ---------------- 三、bad case ----------------
    L += ['## 三、两道 bad case（trace10 第 2、5 道）', '']
    tr = pd.read_parquet(TRIGGERS)
    near = pd.read_parquet(NEAR)
    for k, j, i in BAD_CASES:
        row = v[(v['j'] == j) & (v['i'] == i)]
        ck.expect(f'bad case {k}：(j={j}, i={i}) 在 c1 里', len(row), 1, 'funnel_v1.parquet', '')
        r = row.iloc[0]
        L += [f'### trace10 第 {k} 道：j = {j}（{src[j]}）/ i = {i}（{src[i]}）', '',
              f'**j 的 answer**：`{meta.at[j, "answer"]}`；**i 的 answer**：`{meta.at[i, "answer"]}`', '',
              '**j 的完整题面**', '', '```', str(prob[j]), '```', '', '**i 的完整题面**', '', '```', str(prob[i]), '```', '']
        if k == 2:
            na, nb = normalize(prob[j]), normalize(prob[i])
            A, B = set(sh(na)), set(sh(nb))
            J = jaccard(A, B)
            J_tr = float(tr.loc[(tr['j'] == j) & (tr['i'] == i), 'J'].iloc[0])
            J_np = float(near.loc[(near['j'] == j) & (near['i'] == i), 'J'].iloc[0])
            ck.expect('bad case 2：重算的精确 J = triggers 里的 J', abs(J - J_tr) < 1e-12, True, TRIGGERS, '')
            ck.expect('bad case 2：triggers 的 J = near_pairs 的 J', J_tr == J_np, True, NEAR, '')
            ma, mb = signature(A), signature(B)
            est = float((ma.hashvalues == mb.hashvalues).mean())
            kpos = next((x for x in range(min(len(na), len(nb))) if na[x] != nb[x]), None)
            L += [f'**J 是精确值还是 MinHash 估计**：精确值。`scripts/lsh_pairs.py` 里 LSH 只用来召回候选（签名估计 ≥ 0.5 的才往下算），'
                  '存进 near_pairs 的 J 是 `jaccard(sh(texts[i]), sh_j)`，即真实 Jaccard；triggers 的 J 从 near_pairs 来。',
                  f'按同样的切法重算（`normalize` 默认参数：NFKC + 小写 + 去掉所有空白；按字符切 5-gram；`near_dedup.jaccard`）：'
                  f'j 的片段集合 {len(A):,} 个、i 的 {len(B):,} 个，交集 {len(A & B):,}，并集 {len(A | B):,}，J = {J:.6f}'
                  f'（triggers 里 {J_tr:.6f}，near_pairs 里 {J_np:.6f}；作对照，同一套 128 位 MinHash 签名的估计值是 {est:.4f}）。', '',
                  f'- j 有、i 没有的片段（{len(A - B)} 个）：' + ('无' if not A - B else '、'.join(f'`{"".join(x)}`' for x in sorted(A - B))),
                  f'- i 有、j 没有的片段（{len(B - A)} 个）：' + ('无' if not B - A else '、'.join(f'`{"".join(x)}`' for x in sorted(B - A))),
                  f'- 两边 normalize 后的文本长度 {len(na)} / {len(nb)}，第一个不同的位置 {kpos}：'
                  f'j `…{na[max(0, kpos - 30):kpos + 30]}…`，i `…{nb[max(0, kpos - 30):kpos + 30]}…`。'
                  '片段集合只记「出现过哪些 5 个字的片段」，不记位置和次数：两题只是把 8 和 x 换了位置，换过去的片段在另一题的别处都出现过，所以集合完全一样，J = 1。', '']
        rows = [(s, DESC[s], '是' if r[f'cond_{s}'] else '否', '是' if r[s] else '否') for s in STEPS]
        detail = (f'j_kind {r.j_kind or "—"}，i_kind {r.i_kind or "—"}；j 最后一句 `{clip(r.j_last, 120)}`；'
                  f'i 最后一句 `{clip(r.i_last, 120)}`；遮数后相同：{"是" if r.mask_eq else "否"}')
        L += [f'**在哪一步被去掉**：{r.removed_at}' + ('（一直留到 c9）' if r.removed_at == 'kept' else '') + '。各条件单独看是否满足，以及累加后是否还在：', '',
              md_table(['步', '条件', '这条单独满足', '累加后还在'], rows), '', f'- {detail}', '']
        ck.note('说明', f'bad case trace10 第 {k} 道 (j={j}, i={i}) 在 {r.removed_at} 被去掉')

    # ---------------- 四、三种判法对照 ----------------
    lab = pd.read_csv('results/labels_085.csv')
    ck.expect('labels_085.csv 行数', len(lab), 100, 'results/labels_085.csv', '')
    sub = tr[tr['j'].isin(lab['j'])]
    ntr = sub.groupby('j').size()
    ck.expect('labels 的 n_triggers = triggers 里的触发数', bool((lab['n_triggers'].to_numpy() == ntr.loc[lab['j']].to_numpy()).all()),
              True, TRIGGERS, '100 道')
    top = sub.sort_values(['j', 'J', 'i'], ascending=[True, False, True]).drop_duplicates('j').set_index('j')
    lab['i'] = top.loc[lab['j'], 'i'].to_numpy()
    lab['J'] = top.loc[lab['j'], 'J'].to_numpy()
    j3 = pd.read_csv('results/judge_085_v3.csv')
    j3p1 = j3[~j3['swapped']].set_index(['j', 'i'])
    ck.expect('judge_085_v3.csv 第一遍行数 = 100 道的触发对总数', len(j3p1), int(lab['n_triggers'].sum()), 'results/judge_085_v3.csv', '')
    ck.expect('每道题 J 最高的那一对（并列取 i 小的）都在 judge_085_v3.csv 第一遍里',
              int(sum(k in j3p1.index for k in zip(lab['j'], lab['i']))), 100, 'results/judge_085_v3.csv', '100 道')
    ps = pd.read_parquet('data/aplus/pair_state.parquet').set_index(['j', 'i'])
    lab['p1'] = ps.loc[list(zip(lab['j'], lab['i'])), 'p1_rule_label'].to_numpy()
    lab['v3'] = j3p1.loc[list(zip(lab['j'], lab['i'])), 'rule_label'].to_numpy()
    lab['m_same'] = [mask(prob[a]) == mask(prob[b]) for a, b in zip(lab['j'], lab['i'])]
    lab['n_diff'] = [normalize(prob[a]) != normalize(prob[b]) for a, b in zip(lab['j'], lab['i'])]
    truth = (lab['label'] == 'diff') & (lab['reason'] == 'number')
    preds = {'只用 judge 判 VARIANT': lab['p1'] == 'VARIANT',
             '只用遮数相同且数字不同': lab['m_same'] & lab['n_diff'],
             '两者都满足': (lab['p1'] == 'VARIANT') & lab['m_same'] & lab['n_diff']}
    segs = [('1–30（调过 prompt）', lab['order'] <= 30), ('31–100', lab['order'] > 30), ('全部 100', lab['order'] > 0)]
    rows, miss = [], []
    for sname, sm in segs:
        pos = int((truth & sm).sum())
        for pname, p in preds.items():
            keep = int((p & sm).sum())
            tp = int((p & truth & sm).sum())
            rows.append((sname, pname, keep, tp, f'{tp}/{keep} = {pct_of(tp, keep)}', f'{tp}/{pos} = {pct_of(tp, pos)}'))
    for pname, p in preds.items():
        fp = lab.loc[p & ~truth, 'order'].tolist()
        fn = lab.loc[~p & truth, 'order'].tolist()
        miss.append((pname, len(fp), ', '.join(map(str, fp)) or '—', len(fn), ', '.join(map(str, fn)) or '—'))
    n_v3_diff = int((lab['p1'] != lab['v3']).sum())
    L += ['## 四、三种判法对照（探索性，只用已有的 100 道标注，不新标）', '',
          f'`results/labels_085.csv` 的 100 道，每道取 J 最高的那一对（并列取 i 小的）。'
          f'人工 number 类 = label diff 且 reason number（1–30 有 {int((truth & (lab["order"] <= 30)).sum())} 道，'
          f'31–100 有 {int((truth & (lab["order"] > 30)).sum())} 道）；condition、number_condition、same 都算负类。', '',
          '- 「judge 判 VARIANT」用全量跑的第一遍 rule_label（`data/judge_all_085_fixed.jsonl`，经 `data/aplus/pair_state.parquet`），'
          f'就是漏斗 c1 用的那份。作对照：和调 prompt 时的 `judge_085_v3.csv` 第一遍 rule_label 比，100 对里不同的有 {n_v3_diff} 对。',
          '- 「遮数相同且数字不同」= `d_components.mask` 遮完相同，且两边 `normalize` 文本不同（精确去重后的两道题文本一定不同，'
          '所以遮完相同时不同的只能是数）。', '',
          md_table(['题号段', '判法', '保留数', '其中人工 number', 'precision（分母 = 保留数）', 'recall（分母 = 人工 number 数）'], rows), '',
          '各判法和人工 number 类不一致的题号（全部 100 道）：', '',
          md_table(['判法', '多留的（人工不是 number）', '题号', '漏掉的（人工是 number）', '题号'], miss), '',
          '注意：人工标注就是按遮数的字面规则标的（docs/labeling_rules.md），所以「只用遮数」那一行和标注之间有循环，'
          '不能当成遮数规则的独立准确率；1–30 是调 prompt 时看过的，judge 在这一段的数偏乐观。', '']

    # ---------------- 五、题组 v1 ----------------
    vs = vf['size'].to_numpy()
    p50, p95, p99 = np.percentile(vs, [50, 95, 99])
    brow = []
    for lo, hi, lab_ in BINS:
        sel = (vs >= lo) & (vs <= hi)
        brow.append((lab_, int(sel.sum()), int(vs[sel].sum())))
    mrow = vf.groupby('main_source').agg(n=('family_id', 'size'), probs=('size', 'sum'), pairs=('n_qualified_pairs', 'sum')).sort_values('n', ascending=False)
    top10 = vf.sort_values(['size', 'family_id'], ascending=[False, True]).head(10)
    rng = np.random.default_rng(SEED)
    sample_rows = []
    for r in top10.itertuples():
        members = np.flatnonzero(fam_of == r.family_id)
        comp_src = pd.Series(src[members]).value_counts()
        for p in np.sort(rng.choice(members, min(3, len(members)), replace=False)):
            sample_rows.append((int(r.family_id), int(r.size), int(r.n_qualified_pairs),
                                '，'.join(f'{a} {b}' for a, b in comp_src.head(3).items()), int(p), src[p],
                                clip(str(prob[p]).replace('\n', ' '), 150)))
    recall07 = p_candidate(0.7, 18, 7)
    L += ['## 五、题组 v1 和变式题组', '',
          'family_id = `data/aplus/components.parquet` 的 comp_union：near_pairs 的边（J ≥ 0.7）+ 遮数后完全相同的边，求连通分量'
          '（第 0 步 D 节）。它只用于防泄漏切分：同一个 family 里的题不自动算数字变式，V 组回补和测试集用的只是 c9 合格对。', '',
          f'- 断言：c9 的 {len(q):,} 个合格对，i 和 j 都在同一个 family —— 成立。',
          f'- 变式题组（含至少一个 c9 合格对的 family）：{len(vf):,} 个，共 {int(vs.sum()):,} 道题（分母：comp_union 的 '
          f'{len(size):,} 个 family、884,139 道题）。',
          f'- 大小（family 里全部的题，不只是合格对里的题）：P50 {p50:g}，P95 {p95:g}，P99 {p99:g}，最大 {int(vs.max()):,}'
          '（`numpy.percentile` 默认线性插值）。每个变式题组的合格对数：P50 '
          f'{np.percentile(vf["n_qualified_pairs"], 50):g}，最大 {int(vf["n_qualified_pairs"].max()):,}。', '',
          md_table(['大小', '变式题组数', '题数'], brow), '',
          '按主要 source 拆（主要 source = 题组里题数最多的 source，并列取字母序靠前的；分母 = 变式题组数）：', '',
          md_table(['主要 source', '变式题组数', '题数', 'c9 合格对数'], [(k, int(r.n), int(r.probs), int(r.pairs)) for k, r in mrow.iterrows()]
                   + [('合计', int(mrow['n'].sum()), int(mrow['probs'].sum()), int(mrow['pairs'].sum()))]), '',
          f'最大的 10 个变式题组，各随机抽 3 道（`default_rng({SEED})` 依次抽，前 150 字）：', '',
          md_table(['family_id', '大小', '合格对数', 'source 构成（前 3）', 'pid', 'source', '题面前 150 字'], sample_rows), '',
          f'- 召回的局限：near_pairs 是用 LSH（b = 18、r = 7）召回、再算精确 J 的；12-04 算过，J = 0.7 的一对被召回的概率约 {recall07:.1%}'
          '（`lsh_pairs.p_candidate(0.7, 18, 7)`），所以题组之间可能还有没连上的 J ≥ 0.7 的边。'
          '切分脚本对开发、测试会再和变式题组、GSM8K 做不经过 LSH 的精确 Jaccard 检查。', '']
    ck.expect('变式题组主要 source 表合计 = 变式题组数', int(mrow['n'].sum()), len(vf), 'variant_families_v1.parquet', '')

    # ---------------- 六、输出的表 ----------------
    kv = fams['answer_kind'].value_counts()
    L += ['## 六、输出的表（data/aplus/，不提交）', '',
          md_table(['文件', '行数', '列'], [
              ('qualified_pairs_v1.parquet', len(qp), ', '.join(qp.columns)),
              ('families_v1.parquet', len(fams), ', '.join(fams.columns)),
              ('split_input_v1.parquet', len(split_input), ', '.join(split_input.columns)),
              ('variant_families_v1.parquet', len(vf), ', '.join(vf.columns)),
              ('funnel_v1.parquet', len(v), '（c1 的每一对；各条件单独值 cond_*、累加值 c1–c9、removed_at）')]), '',
          '- qualified_pairs_v1：c9 合格对，按 (j, i) 排序。j、i = load_docs 行号；family_id = comp_union；j_answer_kind、i_answer_kind = '
          '`c_funnel.kind_of` 的类型（这里只会是 整数 / 分数 / 有限小数）；J = triggers 里的精确 Jaccard。',
          '- families_v1：pid = docs_row（load_docs 行号）；text = problem 原文；is_variant_family = 这个 family 含至少一个 c9 合格对；'
          'answer_kind：解析出一个值时是 kind_of 的五类，解析出多个值（≥2 个元素的 Tuple / FiniteSet / Matrix）时是「多个值」，'
          f'缺失、占位（proof、notfound、空串）、解析为空时是 none；判类型超过 {LIMIT} 秒的、出错的也记 none'
          f'（见下面两条）。全部 {len(fams):,} 道的分布：'
          + '，'.join(f'{k} {int(n):,}' for k, n in kv.items()) + f'（{len(uniq):,} 个不同答案，math-verify 用时 {t_kind:.0f} 秒）。',
          '- split_input_v1：变式题组里的全部题（不只是合格对里的题），给 split_check.py 用。',
          f'- 判类型超时、记 none 的答案（{len(slow)} 个不同答案、{n_slow} 道题）：' + ('无' if not slow else '；'.join(f'`{clip(a, 60)}`' for a in slow[:30])
                                                             + ('；…' if len(slow) > 30 else '')),
          f'- 判类型出错、记 none 的答案（{len(errs)} 个不同答案、{n_err} 道题）：' + ('无' if not errs else '；'.join(f'`{clip(a, 60)}`（{e}）' for a, e in errs[:10])
                                                             + ('；…' if len(errs) > 10 else '')), '']
    ck.note('还未知', f'c9 的字面遮数会把写法差异也算成「改了条件」：被 c9 去掉的 {len(rm9):,} 对里，去掉千分位逗号和 $ 后遮完相同的 '
                      f'{sens9["both"]:,} 对；要不要在遮数前统一这些写法要你定')
    ck.note('还未知', f'c7b 去掉的 {len(rm7b):,} 对里有 {n_block} 对命中的「最后一句」是题末的表格或 asy 代码，不是问句')
    ck.note('还未知', 'families_v1 的 answer_kind 里「多个值」这个取值是我加的（你只说了解析不了的标 none）；坐标、集合、矩阵目前都归「多个值」')
    ck.note('还未知', f'c7b「最后一句」是按句末标点切的操作定义；再查「最后一个含 ? 的句子」会多去掉 {len(extra_q):,} 对，'
                      f'写成 per cent 的 {len(per_cent):,} 对没被匹配到（只报数，没改口径）')
    write_section('step1_e', '\n'.join(L))
    ck.note('说明', f'e_qualify.py 用时 {time.time() - t0:.0f} 秒')
    print('\n'.join(L[:12]))
    print(f'用时 {time.time() - t0:.0f} 秒')


if __name__ == '__main__':
    main()
