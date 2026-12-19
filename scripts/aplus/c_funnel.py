"""
用途：C. 数字变式漏斗（只数，不定名单）。从 37,804 道删错题出发，一步加一个条件，每步报 VARIANT 对数、被删题 j 数、
      保留题 i 数，并按 j、i 的 source 各拆一张表。
输入：data/aplus/pair_state.parquet、item_state.parquet（b_checks.py）；data/aplus/docs_meta.parquet（align.py）
条件（逐步累加）：
  c1：被删题 j 删错（item_state = diff），且这一对第一遍 rule_label = VARIANT
  c2：j、i 的 answer 用 math-verify parse 都解析出恰好一个值
      - 裸 LaTeX 包一层 $ $（math-verify README：LaTeX 要在 $...$ 等环境里才提取）；已经有未转义的 $、\\boxed，
        或整体是 \\( \\) / \\[ \\] 的不再包
      - 状态：missing（answer 是 NaN）/ placeholder（''、proof、notfound）/ empty（parse 没有得到 sympy 对象）/
        multi（得到的是 ≥2 个元素的 FiniteSet、Tuple、Matrix）/ one（其余，含 Interval、Equality 等单个对象）
  c3：两个方向 verify(gold=j, pred=i)、verify(gold=i, pred=j) 都是 False（出错的单独计，不进 c3）
  c4：j、i 所在的精确重复组都不是答案冲突组（inspect_pairs.py 的 2,145 组口径，align.py 算的 in_conflict）
  c5：j、i 的 question_type 都不是 proof、MCQ；且两边 answer 都不像多个小问（规则见 multipart()）
输出：data/aplus/variant_pairs.parquet（c1 的每个 VARIANT 对一行，各步的中间结果和是否通过）
      data/aplus/sections/c_funnel.md
用法：python scripts/aplus/c_funnel.py [--procs 12]
"""
import argparse
import logging
import re
import time
from collections import Counter
from multiprocessing import Pool

import pandas as pd

from common import META, Checks, md_table, write_section

PLACEHOLDER = {'', 'proof', 'notfound'}
BAD_QTYPE = {'proof', 'MCQ'}
KINDS = ['整数', '分数', '有限小数', '含根号或π', '其他']


# ---------- 工作进程里跑的部分（math-verify 的超时用 signal，只能在进程主线程，所以用多进程） ----------

def wrap(a):
    s = a.strip()
    if re.search(r'(?<!\\)\$', s) or '\\boxed' in s or re.fullmatch(r'\\\((.*)\\\)|\\\[(.*)\\\]', s, re.S):
        return s
    return f'${s}$'


def kind_of(o, a):
    """答案类型：按 sympy 值（doit 之后）归类。百分数按数值归（110% → 11/10 → 分数）。"""
    from sympy import Basic, Pow, pi
    try:
        if not isinstance(o, Basic) or not o.is_number or o.free_symbols:
            return '其他'
        v = o.doit()
        if v.is_Integer:
            return '整数'
        if v.is_Rational:
            return '分数'
        if v.is_Float:
            return '有限小数'
        if v.has(pi) or any(p.exp.is_Rational and not p.exp.is_Integer for p in v.atoms(Pow)):
            return '含根号或π'
        return '其他'
    except Exception:
        return '其他'


def num_of(o):
    """不含变量的实数 → float（只用来数 verify 的容差问题），其余 None"""
    from sympy import Basic
    try:
        if isinstance(o, Basic) and o.is_number and not o.free_symbols:
            z = complex(o.doit().evalf(30))
            return z.real if z.imag == 0 else None
    except Exception:
        pass
    return None


_cache = {}


def analyze(a):
    """返回 (信息 dict, parse 结果)"""
    if not isinstance(a, str):              # NaN（pandas 会把 None 存成 NaN）
        a = None
    if a in _cache:
        return _cache[a]
    from sympy import FiniteSet, Tuple
    from sympy.matrices import MatrixBase
    from math_verify import parse
    info = {'status': '', 'container': '', 'n': 0, 'kind': '', 'value': '', 'num': None}
    parsed = []
    if a is None:
        info['status'] = 'missing'
    elif a.strip() in PLACEHOLDER:
        info['status'] = 'placeholder'
    else:
        parsed = parse(wrap(a))
        objs = [x for x in parsed if not isinstance(x, str)]
        if not objs:
            info['status'] = 'empty'
        else:
            o = objs[0]
            info['container'] = type(o).__name__
            info['value'] = str(o)[:200]
            if isinstance(o, (FiniteSet, Tuple, list, tuple)):
                n = len(o)
            elif isinstance(o, MatrixBase):
                n = o.rows * o.cols
            else:
                n = 1
            info['n'] = n
            if n >= 2:
                info['status'] = 'multi'
            else:
                info['status'] = 'one'
                inner = list(o)[0] if isinstance(o, (FiniteSet, Tuple, list, tuple)) and n == 1 else o
                info['kind'] = kind_of(inner, a)
                info['num'] = num_of(inner)
    _cache[a] = (info, parsed)
    return _cache[a]


def work(pair):
    from math_verify import verify
    ja, ia = pair
    (ij, pj), (ii, pi) = analyze(ja), analyze(ia)
    out = {f'j_{k}': v for k, v in ij.items()} | {f'i_{k}': v for k, v in ii.items()}
    out.update(eq_ji=None, eq_ij=None, verify_error='')
    if ij['status'] == 'one' and ii['status'] == 'one':
        for key, g, t in (('eq_ji', pj, pi), ('eq_ij', pi, pj)):
            try:
                out[key] = bool(verify(g, t, raise_on_error=True))
            except Exception as e:
                out['verify_error'] += f'{key}:{type(e).__name__} '
    return out


def init_worker():
    logging.disable(logging.CRITICAL)


# ---------- 多小问规则（主进程） ----------

TEXT = re.compile(r'\\(?:text|mathrm|textbf|textit|mbox|operatorname)\s*\{([^{}]*)\}')
SPACING = re.compile(r'\\[,!;: ]')                    # LaTeX 空白命令 \, \! \; \: \（反斜杠空格）
THOUSANDS = re.compile(r'(?<=\d),(?=\d{3}(?!\d))')
ENUM = re.compile(r'\(\s*(1|2|3|4|I|II|III|IV|i|ii|iii|iv|a|b|c|d)\s*\)|([①②③④⑤⑥⑦⑧⑨⑩])')


def top_level(s):
    """去掉 \\left \\right，返回括号（( [ { 任意配对，半开区间也算）外面的字符"""
    s = s.replace('\\left', '').replace('\\right', '').replace('\\{', '{').replace('\\}', '}')
    depth, out = 0, []
    for ch in s:
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return ''.join(out)


def multipart(a):
    """返回命中的规则列表（空列表 = 不像多个小问）。
    R1 顶层分号；R2 顶层逗号（先去掉千分位逗号：数字,三位数字 且后面不再跟数字）；
    R3 顶层 \\quad / \\qquad 或整词 and / or；R4 出现 ≥2 个不同的小问编号 (1)(2)…(I)(II)…(a)(b)… 或 ①②…。
    判断前：把 \\text{…}、\\mathrm{…} 这类包装去掉（保留里面的字）；去掉 LaTeX 空白命令 \\, \\! \\; \\: 和 ~
    （否则 `40\\,cm` 里的逗号、`95,\\!659` 的千分位会被当成逗号，`\\;` 会被当成分号）；去掉末尾的 , . ; 和空白。"""
    if not isinstance(a, str):
        return []
    s = a
    for _ in range(3):
        s = TEXT.sub(r' \1 ', s)
    s = SPACING.sub('', s).replace('~', ' ').strip().rstrip(',.;').strip()
    top = top_level(THOUSANDS.sub('', s))
    hits = []
    if ';' in top:
        hits.append('R1')
    if ',' in top:
        hits.append('R2')
    if re.search(r'\\q?quad', top) or re.search(r'\b(?:and|or)\b', top):
        hits.append('R3')
    labels = {m.group(1) or m.group(2) for m in ENUM.finditer(s)}
    if len(labels) >= 2:
        hits.append('R4')
    return hits


# ---------- 主流程 ----------

def step_counts(df):
    return len(df), df['j'].nunique(), df['i'].nunique()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=12)
    args = ap.parse_args()
    ck = Checks('c')
    t0 = time.time()

    ps = pd.read_parquet('data/aplus/pair_state.parquet')
    st = pd.read_parquet('data/aplus/item_state.parquet')
    meta = pd.read_parquet(META, columns=['docs_row', 'source', 'question_type', 'answer', 'in_conflict']).set_index('docs_row')
    diff_j = set(st.loc[st['state'] == 'diff', 'j'])
    ck.expect('删错题数', len(diff_j), 37804, 'data/aplus/item_state.parquet', '66,151')
    dp = ps[ps['j'].isin(diff_j)]

    # c1 及其拆分（按 j 看它所有触发对的第一遍 rule_label 组合）
    combo = dp.groupby('j')['p1_rule_label'].agg(lambda s: '+'.join(sorted(set(s))))
    combo_vc = combo.value_counts()
    v = dp[dp['p1_rule_label'] == 'VARIANT'].copy()
    for side in ('j', 'i'):
        m = meta.loc[v[side]]
        v[f'{side}_source'] = m['source'].to_numpy()
        v[f'{side}_qtype'] = m['question_type'].to_numpy()
        v[f'{side}_answer'] = m['answer'].to_numpy()
        v[f'{side}_in_conflict'] = m['in_conflict'].to_numpy()
    v = v.reset_index(drop=True)
    print(f'c1：{len(v):,} 对，开始 math-verify（{args.procs} 进程）', flush=True)

    t1 = time.time()
    with Pool(args.procs, initializer=init_worker) as pool:
        res = pool.map(work, list(zip(v['j_answer'], v['i_answer'])), chunksize=64)
    print(f'math-verify：{time.time() - t1:.0f} 秒', flush=True)
    v = pd.concat([v, pd.DataFrame(res)], axis=1)

    v['c1'] = True
    v['c2'] = (v['j_status'] == 'one') & (v['i_status'] == 'one')
    v['c3'] = v['c2'] & (v['eq_ji'] == False) & (v['eq_ij'] == False) & (v['verify_error'] == '')  # noqa: E712
    v['c4'] = v['c3'] & ~v['j_in_conflict'] & ~v['i_in_conflict']
    v['j_multipart'] = v['j_answer'].map(lambda a: ','.join(multipart(a)))
    v['i_multipart'] = v['i_answer'].map(lambda a: ','.join(multipart(a)))
    qt_ok = ~v['j_qtype'].isin(BAD_QTYPE) & ~v['i_qtype'].isin(BAD_QTYPE)
    mp_ok = (v['j_multipart'] == '') & (v['i_multipart'] == '')
    v['c5'] = v['c4'] & qt_ok & mp_ok
    v.to_parquet('data/aplus/variant_pairs.parquet', index=False)

    steps = ['c1', 'c2', 'c3', 'c4', 'c5']
    counts = {s: step_counts(v[v[s]]) for s in steps}
    desc = {
        'c1': '删错题里第一遍 rule_label = VARIANT 的对',
        'c2': '+ 两边 answer 都解析出恰好一个值',
        'c3': '+ 两个方向 verify 都判不相等',
        'c4': '+ 两边都不在答案冲突组',
        'c5': '+ 两边 question_type 不是 proof/MCQ，answer 不像多个小问',
    }
    L = ['## C. 数字变式漏斗（scripts/aplus/c_funnel.py）', '',
         '出发点：37,804 道删错题（`data/aplus/item_state.parquet`，即 judge_all_085_fixed.jsonl + full_error_rate 的 '
         'item_state = diff）。每一步都在上一步基础上再加一个条件；单位是 (j, i) 对（j = 被删题，i = 触发它的保留题）。'
         '逐对明细在 `data/aplus/variant_pairs.parquet`。', '',
         md_table(['步', '条件', 'VARIANT 对数', '被删题 j 数', '保留题 i 数（= 以保留题为中心的题组数）'],
                  [(s, desc[s], *counts[s]) for s in steps]), '']

    # c1 拆分
    only_v = int(combo_vc.get('VARIANT', 0))
    v_d = int(combo_vc.get('DIFFERENT+VARIANT', 0))
    with_same = int(sum(c for k, c in combo_vc.items() if 'VARIANT' in k and 'SAME' in k))
    no_v = int(sum(c for k, c in combo_vc.items() if 'VARIANT' not in k))
    ck.expect('c1 拆分加起来 = c1 的 j 数', only_v + v_d + with_same, counts['c1'][1], 'variant_pairs', '')
    L += ['### c1 拆分', '',
          f'按每道删错题所有触发对的第一遍 rule_label 组合分（分母 {len(diff_j):,} 道删错题）：', '',
          md_table(['第一遍 rule_label 组合', '题数'], [(k, int(c)) for k, c in combo_vc.items()]), '',
          f'- 有 VARIANT 的（= c1 的 j）：{only_v + v_d + with_same:,} 道 = 全是 VARIANT {only_v:,} + VARIANT 和 DIFFERENT 都有 '
          f'{v_d:,} + 含第一遍 SAME（第二遍没过）的 {with_same:,}。',
          f'- 没有 VARIANT 的：{no_v:,} 道（不进漏斗）。', '']

    # c2 明细
    c1 = v
    xt = pd.crosstab(c1['j_status'], c1['i_status'])
    multi = pd.concat([c1.loc[c1['j_status'] == 'multi', 'j_container'], c1.loc[c1['i_status'] == 'multi', 'i_container']])
    L += ['### c2 明细（分母：c1 的 {:,} 对）'.format(len(c1)), '',
          '行 = j 的解析状态，列 = i 的解析状态：', '',
          md_table(['j \\ i'] + list(xt.columns), [(r, *[int(x) for x in xt.loc[r]]) for r in xt.index]), '',
          f'- 解析为空（empty + placeholder + missing）的对：j 侧 {int(c1["j_status"].isin(["empty", "placeholder", "missing"]).sum()):,}，'
          f'i 侧 {int(c1["i_status"].isin(["empty", "placeholder", "missing"]).sum()):,}；'
          f'解析出多个值的对：j 侧 {int((c1["j_status"] == "multi").sum()):,}，i 侧 {int((c1["i_status"] == "multi").sum()):,}'
          f'（两侧可能重叠，所以不能相加）。',
          '- 多个值的容器类型（两侧合计，按次数）：' + '，'.join(f'{k} {v:,}' for k, v in Counter(multi).most_common()) + '。',
          '- 一个值的对象类型（两侧合计，前 12）：' + '，'.join(
              f'{k} {v:,}' for k, v in Counter(list(c1.loc[c1['j_status'] == 'one', 'j_container'])
                                              + list(c1.loc[c1['i_status'] == 'one', 'i_container'])).most_common(12)) + '。', '']

    # 二元组被解析成开区间的情况
    def paren2(a):
        return isinstance(a, str) and re.fullmatch(r'\s*(?:\\left)?\(\s*[^,()]+,\s*[^,()]+(?:\\right)?\)\s*', a) is not None
    iv = {s_: int(((v[s_]) & (((v['j_container'] == 'Interval') & v['j_answer'].map(paren2))
                               | ((v['i_container'] == 'Interval') & v['i_answer'].map(paren2)))).sum())
          for s_ in ['c2', 'c5']}
    tp = int(((v['j_status'] == 'multi') & (v['j_container'] == 'Tuple') & (v['j_n'] == 2)).sum())
    L += [f'- 注意：形如 `(a, b)` 的答案，math-verify 在 a < b 时解析成开区间（算「一个值」），a ≥ b 时解析成二元组 Tuple'
          f'（算「多个值」）；同是坐标，归类可能不同。c2 里任一侧是「圆括号二元、被解析成 Interval」的对：{iv["c2"]:,}，'
          f'c5 里：{iv["c5"]:,}；作对照，j 侧被解析成二元 Tuple、算多个值的对：{tp:,}。', '']

    # c3 明细
    c2 = v[v['c2']]
    both = int(((c2['eq_ji'] == True) & (c2['eq_ij'] == True)).sum())  # noqa: E712
    only_ji = int(((c2['eq_ji'] == True) & (c2['eq_ij'] == False)).sum())  # noqa: E712
    only_ij = int(((c2['eq_ji'] == False) & (c2['eq_ij'] == True)).sum())  # noqa: E712
    err = int((c2['verify_error'] != '').sum())
    eqb = c2[(c2['eq_ji'] == True) & (c2['eq_ij'] == True)]  # noqa: E712
    numd = eqb[eqb['j_num'].notna() & eqb['i_num'].notna() & (eqb['j_num'] != eqb['i_num'])]
    ex = '；'.join(f'`{a}` vs `{b}`' for a, b in numd[['j_answer', 'i_answer']].head(5).itertuples(index=False))
    L += [f'### c3 明细（分母：c2 的 {len(c2):,} 对）', '',
          f'- 两个方向都相等 {both:,}；只有 verify(gold=j, pred=i) 相等 {only_ji:,}；只有 verify(gold=i, pred=j) 相等 {only_ij:,}；'
          f'两个方向都不相等（= c3）{int(v["c3"].sum()):,}；verify 出错（超时等，不进 c3）{err:,}。',
          f'- 注意：verify 默认按 6 位小数比较（float_rounding=6）。两个方向都判相等的 {both:,} 对里，两边都能算出实数值、'
          f'但数值并不完全相等的有 {len(numd):,} 对（这些被 c3 去掉了；其中有真等价的写法差异，也有很小的数被四舍五入成一样的）。'
          f'前 5 个：{ex}。', '']

    # c4 明细
    c3 = v[v['c3']]
    L += [f'### c4 明细（分母：c3 的 {len(c3):,} 对）', '',
          f'- j 在答案冲突组 {int(c3["j_in_conflict"].sum()):,} 对，i 在答案冲突组 {int(c3["i_in_conflict"].sum()):,} 对，'
          f'两边都在 {int((c3["j_in_conflict"] & c3["i_in_conflict"]).sum()):,} 对。', '']

    # c5 明细
    c4 = v[v['c4']]
    qt_all = meta['question_type'].value_counts()
    qt_j, qt_i = c4['j_qtype'].value_counts(), c4['i_qtype'].value_counts()
    keys = list(qt_all.index)
    rule_rows = []
    for r in ['R1', 'R2', 'R3', 'R4']:
        rule_rows.append((r, int(c4['j_multipart'].str.contains(r).sum()), int(c4['i_multipart'].str.contains(r).sum()),
                          int((c4['j_multipart'].str.contains(r) | c4['i_multipart'].str.contains(r)).sum())))
    L += [f'### c5 明细（分母：c4 的 {len(c4):,} 对）', '',
          'question_type 全部取值（注意 `NaN` 是字面字符串 \'NaN\'，不是缺失值）：', '',
          md_table(['question_type', f'全部精确去重后的题（{len(meta):,}）', f'c4 的 j 侧（{len(c4):,} 对）',
                    f'c4 的 i 侧（{len(c4):,} 对）'],
                   [(repr(k), int(qt_all[k]), int(qt_j.get(k, 0)), int(qt_i.get(k, 0))) for k in keys]), '',
          f'- 因 question_type 去掉（任一侧是 proof 或 MCQ）：{int((~qt_ok & v["c4"]).sum()):,} 对。',
          f'- 因答案像多个小问去掉（任一侧命中任一规则）：{int((~mp_ok & v["c4"]).sum()):,} 对；'
          f'两个原因都有：{int((~qt_ok & ~mp_ok & v["c4"]).sum()):,} 对。', '',
          '多小问规则（`c_funnel.multipart`；先把 `\\text{…}`、`\\mathrm{…}` 等包装去掉，保留里面的字；'
          '「顶层」= 不在任何括号 ( ) [ ] { } 里，`\\left` `\\right` 忽略，半开区间也按括号算）：', '',
          '判断前还去掉 LaTeX 空白命令 `\\,` `\\!` `\\;` `\\:` 和 `~`，以及末尾的 `,` `.` `;`'
          '（否则 `40\\,\\text{cm}` 的逗号、`95,\\!659` 的千分位、末尾多余的逗号会被误判）。', '',
          '- R1：顶层有分号 `;`（如 `190;19`、`S=…;AC=…`）',
          '- R2：顶层有逗号（先去掉千分位逗号：数字后接逗号再接恰好三位数字，如 `1,200`、`3,060,000`；'
          '`1968,2010` 不算千分位）。坐标、区间里的逗号在括号里，不算',
          '- R3：顶层有 `\\quad` / `\\qquad`，或整词 and / or（如 `30 \\text{ and } 150`）',
          '- R4：出现 ≥2 个不同的小问编号 (1)(2)(3)(4)、(I)…(IV)、(i)…(iv)、(a)…(d) 或 ①…⑩；只出现一个（如选项 `(A)`）不算', '',
          md_table(['规则', 'j 侧命中对数', 'i 侧命中对数', '任一侧命中对数'], rule_rows), '']

    # source 表
    for side, name in (('j', '被删题 j'), ('i', '保留题 i')):
        tab = pd.DataFrame({s: v[v[s]].drop_duplicates(side)[f'{side}_source'].value_counts() for s in steps}).fillna(0).astype(int)
        tab = tab.sort_values('c1', ascending=False)
        L += [f'### 按 {name} 的 source 拆（每格 = 该步里不同的 {side} 的个数）', '',
              md_table([f'{side} 的 source'] + steps, [(k, *map(int, r)) for k, r in tab.iterrows()]
                       + [('合计', *[int(tab[s].sum()) for s in steps])]), '']
        for s in steps:
            ck.expect(f'{name} source 表 {s} 合计 = {s} 的 {side} 数', int(tab[s].sum()),
                      counts[s][1 if side == 'j' else 2], 'variant_pairs', '')

    # 答案类型
    L += ['### 答案类型分布（c3 之后各步，按对计，j 侧和 i 侧分开）', '',
          '归类（`c_funnel.kind_of`，对 math-verify 解析出的 sympy 值 doit 之后判断）：整数 = Integer；分数 = 非整数的 Rational'
          '（百分数按数值归，如 110% → 11/10）；有限小数 = Float（math-verify 把 `29.63`、`12.0` 解析成 Float）；'
          '含根号或 π = 含 π 或非整数次幂（√、∛）；其他 = 含变量的式子、等式、区间、对数 / 三角值等。', '']
    rows = []
    for s in ['c3', 'c4', 'c5']:
        d = v[v[s]]
        for side in ('j', 'i'):
            vc = d[f'{side}_kind'].value_counts()
            rows.append((s, side, len(d), *[int(vc.get(k, 0)) for k in KINDS]))
    L += [md_table(['步', '侧', '对数'] + KINDS, rows), '']
    pct = int(v[v['c3']]['j_answer'].fillna('').str.contains('%').sum() + v[v['c3']]['i_answer'].fillna('').str.contains('%').sum())
    L += [f'- c3 里 answer 含 % 的：两侧合计 {pct:,} 次。', '']

    mc = Counter(multi)
    ck.note('还未知', f'c2 的「多个值」把 ≥2 个元素的 Tuple / FiniteSet / Matrix 都算进去（c1 两侧合计 Tuple {mc.get("Tuple", 0):,}、'
                      f'FiniteSet {mc.get("FiniteSet", 0):,}、Matrix {mc.get("MutableDenseMatrix", 0):,} 次）；坐标、向量算不算「一个答案」要你定')
    ck.note('还未知', f'math-verify 把 a<b 的 (a, b) 解析成开区间（一个值）、a≥b 的解析成 Tuple（多个值）：'
                      f'c2 里任一侧是「圆括号二元、被解析成 Interval」的 {iv["c2"]:,} 对，c5 里 {iv["c5"]:,} 对')
    ck.note('还未知', f'verify 默认按 6 位小数比较：两个方向都判相等的 {both:,} 对里，有 {len(numd):,} 对两边数值其实不同'
                      f'（如 1/(2·3^49) vs 1/(2·3^59)、8 vs 8%），被 c3 去掉了')
    ck.note('还未知', f'verify 出错（超时等）{err:,} 对，没进 c3')
    ck.note('说明', 'question_type 里的 NaN 是字面字符串 \'NaN\'（全部 5,085 道），c5 只去掉 proof、MCQ，NaN 和 other 留着')
    write_section('c_funnel', '\n'.join(L))
    ck.note('说明', f'c_funnel.py 用时 {time.time() - t0:.0f} 秒')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
