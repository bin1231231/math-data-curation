"""
用途：D. 题组连边的统计（为定 family_id 做准备，不定稿）。在精确去重后的全部题（load_docs，884,139 道）上：
  1. 只用 data/near_pairs.parquet 的边（J ≥ 0.7）求连通分量
  2. 只用「遮数后完全相同」的边：按 docs/labeling_rules.md 的字面遮数规则，把题面里写出来的数遮成同一个符号，
     遮完完全相同的题连边
  3. 两种边合起来
  每种报：分量个数、大小分布（1、2、3–5、6–20、21–100、>100）、最大 5 个分量的大小和 source 构成；
  从最大的分量里随机抽 5 道（种子 20261219），各给前 200 字。
遮数规则（mask()）：
  - 文本：normalize(problem, space='collapse')（scripts/exact_dedup.py，NFKC + 小写 + 空白合并成一个空格）
  - 遮成同一个符号 U+E000（私用区字符，不会和题面里本来就有的 □ 混）
  - 「数」：\\sqrt{3}、\\sqrt[3]{5}、\\sqrt3、√3 这类根号里是数字的常数（整体算一个数）；阿拉伯数字（带小数点的算一个）；
    英文数词整词 zero…twenty、thirty…ninety、hundred、thousand、million、billion
  - 负号：紧挨在数前面的 - 或 −，如果它前面（跳过空格）是运算对象（字母、数字、已遮的数、) ] }、%、!、'），
    就是运算符，不动；否则（开头、( [ { , = 运算符之后等）是数自带的负号，和数一起遮
  - 运算符、没写出来的系数、其他文字都不动；遮完去掉所有空白再比（和精确去重的 norm 一样不看空白）
输出：data/aplus/components.parquet（docs_row、mask_group、comp_near、comp_mask、comp_union）
      data/aplus/sections/d_components.md
用法：python scripts/aplus/d_components.py [--procs 12]
"""
import argparse
import re
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import META, NEAR, SEED, Checks, clip, md_table, write_section

from exact_dedup import normalize

M = '\uE000'
WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
         'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen', 'twenty', 'thirty', 'forty',
         'fifty', 'sixty', 'seventy', 'eighty', 'ninety', 'hundred', 'thousand', 'million', 'billion']
NUMBER = re.compile(
    r'(?P<sign>[-−]\s*)?(?P<num>'
    r'\\sqrt\s*(?:\[\s*\d+\s*\])?\s*\{\s*\d+(?:\.\d+)?\s*\}'     # \sqrt{3}、\sqrt[3]{5}
    r'|\\sqrt\s*\d'                                              # \sqrt3
    r'|√\s*\d+(?:\.\d+)?'                                        # √3
    r'|\d+(?:\.\d+)?'                                            # 12、3.5
    r'|\b(?:' + '|'.join(WORDS) + r')\b)')
OPERAND_END = re.compile(r"[0-9a-z\uE000)\]}%!']")
BINS = [(1, 1, '1'), (2, 2, '2'), (3, 5, '3–5'), (6, 20, '6–20'), (21, 100, '21–100'), (101, 10 ** 9, '>100')]


def mask(text):
    s = normalize(text, space='collapse')
    out, last = [], 0
    for m in NUMBER.finditer(s):
        start = m.start()
        out.append(s[last:start])
        if m.group('sign'):
            before = ''.join(out).rstrip()
            if before and OPERAND_END.match(before[-1]):
                out.append(m.group('sign'))          # 运算符：保留
        out.append(M)
        last = m.end()
    out.append(s[last:])
    return ''.join(out).replace(' ', '')


def components(n, edges):
    if len(edges) == 0:
        return np.arange(n)
    a = np.asarray(edges)
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a[:, 0], a[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def describe(name, comp, meta, ck):
    sizes = np.bincount(comp)
    n_comp = len(sizes)
    rows = []
    for lo, hi, lab in BINS:
        sel = (sizes >= lo) & (sizes <= hi)
        rows.append((lab, int(sel.sum()), int(sizes[sel].sum())))
    ck.expect(f'{name}：各档题数之和 = 题数', sum(r[2] for r in rows), len(meta), 'components', '')
    order = np.argsort(-sizes, kind='stable')[:5]
    top = []
    for c in order:
        src = meta['source'].to_numpy()[comp == c]
        vc = pd.Series(src).value_counts()
        top.append((int(c), int(sizes[c]), '，'.join(f'{k} {v:,}' for k, v in vc.head(6).items())
                    + ('，…' if len(vc) > 6 else '')))
    big = order[0]
    members = np.flatnonzero(comp == big)
    pick = np.sort(np.random.default_rng(SEED).choice(members, min(5, len(members)), replace=False))
    sample = [(int(k), meta.at[k, 'source'], clip(meta.at[k, 'problem'].replace('\n', ' '), 200)) for k in pick]
    text = [f'### {name}', '',
            f'- 分量个数 {n_comp:,}（含只有 1 道题的；分母 {len(meta):,} 道精确去重后的题）。', '',
            md_table(['分量大小', '分量个数', '题数'], rows), '',
            '最大的 5 个分量：', '',
            md_table(['分量编号', '大小', 'source 构成（前 6）'], top), '',
            f'从最大的分量（编号 {int(big)}，{int(sizes[big]):,} 道）里随机抽 5 道（`default_rng({SEED}).choice`），各前 200 字：', '',
            md_table(['docs_row', 'source', '题面前 200 字'], sample), '']
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=12)
    args = ap.parse_args()
    ck = Checks('d')
    t0 = time.time()
    meta = pd.read_parquet(META, columns=['docs_row', 'source', 'problem']).set_index('docs_row')
    n = len(meta)
    ck.expect('题数', n, 884139, META, '')

    # 自检：labeling_rules.md 里的例子
    examples = [('2x', '3x', True), ('x^2', 'x^3', True), ('(4,5)', '(4,-5)', True), ('x=2', 'x=-2', True),
                ('3-i', '3+i', False), ('r-1', '3r-2', False), ('x/2', '2x', False), ('x+3', 'x-3', False),
                ('Eight adults', 'Ten adults', True), ('(\\sqrt{3}, 3, -2)', '(1, \\sqrt{3}, 2)', True),
                ('a weight of 5', 'a weight of 6', True), ('√3 + 1', '2 + 1', True)]
    for a, b, want in examples:
        ck.expect(f'遮数自检 {a!r} vs {b!r} 遮完相同', mask(a) == mask(b), want, 'd_components.mask', '')

    t1 = time.time()
    with Pool(args.procs) as pool:
        keys = pool.map(mask, meta['problem'].tolist(), chunksize=2000)
    print(f'遮数：{time.time() - t1:.0f} 秒', flush=True)
    key_s = pd.Series(keys)
    mask_group = key_s.groupby(key_s).ngroup().to_numpy()
    gsize = np.bincount(mask_group)
    in_multi = gsize[mask_group] >= 2
    order = np.lexsort((np.arange(n), mask_group))
    g_sorted = mask_group[order]
    same = g_sorted[1:] == g_sorted[:-1]
    mask_edges = np.stack([order[:-1][same], order[1:][same]], axis=1)       # 同组的相邻两道连边，够连通
    near = pd.read_parquet(NEAR)
    near_edges = near[['i', 'j']].to_numpy()
    ck.expect('near_pairs 里 J 都 ≥ 0.7', bool((near['J'] >= 0.7).all()), True, NEAR, f'{len(near):,} 对')

    comp_near = components(n, near_edges)
    comp_mask = components(n, mask_edges)
    comp_union = components(n, np.concatenate([near_edges, mask_edges]))
    pd.DataFrame({'docs_row': np.arange(n), 'mask_group': mask_group, 'comp_near': comp_near,
                  'comp_mask': comp_mask, 'comp_union': comp_union}).to_parquet('data/aplus/components.parquet', index=False)

    near_set = set(map(tuple, np.sort(near_edges, axis=1)))
    L = ['## D. 题组连边的统计（scripts/aplus/d_components.py）', '',
         f'在精确去重后的全部 {n:,} 道题（load_docs）上。分量编号和遮数组编号存在 `data/aplus/components.parquet`。', '',
         '遮数规则（`d_components.mask`，按 docs/labeling_rules.md 的字面规则）：在 `normalize(problem, space="collapse")` 上，'
         '把写出来的数遮成同一个符号（U+E000）。「数」= 根号里是数字的常数（`\\sqrt{3}`、`\\sqrt[3]{5}`、`\\sqrt3`、`√3`，'
         '整体算一个）、阿拉伯数字（带小数点算一个）、英文数词整词（zero…twenty、thirty…ninety、hundred、thousand、million、'
         'billion）。紧挨在数前面的负号：前面（跳过空格）是运算对象（字母、数字、已遮的数、`)` `]` `}` `%` `!` `\'`）时算运算符、'
         '不动，否则算数自带的负号一起遮。运算符、没写出来的系数、其他文字不动；遮完去掉空白再比。'
         f'规则文档里的例子（2x/3x、(4,5)/(4,-5)、3-i/3+i、r-1/3r-2、x/2/2x、Eight/Ten、√3 等 {len(examples)} 组）自检全部符合。', '',
         f'- 边：near_pairs {len(near_edges):,} 条（J ≥ 0.7，`{NEAR}`）；遮数后完全相同的组里有 ≥2 道题的 '
         f'{int((gsize >= 2).sum()):,} 组、{int(in_multi.sum()):,} 道题（组内相邻两道连边，共 {len(mask_edges):,} 条）。',
         f'- 遮数边和 near_pairs 重合的：{sum(tuple(sorted(e)) in near_set for e in mask_edges.tolist()):,} 条'
         f'（分母 {len(mask_edges):,} 条遮数边）。', '']
    L += describe('只用 near_pairs（J ≥ 0.7）', comp_near, meta, ck)
    L += describe('只用遮数后完全相同', comp_mask, meta, ck)
    L += describe('两种边合起来', comp_union, meta, ck)
    big_near = int(np.bincount(comp_near).max())
    ck.note('还未知', '遮数规则的边界（需要你定）：π、e 这类字母常数不遮；序数词（first、second…）不遮；'
                      '\\frac{1}{2} 遮成 \\frac{□}{□}，和 0.5 遮成的 □ 不同；代词 one（如 no one）会被当成数词遮掉')
    ck.note('还未知', f'只用 near_pairs 时最大分量 {big_near:,} 道，抽出的 5 道都是 cn_k12「复数对应的点在第几象限」选择题、'
                      '题面里的复数式子各不相同：J ≥ 0.7 的边会把同一种问法、不同的题连成一个分量')
    write_section('d_components', '\n'.join(L))
    ck.note('说明', f'd_components.py 用时 {time.time() - t0:.0f} 秒')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
