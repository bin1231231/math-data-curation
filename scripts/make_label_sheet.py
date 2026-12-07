"""
用途：t = 0.85 删错率标注用的材料。用你写的 sample_deleted 从被删的题里抽 100 道（seed=0）。
输入：data/triggers_085.parquet（j, i, J，见 near_triggers.py）、load_docs()
输出：
  data/label_085.md：按抽样顺序每道一节：序号、j 的 source / answer / 原题；
                     再按 J 从高到低列出每道触发题 i：J、source、answer、原题、和 j 规范化后不一样的地方
  results/labels_085.csv：order, j, n_triggers, label, reason, note（后三列留空，自己填）
    order：标注顺序（1 起），和 md 里的序号一致
    n_triggers：这道 j 有几道留下的题触发了它
「不一样的地方」：在 norm（去空白、小写，也就是算 Jaccard 用的那串）上做字符级 diff。
labels_085.csv 已存在时直接退出，不覆盖已填的标注。
用法：python scripts/make_label_sheet.py
"""
import difflib
import os
import sys

import pandas as pd

from lsh_pairs import load_docs
from error_rate import sample_deleted

K = 100
SEED = 0
TRIGGERS = 'data/triggers_085.parquet'
MD = 'data/label_085.md'
CSV = 'results/labels_085.csv'
CTX = 15          # 每处差异两边各带几个字符的上下文
MAX_DIFFS = 15    # 每对最多列几处差异


def norm_diffs(a, b):
    """a = j 的 norm，b = i 的 norm。返回 (差异总处数, 前 MAX_DIFFS 处的文字描述列表)。"""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    ops = [op for op in sm.get_opcodes() if op[0] != 'equal']
    lines = []
    for tag, a0, a1, b0, b1 in ops[:MAX_DIFFS]:
        left = a[max(0, a0 - CTX):a0]
        right = a[a1:a1 + CTX]
        lines.append(f'- 位置 {a0}：…{left}[j: "{a[a0:a1]}" → i: "{b[b0:b1]}"]{right}…')
    return len(ops), lines


def block(text):
    return f'````text\n{text}\n````'


def main():
    if os.path.exists(CSV):
        sys.exit(f'{CSV} 已存在，为避免覆盖已填的标注，先手动移走再跑')

    docs = load_docs()
    trig = pd.read_parquet(TRIGGERS)
    order = sample_deleted(trig['j'].tolist(), K, seed=SEED)
    assert len(order) == K and len(set(order)) == K

    by_j = {j: g.sort_values('J', ascending=False, kind='stable') for j, g in trig.groupby('j')}

    out = [f'# t = 0.85 删错率标注材料（抽 {K} 道，seed = {SEED}）\n',
           f'标注填在 {CSV}，序号对应 order 列。\n']
    rows = []
    for k, j in enumerate(order, 1):
        dj = docs.loc[j]
        g = by_j[j]
        rows.append({'order': k, 'j': j, 'n_triggers': len(g), 'label': '', 'reason': '', 'note': ''})

        out.append(f'---\n\n## {k}. j = {j}（{len(g)} 道触发题）\n')
        out.append(f'- source：{dj["source"]}')
        out.append(f'- answer：`{dj["answer"]}`\n')
        out.append(block(dj['problem']) + '\n')
        for _, r in g.iterrows():
            i = int(r['i'])
            di = docs.loc[i]
            n_ops, lines = norm_diffs(dj['norm'], di['norm'])
            out.append(f'### 触发题 i = {i}，J = {r["J"]:.4f}\n')
            out.append(f'- source：{di["source"]}')
            out.append(f'- answer：`{di["answer"]}`\n')
            out.append(block(di['problem']) + '\n')
            if n_ops == 0:
                out.append('规范化后不一样的地方：无（norm 完全相同）\n')
            else:
                more = f'，下面只列前 {MAX_DIFFS} 处' if n_ops > MAX_DIFFS else ''
                out.append(f'规范化后不一样的地方（共 {n_ops} 处{more}）：\n')
                out.extend(lines)
                out.append('')

    with open(MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')
    pd.DataFrame(rows, columns=['order', 'j', 'n_triggers', 'label', 'reason', 'note']).to_csv(CSV, index=False)

    nt = pd.Series([r['n_triggers'] for r in rows])
    print(f'抽了 {K} 道，触发题共 {nt.sum()} 道（1 个：{(nt == 1).sum()}，2 个：{(nt == 2).sum()}，3 个及以上：{(nt >= 3).sum()}）')
    print(f'已写入 {MD}、{CSV}')


if __name__ == '__main__':
    main()
