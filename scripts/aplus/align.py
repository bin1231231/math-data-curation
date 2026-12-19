"""
用途：把 load_docs() 的行号（triggers、judge_all 里的 i、j）对齐到 data/raw/numinamath15.parquet 的行号，
      顺带标出每道题是不是在精确去重的「同题答案冲突」组里（README 里 2,145 组的口径）。
做法：
  1. import scripts/inspect_pairs.py（当时数出 2,145 组的代码，模块级脚本，import 会整个跑一遍，输出吞掉），
     复用它的 norm_len（删空题前每行 norm 的长度）、groups（group_exact 的结果）、has_checkable、answers_conflict。
  2. 按 load_docs 同样的步骤：删掉 norm 为空的行 → group_exact → 每组取第一个 → 排序。
     docs 第 k 行 = 删空后第 keep[k] 行 = raw 第 raw_row[k] 行。
  3. 调 load_docs()，逐行比 problem、source、answer 是否和 raw 对应行完全相同（全部 ~86 万行都比）；
     再单独读一遍 raw 的 problem 列，按 raw_row 取出来再比一次；抽 5 道打出来。
  4. 重复组数（README 11,625）、答案冲突组数（README 2,145）对不上就停。
输出：data/aplus/docs_meta.parquet，每道精确去重后的题一行：
  docs_row（= load_docs 行号 = i、j）、raw_row（raw parquet 行号）、exact_group_size（精确重复组大小）、
  in_conflict（所在精确重复组是答案冲突组）、source、question_type、problem_type、answer、problem
用法：python scripts/aplus/align.py
"""
import contextlib
import io
import time

import numpy as np
import pandas as pd

from common import META, RAW, SEED, Checks, clip, md_table, write_section

from lsh_pairs import load_docs


def main():
    ck = Checks('align')
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        import inspect_pairs as ip
    print(f'import inspect_pairs：{time.time() - t0:.0f} 秒', flush=True)

    groups = list(ip.groups.values())               # 每组：删空后的行位置，升序
    n_dup = sum(len(v) > 1 for v in groups)
    conflict = {v[0]: (len(v) > 1 and ip.answers_conflict(v, ip.has_checkable, ip.answers)) for v in groups}
    n_conflict = sum(conflict.values())
    ck.expect('精确重复组数（组里不止 1 条）', n_dup, 11625, 'inspect_pairs.groups，口径同 README', '全部精确去重组')
    ck.expect('答案冲突组数', n_conflict, 2145, 'inspect_pairs.answers_conflict，口径同 README', f'{n_dup:,} 个精确重复组')

    keep = np.array(sorted(v[0] for v in groups))
    size = {v[0]: len(v) for v in groups}
    nonempty = np.flatnonzero(ip.norm_len.to_numpy() != 0)          # 删空后第 p 行 = raw 第 nonempty[p] 行
    raw_row = nonempty[keep]

    t1 = time.time()
    docs = load_docs()
    print(f'load_docs：{time.time() - t1:.0f} 秒，{len(docs):,} 行', flush=True)
    ck.expect('load_docs 行数 = 精确去重组数', len(docs), len(keep), 'load_docs() 与 inspect_pairs.groups', '')

    sub = ip.df.iloc[keep].reset_index(drop=True)                     # ip.df 是删空后的全列数据
    for col in ['problem', 'source', 'answer']:
        same = (docs[col].fillna('<NA>').to_numpy() == sub[col].fillna('<NA>').to_numpy())
        ck.expect(f'{col} 逐行一致（load_docs vs inspect_pairs 删空后的表）', int(same.sum()), len(docs),
                  'load_docs()、inspect_pairs.df', f'{len(docs):,} 道精确去重后的题')
    raw = pd.read_parquet(RAW, columns=['problem'])
    same = docs['problem'].to_numpy() == raw['problem'].to_numpy()[raw_row]
    ck.expect('problem 逐行一致（load_docs vs 重新读 raw 按 raw_row 取）', int(same.sum()), len(docs),
              RAW, f'{len(docs):,} 道精确去重后的题')

    meta = pd.DataFrame({
        'docs_row': np.arange(len(docs)), 'raw_row': raw_row,
        'exact_group_size': [size[p] for p in keep], 'in_conflict': [conflict[p] for p in keep],
        'source': sub['source'], 'question_type': sub['question_type'], 'problem_type': sub['problem_type'],
        'answer': sub['answer'], 'problem': sub['problem'],
    })
    meta.to_parquet(META, index=False)

    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(len(docs), 5, replace=False))
    rows = [(int(k), int(raw_row[k]), docs.at[k, 'source'], clip(docs.at[k, 'problem'], 60),
             clip(raw.at[raw_row[k], 'problem'], 60), docs.at[k, 'problem'] == raw.at[raw_row[k], 'problem'])
            for k in pick]
    n_conf_docs = int(meta['in_conflict'].sum())
    text = f"""### 编号对齐（scripts/aplus/align.py）

- 对齐方法：按 load_docs 同样的步骤（normalize → 删 norm 为空的行 → group_exact → 每组取第一个、排序），
  得到 load_docs 第 k 行对应 raw 第 raw_row[k] 行；对齐表存在 `{META}`。
- 全量比对：{len(docs):,} 道精确去重后的题，problem、source、answer 三列和 raw 对应行逐行完全一致（分母 {len(docs):,}）；
  另外重新读一遍 raw 的 problem 列、按 raw_row 取出来再比，也是 {len(docs):,} / {len(docs):,} 一致。
- 抽 5 道（种子 {SEED}，`numpy.random.default_rng(SEED).choice(N, 5, replace=False)`）：

{md_table(['docs_row（i/j）', 'raw_row', 'source', 'load_docs 题面前 60 字', 'raw 题面前 60 字', '完全相同'], rows)}

- 精确重复组（不止 1 条）{n_dup:,} 组，其中答案冲突组 {n_conflict:,} 组（出自 scripts/inspect_pairs.py 的
  answers_conflict / has_checkable，直接 import 复用；分母 {n_dup:,} 个精确重复组）。
- 精确去重后留下的题里，所在组是答案冲突组的：{n_conf_docs:,} 道（每个冲突组留 1 道，= 冲突组数；分母 {len(docs):,}）。
"""
    write_section('align', text)
    ck.note('说明', f'align.py 用时 {time.time() - t0:.0f} 秒')
    print(text)


if __name__ == '__main__':
    main()
