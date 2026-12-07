"""
用途：阈值 t = 0.85 下，记下每道被近似去重删掉的题是被哪些「留下的」题触发的（用你写的 keep_first_near_triggers）。
输入：data/near_pairs.parquet（i, j, J：精确去重后第 i、j 道题，i < j，真实 J ≥ 0.7）
输出：data/triggers_085.parquet，三列
  j：被删的题（精确去重后的编号）
  i：触发它的、留下的题
  J：i 和 j 的真实 Jaccard（≥ 0.85）
  一道被删的题有几个触发就有几行；同一个 j 内按 J 从高到低排
用法：python scripts/near_triggers.py
"""
import pandas as pd

from lsh_pairs import load_docs
from near_dedup import keep_first_near_triggers

T = 0.85
EXPECTED_DELETED = 66151       # near_results.py 表 1，t = 0.85 的「近似去重删掉」
OUT = 'data/triggers_085.parquet'


def main():
    n = len(load_docs())
    pairs = list(pd.read_parquet('data/near_pairs.parquet').itertuples(index=False, name=None))
    print(f'精确去重后 {n} 道题，J ≥ 0.7 的对 {len(pairs)} 个')

    res, triggers = keep_first_near_triggers(n, pairs, T)
    deleted = sum(res)
    assert deleted == EXPECTED_DELETED, f'删掉 {deleted} 道，应为 {EXPECTED_DELETED}'
    assert len(triggers) == deleted, f'有触发记录的 {len(triggers)} 道，删掉的 {deleted} 道'
    print(f't = {T}：删掉 {deleted} 道，和表 1 一致')

    rows = [(j, i, J) for j, lst in triggers.items() for i, J in lst]
    out = pd.DataFrame(rows, columns=['j', 'i', 'J'])
    out = out.sort_values(['j', 'J'], ascending=[True, False], kind='stable').reset_index(drop=True)
    out.to_parquet(OUT, index=False)
    print(f'已写入 {OUT}：{len(out)} 行（j, i 对）')

    cnt = out.groupby('j').size()
    print('\n每道被删的题有几个触发：')
    print(f'  1 个      {(cnt == 1).sum():>7}')
    print(f'  2 个      {(cnt == 2).sum():>7}')
    print(f'  3 个及以上 {(cnt >= 3).sum():>7}')
    print(f'  合计      {len(cnt):>7}')


if __name__ == '__main__':
    main()
