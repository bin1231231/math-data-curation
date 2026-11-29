import pandas as pd
from exact_dedup import normalize, group_exact
from collections import Counter


def mark_flags(groups, n):
    """
    输入：groups（group_exact 的输出），n（总行数）。
    输出：两个长度为 n 的列表 (has_dup, deleted)，元素是 0 或 1。
      has_dup[i] = 1：第 i 行所在的组不止 1 条（口径 b）
      deleted[i] = 1：第 i 行在 keep first 下被删（口径 a）
    例：groups = {'a': [0, 2, 3], 'b': [1]}, n = 4
        -> has_dup = [1, 0, 1, 1], deleted = [0, 0, 1, 1]
    """
    has_dup = [0] * n
    deleted = [0] * n
    for value in groups.values():
        if len(value) > 1:
            for i in value:
                has_dup[i] = 1
            for i in value[1:]:
                deleted[i] = 1
    return has_dup, deleted

def source_pairs(groups, sources):
    """
    输入：groups（group_exact 的输出）；sources（每一行的 source，列表，下标和 groups 里的位置对应）。
    输出：Counter，key 是 (留下那条的 source, 被删那条的 source)，value 是次数。
    例：groups = {'a': [0, 2, 3], 'b': [1], 'c': [4, 5]}
        sources = ['cn_k12', 'olympiads', 'olympiads', 'olympiads', 'amc_aime', 'aops_forum']
        -> Counter({('cn_k12', 'olympiads'): 2, ('amc_aime', 'aops_forum'): 1})
    """
    c = Counter()
    # 你来写（Counter 的用法：c[某个 key] += 1，key 不存在时从 0 开始加）
    for value in groups.values():
        if len(value) > 1:
            saved_source = sources[value[0]]
            for i in value[1:]:
                c[(saved_source,sources[i])] += 1
    return c

if __name__ == "__main__":
    has_dup, deleted = mark_flags({'a': [0, 2, 3], 'b': [1]}, 4)
    assert has_dup == [1, 0, 1, 1]
    assert deleted == [0, 0, 1, 1]
    assert source_pairs({'a': [0, 2, 3], 'b': [1], 'c': [4, 5]},['cn_k12', 'olympiads', 'olympiads', 'olympiads', 'amc_aime', 'aops_forum']) == Counter({('cn_k12', 'olympiads'): 2, ('amc_aime', 'aops_forum'): 1})
    print("mark_flags ok")
    df = pd.read_parquet('data/raw/numinamath15.parquet')
    # 1. 规范化 → 删掉规范化后为空的 → reset_index（照 exact_dedup.py 那几行）
    df['norm'] = df['problem'].map(normalize)
    norm_len = df["norm"].str.len()
    df = df[norm_len!=0].reset_index(drop=True)
    
    # 2. group_exact → mark_flags，把两个列表存成 df 的两列
    groups = group_exact(list(df['norm']))
    n = len(df)
    df['has_dup'],df['deleted'] = mark_flags(groups,n)

    # 3. 检查：用 assert 确认两列之和是 12075 和 23700
    assert df['has_dup'].sum() == 23700
    assert df['deleted'].sum() == 12075
    
    # 4. 按 source 出表：总数、deleted 之和、has_dup 之和、两个比例（%，保留 2 位），按 has_dup 比例从大到小排
    table_group_by_source = df.groupby('source')[['has_dup', 'deleted']].sum()
    table_group_by_source['total'] = df['source'].value_counts()
    table_group_by_source['del_rate'] = (table_group_by_source['deleted']/table_group_by_source['total']*100).round(2)
    table_group_by_source['dup_rate'] = (table_group_by_source['has_dup']/table_group_by_source['total']*100).round(2)
    table_group_by_source = table_group_by_source.sort_values('dup_rate', ascending=False)
    
    # 5. 打印这张表
    print(table_group_by_source)
    table_group_by_source.to_csv('results/exact_dedup_by_source.csv')
    
    c = source_pairs(groups,list(df['source']))
    assert sum(c.values()) == 12075
    print(c.most_common(10))