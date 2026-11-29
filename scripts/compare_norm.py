import os
import random
import pandas as pd
from exact_dedup import normalize, group_exact


def extra_merged(groups_coarse, norm_fine):
    """
    输入：groups_coarse（粗写法下 group_exact 的结果）；norm_fine（细写法下每行的规范化文本，列表）。
    输出：列表，放粗写法下不止 1 条、而且组内 norm_fine 不止一种的组。
    例：groups_coarse = {'ab': [0, 1, 2], 'c': [3]}
        norm_fine = ['a b', 'ab', 'a b', 'c']
        -> [[0, 1, 2]]
    """
    result = []
    for value in groups_coarse.values():
        if len(value) > 1:
            temp = set()
            for i in value:
                temp.add(norm_fine[i])
            if len(temp) != 1:
                result.append(value)
    return result

def show_diff(a, b, width=40):
    """工具函数，直接用：打印两段文本第一个不同的位置前后的内容。"""
    k = len(os.path.commonprefix([a, b]))
    print('  A:', repr(a[max(0, k - width):k + width]))
    print('  B:', repr(b[max(0, k - width):k + width]))


if __name__ == "__main__":
    assert extra_merged({'ab': [0, 1, 2], 'c': [3]},['a b', 'ab', 'a b', 'c']) == [[0, 1, 2]]
    df = pd.read_parquet('data/raw/numinamath15.parquet')
    df['norm'] = df['problem'].map(normalize)
    df = df[df['norm'].str.len() != 0].reset_index(drop=True)
    norm_base = list(df['norm'])
    norm_collapse = list(df['problem'].map(lambda t: normalize(t, space='collapse')))
    norm_nonfkc = list(df['problem'].map(lambda t: normalize(t, nfkc=False)))
    groups_base = group_exact(norm_base)

    for name, norm_fine in [('collapse', norm_collapse), ('no_nfkc', norm_nonfkc)]:
        print(name, '删除数：', len(norm_fine) - len(group_exact(norm_fine)))
        extra = extra_merged(groups_base, norm_fine)
        print(name, '下会被拆开的组：', len(extra))
        random.seed(0)
        for value in random.sample(extra, min(3, len(extra))):
            fines = list(dict.fromkeys(norm_fine[i] for i in value))  # 去重，保持原来的顺序
            show_diff(fines[0], fines[1])
            print('-----')
            
    extra_nfkc = extra_merged(groups_base, norm_nonfkc)
    problems = list(df['problem'])
    risky = []
    for value in extra_nfkc:
        # 你来写：组里只要有一条原题（problems[i]）含 '²' 或 '₂'，就把这组 append 进 risky
        for i in value:
            if '²' in problems[i] or '₂' in problems[i]:
                risky.append(value)
                break
    print(len(risky))
    
    for value in risky:
        fines = list(dict.fromkeys(norm_nonfkc[i] for i in value))
        show_diff(fines[0], fines[1])
        print('-----')