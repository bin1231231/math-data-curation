import random
import math
import pandas as pd

def sample_deleted(deleted, k, seed=0):
    """
    输入：deleted 是被删的题的编号（可能有重复、顺序不定）；k 是抽几道；seed 是随机种子。
    输出：长度 k 的列表，不重复，顺序就是标注的顺序（随机）。
    要求：同样的编号集合（不管传进来是什么顺序）、同样的 k 和 seed，每次结果都一样。
    """
    rng = random.Random(seed)
    deleted = sorted(set(deleted))
    return rng.sample(deleted,k)

def wilson(k, n, z=1.96):
    """
    k 道删错，一共 n 道（只算 same + diff）。返回 95% 区间 (low, high)。p = k / n
    center = (p + z²/(2n)) / (1 + z²/n)
    half   = z / (1 + z²/n) * sqrt(p(1−p)/n + z²/(4n²))
    区间 = center ± half
    """
    p = k/n
    center = (p+z**2/(2*n))/(1+z**2/n)
    half = z/(1+z**2/n)*math.sqrt(p*(1-p)/n + z**2/(4*n**2))
    return center-half,center+half

if __name__ == '__main__':
    d = [5, 3, 9, 1, 7, 3]
    a = sample_deleted(d, 3, seed=0)
    assert len(a) == 3 and len(set(a)) == 3
    assert set(a) <= {1, 3, 5, 7, 9}
    assert sample_deleted(d, 3, seed=0) == a
    assert sample_deleted([7, 1, 9, 3, 5], 3, seed=0) == a
    assert sorted(sample_deleted(d, 5, seed=0)) == [1, 3, 5, 7, 9]
    print('sample passed')
    lo, hi = wilson(0, 30);  assert abs(lo - 0) < 1e-3 and abs(hi - 0.1135) < 1e-3
    lo, hi = wilson(9, 30);  assert abs(lo - 0.1666) < 1e-3 and abs(hi - 0.4788) < 1e-3
    lo, hi = wilson(30, 30); assert abs(lo - 0.8865) < 1e-3 and abs(hi - 1) < 1e-3
    print('wilson passed')

    df = pd.read_csv('results/labels_085.csv')
    df = df[df['label'].notna()]                 # 只看标过的
    for col in ['label', 'reason', 'note']:
        print(df[col].value_counts(dropna=False), '\n')
    # 下面你写：same、diff、unsure 各几道 → 删错率（分母只算 same + diff）→ Wilson 区间
    #           → 上下界：unsure 全算 diff 时、全算 same 时的删错率各是多少
    same_num = (df['label']=='same').sum()
    diff_num = (df['label']=='diff').sum()
    unsure_num = (df['label']=='unsure').sum()
    wrong_delete_rate = diff_num/(same_num+diff_num)
    lo, hi = wilson(diff_num, same_num+diff_num)
    print(f'删错率 {wrong_delete_rate:.1%}，95% 区间 [{lo:.1%}, {hi:.1%}]')
    wrong_delete_rate_all_diff = (diff_num+unsure_num)/(same_num+diff_num+unsure_num)
    wrong_delete_rate_all_same = diff_num/(same_num+diff_num+unsure_num)
    print(f'unsure全算diff删错率 {wrong_delete_rate_all_diff:.1%}')
    print(f'unsure全算same删错率 {wrong_delete_rate_all_same:.1%}')
    