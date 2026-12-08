import random
import math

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
