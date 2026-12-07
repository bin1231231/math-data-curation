import random

def sample_deleted(deleted, k, seed=0):
    """
    输入：deleted 是被删的题的编号（可能有重复、顺序不定）；k 是抽几道；seed 是随机种子。
    输出：长度 k 的列表，不重复，顺序就是标注的顺序（随机）。
    要求：同样的编号集合（不管传进来是什么顺序）、同样的 k 和 seed，每次结果都一样。
    """
    rng = random.Random(seed)
    deleted = sorted(set(deleted))
    return rng.sample(deleted,k)

if __name__ == '__main__':
    d = [5, 3, 9, 1, 7, 3]
    a = sample_deleted(d, 3, seed=0)
    assert len(a) == 3 and len(set(a)) == 3
    assert set(a) <= {1, 3, 5, 7, 9}
    assert sample_deleted(d, 3, seed=0) == a
    assert sample_deleted([7, 1, 9, 3, 5], 3, seed=0) == a
    assert sorted(sample_deleted(d, 5, seed=0)) == [1, 3, 5, 7, 9]
    print('sample passed')