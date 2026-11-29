def shingles(tokens, n):
    """
    输入：tokens 是一个列表（按词切用 text.split()，按字符切用 list(text)）；n 是片段长度。
    输出：集合，每个元素是连续 n 个 token 组成的 tuple。
    tokens 不到 n 个时：整段当成一个片段，返回 {tuple(tokens)}。
    """
    res = set()
    tokens_len = len(tokens)
    if tokens_len < n:
        return {tuple(tokens)}
    for i in range(tokens_len-n+1):
        res.add(tuple(tokens[i:i+n]))
    return res

def jaccard(a, b):
    """
    输入：两个集合。输出：交集大小 / 并集大小。
    """
    same = a & b
    all_ab = a | b
    return len(same)/len(all_ab)


if __name__ == "__main__":
    A = 'find the sum of x'.split()
    B = 'find the sum of y'.split()
    assert shingles(A, 2) == {('find', 'the'), ('the', 'sum'), ('sum', 'of'), ('of', 'x')}
    assert jaccard(shingles(A, 2), shingles(B, 2)) == 3 / 5

    C = 'a box has 5 red balls and 3 blue balls'.split()
    D = 'a box has 6 red balls and 3 blue balls'.split()
    assert len(shingles(C, 2)) == 9
    assert jaccard(shingles(C, 2), shingles(D, 2)) == 7 / 11
    assert shingles(['hi'], 2) == {('hi',)}
    assert len(shingles(list('abcd'), 3)) == 2   # 'abc'、'bcd'
    print('all passed')