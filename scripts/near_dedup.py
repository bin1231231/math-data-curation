import hashlib
import random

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


# ---------- 第 2 步：MinHash 签名 ----------
# 下面 base_hash、make_params 是工具代码（Claude 给）；minhash_signature、estimate_jaccard 你来写

P = (1 << 61) - 1   # 一个很大的质数，打分结果对它取余


def base_hash(sh):
    """把一个 shingle（tuple）变成一个固定的 32 位整数（和 datasketch 默认一样用 sha1 取 32 位）。同一个 shingle 每次运行结果都一样。"""
    return int.from_bytes(hashlib.sha1(repr(sh).encode('utf-8')).digest()[:4], 'little')


def make_params(k, seed=0):
    """
    生成 k 组随机参数 (a, b)。每组就是一种打分规则：score = (a * base_hash(sh) + b) % P。
    seed 固定，规则就固定（和 11-29 抽样时的 random.seed(0) 一个道理）。
    """
    rng = random.Random(seed)
    return [(rng.randrange(1, P), rng.randrange(0, P)) for _ in range(k)]


def minhash_signature(shingle_set, params):
    """
    输入：一道题的 shingle 集合；params 是 make_params 给的 k 组 (a, b)。
    输出：长度 k 的列表。第 i 位 = 用第 i 组 (a, b) 给集合里每个 shingle 打分，取最低分。
    打分：score = (a * base_hash(sh) + b) % P
    """
    res = []
    hash_value = [base_hash(shingle) for shingle in shingle_set]
    for a, b in params:
        scores = []
        for value in hash_value:
            score = (a * value + b) % P
            scores.append(score)
        res.append(min(scores))
    return res


def estimate_jaccard(sig_a, sig_b):
    """
    输入：两个等长的签名。输出：相等的位数 / 总位数。
    """
    same_num = 0
    for x, y in zip(sig_a, sig_b):
        if x == y:
            same_num+=1
    return same_num/len(sig_a)

def keep_first_near(n, pairs, t):
    """
    输入：n 道题（编号 0 到 n-1）；pairs 是 (i, j, J) 的列表，i < j，J 是真实 Jaccard；t 是阈值。
    规则：从前往后看每道题 j，如果前面有一道「留下了的」题 i，和它 J >= t，就删掉 j；否则留下 j。
    输出：长度 n 的列表，第 j 个是 True 表示删掉。
    """
    res = [False] * n
    pairs = sorted(pairs,key=lambda x:x[0])
    for i, j, J in pairs:
        if J >= t:
            if not res[i]:
                res[j] = True
    return res

def keep_first_near_triggers(n, pairs, t):
    """
    规则和 keep_first_near 一样，另外记下每道被删的题是被哪些「留下的」题触发的。
    输出 (res, triggers)：
      res：和 keep_first_near 的输出完全一样
      triggers：dict，key 是被删的题 j，value 是 [(i, J), ...]：所有留下的、和 j 的 J >= t 的 i，按 J 从高到低排
    """
    res = [False] * n
    triggers = {}
    pairs = sorted(pairs,key=lambda x:x[0])
    for i, j, J in pairs:
        if J >= t:
            if not res[i]:
                res[j] = True
                if j in triggers:
                    triggers[j].append((i,J))
                else:
                    triggers[j] = [(i,J)]
    for key in triggers.keys():
        cur = triggers[key]
        triggers[key] = sorted(cur,key=lambda x:x[-1],reverse=True)
    return (res,triggers)
    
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

    # ---------- 第 2 步的测试 ----------
    assert minhash_signature({('x',), ('y',)}, [(1, 0)]) == [min(base_hash(('x',)), base_hash(('y',)))]
    assert estimate_jaccard([1, 2, 2, 1], [1, 4, 2, 2]) == 0.5   # 11-30 手算的例子
    params = make_params(128)
    sig_C = minhash_signature(shingles(C, 2), params)
    sig_D = minhash_signature(shingles(D, 2), params)
    assert len(sig_C) == 128
    assert estimate_jaccard(sig_C, sig_C) == 1.0
    est = estimate_jaccard(sig_C, sig_D)
    print('5 / 6 个红球：真实 J =', round(7 / 11, 3), ' 估计 =', round(est, 3))
    assert abs(est - 7 / 11) < 0.15
    sig_E = minhash_signature(shingles('completely different words appear in this sentence'.split(), 2), params)
    assert estimate_jaccard(sig_C, sig_E) < 0.1
    print('step 2 passed')
    # ---------- 第 3 步：删哪道 ----------
    chain = [(0, 1, 0.9), (1, 2, 0.9), (0, 2, 0.8)]          # A、B、C 那个例子
    assert keep_first_near(3, chain, 0.85) == [False, True, False]
    assert keep_first_near(3, chain, 0.75) == [False, True, True]
    assert keep_first_near(3, chain, 0.95) == [False, False, False]
    assert keep_first_near(2, [], 0.85) == [False, False]
    assert keep_first_near(2, [(0, 1, 0.85)], 0.85) == [False, True]                    # 正好等于阈值也删
    assert keep_first_near(4, [(2, 3, 0.9), (1, 2, 0.9)], 0.85) == [False, False, True, False]   # pairs 的顺序打乱也要对
    print('step 3 passed')
    assert keep_first_near_triggers(3, chain, 0.85) == ([False, True, False], {1: [(0, 0.9)]})
    assert keep_first_near_triggers(3, chain, 0.75) == ([False, True, True], {1: [(0, 0.9)], 2: [(0, 0.8)]})
    assert keep_first_near_triggers(4, [(1, 3, 0.97), (0, 3, 0.86)], 0.85) == ([False, False, False, True], {3: [(1, 0.97), (0, 0.86)]})
    assert keep_first_near_triggers(4, [(1, 3, 0.97), (0, 1, 0.9), (0, 3, 0.86)], 0.85) == ([False, True, False, True], {1: [(0, 0.9)], 3: [(0, 0.86)]})
    print('triggers passed')