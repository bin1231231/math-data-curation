"""
A+ 第 1 步：按题组切分、锁定测试集、重叠检查。
12-19 由项目线程里的 Claude 写（v1.2，12-19 晚：遮数字索引不建 shingle 省内存；--train_list 复查有命中时退出码 1、空清单报错。切分结果和 v1 相同）（原定是你自己写的 5 段小逻辑之一，你要求改由 Claude 写；
你之后不看这份代码独立重写一遍，复算这里出的数）。

输入（Claude Code 第 1 步生成）：
  data/aplus/split_input_v1.parquet      变式题组里的全部题：pid, family_id, text
  data/aplus/families_v1.parquet         精确去重后全部 884,139 道：pid, family_id, text（只用来做遮数字检查）
  data/aplus/qualified_pairs_v1.parquet  合格变式对：j, i, family_id（其他列原样带进测试清单）
  data/raw/gsm8k_train.parquet           GSM8K 训练集（= 11 月 SFT 的全部数据）：question

做什么：
  1. 切分：变式题组的 family_id 去重、排序，用固定种子打乱，按这个顺序一个个看：
     有嫌疑 → 放训练；没嫌疑 → 先填满测试（N_TEST 个），再填满开发（N_DEV 个）；其余放训练。
     有嫌疑 = 这个题组里任何一道题满足其一：
       a. 遮数字后和「题组外」的某道题（884,139 道里任何一道）或 GSM8K 某道完全相同
       b. 和「题组外」的某道变式题组里的题、或 GSM8K 某道的 Jaccard ≥ T（T 比去重的 0.85 低：查泄漏宁可多报）
  2. 锁定：测试、开发的每个题组，用固定种子从它的合格对里抽一对 (j, i)。
  3. 最终检查（另一条代码路径重算，结果都应该是 0）：
       检查 1 同一个 family 出现在不止一份里
       检查 2 开发 / 测试的题和训练份的题、测试和开发之间：遮数字相同或 J ≥ T
       检查 3 开发 / 测试的题和 GSM8K：遮数字相同或 J ≥ T
     注意：这里的「训练份」是变式题组里分到训练的题；12-21 定好 U / V / 公共训练清单后，
     要用 --train_list 再查一次真正用来训练的题。

遮数字（docs/labeling_rules.md 的字面规则）：写出来的数（阿拉伯数字、英文数词、√3 这类根号常数）遮成 □；
  数自带的负号一起遮（前面紧挨的不是运算对象时，如 (4,-5)、x=-2）；运算符、没写出来的系数、其他文字不动；
  遮完去掉空白再比。

输出：
  data/aplus/split_v1.parquet           family_id, split, flagged, reason
  results/aplus/test_pairs_v1.csv        锁定的测试集（一题组一对）
  results/aplus/dev_pairs_v1.csv
  results/aplus/split_report_v1.md       所有数 + 测试清单的 sha256

用法（仓库根目录）：
  python scripts/aplus/split_check.py --selftest     先跑：遮数字规则 12 例 + 小数据全流程
  python scripts/aplus/split_check.py                正式
  python scripts/aplus/split_check.py --train_list data/aplus/xxx.parquet   12-21 复查（文件要有 pid, text 两列）
"""
import argparse
import hashlib
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 让下面能 import scripts/ 里的模块
from exact_dedup import normalize
from near_dedup import shingles, jaccard

N = 5                  # shingle 长度，和第一阶段一样
SEED = 20261219
N_TEST, N_DEV = 200, 40
T = 0.5                # 查泄漏的 Jaccard 阈值
MASK = '□'
GSM = '__gsm8k__'      # GSM8K 题在索引里的 family 名

NUM_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
             'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen',
             'nineteen', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety',
             'hundred', 'thousand', 'million', 'billion']
NUM_RE = re.compile(
    r'\\sqrt\[\d+\]\{\d+(?:\.\d+)?\}'        # \sqrt[3]{5}
    r'|\\sqrt\{\d+(?:\.\d+)?\}'              # \sqrt{3}
    r'|\\sqrt\s*\d+'                         # \sqrt3
    r'|√\s*\{\d+(?:\.\d+)?\}|√\s*\d+(?:\.\d+)?'   # √{3}、√3
    r'|\d+(?:\.\d+)?'                        # 12、3.5
    r'|\b(?:' + '|'.join(NUM_WORDS) + r')\b'  # 英文数词（normalize 后已是小写）
)
SIGN_RE = re.compile(r'-(?=\s*' + MASK + ')')
OPERAND = set(MASK + ")]}%!'")


def mask_numbers(text):
    """题面 → 遮数字后的字符串（规则见文件开头）"""
    s = NUM_RE.sub(MASK, normalize(str(text), space='collapse'))
    parts, last = [], 0
    for m in SIGN_RE.finditer(s):
        k = m.start() - 1
        while k >= 0 and s[k].isspace():
            k -= 1
        prev = s[k] if k >= 0 else ''
        if prev and (prev.isalnum() or prev in OPERAND):
            continue                      # 前面是运算对象：这个 - 是运算符，不动
        parts.append(s[last:m.start()])   # 数自带的负号：去掉，和数一起算成 □
        last = m.end()
    parts.append(s[last:])
    return re.sub(r'\s+', '', ''.join(parts))


def shingle_set(text):
    """和第一阶段一样：normalize（NFKC、小写、去空白）后按字符切 5-gram"""
    return frozenset(shingles(list(normalize(str(text))), N))


class Ref:
    """一批参照题（pid、family、遮数字串、shingle 集合），供查询"""
    def __init__(self, pids, fams, texts, need_shingles=True):
        self.pids = list(pids)
        self.fams = list(fams)
        # 只做遮数字查询时不建 shingle（12-19 review：884,139 道全建要多占约 20 GB 内存，结果不受影响）
        self.sh = [shingle_set(t) for t in texts] if need_shingles else []
        self.size = np.array([len(x) for x in self.sh])
        self.mask = {}
        for m, f, p in zip((mask_numbers(t) for t in texts), self.fams, self.pids):
            self.mask.setdefault(m, []).append((f, p))

    def jaccard_hits(self, a, t):
        """集合 a 和所有参照题里 J ≥ t 的：[(下标, J)]。J ≥ t 必须 min/max 大小 ≥ t，先按大小筛掉不可能的"""
        n = len(a)
        cand = np.nonzero((self.size >= t * n) & (self.size * t <= n))[0]
        out = []
        for k in cand:
            J = jaccard(a, self.sh[k])
            if J >= t:
                out.append((k, J))
        return out


def suspects(fam, rows, mask_ref, jac_ref, t):
    """题组 fam 的题（rows：pid, text）有没有嫌疑 → 理由列表（空 = 没嫌疑）"""
    reasons = []
    for pid, text in zip(rows['pid'], rows['text']):
        for f, p in mask_ref.mask.get(mask_numbers(text), []):
            if f != fam:
                reasons.append(f'mask:{pid}~{"gsm8k" if f == GSM else f}/{p}')
        for k, J in jac_ref.jaccard_hits(shingle_set(text), t):
            f = jac_ref.fams[k]
            if f != fam:
                reasons.append(f'jaccard:{pid}~{"gsm8k" if f == GSM else f}/{jac_ref.pids[k]}:{J:.3f}')
    return reasons


def order_families(fams, seed):
    """family_id 去重、排序后用固定种子打乱：输入行的顺序怎么变，结果都一样"""
    order = sorted(set(fams))
    random.Random(seed).shuffle(order)
    return order


def split(split_input, mask_ref, jac_ref, seed, n_test, n_dev, t, log=print):
    """返回 DataFrame：family_id, split, flagged, reason（只有看过的题组有 flagged / reason）"""
    groups = {f: g for f, g in split_input.groupby('family_id')}
    out, n_te, n_de, seen, flagged = [], 0, 0, 0, 0
    t0 = time.time()
    for f in order_families(split_input['family_id'], seed):
        if n_te < n_test or n_de < n_dev:
            seen += 1
            r = suspects(f, groups[f], mask_ref, jac_ref, t)
            if r:
                flagged += 1
                out.append((f, 'train', True, '; '.join(r[:5])))
            elif n_te < n_test:
                n_te += 1
                out.append((f, 'test', False, ''))
            else:
                n_de += 1
                out.append((f, 'dev', False, ''))
            if seen % 50 == 0:
                log(f'  看了 {seen} 个题组，有嫌疑 {flagged}，测试 {n_te}，开发 {n_de}，{time.time() - t0:.0f} 秒')
        else:
            out.append((f, 'train', None, ''))
    if n_te < n_test or n_de < n_dev:
        raise ValueError(f'干净的题组不够：测试 {n_te}/{n_test}，开发 {n_de}/{n_dev}')
    return pd.DataFrame(out, columns=['family_id', 'split', 'flagged', 'reason'])


def pick_pairs(pairs, fams, seed):
    """每个题组从合格对里固定抽一对：先按 (j, i) 排序，再用 seed 抽"""
    rng = random.Random(seed)
    rows = []
    for f in sorted(fams):
        g = pairs[pairs['family_id'] == f].sort_values(['j', 'i'])
        if len(g) == 0:
            raise ValueError(f'题组 {f} 没有合格对')
        rows.append(g.iloc[rng.randrange(len(g))])
    return pd.DataFrame(rows).reset_index(drop=True)


def check_pairs(query, ref, t):
    """最终检查用（和 split 里的 suspects 是两条代码路径）：query、ref 都有 pid、text。
    返回 query 和 ref 之间遮数字相同或 J ≥ t 的所有对：q_pid, r_pid, how, J"""
    r_mask = {}
    for m, p in zip((mask_numbers(x) for x in ref['text']), ref['pid']):
        r_mask.setdefault(m, []).append(p)
    r_sh = [shingle_set(x) for x in ref['text']]
    rows = []
    for qp, qt in zip(query['pid'], query['text']):
        for rp in r_mask.get(mask_numbers(qt), []):
            rows.append((qp, rp, 'mask', None))
        a = shingle_set(qt)
        for rp, b in zip(ref['pid'], r_sh):
            if min(len(a), len(b)) >= t * max(len(a), len(b)):
                J = jaccard(a, b)
                if J >= t:
                    rows.append((qp, rp, 'jaccard', J))
    return pd.DataFrame(rows, columns=['q_pid', 'r_pid', 'how', 'J'])


def final_checks(split_input, assign, gsm, t, train_list=None):
    """三种检查，返回 {名字: 命中的 DataFrame 或 family 列表}"""
    df = split_input.merge(assign[['family_id', 'split']], on='family_id', how='left')
    res = {}
    multi = df.groupby('family_id')['split'].nunique()
    res['检查 1 同一 family 跨份'] = sorted(multi[multi > 1].index)
    part = {s: df[df['split'] == s] for s in ['train', 'dev', 'test']}
    train = train_list if train_list is not None else part['train']
    res['检查 2 dev vs train'] = check_pairs(part['dev'], train, t)
    res['检查 2 test vs train'] = check_pairs(part['test'], train, t)
    res['检查 2 test vs dev'] = check_pairs(part['test'], part['dev'], t)
    res['检查 3 dev vs gsm8k'] = check_pairs(part['dev'], gsm, t)
    res['检查 3 test vs gsm8k'] = check_pairs(part['test'], gsm, t)
    return res


def n_hits(v):
    return len(v)


def recheck(si, assign, gsm, train_list, t):
    """12-21 复查：开发 / 测试对真正的训练清单。返回 {检查名: 命中数}（只列不为 0 的）。
    训练清单为空或缺列直接报错（12-19 GPT 复核指出：之前空清单也能「通过」，有泄漏也正常退出）"""
    if len(train_list) == 0:
        raise ValueError('训练清单是空的')
    if not {'pid', 'text'} <= set(train_list.columns):
        raise ValueError(f'训练清单要有 pid、text 两列，实际是 {list(train_list.columns)}')
    res = final_checks(si, assign, gsm, t, train_list=train_list)
    return res, {k: n_hits(v) for k, v in res.items() if n_hits(v)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------- 自检 ----------------

MASK_CASES = [   # (题面 a, 题面 b, 遮完是否相同)，来自 docs/labeling_rules.md 的例子
    ('Find 2x + 1', 'Find 3x + 1', True),
    ('Compute x^2', 'Compute x^3', True),
    ('The point (4,5)', 'The point (4,-5)', True),
    ('Let x=2', 'Let x=-2', True),
    ('Eight apples', 'Ten apples', True),
    (r'Simplify \sqrt{3}+1', r'Simplify \sqrt{5}+1', True),
    ('Simplify √3 + 1', 'Simplify √7 + 1', True),
    ('z = 3-i', 'z = 3+i', False),
    ('Solve r-1=0', 'Solve 3r-2=0', False),
    ('Compute x/2', 'Compute 2x', False),
    ('Solve 4x-3y=24', 'Solve 4x+7y=28', False),
    ('Find x+3', 'Find x-3', False),
]


def selftest():
    print('遮数字规则：')
    for a, b, want in MASK_CASES:
        got = mask_numbers(a) == mask_numbers(b)
        print(f'  {"通过" if got == want else "不通过"}  {a!r} / {b!r} → {mask_numbers(a)!r} / {mask_numbers(b)!r}')
        assert got == want
    texts = {
        # family: [(pid, text)]
        'A': [(1, 'Tom has 5 apples and buys 3 more. How many apples does he have?'),
              (2, 'Tom has 9 apples and buys 2 more. How many apples does he have?')],
        'B': [(3, 'Tom has 7 apples and buys 4 more. How many apples does he have?'),   # 和 A 同模板、family 不同：A、B 都该有嫌疑
              (4, 'Tom has 6 apples and buys 1 more. How many apples does he have?')],
        'C': [(5, 'Find the area of a circle with radius 2.'), (6, 'Find the area of a circle with radius 7.')],
        'D': [(7, 'A train travels 60 km in 1.5 hours. What is its average speed?'),
              (8, 'A train travels 90 km in 2.5 hours. What is its average speed?')],
        'E': [(9, 'Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?'),
              (10, 'Natalia sold clips to 36 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?')],   # 和 GSM8K 只差数：该有嫌疑
        'F': [(11, 'How many primes are less than 20?'), (12, 'How many primes are less than 50?')],
        'G': [(13, 'A rectangle has length 8 and width 3. Find its perimeter.'), (14, 'A rectangle has length 5 and width 4. Find its perimeter.')],
        'H': [(15, 'What is the remainder when 2^10 is divided by 7?'), (16, 'What is the remainder when 3^12 is divided by 5?')],
        'I': [(17, 'Compute 15% of 80.'), (18, 'Compute 25% of 60.')],
        'J': [(19, 'Solve for x: 2x + 3 = 11.'), (20, 'Solve for x: 5x + 2 = 17.')],
    }
    si = pd.DataFrame([(p, f, t) for f, lst in texts.items() for p, t in lst], columns=['pid', 'family_id', 'text'])
    allp = pd.concat([si, pd.DataFrame([(99, 'Z', 'An unrelated kept problem about triangles and angles.')],
                                       columns=['pid', 'family_id', 'text'])])
    gsm = pd.DataFrame({'pid': ['g1', 'g2'], 'text': [
        'Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?',
        'Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?']})
    pairs = pd.DataFrame([(lst[1][0], lst[0][0], f) for f, lst in texts.items()], columns=['j', 'i', 'family_id'])
    mask_ref = Ref(list(allp['pid']) + list(gsm['pid']), list(allp['family_id']) + [GSM] * len(gsm),
                   list(allp['text']) + list(gsm['text']))
    jac_ref = Ref(list(si['pid']) + list(gsm['pid']), list(si['family_id']) + [GSM] * len(gsm),
                  list(si['text']) + list(gsm['text']))
    print('\n小数据全流程（测试 3 个、开发 2 个）：')
    assign = split(si, mask_ref, jac_ref, seed=0, n_test=3, n_dev=2, t=T, log=lambda *_: None)
    print(assign.to_string())
    flagged = set(assign.loc[assign['flagged'] == True, 'family_id'])
    seen = set(assign.loc[assign['flagged'].notna(), 'family_id'])
    for f in ['A', 'B', 'E']:
        if f in seen:
            assert f in flagged, f'{f} 应该有嫌疑'
    assert not (flagged - {'A', 'B', 'E'}), f'不该有嫌疑的被标了：{flagged - {"A", "B", "E"}}'
    print('有嫌疑的（看过的题组里）：', sorted(flagged), '—— 应该只在 A、B、E 里')
    res = final_checks(si, assign, gsm, T)
    for k, v in res.items():
        print(f'  {k}：{n_hits(v)}')
        assert n_hits(v) == 0
    # 故意制造一次泄漏：把 B 改成测试，检查 2 必须报警
    bad = assign.copy()
    bad.loc[bad['family_id'] == 'B', 'split'] = 'test'
    bad.loc[bad['family_id'] == 'A', 'split'] = 'train'
    leak = final_checks(si, bad, gsm, T)['检查 2 test vs train']
    print('故意把 A 放训练、B 放测试，检查 2 报出：\n', leak.to_string())
    assert len(leak) > 0
    # 可复现：打乱行顺序、同一个 seed，切分一样
    again = split(si.sample(frac=1, random_state=1), mask_ref, jac_ref, seed=0, n_test=3, n_dev=2, t=T, log=lambda *_: None)
    same = assign.sort_values('family_id').reset_index(drop=True)[['family_id', 'split']].equals(
        again.sort_values('family_id').reset_index(drop=True)[['family_id', 'split']])
    print('打乱行顺序、同一个 seed 再分一次，结果相同：', same)
    assert same
    # --train_list 复查：干净的清单通过；混进一道测试题的改数字版本要报警；空清单要报错
    train_ok = si.merge(assign[assign['split'] == 'train'][['family_id']], on='family_id')[['pid', 'text']]
    _, bad_ok = recheck(si, assign, gsm, train_ok, T)
    test_pid = int(si.merge(assign[assign['split'] == 'test'][['family_id']], on='family_id')['pid'].iloc[0])
    test_text = si.loc[si['pid'] == test_pid, 'text'].iloc[0]
    leaky = pd.concat([train_ok, pd.DataFrame({'pid': [999], 'text': [re.sub(r'\d+', '42', test_text)]})])
    _, bad_leak = recheck(si, assign, gsm, leaky, T)
    print('复查：干净清单命中', bad_ok, '；混进测试题改数字版本后命中', bad_leak)
    assert not bad_ok and bad_leak
    try:
        recheck(si, assign, gsm, train_ok.iloc[0:0], T)
        raise AssertionError('空清单应该报错')
    except ValueError as e:
        print('复查：空清单报错 →', e)
    tp = pick_pairs(pairs, assign.loc[assign['split'] == 'test', 'family_id'], seed=0)
    print('测试对：\n', tp.to_string())
    print('\n自检全部通过')


# ---------------- 正式 ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--train_list', help='12-21 复查：真正用来训练的题（pid, text）')
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    t0 = time.time()
    si = pd.read_parquet('data/aplus/split_input_v1.parquet')
    fam_all = pd.read_parquet('data/aplus/families_v1.parquet', columns=['pid', 'family_id', 'text'])
    pairs = pd.read_parquet('data/aplus/qualified_pairs_v1.parquet')
    gsm = pd.read_parquet('data/raw/gsm8k_train.parquet')
    gsm = pd.DataFrame({'pid': [f'gsm{k}' for k in range(len(gsm))], 'text': gsm['question']})
    assert si['pid'].is_unique, 'split_input 的 pid 有重复'
    assert set(pairs['family_id']) <= set(si['family_id']), '有合格对的题组不在 split_input 里'
    print(f'变式题组 {si["family_id"].nunique()} 个、{len(si)} 道题；合格对 {len(pairs)}；GSM8K {len(gsm)} 道')

    if args.train_list:
        assign = pd.read_parquet('data/aplus/split_v1.parquet')
        tl = pd.read_parquet(args.train_list)
        print(f'训练清单 {len(tl)} 道（{args.train_list}）')
        res, bad = recheck(si, assign, gsm, tl, T)
        for k, v in res.items():
            print(f'{k}：{n_hits(v)}')
            if n_hits(v):
                print(v.to_string() if isinstance(v, pd.DataFrame) else v)
        if bad:
            print('\n复查没过：', bad)
            sys.exit(1)
        print('\n复查通过')
        return

    print('建索引（884,139 道的遮数字串；变式题组 + GSM8K 的 shingle）……')
    mask_ref = Ref(list(fam_all['pid']) + list(gsm['pid']), list(fam_all['family_id']) + [GSM] * len(gsm),
                   list(fam_all['text']) + list(gsm['text']), need_shingles=False)
    jac_ref = Ref(list(si['pid']) + list(gsm['pid']), list(si['family_id']) + [GSM] * len(gsm),
                  list(si['text']) + list(gsm['text']))
    print(f'  {time.time() - t0:.0f} 秒')

    assign = split(si, mask_ref, jac_ref, SEED, N_TEST, N_DEV, T)
    Path('data/aplus').mkdir(parents=True, exist_ok=True)
    Path('results/aplus').mkdir(parents=True, exist_ok=True)
    assign.to_parquet('data/aplus/split_v1.parquet', index=False)

    test_pairs = pick_pairs(pairs, assign.loc[assign['split'] == 'test', 'family_id'], SEED)
    dev_pairs = pick_pairs(pairs, assign.loc[assign['split'] == 'dev', 'family_id'], SEED + 1)
    test_pairs.to_csv('results/aplus/test_pairs_v1.csv', index=False)
    dev_pairs.to_csv('results/aplus/dev_pairs_v1.csv', index=False)

    print('最终检查……')
    res = final_checks(si, assign, gsm, T)

    seen = assign[assign['flagged'].notna()]
    n_fam = si.groupby('family_id').size()
    lines = [
        '# A+ 第 1 步：切分、锁定测试集、重叠检查（v1）', '',
        f'脚本 scripts/aplus/split_check.py；种子 {SEED}；Jaccard 阈值 T = {T}（shingle：normalize 后按字符 {N}-gram）；'
        f'测试 {N_TEST} 个题组、开发 {N_DEV} 个；用时 {time.time() - t0:.0f} 秒。', '',
        '## 切分',
        f'- 变式题组 {len(n_fam)} 个、{len(si)} 道题（data/aplus/split_input_v1.parquet）。',
        f'- 按打乱后的顺序看了 {len(seen)} 个题组，有嫌疑 {int(seen["flagged"].sum())} 个（放训练，分母 {len(seen)}），'
        f'其中遮数字命中的 {int(seen["reason"].str.contains("mask:").sum())} 个、Jaccard 命中的 {int(seen["reason"].str.contains("jaccard:").sum())} 个、'
        f'和 GSM8K 有关的 {int(seen["reason"].str.contains("gsm8k").sum())} 个（一个题组可能几种都有）。',
    ]
    for s in ['test', 'dev', 'train']:
        fs = assign.loc[assign['split'] == s, 'family_id']
        lines.append(f'- {s}：{len(fs)} 个题组、{int(n_fam[fs].sum())} 道题')
    lines += ['', '## 锁定',
              f'- results/aplus/test_pairs_v1.csv：{len(test_pairs)} 对，sha256 `{sha256("results/aplus/test_pairs_v1.csv")}`',
              f'- results/aplus/dev_pairs_v1.csv：{len(dev_pairs)} 对，sha256 `{sha256("results/aplus/dev_pairs_v1.csv")}`',
              '', '## 最终检查（应该都是 0）']
    for k, v in res.items():
        lines.append(f'- {k}：{n_hits(v)}')
    lines += ['', '## 有嫌疑的题组（前 30 个，理由最多列 5 条）', '', '| family_id | 理由 |', '|---|---|']
    for f, r in seen[seen['flagged'] == True][['family_id', 'reason']].head(30).itertuples(index=False):
        lines.append(f'| {f} | {r.replace("|", "/")} |')
    lines += ['', '## 局限',
              '- 测试、开发只从「题组外没有遮数字相同、也没有 J ≥ T 的题」的题组里选，会偏向模板不那么多的题组。',
              '- Jaccard 只和变式题组里的题、GSM8K 比；和其余 88 万道只比了遮数字。12-21 用 --train_list 和真正的训练清单再查一次。',
              '- 遮数字是字面规则：π、e 不遮，序数词不遮，\\frac{1}{2} 和 0.5 遮完不同。']
    Path('results/aplus/split_report_v1.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    bad = {k: n_hits(v) for k, v in res.items() if n_hits(v)}
    if bad:
        print('\n最终检查没过：', bad)
        sys.exit(1)


if __name__ == '__main__':
    main()
