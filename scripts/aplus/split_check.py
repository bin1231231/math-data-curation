"""
A+ 第 1 步：按题组切分、锁定测试集、重叠检查。
12-19 由项目线程里的 Claude 写（v1.2，12-19 晚：遮数字索引不建 shingle 省内存；--train_list 复查有命中时退出码 1、空清单报错。切分结果和 v1 相同）（原定是你自己写的 5 段小逻辑之一，你要求改由 Claude 写；
你之后不看这份代码独立重写一遍，复算这里出的数）。
v1.3（12-20，Claude Code 按任务 B 交接加的，只有防护和测试；切分、遮数字、三种检查的函数没动）：
  复查前先核 6 个锁定 / 输入文件的 sha256，再验分配表（每个题组恰好一个合法标签，不缺不多）和锁定清单
  （测试、开发的题组集合分别和两份 CSV 相同，题对在合格对里、两端都属于这个题组）；训练清单查空、缺字段、
  pid 和题面对不上、混进测试 / 开发题组的题。正式切分必须给一个还不存在的新目录 --out_dir：先在同级临时目录生成、
  最终检查全是 0 才整个改名发布，v1 的锁定文件任何模式都不覆盖。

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

输出（v1 锁定版本在下面四个位置，任何模式都不覆盖；新切分的四个文件同名，写进 --out_dir）：
  data/aplus/split_v1.parquet           family_id, split, flagged, reason
  results/aplus/test_pairs_v1.csv        锁定的测试集（一题组一对）
  results/aplus/dev_pairs_v1.csv
  results/aplus/split_report_v1.md       所有数 + 测试清单的 sha256

用法（仓库根目录）：
  python scripts/aplus/split_check.py --selftest     先跑：遮数字规则 12 例 + 小数据全流程 + 防护回归 7 例
  python scripts/aplus/split_check.py --verify_locked   只读：核 v1 锁定文件和输入（不跑相似度）
  python scripts/aplus/split_check.py --out_dir data/aplus/split_rerun   正式切分，只写进还不存在的新目录；不给 --out_dir 就拒绝
  python scripts/aplus/split_check.py --train_list data/aplus/xxx.parquet   12-21 复查，只读（文件要有 pid, text 两列；
                                                                          变式题组里的题 pid 用 load_docs 编号）
退出码：0 通过；1 复查 / 最终检查有命中；2 防护拒绝（输入校验值、分配表、锁定清单、训练清单、输出位置不对）
"""
import argparse
import hashlib
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections import namedtuple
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


# ---------------- 防护（v1.3，12-20 任务 B） ----------------

# v1 锁定对象和复查要读的输入：名字 → (路径, 记录的 sha256)。值抄自 docs/PROJECT_STATE.md「证据与版本」，不是当场算的：
# 两份 CSV 的值来自 v1 首次运行的切分报告；split_v1.parquet 和 v1 备份逐字节相同；
# split_input、qualified_pairs、gsm8k 是 12-19 只读核验时的快照值（没有更早的独立记录，只能发现「之后被改了」）。
LOCKED_V1 = {
    'split_v1': ('data/aplus/split_v1.parquet', '73e5dd17b5145bd1e3d4a987fb290ac529f123d06e14c4942bd8f24b1376357f'),
    'test_pairs': ('results/aplus/test_pairs_v1.csv', '0e08f3cf7e326a68518a7d41ff469677c30042824d6c91a5a8079ed9240aa384'),
    'dev_pairs': ('results/aplus/dev_pairs_v1.csv', '8784cfae44941cbd44e944b62fa3060a6897b6767bc567d66659214b2d99ef5b'),
    'split_input': ('data/aplus/split_input_v1.parquet', '5533a1ddba1157d001e8f53877af604a874d14cb793c9b7558d325920241e2de'),
    'qualified_pairs': ('data/aplus/qualified_pairs_v1.parquet', 'cb3a694f8b3f58a0d03e4f066f4b83e806f89316ba52f854960e1520c088ef47'),
    'gsm8k': ('data/raw/gsm8k_train.parquet', 'b3b60ce263eb3b593e96ce7f57eb0b03424f4f3de7a2816ea380116064f6048b'),
}
N_FAMILIES_V1 = 5584   # v1 变式题组数，split_input 和分配表都必须正好是这么多
# 正式切分的四个产物（文件名）；v1 版本就在下面四个位置，不覆盖
OUT_NAMES = {'split': 'split_v1.parquet', 'test_pairs': 'test_pairs_v1.csv',
             'dev_pairs': 'dev_pairs_v1.csv', 'report': 'split_report_v1.md'}
LOCKED_OUTPUTS = ['data/aplus/split_v1.parquet', 'results/aplus/test_pairs_v1.csv',
                  'results/aplus/dev_pairs_v1.csv', 'results/aplus/split_report_v1.md']
LABELS = ('train', 'dev', 'test')
CHECK0 = '检查 0 训练清单里有测试 / 开发题组的题'

Locked = namedtuple('Locked', 'si assign test_pairs dev_pairs pairs gsm')


class GuardError(ValueError):
    """防护没过：拒绝往下做（命令行退出码 2）"""


def _py(x):
    """numpy 数转成普通数，报错信息好读"""
    return x.item() if isinstance(x, np.generic) else x


def _few(xs, k=5):
    """报错时列前几个：排序（混类型也能排）"""
    return [_py(x) for x in sorted(xs, key=str)[:k]]


def check_sha(files):
    """files：{名字: (路径, 记录的 sha256)}。缺文件或对不上 → GuardError，一次列出全部"""
    errs = []
    for name, (path, want) in files.items():
        if not Path(path).is_file():
            errs.append(f'{name}：{path} 不存在')
            continue
        got = sha256(path)
        if got != want:
            errs.append(f'{name}：{path} 现在是 {got[:12]}…，记录是 {want[:12]}…')
    if errs:
        raise GuardError('关键文件校验值不对，不往下查：\n  ' + '\n  '.join(errs))


def validate_locked(lk, n_families, n_test, n_dev):
    """复查前验分配表和两份锁定清单。只数数量看不出等量换组，所以每份都比题组集合。
    问题一次列全，有任何一条 → GuardError"""
    need = [('split_input', lk.si, {'pid', 'family_id', 'text'}), ('分配表', lk.assign, {'family_id', 'split'}),
            ('合格对', lk.pairs, {'j', 'i', 'family_id'}), ('测试清单', lk.test_pairs, {'j', 'i', 'family_id'}),
            ('开发清单', lk.dev_pairs, {'j', 'i', 'family_id'})]
    errs = [f'{name} 缺列 {sorted(cols - set(df.columns))}' for name, df, cols in need if not cols <= set(df.columns)]
    if errs:
        raise GuardError('分配表 / 锁定清单校验没过，不往下查：\n  ' + '\n  '.join(errs))
    si, assign = lk.si, lk.assign
    if not si['pid'].is_unique:
        errs.append('split_input 的 pid 有重复')
    fams = set(si['family_id'])
    if len(fams) != n_families:
        errs.append(f'split_input 有 {len(fams)} 个题组，应为 {n_families}')
    # 分配表：每个题组恰好一行、一个合法标签，不缺不多
    dup = set(assign.loc[assign['family_id'].duplicated(), 'family_id'])
    if dup:
        errs.append(f'分配表有 {len(dup)} 个题组重复出现，如 {_few(dup)}')
    bad = assign[~assign['split'].isin(LABELS)]
    if len(bad):
        errs.append(f'分配表有 {len(bad)} 行标签不合法（只能是 train / dev / test），如 '
                    f'{[(_py(f), s) for f, s in zip(bad["family_id"].head(5), bad["split"].head(5))]}')
    got = set(assign['family_id'])
    if fams - got:
        errs.append(f'分配表缺 {len(fams - got)} 个题组，如 {_few(fams - got)}')
    if got - fams:
        errs.append(f'分配表多出 {len(got - fams)} 个 split_input 里没有的题组，如 {_few(got - fams)}')
    # 锁定清单：题组集合 = 分配表里这一份的集合；每组一对；题对在合格对里，两端都属于这个题组
    fam_of = dict(zip(si['pid'], si['family_id']))
    qualified = set(zip(lk.pairs['j'], lk.pairs['i'], lk.pairs['family_id']))
    for s, lp, n in [('test', lk.test_pairs, n_test), ('dev', lk.dev_pairs, n_dev)]:
        locked = set(lp['family_id'])
        if len(lp) != n or len(locked) != n:
            errs.append(f'{s} 锁定清单应为 {n} 个题组各一对，实际 {len(lp)} 行、{len(locked)} 个题组')
        assigned = set(assign.loc[assign['split'] == s, 'family_id'])
        if assigned != locked:
            errs.append(f'分到 {s} 的题组和锁定清单不符：分配表多 {_few(assigned - locked)}，少 {_few(locked - assigned)}')
        rows = list(zip(lp['j'], lp['i'], lp['family_id']))
        wrong = [r for r in rows if fam_of.get(r[0]) != r[2] or fam_of.get(r[1]) != r[2]]
        if wrong:
            errs.append(f'{s} 锁定题对和所属题组不符 {len(wrong)} 对，如 (j, i, family_id) = '
                        f'{[tuple(map(_py, r)) for r in wrong[:3]]}，j、i 实际属于 '
                        f'{[(_py(fam_of.get(r[0])), _py(fam_of.get(r[1]))) for r in wrong[:3]]}')
        notq = [r for r in rows if r not in qualified]
        if notq:
            errs.append(f'{s} 锁定题对不在合格对里 {len(notq)} 对，如 {[tuple(map(_py, r)) for r in notq[:3]]}')
    if errs:
        raise GuardError('分配表 / 锁定清单校验没过，不往下查：\n  ' + '\n  '.join(errs))


def load_locked(files, n_families, n_test, n_dev):
    """--verify_locked 和 --train_list 的入口：先核 sha256，再读，再验分配表和锁定清单。只读。
    测试时传小规模的 files / 数量；正式检查用 LOCKED_V1、N_FAMILIES_V1、N_TEST、N_DEV"""
    check_sha(files)
    path = {k: v[0] for k, v in files.items()}
    gsm = pd.read_parquet(path['gsm8k'])
    lk = Locked(si=pd.read_parquet(path['split_input']), assign=pd.read_parquet(path['split_v1']),
                test_pairs=pd.read_csv(path['test_pairs']), dev_pairs=pd.read_csv(path['dev_pairs']),
                pairs=pd.read_parquet(path['qualified_pairs']),
                gsm=pd.DataFrame({'pid': [f'gsm{k}' for k in range(len(gsm))], 'text': gsm['question']}))
    validate_locked(lk, n_families, n_test, n_dev)
    return lk


def validate_train_list(tl):
    """训练清单：不空；有 pid、text；pid 不缺不重复；text 是非空字符串。不满足 → GuardError"""
    if len(tl) == 0:
        raise GuardError('训练清单是空的')
    if not {'pid', 'text'} <= set(tl.columns):
        raise GuardError(f'训练清单要有 pid、text 两列，实际是 {list(tl.columns)}')
    errs = []
    if tl['pid'].isna().any():
        errs.append(f'pid 缺 {int(tl["pid"].isna().sum())} 行')
    pid = tl['pid'].dropna()
    dup = set(pid[pid.duplicated()])
    if dup:
        errs.append(f'pid 重复 {len(dup)} 个，如 {_few(dup)}')
    blank = ~tl['text'].map(lambda x: isinstance(x, str) and x.strip() != '')
    if blank.any():
        errs.append(f'text 缺或全是空白 {int(blank.sum())} 行，如 pid {_few(tl.loc[blank, "pid"])}')
    if errs:
        raise GuardError('训练清单内容不对：' + '；'.join(errs))


def family_conflicts(si, assign, tl):
    """训练清单里 pid 在 split_input 里的题（同一数据源，pid = load_docs 编号）：
    规范化后的题面要和 split_input 一样，否则编号体系对不上 → GuardError；
    属于测试 / 开发题组的列出来，算泄漏。测试、开发题组的题全在 split_input 里，所以只查它就够。
    返回 (冲突的题 DataFrame: pid, family_id, split, 落在变式题组里的题数)"""
    text_of = dict(zip(si['pid'], si['text']))
    m = tl[tl['pid'].isin(si['pid'])]
    mism = [p for p, x in zip(m['pid'], m['text']) if normalize(str(x)) != normalize(str(text_of[p]))]
    if mism:
        raise GuardError(f'训练清单有 {len(mism)} 道题的 pid 在变式题组里，但题面和 split_input 对不上'
                         f'（pid 可能不是 load_docs 的编号），如 pid {_few(mism)}')
    fam = m['pid'].map(dict(zip(si['pid'], si['family_id'])))
    sp = fam.map(dict(zip(assign['family_id'], assign['split'])))
    out = pd.DataFrame({'pid': m['pid'].to_numpy(), 'family_id': fam.to_numpy(), 'split': sp.to_numpy()})
    return out[out['split'].isin(['test', 'dev'])].reset_index(drop=True), len(m)


def recheck_guarded(lk, tl, t):
    """--train_list 的完整复查（lk 要是 load_locked 验过的）：训练清单 → 题组冲突 → recheck 原样调用（遮数字 + Jaccard）。
    返回 (结果, {检查名: 命中数}，只列不为 0 的, 训练清单里落在变式题组的题数)"""
    validate_train_list(tl)
    conflict, n_in = family_conflicts(lk.si, lk.assign, tl)
    res, bad = recheck(lk.si, lk.assign, lk.gsm, tl, t)
    res = {CHECK0: conflict, **res}
    if len(conflict):
        bad = {CHECK0: len(conflict), **bad}
    return res, bad, n_in


def generate(si, fam_all, pairs, gsm, out_dir, seed, n_test, n_dev, t, input_sha=None,
             checks=final_checks, log=print, t0=None):
    """正式切分。只写进一个还不存在的新目录 out_dir：先在同级临时目录生成四个文件、跑最终检查，
    全是 0 才把临时目录整个改名成 out_dir（同一磁盘上是原子操作）；没过或出异常，临时目录删掉，out_dir 不出现。
    checks 只为自检里模拟「最终检查没过」而留，正式用 final_checks。返回 (没过的检查 {名字: 命中数}, 报告各行)"""
    t0 = time.time() if t0 is None else t0
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise GuardError(f'{out_dir} 已存在：正式切分只写进还不存在的新目录，不覆盖任何文件')
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{out_dir.name}.staging-', dir=out_dir.parent))
    try:
        log('建索引（全部题的遮数字串；变式题组 + GSM8K 的 shingle）……')
        mask_ref = Ref(list(fam_all['pid']) + list(gsm['pid']), list(fam_all['family_id']) + [GSM] * len(gsm),
                       list(fam_all['text']) + list(gsm['text']), need_shingles=False)
        jac_ref = Ref(list(si['pid']) + list(gsm['pid']), list(si['family_id']) + [GSM] * len(gsm),
                      list(si['text']) + list(gsm['text']))
        log(f'  {time.time() - t0:.0f} 秒')

        assign = split(si, mask_ref, jac_ref, seed, n_test, n_dev, t, log=log)
        assign.to_parquet(stage / OUT_NAMES['split'], index=False)
        test_pairs = pick_pairs(pairs, assign.loc[assign['split'] == 'test', 'family_id'], seed)
        dev_pairs = pick_pairs(pairs, assign.loc[assign['split'] == 'dev', 'family_id'], seed + 1)
        test_pairs.to_csv(stage / OUT_NAMES['test_pairs'], index=False)
        dev_pairs.to_csv(stage / OUT_NAMES['dev_pairs'], index=False)

        log('最终检查……')
        res = checks(si, assign, gsm, t)

        seen = assign[assign['flagged'].notna()]
        n_fam = si.groupby('family_id').size()
        lines = [
            '# A+ 第 1 步：切分、锁定测试集、重叠检查（v1）', '',
            f'脚本 scripts/aplus/split_check.py；种子 {seed}；Jaccard 阈值 T = {t}（shingle：normalize 后按字符 {N}-gram）；'
            f'测试 {n_test} 个题组、开发 {n_dev} 个；用时 {time.time() - t0:.0f} 秒。', '',
            '## 切分',
            f'- 变式题组 {len(n_fam)} 个、{len(si)} 道题（data/aplus/split_input_v1.parquet）。',
            f'- 按打乱后的顺序看了 {len(seen)} 个题组，有嫌疑 {int(seen["flagged"].sum())} 个（放训练，分母 {len(seen)}），'
            f'其中遮数字命中的 {int(seen["reason"].str.contains("mask:").sum())} 个、Jaccard 命中的 {int(seen["reason"].str.contains("jaccard:").sum())} 个、'
            f'和 GSM8K 有关的 {int(seen["reason"].str.contains("gsm8k").sum())} 个（一个题组可能几种都有）。',
        ]
        if input_sha:
            lines.append('- 输入 sha256：' + '；'.join(f'{p} `{h}`' for p, h in input_sha.items()))
        for s in ['test', 'dev', 'train']:
            fs = assign.loc[assign['split'] == s, 'family_id']
            lines.append(f'- {s}：{len(fs)} 个题组、{int(n_fam[fs].sum())} 道题')
        lines += ['', '## 锁定',
                  f'- {out_dir / OUT_NAMES["test_pairs"]}：{len(test_pairs)} 对，sha256 `{sha256(stage / OUT_NAMES["test_pairs"])}`',
                  f'- {out_dir / OUT_NAMES["dev_pairs"]}：{len(dev_pairs)} 对，sha256 `{sha256(stage / OUT_NAMES["dev_pairs"])}`',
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
        (stage / OUT_NAMES['report']).write_text('\n'.join(lines) + '\n', encoding='utf-8')
        bad = {k: n_hits(v) for k, v in res.items() if n_hits(v)}
        if not bad:
            os.chmod(stage, 0o755)          # mkdtemp 建的是 700，发布后改回普通目录权限
            os.rename(stage, out_dir)       # 发布：临时目录整个改名，不会只出现一半文件
        return bad, lines
    finally:
        if stage.exists():                  # 没过、出异常或改名失败：删掉临时目录，不留像是合格的产物
            shutil.rmtree(stage)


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
    guard_selftest()
    print('\n自检全部通过')


def tree_sha(root):
    """root 下所有文件 → sha256：用来确认「什么都没改、什么都没多」"""
    root = Path(root)
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob('*')) if p.is_file()}


def guard_selftest():
    """任务 B 的 7 个合成回归案例（交接说明「最小回归测试」那张表，一行一个案例）。
    四个虚构题组 A–D 各两道不同的题组成一对，组间互不相似；A、B 分到测试，C 分到开发，D 分到训练。
    每个案例从同一份基准独立构造；全部在临时目录里跑，不碰仓库里的文件。
    数量用小规模基准（4 个题组、测试 2、开发 1）传进去，正式检查用的常量不变"""
    print('\n防护回归（合成数据，临时目录）：')
    texts = {
        'A': [(101, 'Tom has 5 apples and buys 3 more. How many apples does Tom have now?'),
              (102, 'Tom has 9 apples and buys 2 more. How many apples does Tom have now?')],
        'B': [(103, 'Find the area of a circle whose radius is 4 centimeters.'),
              (104, 'Find the area of a circle whose radius is 6 centimeters.')],
        'C': [(105, 'A train travels 120 km in 2 hours. What is its average speed in km per hour?'),
              (106, 'A train travels 150 km in 3 hours. What is its average speed in km per hour?')],
        'D': [(107, 'What is the remainder when 7^20 is divided by 9?'),
              (108, 'What is the remainder when 5^17 is divided by 11?')],
    }
    si = pd.DataFrame([(p, f, t) for f, lst in texts.items() for p, t in lst], columns=['pid', 'family_id', 'text'])
    pairs = pd.DataFrame([(lst[1][0], lst[0][0], f) for f, lst in texts.items()], columns=['j', 'i', 'family_id'])
    assign = pd.DataFrame({'family_id': ['A', 'B', 'C', 'D'], 'split': ['test', 'test', 'dev', 'train']})
    tp = pairs[pairs['family_id'].isin(['A', 'B'])].reset_index(drop=True)
    dp = pairs[pairs['family_id'] == 'C'].reset_index(drop=True)
    gsm = pd.DataFrame({'question': ['Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of '
                                     'babysitting. How much did she earn?'], 'answer': ['10']})
    train_d = si.loc[si['family_id'] == 'D', ['pid', 'text']].reset_index(drop=True)
    train_da = pd.concat([train_d, si.loc[si['pid'] == 101, ['pid', 'text']]], ignore_index=True)   # 加入 A 的一道题
    small = dict(n_families=4, n_test=2, n_dev=1)
    quiet = lambda *_, **__: None
    passed = []

    def write_case(root, **override):
        """把一组输入写进 root（缺省用基准，override 换掉某张表），返回 {名字: (路径, 写出来的 sha256)}。
        记录的是写出来的值：模拟「校验值对得上、内容本身错了」，这样测到的是分配表 / 清单这一层"""
        root = Path(root)
        root.mkdir(parents=True)
        tabs = dict(split_v1=assign, test_pairs=tp, dev_pairs=dp, split_input=si, qualified_pairs=pairs, gsm8k=gsm)
        tabs.update(override)
        files = {}
        for name, df in tabs.items():
            p = root / (name + ('.csv' if name in ('test_pairs', 'dev_pairs') else '.parquet'))
            df.to_csv(p, index=False) if p.suffix == '.csv' else df.to_parquet(p, index=False)
            files[name] = (str(p), sha256(p))
        return files

    def expect_refuse(case, keys, fn):
        """fn 必须抛 GuardError，且报错里有 keys 里的每个词（指出具体原因）"""
        try:
            fn()
        except GuardError as e:
            msg = ' '.join(x.strip() for x in str(e).splitlines())
            assert all(k in msg for k in keys), f'{case}：拒绝了，但原因不对：{msg}'
            print(f'  [{case}] 按预期拒绝 —— {msg}')
            passed.append(case)
            return
        raise AssertionError(f'{case}：应该拒绝，实际放行了')

    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base = write_case(tmp / 'base')
        base_sha = tree_sha(tmp / 'base')
        lk = load_locked(base, **small)

        # 案例 1：分配与清单一致，训练只含 D → 通过
        _, bad, n_in = recheck_guarded(lk, train_d, T)
        assert not bad, bad
        print(f'  [案例 1 一致，训练只含 D] 通过 —— 训练清单 {len(train_d)} 道、落在变式题组 {n_in} 道，各项命中都是 0')
        passed.append('案例 1')

        # 案例 2：训练清单加入 A → 泄漏报警
        res, bad, _ = recheck_guarded(lk, train_da, T)
        assert CHECK0 in bad and '检查 2 test vs train' in bad, bad
        print(f'  [案例 2 训练清单加入 A] 报警 —— 命中 {bad}；题组冲突：'
              f'{res[CHECK0][["pid", "family_id", "split"]].values.tolist()}')
        passed.append('案例 2')

        # 案例 3：训练仍含 A，分配表漏掉 A → 分配不完整，拒绝
        miss = assign[assign['family_id'] != 'A']
        _, old = recheck(lk.si, miss, lk.gsm, train_da, T)
        assert not old, old           # 旧路径（不先验分配表）在这里漏报：这就是要防的
        expect_refuse('案例 3 分配表漏掉 A，训练仍含 A', ['分配表缺 1 个题组', "'A'"],
                      lambda: load_locked(write_case(tmp / 'c3', split_v1=miss), **small))
        print(f'      对照：旧路径不先验分配表，命中 {old}（漏报）')

        # 案例 4：训练仍含 A，交换 A 和 D 的标签 → 计数相同，锁定集合不符，拒绝
        swap = assign.copy()
        swap.loc[swap['family_id'] == 'A', 'split'] = 'train'
        swap.loc[swap['family_id'] == 'D', 'split'] = 'test'
        assert swap['split'].value_counts().to_dict() == assign['split'].value_counts().to_dict()
        old_res, old = recheck(lk.si, swap, lk.gsm, train_da, T)
        n_a = int(old_res['检查 2 test vs train']['r_pid'].isin([101]).sum())
        expect_refuse('案例 4 等量换组：交换 A、D，训练仍含 A', ['分到 test 的题组和锁定清单不符', "多 ['D']", "少 ['A']"],
                      lambda: load_locked(write_case(tmp / 'c4', split_v1=swap), **small))
        print(f'      对照：三份计数和基准相同 {swap["split"].value_counts().to_dict()}；旧路径命中 {old}，'
              f'其中和 A 那道题有关的 {n_a} 条（报的是 D，A 混进训练没被看见）')

        # 案例 5：分配重复、标签非法、锁定题对错组、关键输入校验值变化 → 指出具体原因
        dup = pd.concat([assign, pd.DataFrame({'family_id': ['C'], 'split': ['train']})], ignore_index=True)
        expect_refuse('案例 5a 分配表重复', ['重复出现', "'C'"],
                      lambda: load_locked(write_case(tmp / 'c5a', split_v1=dup), **small))
        bad_label = assign.copy()
        bad_label.loc[bad_label['family_id'] == 'D', 'split'] = 'training'
        expect_refuse('案例 5b 标签非法', ['标签不合法', "'training'"],
                      lambda: load_locked(write_case(tmp / 'c5b', split_v1=bad_label), **small))
        wrong_pair = tp.copy()
        wrong_pair.loc[wrong_pair['family_id'] == 'A', 'j'] = 107          # A 的锁定题对换成 D 的题
        expect_refuse('案例 5c 锁定题对错组', ['锁定题对和所属题组不符', '不在合格对里'],
                      lambda: load_locked(write_case(tmp / 'c5c', test_pairs=wrong_pair), **small))
        c5d = write_case(tmp / 'c5d')
        changed = si.copy()
        changed.loc[changed['pid'] == 101, 'text'] += ' '                  # 记录之后输入被改了一个空格
        changed.to_parquet(c5d['split_input'][0], index=False)
        expect_refuse('案例 5d 关键输入校验值变化', ['校验值不对', 'split_input'], lambda: load_locked(c5d, **small))

        # 案例 6：训练路径为空、清单为空或字段缺失（加：文件不存在、题面空白、pid 和题面对不上）→ 拒绝复查，不能执行生成
        c6 = tmp / 'c6_cwd'
        c6.mkdir()
        try:
            os.chdir(c6)
            expect_refuse('案例 6a 训练清单路径为空', ['路径是空的'], lambda: main(['--train_list', '']))
            expect_refuse('案例 6b 训练清单文件不存在', ['不存在'], lambda: main(['--train_list', 'no_such.parquet']))
        finally:
            os.chdir(cwd)
        assert not any(c6.iterdir()), '路径不对时不该生成任何文件'
        print('      6a、6b 之后工作目录仍是空的：没有转去正式切分')
        expect_refuse('案例 6c 训练清单为空', ['训练清单是空的'], lambda: recheck_guarded(lk, train_d.iloc[0:0], T))
        expect_refuse('案例 6d 训练清单缺字段', ['要有 pid、text 两列'], lambda: recheck_guarded(lk, train_d[['pid']], T))
        blank = train_d.copy()
        blank.loc[1, 'text'] = '   '
        expect_refuse('案例 6e 题面空白', ['text 缺或全是空白'], lambda: recheck_guarded(lk, blank, T))
        alien = pd.DataFrame({'pid': [107], 'text': [texts['C'][0][1]]})   # D 的 pid 配 C 的题面
        expect_refuse('案例 6f pid 和题面对不上', ['题面和 split_input 对不上'], lambda: recheck_guarded(lk, alien, T))

        assert tree_sha(tmp / 'base') == base_sha
        print('      复查全程只读：基准的 6 个文件 sha256 前后不变')

        # 案例 7：输出位置已有锁定文件，或模拟最终检查失败 → 原文件逐字节不变，没有合格状态的新产物
        work = tmp / 'c7_cwd'
        for rel, src in zip(LOCKED_OUTPUTS, [base['split_v1'][0], base['test_pairs'][0], base['dev_pairs'][0], None]):
            p = work / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, p) if src else p.write_text('# 合成的锁定报告\n', encoding='utf-8')
        snap = tree_sha(work)
        try:
            os.chdir(work)
            expect_refuse('案例 7a 默认运行撞上锁定文件', ['必须用 --out_dir', 'data/aplus/split_v1.parquet'], lambda: main([]))
            expect_refuse('案例 7b --out_dir 指到已有目录', ['已存在'], lambda: main(['--out_dir', 'results/aplus']))
        finally:
            os.chdir(cwd)
        assert tree_sha(work) == snap

        fam_all = pd.concat([si, pd.DataFrame([(199, 'Z', 'An unrelated kept problem about triangles and angles.')],
                                              columns=si.columns)], ignore_index=True)
        out = work / 'data' / 'aplus' / 'split_new'

        def broken(*a, **k):
            r = final_checks(*a, **k)
            r['检查 1 同一 family 跨份'] = ['模拟命中']
            return r

        bad, _ = generate(si, fam_all, pairs, lk.gsm, out, seed=0, n_test=2, n_dev=1, t=T, checks=broken, log=quiet)
        stray = [p.name for p in out.parent.iterdir() if 'staging' in p.name]
        assert bad and not out.exists() and not stray and tree_sha(work) == snap
        print(f'  [案例 7c 模拟最终检查失败] 没有发布 —— 命中 {bad}；新目录没出现、没有残留临时目录、已有文件 sha256 不变')
        passed.append('案例 7c')

        def crash(*a, **k):
            raise RuntimeError('模拟最终检查中途出错')

        try:
            generate(si, fam_all, pairs, lk.gsm, out, seed=0, n_test=2, n_dev=1, t=T, checks=crash, log=quiet)
            raise AssertionError('应该抛出 RuntimeError')
        except RuntimeError:
            pass
        stray = [p.name for p in out.parent.iterdir() if 'staging' in p.name]
        assert not out.exists() and not stray and tree_sha(work) == snap
        print('  [案例 7d 生成中途出异常] 没有发布 —— 新目录没出现、没有残留临时目录、已有文件 sha256 不变')
        passed.append('案例 7d')

        bad, _ = generate(si, fam_all, pairs, lk.gsm, out, seed=0, n_test=2, n_dev=1, t=T, log=quiet)
        assert not bad and sorted(p.name for p in out.iterdir()) == sorted(OUT_NAMES.values())
        new = {k: (str(out / OUT_NAMES[n]), sha256(out / OUT_NAMES[n]))
               for k, n in [('split_v1', 'split'), ('test_pairs', 'test_pairs'), ('dev_pairs', 'dev_pairs')]}
        new.update({k: base[k] for k in ('split_input', 'qualified_pairs', 'gsm8k')})
        load_locked(new, **small)
        assert {k: v for k, v in tree_sha(work).items() if not k.startswith('data/aplus/split_new/')} == snap
        print('  [案例 7e 对照：最终检查全 0] 发布到新目录 —— 四个文件齐全，能过同一套分配表 / 锁定清单校验；已有文件 sha256 不变')
        passed.append('案例 7e')
    print(f'防护回归全部通过（{len(passed)} 项）')


# ---------------- 正式 ----------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--verify_locked', action='store_true', help='只读：核 v1 锁定文件和输入的 sha256、分配表、锁定清单')
    ap.add_argument('--train_list', help='12-21 复查：真正用来训练的题（pid, text），只读')
    ap.add_argument('--out_dir', help='正式切分的输出目录，必须还不存在；不给就拒绝')
    args = ap.parse_args(argv)
    if args.selftest:
        selftest()
        return

    t0 = time.time()
    if args.verify_locked or args.train_list is not None:       # 只读模式
        if args.out_dir is not None:
            raise GuardError('--out_dir 只用于正式切分，不能和 --verify_locked / --train_list 一起用')
        tl = None
        if args.train_list is not None:
            if not args.train_list.strip():
                raise GuardError('训练清单路径是空的：拒绝复查，也不会转去正式切分')
            if not Path(args.train_list).is_file():
                raise GuardError(f'训练清单文件不存在：{args.train_list}')
            tl = pd.read_parquet(args.train_list)
            print(f'训练清单 {len(tl)} 道（{args.train_list}）')
            validate_train_list(tl)          # 先查清单本身，不对就不用读锁定文件
        lk = load_locked(LOCKED_V1, N_FAMILIES_V1, N_TEST, N_DEV)
        n = lk.assign['split'].value_counts()
        print(f'锁定文件校验通过：{len(LOCKED_V1)} 个文件的 sha256 和记录一致；分配表 {len(lk.assign)} 个题组各一个合法标签'
              f'（train {n.get("train", 0)}、dev {n.get("dev", 0)}、test {n.get("test", 0)}）；'
              f'测试 {len(lk.test_pairs)}、开发 {len(lk.dev_pairs)} 个锁定题组和分配表的集合相同，'
              f'题对都在合格对里、两端都属于所在题组')
        if tl is None:
            return
        res, bad, n_in = recheck_guarded(lk, tl, T)
        print(f'训练清单里按 pid 落在变式题组的 {n_in} 道')
        for k, v in res.items():
            print(f'{k}：{n_hits(v)}')
            if n_hits(v):
                print(v.to_string() if isinstance(v, pd.DataFrame) else v)
        if bad:
            print('\n复查没过：', bad)
            sys.exit(1)
        print('\n复查通过')
        return

    # 正式切分：只写进还不存在的新目录
    if not args.out_dir:
        existing = [p for p in LOCKED_OUTPUTS if Path(p).exists()]
        raise GuardError('正式切分必须用 --out_dir 指定一个还不存在的新目录'
                         + (f'；默认位置已有锁定文件，不覆盖：{existing}' if existing else ''))
    if Path(args.out_dir).exists():
        raise GuardError(f'{args.out_dir} 已存在：正式切分只写进还不存在的新目录，不覆盖任何文件')
    inputs = ['data/aplus/split_input_v1.parquet', 'data/aplus/families_v1.parquet',
              'data/aplus/qualified_pairs_v1.parquet', 'data/raw/gsm8k_train.parquet']
    input_sha = {p: sha256(p) for p in inputs}
    si = pd.read_parquet(inputs[0])
    fam_all = pd.read_parquet(inputs[1], columns=['pid', 'family_id', 'text'])
    pairs = pd.read_parquet(inputs[2])
    gsm = pd.read_parquet(inputs[3])
    gsm = pd.DataFrame({'pid': [f'gsm{k}' for k in range(len(gsm))], 'text': gsm['question']})
    assert si['pid'].is_unique, 'split_input 的 pid 有重复'
    assert set(pairs['family_id']) <= set(si['family_id']), '有合格对的题组不在 split_input 里'
    print(f'变式题组 {si["family_id"].nunique()} 个、{len(si)} 道题；合格对 {len(pairs)}；GSM8K {len(gsm)} 道')
    bad, lines = generate(si, fam_all, pairs, gsm, args.out_dir, SEED, N_TEST, N_DEV, T, input_sha=input_sha, t0=t0)
    print('\n'.join(lines))
    if bad:
        print('\n最终检查没过，什么都没发布：', bad)
        sys.exit(1)
    print(f'\n已发布到 {args.out_dir}')


if __name__ == '__main__':
    try:
        main()
    except GuardError as e:
        print(f'\n拒绝：{e}', file=sys.stderr)
        sys.exit(2)
