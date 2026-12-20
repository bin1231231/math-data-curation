"""
A+ 第 2 步补充统计（Claude Code 写，12-20）。只读已有的判分结果和回答原文：不改 verifier 的判定规则、不改报告第三节的数、
不改选型规则，不调 API、不重新采样。这里的数只用于诊断，选型仍按 docs/PROJECT_STATE.md「已定决定」第 3 条。

输入：
  data/aplus/audit_pilot60_graded.jsonl   三个强模型 × 60 题的判分（pred = 最后一个完整 boxed 的原文）
  data/aplus/audit_pilot60.csv            60 题的标准答案、来源
  data/aplus/presample/graded.jsonl       A、B 各 800 个回答的原文和判分（报告第三节用的那份）
  data/aplus/presample_200.csv            200 题的标准答案、来源、题面
统计一（四舍五入的标准答案）、统计二（答完还续写）的口径写在各自函数的说明里，也原样写进输出文件。
输出（任何一个已存在就拒绝写）：
  results/aplus/step2_addendum.md
  data/aplus/step2_evidence/addendum_rounding.csv       统计一：全部判错回答的标准答案类别、命中情况
  data/aplus/step2_evidence/addendum_continuation.csv   统计二：A、B 每个回答的第一个 boxed、续写长度、新题判定、按第一个 boxed 的判分
用法（仓库根目录）：python scripts/aplus/step2_addendum.py
"""
import hashlib
import random
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

import pandas as pd
import sympy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from math_verify.errors import TimeoutException  # noqa: E402
from presample_report import per_problem  # noqa: E402
from verifier import PCT_RE, _parse, clean, extract_boxed, grade_many  # noqa: E402

AUDIT_GRADED = Path('data/aplus/audit_pilot60_graded.jsonl')
AUDIT_LIST = Path('data/aplus/audit_pilot60.csv')
PRE_GRADED = Path('data/aplus/presample/graded.jsonl')
PRE_LIST = Path('data/aplus/presample_200.csv')
VERIFIER = Path('scripts/aplus/verifier.py')
OUT = Path('results/aplus/step2_addendum.md')
EV_ROUND = Path('data/aplus/step2_evidence/addendum_rounding.csv')
EV_CONT = Path('data/aplus/step2_evidence/addendum_continuation.csv')

AUDIT_MODELS = ['hy4', 'kimi-k3.1-pro', 'deepseek-flash']
TAGS = ['A', 'B']
TAIL_MIN = 200          # 第一个 boxed 之后超过这么多字符（去掉首尾空白）才算「答完还续写」
NEWQ_MIN_LEN = 40       # 新题段落至少这么长
NEWQ_THR = 0.3          # 段落 5-gram 有多少比例出现在「原题 + 回答里这段之前的全部文字」里；低于它才算新题
SEED_SHOW = 20261220    # 抽 3 条样例的种子（和 presample_report.py 抽样同一个）

# Claude 逐条看过 A 的 67 条、B 的 22 条之后的结论（不是用户标注）。规则判成新题的条目都看过，下面只记规则和人工不一致的。
REVIEWED = {'A': (67, 28), 'B': (22, 0)}     # 看过时的（续写 > 200 字符的条数，规则判新题的条数）
MANUAL_EXTRA = {('A', 622923, 2): '续写一段和原题无关的交通灯文字，是新题的题干，但没有问句，也没有 Find、Given 这类出题用语，规则漏判'}
EDGE = {('A', 579781, 0): '回答开头先替用户补了第二道题（20 条短裤），再把两道一起做；第一个 boxed 之后做的是这道自编题。'
                          '新题题面出现在第一个 boxed 之前，规则和人工都不算「第一个 boxed 之后续写出新题」，单列'}

NUM_RE = re.compile(r'-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')   # 纯数字，千分位逗号只认三位一组
HAS_DEC_RE = re.compile(r'\d\.\d')
TEXT_RE = re.compile(r'\\(?:text|mathrm|mbox)\s*\{[^{}]*\}')
APPROX_RE = re.compile(r'\\approx|≈')
PROBLEM_START = re.compile(r'^(?:#+\s*|\*\*)?(Evaluate|Simplify|Compute|Calculate|Find|Solve|Determine|Given that|Given|If|'
                           r'Suppose|List|Problem|Question)\b')
NARRATION = re.compile(r"^(?:#+\s*|\*\*)?(\d+[.)]\s|Step\b|Let'?s\b|Let us\b|To\b|In this case|For case|Now\b|Then\b|So\b|"
                       r"Thus\b|Therefore\b|Here\b|We\b|This\b|Since\b|Final)", re.I)
VERIFY_RE = re.compile(r'verif|confirm|double.?check|check (?:the|our|this)', re.I)
QUESTIONISH = re.compile(r'\?|_{3,}|(?:^|\n)\s*\(?[A-D][:.)]\s')
CODE_RE = re.compile(r'```.*?(?:```|$)', re.S)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pct(a, b):
    return f'{a} / {b} = {a / b:.1%}' if b else f'{a} / 0'


def md_cell(s, n=None):
    s = '' if s is None else str(s)
    if n and len(s) > n:
        s = s[:n] + '…'
    return '`' + s.replace('|', '\\|').replace('`', "'").replace('\n', ' ') + '`'


# ---------------- 统计一：四舍五入的标准答案 ----------------

def plain_number(s):
    """纯数字文字 → 去掉千分位后的文字；不是纯数字 → None。先去掉 \\text{…} 这类单位文字；{,} 和 \\, 当千分位逗号；
    逗号后面跟空白（1, 234）当多个答案，不算纯数字；千分位只认三位一组"""
    t = TEXT_RE.sub('', s).replace('{,}', ',').replace('\\,', ',')
    if re.search(r',\s', t):
        return None
    t = t.replace(' ', '')
    return t.replace(',', '') if NUM_RE.fullmatch(t) else None


def top_level_split(s):
    """按花括号、圆括号、方括号外面的逗号切开（反斜杠后一个字符跳过，\\, 这种空白不算逗号）"""
    parts, cur, depth, i = [], '', 0, 0
    while i < len(s):
        ch = s[i]
        if ch == '\\':
            cur += s[i:i + 2]
            i += 2
            continue
        if ch in '{([':
            depth += 1
        elif ch in '})]':
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append(cur)
            cur = ''
        else:
            cur += ch
        i += 1
    return parts + [cur]


def gold_decimal(gold):
    """标准答案 → (类别, 纯小数文字)。先用 verifier 的 clean（去 $、「数 + 英文单词」只留数），再按 plain_number 去千分位。
    plain：整段是纯数字且至少一位小数；percent：带小数且带百分号；other：带小数但不是纯小数（如 1.0309 \\times 10^2）；
    none：没有小数"""
    s = clean(gold)
    t = plain_number(s)
    if t is not None and '.' in t:
        return 'plain', t
    if not HAS_DEC_RE.search(s):
        return 'none', None
    return ('percent' if PCT_RE.search(s) else 'other'), None


def real_value(s):
    """一段 boxed 文字 → 实数值（Decimal，30 位有效数字）。纯数字直接读（避免浮点误差：2.675 不会读成 2.67499…）；
    其余用 verifier 的 clean 和 _parse（math-verify 0.9.0），x = … 取右边。顶层逗号分开的多个答案、解析不出、
    不是单个数（集合等）、不是实数 → None"""
    s = clean(s).strip()
    if not s:
        return None
    t = plain_number(s)
    if t is not None:
        return Decimal(t)
    if len(top_level_split(s)) > 1:
        return None
    try:
        p = _parse(s)
        if not p:
            return None
        e = p[0]
        if isinstance(e, sympy.Eq):
            e = e.rhs
        if not isinstance(e, sympy.Basic):
            return None
        v = sympy.N(e.doit(), 30)
        if not v.is_number or v.is_real is not True:
            return None
        return Decimal(str(v))
    except (Exception, TimeoutException):
        return None


def rounds_to(v, gold_s):
    """v 按标准答案的小数位数四舍五入（ROUND_HALF_UP）后是否等于标准答案"""
    d = len(gold_s.split('.')[1])
    with localcontext() as ctx:
        ctx.prec = 80
        try:
            return v.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP) == Decimal(gold_s)
        except ArithmeticError:
            return False


def check_rounding(r):
    """判错（status = wrong）且标准答案是纯小数的回答：最后一个 boxed 有 ≈ 时按 ≈ 切开、各段分别算，任一段命中就算；
    没有 ≈ 时整段算。返回 (命中的段, 那段的值, 是否多个答案之一)；没命中 ('', None, False)。
    某段是顶层逗号分开的多个答案时不算命中，但其中一个命中的另记（第三项 True），单列不进命中数"""
    sides = [('整段', x) if len(APPROX_RE.split(r['pred'])) == 1 else (f'≈ 第 {i + 1} 段', x)
             for i, x in enumerate(APPROX_RE.split(r['pred']))]
    for name, x in sides:
        v = real_value(x)
        if v is not None and rounds_to(v, r['gold_s']):
            return name, v, False
    for name, x in sides:
        items = top_level_split(clean(x))
        for k, y in enumerate(items if len(items) > 1 else []):
            v = real_value(y)
            if v is not None and rounds_to(v, r['gold_s']):
                return f'{name}，逗号分开的第 {k + 1} 个', v, True
    return '', None, False


def stat_rounding(rows):
    L = ['## 一、被判错的回答里，标准答案是四舍五入值的有多少', '',
         '口径：',
         '- 范围：审查试跑 180 个回答（3 个强模型 × 60 题）和预采样 1,600 个回答（A、B 各 800）里 status = wrong 的。'
         '解析不出（unparsable）、截断、没有 boxed 的不在范围内。',
         '- 标准答案：先用 verifier 的 `clean`（去 `\\$`、`$`，「数 + 英文单词」只留数），去掉 `\\text{…}`，再去掉千分位（`{,}`、`\\,`、`,`，只认三位一组；'
         '逗号后面跟空白的当多个答案）和空格，整段是「数字.数字」（至少一位小数）的才算纯小数；带百分号的、科学计数法之类不是纯小数的不算，下面单列个数。',
         '- 回答：取最后一个完整 boxed（就是判分用的那个）。有 `\\approx` 或 `≈` 时按它切开，各段分别算，任一段命中就算；'
         '没有就整段算。每段是纯数字就直接读；否则用 verifier 的 `clean` + math-verify 解析（`\\text{…}` 单位由 math-verify 去掉），'
         '`x = …` 取右边，算成 30 位有效数字的实数。集合、复数算不出值，不算命中。顶层逗号分开的多个答案也不算命中，'
         '其中一个命中的单列在命中表下面。',
         '- 命中：这个值按标准答案的小数位数四舍五入（ROUND_HALF_UP）后等于标准答案。'
         '例：标准答案 27.43，回答 192/7 = 27.4285…，保留两位是 27.43，命中。',
         '- 「值恰好相等」另标：值和标准答案完全相等却被判错，说明是解析或比较的问题，不是精度问题。', '']
    wrong = [r for r in rows if r['status'] == 'wrong']
    for r in wrong:
        r['gold_kind'], r['gold_s'] = gold_decimal(r['gold'])
        r['hit'], r['value'], r['multi'] = check_rounding(r) if r['gold_kind'] == 'plain' else ('', None, False)
        if r['multi']:
            r['multi_hit'], r['hit'] = r['hit'], ''

    L += ['### 判错回答的标准答案类别', '', '| 数据 | 判错回答 | 纯小数 | 带小数的百分数 | 带小数但不是纯小数 | 没有小数 |',
          '|---|---|---|---|---|---|']
    for ds in ['审查试跑', '预采样']:
        w = [r for r in wrong if r['dataset'] == ds]
        c = {k: sum(r['gold_kind'] == k for r in w) for k in ['plain', 'percent', 'other', 'none']}
        L.append(f'| {ds} | {len(w)} | {c["plain"]} | {c["percent"]} | {c["other"]} | {c["none"]} |')
    other = sorted({(r['pid'], r['gold']) for r in wrong if r['gold_kind'] in ('percent', 'other')})
    L += ['', '没算进分母的带小数标准答案（百分数、非纯小数）：' +
          ('；'.join(f'{pid} {md_cell(g)}（判错回答：审查试跑 '
                    f'{sum(r["pid"] == pid and r["dataset"] == "审查试跑" for r in wrong)} 条，预采样 '
                    f'{sum(r["pid"] == pid and r["dataset"] == "预采样" for r in wrong)} 条）' for pid, g in other)
           if other else '无') + '。', '']

    L += ['### 按模型', '', '| 数据 | 模型 | 判错回答 | 其中标准答案是纯小数 | 四舍五入后等于标准答案 | 占纯小数的比例 |',
          '|---|---|---|---|---|---|']
    for ds, models in [('审查试跑', AUDIT_MODELS), ('预采样', TAGS)]:
        for m in models + ['合计']:
            w = [r for r in wrong if r['dataset'] == ds and (m == '合计' or r['model'] == m)]
            pl = [r for r in w if r['gold_kind'] == 'plain']
            h = sum(bool(r['hit']) for r in pl)
            L.append(f'| {ds} | {m} | {len(w)} | {len(pl)} | {h} | {h / len(pl):.1%} |' if pl else
                     f'| {ds} | {m} | {len(w)} | 0 | 0 | — |')
    L += ['', '### 按来源', '', '| 数据 | 来源 | 判错回答 | 其中标准答案是纯小数 | 四舍五入后等于标准答案 |', '|---|---|---|---|---|']
    for ds in ['审查试跑', '预采样']:
        for src in sorted({r['source'] for r in wrong if r['dataset'] == ds}):
            w = [r for r in wrong if r['dataset'] == ds and r['source'] == src]
            pl = [r for r in w if r['gold_kind'] == 'plain']
            L.append(f'| {ds} | {src} | {len(w)} | {len(pl)} | {sum(bool(r["hit"]) for r in pl)} |')

    hits = [r for r in wrong if r['hit']]
    L += ['', f'### 命中的每一条（{len(hits)} 条）', '',
          '| 数据 | 模型 | 第几次 | pid | 来源 | 标准答案 | 最后一个 boxed | 命中的段 | 那段的值（前 12 位） | 值恰好相等 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for r in sorted(hits, key=lambda r: (r['dataset'] != '审查试跑', r['model'], r['pid'], r['sample'])):
        L.append(f'| {r["dataset"]} | {r["model"]} | {"" if r["sample"] is None else r["sample"]} | {r["pid"]} | '
                 f'{r["source"]} | {md_cell(r["gold"])} | {md_cell(r["pred"], 80)} | {r["hit"]} | '
                 f'{str(r["value"])[:12]} | {"是" if r["value"] == Decimal(r["gold_s"]) else ""} |')
    multi = [r for r in wrong if r.get('multi')]
    L += ['', f'多个答案、其中一个四舍五入后等于标准答案（不进上面的命中数）：{len(multi)} 条' +
          ('：' + '；'.join(f'{r["dataset"]} {r["model"]} {r["pid"]}，标准答案 {md_cell(r["gold"])}，最后一个 boxed '
                           f'{md_cell(r["pred"], 80)}（{r["multi_hit"]}，值 {str(r["value"])[:12]}）' for r in multi)
           if multi else '') + '。']

    ap = [r for r in rows if isinstance(r['pred'], str) and APPROX_RE.search(r['pred'])]
    L += ['', f'### 最后一个 boxed 里带 ≈ 的回答（不限判定结果，{len(ap)} 条）', '',
          '这里看的是最后一个完整 boxed 的原文（`\\approx` 或 `≈`），不看回答别处。', '',
          '| 数据 | 模型 | 回答数 | ' + ' | '.join(['correct', 'wrong', 'unparsable', 'truncated', 'error']) + ' |',
          '|---|---|---|---|---|---|---|---|']
    for ds, models in [('审查试跑', AUDIT_MODELS), ('预采样', TAGS)]:
        for m in models:
            a = [r for r in ap if r['dataset'] == ds and r['model'] == m]
            L.append(f'| {ds} | {m} | {len(a)} | ' +
                     ' | '.join(str(sum(r['status'] == s for r in a)) for s in
                                ['correct', 'wrong', 'unparsable', 'truncated', 'error']) + ' |')
    if ap:
        L += ['', '| 数据 | 模型 | 第几次 | pid | 标准答案 | 最后一个 boxed | 判定 | ≈ 各段的值（前 10 位，— 是算不出） | 统计一命中 |',
              '|---|---|---|---|---|---|---|---|---|']
        for r in sorted(ap, key=lambda r: (r['dataset'] != '审查试跑', r['model'], r['pid'], r['sample'] or 0)):
            vals = [real_value(x) for x in APPROX_RE.split(r['pred'])]
            L.append(f'| {r["dataset"]} | {r["model"]} | {"" if r["sample"] is None else r["sample"]} | {r["pid"]} | '
                     f'{md_cell(r["gold"])} | {md_cell(r["pred"], 80)} | {r["status"]} | '
                     f'{" ; ".join("—" if v is None else str(v)[:10] for v in vals)} | {r.get("hit") or ""} |')
    L.append('')
    return L, wrong


# ---------------- 统计二：答完还续写 ----------------

def boxed_spans(text):
    """和 verifier.extract_boxed 同样的扫描（花括号按层配对，反斜杠后一个字符跳过，没闭合就停），另外返回每个完整 boxed
    右花括号的位置：[(右花括号位置, 内容)]。main 里逐条核对内容和 extract_boxed 一致"""
    out, i = [], 0
    while True:
        k = text.find('\\boxed', i)
        if k < 0:
            return out
        j = k + len('\\boxed')
        while j < len(text) and text[j] in ' \t':
            j += 1
        if j >= len(text) or text[j] != '{':
            i = j
            continue
        depth, m = 0, j
        while m < len(text):
            ch = text[m]
            if ch == '\\':
                m += 2
                continue
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    break
            m += 1
        if m >= len(text):
            return out
        out.append((m, text[j + 1:m]))
        i = m + 1


def grams(s):
    s = re.sub(r'\s+', '', s.lower())
    return {s[i:i + 5] for i in range(len(s) - 4)}


def paragraphs(s):
    """[(段落在 s 里的起点, 段落)]：代码块换成等长空白（不算段落），再按空行切"""
    s = CODE_RE.sub(lambda m: '\n\n' + ' ' * (len(m.group()) - 2), s)
    return [(m.start(), m.group().strip()) for m in re.finditer(r'(?:(?!\n\s*\n).)+', s, flags=re.S) if m.group().strip()]


def candidates(text, close, problem):
    """第一个 boxed（右花括号在 close）之后的候选段落 → [(段落, 包含率)]，规则见 new_problem"""
    after, out = text[close + 1:], []
    for pos, p in paragraphs(after):
        body = p.lstrip('.,;:)]}\\ $')
        if len(body) < NEWQ_MIN_LEN or NARRATION.match(body) or VERIFY_RE.search(body[:80]):
            continue
        if not (QUESTIONISH.search(body) or PROBLEM_START.match(body)):
            continue
        ref = grams(problem + '\n' + text[:close + 1 + pos])
        gp = grams(body)
        out.append((body, len(gp & ref) / len(gp)))
    return out


def new_problem(text, close, problem):
    """第一个 boxed（右花括号在 close）之后，第一段「像新题」的段落 → (段落, 包含率)；没有 → None。规则：
    1. 段落：第一个 boxed 之后的文字去掉代码块，按空行切；段首的 . , ; : ) ] } \\ $ 和空格去掉。
    2. 候选：至少 40 字符；不以解题叙述开头（编号步骤「1. 」、Step、Let's、To、Now、So、Therefore、We、This、Since、Final 等）；
       前 80 字符里没有 verify、confirm、double check、check the/our/this；并且像题：有问号、___、A-D 选项，
       或以 Evaluate、Simplify、Compute、Calculate、Find、Solve、Determine、Given、If、Suppose、List、Problem、Question 开头。
    3. 包含率：候选段落的字符 5-gram（小写、去空白）有多少比例出现在「原题 + 回答里这段之前的全部文字」里。< 0.3 才算新题
       （改写、重做原题的段落会大量重复原题和前面解题的字句）"""
    for body, c in candidates(text, close, problem):
        if c < NEWQ_THR:
            return body, c
    return None


def stat_continuation(g, prob, gold):
    # 第一个 boxed 和续写
    g = g.reset_index(drop=True)
    cols = {k: [] for k in ['n_complete', 'first', 'tail_len', 'new_rule', 'new_para', 'new_contain', 'cand_min']}
    for t, pid, smp in zip(g['text'], g['pid'], g['sample']):
        sp = boxed_spans(t)
        assert [c for _, c in sp] == extract_boxed(t), f'boxed 扫描和 verifier 不一致：{pid} {smp}'
        tail = t[sp[0][0] + 1:].strip() if sp else ''
        hit = new_problem(t, sp[0][0], prob[pid]) if sp and len(tail) > TAIL_MIN else None
        cols['n_complete'].append(len(sp))
        cols['first'].append(sp[0][1] if sp else None)
        cols['tail_len'].append(len(tail))
        cols['new_rule'].append(hit is not None)
        cols['new_para'].append(hit[0][:200] if hit else '')
        cols['new_contain'].append(round(hit[1], 3) if hit else None)
        cand = candidates(t, sp[0][0], prob[pid]) if sp and len(tail) > TAIL_MIN else []
        cols['cand_min'].append(round(min(c for _, c in cand), 3) if cand else None)
    for k, v in cols.items():
        g[k] = pd.Series(v, dtype=object) if k in ('first', 'new_contain', 'cand_min') else v
    g['long_tail'] = g['tail_len'] > TAIL_MIN
    g['new_manual'] = [bool(n) or (t, p, s) in MANUAL_EXTRA
                       for n, t, p, s in zip(g['new_rule'], g['model_tag'], g['pid'], g['sample'])]

    # 按第一个 boxed 判分（只判有完整 boxed 的；finish_reason 一律按 stop 给，截断另外按两种口径处理）
    idx = [i for i, f in enumerate(g['first']) if isinstance(f, str)]
    items = [dict(response='\\boxed{' + g.at[i, 'first'] + '}', gold=gold[g.at[i, 'pid']], finish_reason='stop') for i in idx]
    res, failed = grade_many(items, procs=4, limit=30, retries=1)
    fs, fc = [None] * len(g), [None] * len(g)
    for i, r in zip(idx, res):
        fs[i], fc[i] = r['status'], r['score']
    g['first_status'] = pd.Series(fs, dtype=object)
    g['first_score'] = pd.Series(fc, dtype=object)
    # 自检：只有一个 boxed、没截断的回答，第一个 = 最后一个，判定应和 graded.jsonl 一样
    one = g[(g['n_complete'] == 1) & (g['finish_reason'] != 'length')]
    mismatch = one[one['first_status'] != one['status']]

    L = ['## 二、答完还续写', '',
         '口径：',
         f'- 「第一个 boxed」：回答里第一个完整的 `\\boxed{{…}}`，扫描方法和 verifier 的 `extract_boxed` 相同'
         f'（1,600 个回答逐条核对过，内容一致）。「之后的文字」= 它右花括号之后的全部文字，去掉首尾空白。',
         f'- (a) 之后的文字超过 {TAIL_MIN} 个字符的回答。被截断的回答也算（只要截断前有完整 boxed）。',
         '- (b) 续写出新题目，判法见下。',
         '- (c) 被截断（finish_reason = length）的回答里，截断前已有完整 boxed 的有几条、其中第一个 boxed 判对的有几条。',
         '- (d) 改按第一个 boxed 判分：把 `\\boxed{第一个 boxed 的内容}` 交给 verifier 的 `grade_many`（finish_reason 按 stop 给）。'
         '截断分两种口径：「截断记 0」和原规则一样，被截断就是 truncated、0 分；「截断不管」是截断前有完整 boxed 就照判。'
         '没有完整 boxed 的：被截断记 truncated，否则 no_boxed。', '',
         '**这只是诊断：不改 verifier，不改报告第三节的数，选型仍按「已定决定」第 3 条（最后一个 boxed、截断记 0）。**', '',
         '### (b) 「续写出新题目」的判法', '',
         new_problem.__doc__.split('规则：')[1].strip().replace('\n       ', '').replace('\n    ', '\n'), '',
         '一个回答只要有一段满足就算续写出新题。', '']
    flagged = g[g['new_rule']]
    rest = g[g['long_tail'] & ~g['new_rule'] & g['cand_min'].notna()]
    lo = flagged.loc[flagged['new_contain'].astype(float).idxmax()]
    hi = rest.loc[rest['cand_min'].astype(float).idxmin()]
    L += [f'阈值 {NEWQ_THR} 是看过下面这些回答之后定的：判成新题的回答里，触发段落的包含率最高 {lo["new_contain"]:.2f}'
          f'（{lo["model_tag"]} {lo["pid"]} 第 {lo["sample"]} 次）；没判成新题的回答里，候选段落的包含率最低 {hi["cand_min"]:.2f}'
          f'（{hi["model_tag"]} {hi["pid"]} 第 {hi["sample"]} 次，人工看是在重做原题）。中间空隙很窄，换一批数据要重看。', '']

    L += ['### (a)(b) 条数', '', '| | A | B |', '|---|---|---|']
    rows = []
    for t in TAGS:
        s = g[g.model_tag == t]
        lt = s[s['long_tail']]
        rows.append([len(s), int((s['n_complete'] > 0).sum()), int(lt.shape[0]),
                     int((lt['finish_reason'] != 'length').sum()), int((lt['finish_reason'] == 'length').sum()),
                     int(lt['new_rule'].sum()), int(lt['new_manual'].sum())])
    names = ['回答数', '有完整 boxed', '(a) 第一个 boxed 之后超过 200 字符', '　其中正常结束（stop）', '　其中被截断（length）',
             '(b) 规则判为续写出新题', '(b) Claude 逐条看过后的条数']
    for k, nm in enumerate(names):
        L.append(f'| {nm} | {rows[0][k]} | {rows[1][k]} |')
    ok_review = {t: (int(g[(g.model_tag == t) & g['long_tail']].shape[0]),
                     int(g[(g.model_tag == t) & g['long_tail']]['new_rule'].sum())) == REVIEWED[t] for t in TAGS}
    L += ['', '人工核对（Claude 逐条看了 A 的 67 条、B 的 22 条第一个 boxed 之后的文字，不是用户标注）：']
    if all(ok_review.values()):
        L += ['- 规则判成新题的 A 28 条都是新题（和原题无关的另一道题的题干，多数接着就开始解）；B 规则判 0 条，人工看也是 0 条，'
              'B 的长续写都是重做、验算、改答案。']
        for (t, pid, s), why in MANUAL_EXTRA.items():
            L.append(f'- 规则漏判 1 条：{t} {pid} 第 {s} 次，{why}。')
        for (t, pid, s), why in EDGE.items():
            L.append(f'- 边界 1 条，不计入：{t} {pid} 第 {s} 次，{why}。把这种也算上，A 是 '
                     f'{rows[0][6] + 1} 条。')
    else:
        L.append(f'- **这次的条数和看过时的不一致（看过时：{REVIEWED}），上面的人工结论不适用，要重看。**')

    lt_a = g[(g.model_tag == 'A') & g['new_rule']].sort_values(['pid', 'sample'])
    pick = random.Random(SEED_SHOW).sample(list(lt_a.index), 3)
    fa = g[(g.model_tag == 'A') & g['new_rule']]
    L += ['', f'A 规则判为新题的 {len(fa)} 条里，被截断（length）{int((fa["finish_reason"] == "length").sum())} 条；'
          f'原判定：' + '、'.join(f'{k} {v}' for k, v in fa['status'].value_counts().items()) + '。']
    L += ['', f'### (b) 抽 3 条（A 规则判为新题的 {len(lt_a)} 条里，种子 {SEED_SHOW}）：第一个 boxed 之后的前 300 个字符', '']
    for i in sorted(pick, key=lambda i: (g.at[i, 'pid'], g.at[i, 'sample'])):
        r = g.loc[i]
        close = boxed_spans(r['text'])[0][0]
        L += [f'A，pid {r["pid"]}，第 {r["sample"]} 次，判定 {r["status"]}，第一个 boxed {md_cell(r["first"])}，'
              f'标准答案 {md_cell(gold[r["pid"]])}；原题开头：{md_cell(prob[r["pid"]], 100)}', '',
              '````text', r['text'][close + 1:close + 301], '````', '']

    L += ['### (c) 被截断的回答', '', '| | A | B |', '|---|---|---|']
    cc = []
    for t in TAGS:
        tr = g[(g.model_tag == t) & (g['finish_reason'] == 'length')]
        hb = tr[tr['n_complete'] > 0]
        cc.append([len(tr), len(hb), int((hb['first_score'] == 1).sum()),
                   int((hb['first_status'] == 'wrong').sum()), int((hb['first_status'] == 'unparsable').sum()),
                   int((hb['first_status'] == 'error').sum())])
    for k, nm in enumerate(['被截断的回答', '截断前已有完整 boxed', '　其中第一个 boxed 判对', '　其中第一个 boxed 判错',
                            '　其中第一个 boxed 解析不出', '　其中 verifier error']):
        L.append(f'| {nm} | {cc[0][k]} | {cc[1][k]} |')

    L += ['', '### (d) 改按第一个 boxed 判分', '',
          '| 口径 | 模型 | 可解析率 | 截断率 | 正确率（全部回答） | 正确率（只算可解析的） | 4 次全对的题 | 4 次全错的题 | 有对有错 | 含 error 的题 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for name in ['最后一个 boxed，截断记 0（原口径，报告第三节）', '第一个 boxed，截断记 0', '第一个 boxed，截断不管']:
        for t in TAGS:
            s = g[g.model_tag == t].copy()
            if name.startswith('第一个'):
                trunc = s['finish_reason'] == 'length'
                has = s['n_complete'] > 0
                s['status'] = s['first_status']
                s['score'] = s['first_score']
                cut = trunc if name.endswith('记 0') else (trunc & ~has)
                s.loc[cut, ['status', 'score']] = ['truncated', 0]
                s.loc[~has & ~trunc, ['status', 'score']] = ['no_boxed', 0]
            n = len(s)
            parse = int(s['status'].isin(['correct', 'wrong']).sum())
            corr = int((s['score'] == 1).sum())
            k = per_problem(s)
            ks = [v for v in k.values() if v is not None]
            allc, allw = sum(v == 4 for v in ks), sum(v == 0 for v in ks)
            L.append(f'| {name} | {t} | {pct(parse, n)} | {pct(int((s["status"] == "truncated").sum()), n)} | '
                     f'{pct(corr, n)} | {pct(corr, parse)} | {allc} | {allw} | {len(ks) - allc - allw} | '
                     f'{sum(v is None for v in k.values())} |')
    L += ['', '分母：可解析率、截断率、正确率（全部回答）是 800 个回答；4 次全对、全错、有对有错按 200 道题数（含 error 的题不进三档）。',
          '', f'自检：只有一个完整 boxed、没被截断的回答（{len(one)} 条）第一个 boxed 就是最后一个，按第一个 boxed 重判和 '
          f'graded.jsonl 的判定不一致 {len(mismatch)} 条' + ('。' if mismatch.empty else
                                                     '：' + '；'.join(f'{r.model_tag} {r.pid} 第 {r.sample} 次'
                                                                     for r in mismatch.itertuples()) + '。') +
          f'第一个 boxed 判分重试后仍失败 {len(failed)} 条。', '']

    a5 = g[(g.model_tag == 'A') & (g.pid == 645601) & (g.status == 'wrong') & (g.pred == '24')]['sample'].tolist()
    a9 = g[(g.model_tag == 'A') & (g.pid == 571056) & (g.status == 'truncated')]['sample'].tolist()
    assert len(a5) == 1 and len(a9) == 1, (a5, a9)
    L += ['### 报告第三节 A5、A9 两题的 4 次回答', '',
          f'A5 是 pid 645601 第 {a5[0]} 次（wrong，最后一个 boxed 24），A9 是 pid 571056 第 {a9[0]} 次（截断）。'
          '下面列这两题 A 的全部 4 次：', '',
          '| pid | 第几次 | 原判定 | 最后一个 boxed | 完整 boxed 个数 | 第一个 boxed | 按第一个 boxed | 之后字符数 | 规则判新题 |',
          '|---|---|---|---|---|---|---|---|---|']
    for pid in [645601, 571056]:
        for r in g[(g.model_tag == 'A') & (g.pid == pid)].sort_values('sample').itertuples():
            L.append(f'| {pid} | {r.sample} | {r.status} | {md_cell(r.pred, 40) if isinstance(r.pred, str) else "—"} | '
                     f'{int(r.n_complete)} | '
                     f'{md_cell(r.first, 40) if isinstance(r.first, str) else "—"} | {r.first_status or "—"} | {int(r.tail_len)} | '
                     f'{"是" if r.new_rule else ""} |')
    L += ['', f'标准答案：645601 是 {md_cell(gold[645601])}，571056 是 {md_cell(gold[571056])}。', '']
    return L, g, failed


def main():
    for p in (OUT, EV_ROUND, EV_CONT):
        if p.exists():
            sys.exit(f'{p} 已存在，不覆盖；要重出请先确认再手动挪走')

    al = pd.read_csv(AUDIT_LIST)
    a_gold, a_src = dict(zip(al.pid, al.answer.astype(str))), dict(zip(al.pid, al.source))
    ag = pd.read_json(AUDIT_GRADED, lines=True)
    ql = pd.read_csv(PRE_LIST)
    gold, src, prob = dict(zip(ql.pid, ql.answer.astype(str))), dict(zip(ql.pid, ql.source)), dict(zip(ql.pid, ql.text))
    g = pd.read_json(PRE_GRADED, lines=True)
    assert len(ag) == 180 and len(g) == 1600, (len(ag), len(g))
    assert set(g['finish_reason']) <= {'stop', 'length'}, set(g['finish_reason'])

    rows = [dict(dataset='审查试跑', model=r.model, sample=None, pid=r.pid, source=a_src[r.pid], gold=a_gold[r.pid],
                 status=r.status, pred=r.pred if isinstance(r.pred, str) else None) for r in ag.itertuples()]
    rows += [dict(dataset='预采样', model=r.model_tag, sample=r.sample, pid=r.pid, source=src[r.pid], gold=gold[r.pid],
                  status=r.status, pred=r.pred if isinstance(r.pred, str) else None) for r in g.itertuples()]
    L1, wrong = stat_rounding(rows)
    L2, g2, failed = stat_continuation(g.copy(), prob, gold)

    head = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    L = ['# A+ 第 2 步补充统计（诊断用）', '',
         f'由 `scripts/aplus/step2_addendum.py` 生成（Claude Code 写，12-20；仓库 HEAD {head}，脚本和本文件当时未提交）。'
         '只读已有的判分结果和回答原文：没有调 API，没有重新采样，没有改 verifier、报告第三节的数和选型规则。'
         '选型仍按 docs/PROJECT_STATE.md「已定决定」第 3 条。', '',
         '| 输入 | sha256 |', '|---|---|']
    for p in (AUDIT_GRADED, AUDIT_LIST, PRE_GRADED, PRE_LIST, VERIFIER):
        L.append(f'| `{p}` | `{sha(p)}` |')
    L += ['', f'明细（不提交）：`{EV_ROUND}`（全部判错回答）、`{EV_CONT}`（预采样 1,600 个回答，不含原文）。', ''] + L1 + L2

    OUT.write_text('\n'.join(L) + '\n', encoding='utf-8')
    pd.DataFrame([{k: r.get(k) for k in ['dataset', 'model', 'sample', 'pid', 'source', 'gold', 'status', 'pred',
                                         'gold_kind', 'hit', 'multi_hit', 'value']} for r in wrong]).to_csv(EV_ROUND, index=False)
    g2.drop(columns=['text']).to_csv(EV_CONT, index=False)
    print('写出', OUT, EV_ROUND, EV_CONT)
    if failed:
        print('第一个 boxed 判分重试后仍失败：', failed)


if __name__ == '__main__':
    main()
