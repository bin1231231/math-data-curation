"""
A+ 答案判定（verifier）。训练奖励、答案审查、评测共用这一份。
12-20 由 Claude Code 写（第 2 步，提交 ef26e99）；12-21 由 Claude Code 改成严格口径（用户 12-21 定），同日按用户定的
7a（变量名 = 值）、7b（限定词 → hedged）再补两处（严格口径第一版 sha256 7732d0b4…，GRPO 试跑 pilot_run1 用的是第一版）；
12-22 由 Claude Code 按用户当天定的规则改 7b（限定词看位置、加拒答词和条件词，PROJECT_STATE 决定 19）。改之前的第二版 sha256
592ffbd2…（提交 3c60d9d 到 09e4199），学习率试跑和 96 步诊断试跑的训练奖励、评测用的都是第二版。
按 docs/PROJECT_STATE.md 决定 7，5 段小逻辑都由 Claude Code 写，用户读规则和用例表过讲懂关，不独立重写；
会进报告的数用交叉核对（verifier 判定、强模型、用户人工核对）。

判定规则（按顺序，先命中先返回）：
1. finish_reason == 'length'（被截断）→ 0，status = truncated。前面已经出现过 boxed 也一样。
2. 从回答里取全部「完整」的 \\boxed{...}：花括号按层数配对，\\{ \\} 不算层；没闭合的不算。一个都没有 → 0，no_boxed。
3. 多个 boxed：按最后一个判。前面某个 boxed 和最后一个判不相等（或解析不出）时另记 conflict = True，分数不变。
4. 清理（标准答案和最后一个 boxed 做同样的清理）：
   a. 旧清理 clean()：去掉 \\$ 和 $；整段是「数 + 纯英文单词」（8 dollars）时只留数，单词是 percent 时换成 \\%。
   b. 12-21 加（规则 ①）：\\text{…}、\\mathrm{…} 等文字片段里没有数字的，整段去掉（单位、货币、per book、hours），
      紧跟的单位指数（m^2 的 ^2）一起去掉；片段里有 or / and / 逗号 / 分号 / 括号这类连接的，换成分隔符；
      内容是 percent / % 的换成 \\%；\\mathrm{e} 这类单个字母保留。片段里有数字的，拆掉外壳、去掉其中的英文单词。
      再去掉货币符号（Rs.、₹、€、£、¥、USD、INR）、单独的句点、千分位（1,000、1{,}000、1\\,000 只认三位一组）。
      清理后什么都不剩时，退回 a 的结果。
   c. 7b（用户 12-21 定，12-22 改）：最后一个 boxed 里有下面两类词之一 → score 0，status = hedged。不分大小写，写在 \\text{} 里的
      也算；前面紧挨反斜杠或字母的不算（\\over、\\underline、overall 不算）。在旧清理 clean() 之前找，免得「5 only if …」先被削成 5。
      (a) 限定词，后面紧跟着数才算：approximately、approx、approx.、about、around、nearly、roughly、almost、at least、at most、
          more than、less than、over、under、up to。中间可以隔空白、间距命令、花括号、\\text{（\\mathrm{ 等同类命令一样）、货币符号、
          左括号（含 \\left）、负号；数指数字、小数点开头、\\frac、\\dfrac、\\sqrt。后面不是数的，按规则 ① 当说明文字去掉。
      (b) 拒答词和条件词，出现就算，不看位置：cannot、can't、can not、not (be / uniquely / enough) determined / unique /
          possible / information、undetermined、indeterminate、no (unique / real / valid) solution(s) / answer、no such、
          insufficient、impossible、does not exist、only if、unless。括号里的词可以没有，也可以连着出现（not be uniquely
          determined）。单独的 if 不算（用户没定这个词）。
      另记 side_match：把命中的词去掉后按 5 拆值，有没有一个值和标准答案相等（标准答案是多个值时整段比）。训练奖励、评测记 0；
      答案审查和 multi_value 一样看 side_match（audit_agree()）。只看回答这一边，标准答案不查这些词。
      已知代价：限定词写在数后面的接不住（15 \\text{ at most} 判对）；词表以外的拒答说法（如 not enough data）也接不住。
5. 拆值（规则 ②，12-21 加）：清理后的串在最外层按 =、\\approx、≈、\\sim、~、逗号、分号、\\quad、\\Rightarrow、
   or / and 切开；最外层前面有空白的括号也算一个单独的值（5.4 (5 h 24 min)）；两个数字之间只有空白时算两个值
   （5 34）；整段是 (3, 4)、[1, 2)、\\{1, 2\\} 这类容器时按元素算。
   - 标准答案本身切出多个值（元组、区间、集合、列表）→ 不做下面的判断，照旧：clean() 后整段交给 math-verify 比。
   - 标准答案是单个值、回答切出多个值 → score 0，status = multi_value（不挑一边）；另记 side_match：
     有没有哪一个值和标准答案相等（训练奖励、评测一律记 0；答案审查时 side_match = True 算和标准答案一致，
     见 audit_agree()）。例外：恰好是「名字 = 一个值」时按右边的值判。名字：单个字母（x = 20，note single_letter_var）；
     12-21 补（7a，用户定）：等号左边没有数字、也没有运算符（+ - × ÷ / ^、\\times、\\div、\\cdot、\\frac、\\sqrt 等），
     只有字母、下标（x_1、a_{n}，下标里可以有数字和字母、不能有运算符）、撇号（'、\\prime、^{\\prime}）、
     \\angle 这类命令、花括号时也按右边的值判（AB = 5、x_1 = 3、\\angle ABC = 30^\\circ，note named_var）。
     左边有数字或运算符（2x = 10、x + y = 5）、括号（P(A) = 0.3）、竖线等别的符号时仍是 multi_value。
   - 只剩一个值 → 用这个值和标准答案比（6）。
6. 比较：math-verify 0.9.0，parse('$' + 内容 + '$') 和 verify(标准答案, 回答)。
   - 回答解析不出 → 0，unparsable；标准答案解析不出 → error（不算 0 也不算 1）。
   - 百分号按数值算（用户 12-20 定）：8% = 0.08。标准答案 8、回答 8% → 错；标准答案 8%、回答 8 → 错；标准答案 8%、
     回答 0.08 → 对。只要任一边带百分号，就把两边都化成数值严格比（|差| ≤ 1e-6 × max(1, |标准答案|)）；
     有一边不是数时退回 verify，note 记 percent_fallback。
   - 和标准答案不相等时，再和 data/aplus/alt_answers_v1.csv 里这道题的可接受答案比（规则 ④，12-21 加）：只用「确认人」
     一栏不为空的行；相等 → correct，note 记 alt_answer。表里没确认的行不生效。
7. 超时或报错 → error，score = None（不算 0 也不算 1）。parse、verify 都打开 raise_on_error。批量判定（grade_many）
   时每条另有硬超时：超过就杀掉那个进程，换一个新进程重试；重试后仍失败的照样是 error，并列进失败清单。

grade() 返回 dict：
  score        1 / 0 / None
  status       correct / wrong / unparsable / multi_value / hedged / no_boxed / truncated / error
  pred         最后一个 boxed 的原文（没有就是 None）
  n_boxed      完整 boxed 的个数
  conflict     多个 boxed 互相矛盾
  side_match   只有 multi_value、hedged 才有：True / False / None（比较时出错）
  multi_reason 只有 multi_value 才有：切开的依据（= / ≈ / ~ / , / ; / paren / juxtapose / container / text_sep（文字片段里的
               or、and、逗号、括号）/ ⇒ / quad）
  note         percent_by_value / percent_fallback / alt_answer / single_letter_var / named_var / conflict_check_error / ''
  hedge        只有 hedged 才有：命中的限定词、拒答词、条件词（小写，按出现顺序，多个用 + 连）
  error        出错原因（只有 error 才有）
「可解析」：旧口径 status ∈ {correct, wrong}；multi_value、hedged 算不算由使用方写明（报告里两种都给）。

用法：
  from verifier import grade, grade_many, audit_agree
  grade(回答, 标准答案, finish_reason, pid=None)          单条（pid 用来查可接受答案表）
  grade_many([dict(response=…, gold=…, finish_reason=…, pid=…), …], procs=4, limit=30, retries=1)
                                                          批量，多进程 + 硬超时，返回 (结果列表, 失败清单)
"""
import csv
import hashlib
import multiprocessing as mp
import re
import time
from multiprocessing.connection import wait
from pathlib import Path

import sympy
from math_verify import parse, verify
from math_verify.errors import TimeoutException   # 注意：它继承 BaseException，except Exception 接不住

PARSE_TIMEOUT = 5      # math-verify 自带的超时（秒，signal，只在主线程有效）
VERIFY_TIMEOUT = 5
REL_TOL = 1e-6         # 百分数按数值比时的相对误差

PCT_RE = re.compile(r'%|\\percent\b')
NUM_WORDS_RE = re.compile(r'([-+−]?\s*\d[\d,]*(?:\.\d+)?)\s+([A-Za-z][A-Za-z.\s]*?)')
STATUSES = ('correct', 'wrong', 'unparsable', 'multi_value', 'hedged', 'no_boxed', 'truncated', 'error')

ALT_PATH = Path(__file__).resolve().parents[2] / 'data' / 'aplus' / 'alt_answers_v1.csv'
TEXT_CMD_RE = re.compile(r'\\(text|textrm|textbf|textit|textsf|mbox|mathrm)\s*\{')
SEP_WORDS_RE = re.compile(r'\b(or|and|approximately|approx|about|roughly|i\.e|equivalently)\b|[,;()\[\]]', re.I)
WORD_RE = re.compile(r'(?<![\\A-Za-z])[A-Za-z]{2,}(?![A-Za-z])')
MATH_WORDS = {'pi', 'sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'log', 'ln', 'lg', 'exp', 'sqrt', 'arcsin', 'arccos',
              'arctan', 'max', 'min', 'mod', 'gcd', 'lcm', 'infty'}
PCT_TEXT = {'%', '\\%', 'percent', 'per cent', 'percentage'}
CURRENCY_RE = re.compile(r'\\\$|\$|₹|€|£|¥|\\euro\b|\\pounds\b|\\yen\b|(?<![A-Za-z\\])(?:Rs|INR|USD)\.?(?![A-Za-z])')
THOUSANDS_RE = re.compile(r'(?<![\d.])\d{1,3}(?:(?:,|\{,\}|\\,)\d{3})+(?![\d])')
SEP_CMDS = {'approx': '≈', 'sim': '≈', 'simeq': '≈', 'Rightarrow': '⇒', 'implies': '⇒', 'Longrightarrow': '⇒',
            'quad': 'quad', 'qquad': 'quad'}
SEP_CHARS = {'=': '=', ',': ',', ';': ';', '~': '~', '≈': '≈', '≃': '≈', '\x00': 'text_sep'}
SPACE_CMDS = {',', ';', ':', '!', ' '}
JUX_RE = re.compile(r'(?<=\d)(?:\s|\\[,;:! ])+(?=-?\d)')
SINGLE_VAR_RE = re.compile(r'[A-Za-z]')
# 7b（12-22 版）：(a) 限定词，后面紧跟着数才算；(b) 拒答词、条件词，出现就算。词之间可以是空白、~、\ 或 \, 这类间距
_GAP = r'(?:\s|~|\\[ ,;:])+'


def _phrases(text):
    """'at least|up to' → 词之间的空格换成 _GAP 的正则"""
    return text.replace(' ', _GAP)


_NUM_NEXT = (r'(?=(?:\s|~|\\[ ,;:!]|\\q?quad(?![A-Za-z])|[{}(\[]|\\(?:text|textrm|textbf|textit|textsf|mbox|mathrm)(?=\s*\{)'
             r'|\\left(?![A-Za-z])|[₹€£¥]|\\(?:euro|pounds|yen)(?![A-Za-z])|(?:Rs|INR|USD)\.?(?![A-Za-z])|[-−])*'
             r'(?:\d|\.\d|\\d?frac(?![A-Za-z])|\\sqrt(?![A-Za-z])))')
_LIMIT = _phrases(r'approximately|approx\.?|about|around|nearly|roughly|almost|at least|at most|more than|less than|over|under|up to')
_REFUSE = _phrases(r"cannot|can['’]t|can not|not (?:(?:be|uniquely|enough) )*(?:determined|unique|possible|information)|undetermined"
                   r'|indeterminate|no (?:(?:unique|real|valid) )*(?:solutions?|answer)|no such|insufficient|impossible'
                   r'|does not exist|only if|unless')
HEDGE_RE = re.compile(r'(?<![\\A-Za-z])((?:' + _LIMIT + r')(?![A-Za-z])' + _NUM_NEXT + r'|(?:' + _REFUSE + r')(?![A-Za-z]))', re.I)
# 7a：名字里不能出现的命令（运算符、根号、分数、常数）
NAME_BAD_CMDS = {'frac', 'dfrac', 'tfrac', 'cfrac', 'sqrt', 'times', 'div', 'cdot', 'pm', 'mp', 'ast', 'sum', 'prod',
                 'int', 'over', 'circ', 'pi', 'infty', 'approx', 'sim', 'neq', 'le', 'ge', 'leq', 'geq', 'lt', 'gt'}
NAME_OP_RE = re.compile(r'[+\-*/^=<>×÷·−]|\\(?:' + '|'.join(sorted(NAME_BAD_CMDS)) + r')(?![A-Za-z])')


class Unparsable(Exception):
    def __init__(self, side):
        super().__init__(side)
        self.side = side


def extract_boxed(text):
    """回答里全部完整的 \\boxed{...} 的内容（按出现顺序）。花括号按层配对，反斜杠后面那个字符跳过（\\{ \\} 不算层）"""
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
        if m >= len(text):          # 没闭合：后面都在这个 boxed 里，不会再有完整的
            return out
        out.append(text[j + 1:m])
        i = m + 1


def clean(s):
    """去掉美元符号；整段是「数 + 纯英文单词」时只留数（percent 换成 \\%）"""
    s = str(s).replace('\\$', '').replace('$', '').strip()
    m = NUM_WORDS_RE.fullmatch(s)
    if m:
        words = m.group(2).strip().lower()
        s = m.group(1) + ('\\%' if words in ('percent', 'per cent') else '')
    return s


def _parse(s):
    return parse('$' + s + '$', parsing_timeout=PARSE_TIMEOUT, raise_on_error=True)


def _number(expr):
    """sympy 表达式 → 数值（复数），不是数就 None。8% 在 math-verify 里是 8*UnevaluatedExpr(1/100)，doit() 后是 2/25"""
    if not isinstance(expr, sympy.Basic):
        return None
    v = expr.doit()
    return complex(v) if v.is_number else None


def same(gold, pred):
    """清理过的标准答案、回答是否相等 → (bool, note)。解析不出抛 Unparsable('gold' / 'pred')；超时、报错原样抛"""
    g = _parse(gold)
    if not g:
        raise Unparsable('gold')
    p = _parse(pred)
    if not p:
        raise Unparsable('pred')
    if PCT_RE.search(gold) or PCT_RE.search(pred):
        a, b = _number(g[0]), _number(p[0])
        if a is not None and b is not None:
            return abs(a - b) <= REL_TOL * max(1.0, abs(a)), 'percent_by_value'
        return verify(g, p, timeout_seconds=VERIFY_TIMEOUT, raise_on_error=True), 'percent_fallback'
    return verify(g, p, timeout_seconds=VERIFY_TIMEOUT, raise_on_error=True), ''


def _match_brace(s, j):
    """s[j] == '{'：返回配对的 '}' 的位置，没闭合返回 None（反斜杠后一个字符跳过，和 extract_boxed 一样）"""
    depth, m = 0, j
    while m < len(s):
        ch = s[m]
        if ch == '\\':
            m += 2
            continue
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return m
        m += 1
    return None


def _strip_text(s):
    """规则 4b 的文字片段部分：没有数字的 \text{…} 去掉（连带单位指数），有连接词、逗号、括号的换成分隔符 \x00；
    percent 换成 \%；\mathrm{e} 这类单个字母保留；有数字的拆壳并去掉其中的英文单词"""
    out, i = [], 0
    while True:
        m = TEXT_CMD_RE.search(s, i)
        if not m:
            out.append(s[i:])
            return ''.join(out)
        out.append(s[i:m.start()])
        j = m.end() - 1
        k = _match_brace(s, j)
        if k is None:
            out.append(s[m.start():])
            return ''.join(out)
        inner, end = s[j + 1:k], k + 1
        c = inner.strip()
        if c.lower() in PCT_TEXT:
            rep = '\\%'
        elif re.search(r'\d', inner):
            body = _strip_text(inner)
            body = WORD_RE.sub(lambda w: w.group() if w.group().lower() in MATH_WORDS else ' ', body)
            rep = ' ' + body + ' '
        elif m.group(1) == 'mathrm' and re.fullmatch(r'[A-Za-z]', c):
            rep = s[m.start():end]
        else:
            ex = re.match(r'\s*\^\s*(?:\{\s*\d\s*\}|\d)', s[end:])
            if ex:
                end += ex.end()
            rep = ' \x00 ' if SEP_WORDS_RE.search(inner) else ' '
        out.append(rep)
        i = end


def normalize(s):
    """规则 4b：在 clean() 之后做。去文字片段、货币、单独的句点、千分位、\left \right；返回去掉首尾空白的串（可能为空）"""
    t = _strip_text(s)
    t = CURRENCY_RE.sub(' ', t)
    t = re.sub(r'\.(?!\d)', ' ', t)
    t = THOUSANDS_RE.sub(lambda m: re.sub(r'\{,\}|,|\\,', '', m.group()), t)
    t = re.sub(r'\\left(?![A-Za-z])|\\right(?![A-Za-z])', '', t)
    t = re.sub(r'(?<!\\)\\ ', ' ', t)                        # \ （反斜杠空格）就是空白
    return re.sub(r'\s+', ' ', t).strip()


def _trim(seg):
    """去掉首尾的空白和间距命令"""
    return re.sub(r'^(?:\s|\\[,;:! ]|\\quad|\\qquad)+|(?:\s|\\[,;:! ]|\\quad|\\qquad)+$', '', seg)


def _container(t):
    """整段是一个括号组（( [ \{ 开头，配对的收尾在最后；区间 [a, b) 也算）且里面最外层有逗号 → 元素列表，否则 None"""
    if t.startswith('\\{'):
        o = 2
    elif t[:1] in '([':
        o = 1
    else:
        return None
    depth, i = 0, 0
    while i < len(t):
        if t[i] == '\\':
            cmd = re.match(r'\\([A-Za-z]+|.)', t[i:])
            if cmd.group(1) == '{':
                depth += 1
            elif cmd.group(1) == '}':
                depth -= 1
                if depth == 0 and i + 2 < len(t):
                    return None
            i += len(cmd.group())
            continue
        if t[i] in '([{':
            depth += 1
        elif t[i] in ')]}':
            depth -= 1
            if depth == 0 and i + 1 < len(t):
                return None
        i += 1
    inner = t[o:-2] if t.endswith('\\}') else t[o:-1]
    parts, cur, depth, i = [], '', 0, 0
    while i < len(inner):
        ch = inner[i]
        if ch == '\\':
            cmd = re.match(r'\\([A-Za-z]+|.)', inner[i:]).group()
            depth += cmd == '\\{'
            depth -= cmd == '\\}'
            cur += cmd
            i += len(cmd)
            continue
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        if depth == 0 and ch in ',;':
            parts.append(cur)
            cur = ''
        else:
            cur += ch
        i += 1
    parts = [x for x in (_trim(x) for x in parts + [cur]) if x]
    return parts if len(parts) >= 2 else None


def _split(t):
    """规则 5：最外层切值 → [(值, 和前一个值之间的分隔依据)]。值去掉首尾空白，空的丢掉"""
    t = _trim(t)
    cont = _container(t)
    if cont is not None:
        return [(x, '' if k == 0 else 'container') for k, x in enumerate(cont)]
    pieces, cur, sep, depth, i, space = [], '', '', 0, 0, False

    def cut(label):
        nonlocal cur, sep
        pieces.append((cur, sep))
        cur, sep = '', label
    while i < len(t):
        ch = t[i]
        if ch == '\\':
            tok = re.match(r'\\([A-Za-z]+|.)', t[i:], re.S)
            if tok is None:                                 # 结尾孤立的反斜杠
                cur += ch
                i += 1
                continue
            cmd = tok.group(1)
            if cmd == '{':
                depth += 1
            elif cmd == '}':
                depth -= 1
            if depth == 0 and cmd in SEP_CMDS:
                cut(SEP_CMDS[cmd])
                space = False
            else:
                cur += tok.group()
                space = cmd in SPACE_CMDS
            i += len(tok.group())
            continue
        if ch in '([{':
            if ch in '([' and depth == 0 and space and _trim(cur):
                cut('paren')
            depth += 1
        elif ch in ')]}':
            depth -= 1
        elif depth == 0 and ch in SEP_CHARS and not (ch == '=' and (t[i - 1:i] in ('<', '>', '!') or t[i + 1:i + 2] == '=')):
            cut(SEP_CHARS[ch])
            space = False
            i += 1
            continue
        cur += ch
        space = ch.isspace()
        i += 1
    pieces.append((cur, sep))
    out, carry = [], ''
    for seg, sp in pieces:
        carry = carry or sp
        seg = _trim(seg)
        if not seg:
            continue
        if seg[0] in '([' and _container(seg) is None and _match_paren(seg) == len(seg) - 1:
            inner = _split(seg[1:-1])                       # 括号里的值（5.4 (5 h 24 min) 的后半）单独拆
            for k, (x, s2) in enumerate(inner):
                out.append((x, (carry if k == 0 else s2) if out or k else ''))
            carry = ''
            continue
        jux = [x for x in JUX_RE.split(seg) if x.strip()]
        for k, x in enumerate(jux):
            out.append((x.strip(), ('' if not out else carry) if k == 0 else 'juxtapose'))
        carry = ''
    return out


def _match_paren(seg):
    """seg[0] 是 ( 或 [：返回配对收尾的位置（类型不必相同），没有返回 -1"""
    depth = 0
    for i, ch in enumerate(seg):
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
            if depth == 0:
                return i
    return -1


def _is_name(s):
    """7a：等号左边是不是一个「名字」——只有字母、下标（里面不能有运算符）、撇号、命令（不在 NAME_BAD_CMDS 里）、花括号、
    空白，没有数字（下标里的除外）、运算符、括号、竖线等别的符号；至少有一个字母或命令"""
    i, has = 0, False
    while i < len(s):
        ch = s[i]
        if ch.isalpha() or ch in '∠△':
            has, i = True, i + 1
        elif ch.isspace() or ch in "'{}":
            i += 1
        elif ch == '_':
            m = re.match(r'_\s*(\{[^{}]*\}|[A-Za-z0-9]|\\[A-Za-z]+)', s[i:])
            if not m or NAME_OP_RE.search(m.group(1)):
                return False
            i += m.end()
        elif ch == '^':
            m = re.match(r'\^\s*(?:\\prime|\{\s*(?:\\prime\s*|\'\s*)+\})', s[i:])
            if not m:
                return False
            i += m.end()
        elif ch == '\\':
            m = re.match(r'\\([A-Za-z]+)', s[i:])
            if not m or m.group(1) in NAME_BAD_CMDS:
                return False
            has, i = True, i + m.end()
        else:                                               # 数字、运算符、括号、竖线等
            return False
    return has


def _values(s):
    """清理后的串 → (值的列表, 切开依据, note)。恰好「名字 = 一个值」时只留右边：单个字母 note = single_letter_var，
    7a 的名字（AB、x_1、\\angle ABC）note = named_var"""
    parts = _split(s)
    vals = [x for x, _ in parts]
    reason = '+'.join(dict.fromkeys(sp for _, sp in parts[1:] if sp))
    if len(parts) == 2 and parts[1][1] == '=':
        if SINGLE_VAR_RE.fullmatch(vals[0]):
            return vals[1:], '', 'single_letter_var'
        if _is_name(vals[0]):
            return vals[1:], '', 'named_var'
    return vals, reason, ''


def _side(gs, pv):
    """multi_value、hedged 的 side_match：pv 里有没有一个值和 gs 相等；比较时出错（不是解析不出）记 None"""
    side = False
    for v in pv:
        try:
            eq, _ = same(gs, v)
        except Unparsable:
            continue
        except (Exception, TimeoutException):
            side = None
            continue
        if eq:
            return True
    return side


def _judge(gold, pred, alts):
    """规则 4–6（不含截断、没有 boxed）。返回 dict(score, status, note, side_match, multi_reason)；
    标准答案解析不出抛 Unparsable('gold')，超时和其他报错原样抛"""
    g0, p0 = clean(gold), clean(pred)
    gv, _, _ = _values(normalize(g0) or g0)
    raw = pred.replace('\\$', '').replace('$', '')          # 7b 在 clean() 之前找词，只先去掉美元符号
    hw = [re.sub(_GAP, ' ', m.group(1)).lower() for m in HEDGE_RE.finditer(raw)]
    if hw:                                                  # 7b：限定词、拒答词、条件词 → hedged，0 分，另记 side_match
        t = clean(HEDGE_RE.sub(' ', raw))
        if len(gv) != 1:                                    # 标准答案是多个值（或空）：去掉限定词后整段比
            try:
                side, _ = same(g0, t)
            except Unparsable as e:
                if e.side == 'gold':
                    raise
                side = False
            except (Exception, TimeoutException):
                side = None
        else:
            if not _parse(gv[0]):
                raise Unparsable('gold')
            pv, _, _ = _values(normalize(t) or t)
            side = _side(gv[0], pv)
        return dict(score=0, status='hedged', note='', side_match=side, multi_reason='',
                    hedge='+'.join(dict.fromkeys(hw)))
    if len(gv) != 1:                                        # 标准答案是多个值（或空）：照旧整段比
        try:
            ok, note = same(g0, p0)
        except Unparsable as e:
            if e.side == 'gold':
                raise
            return dict(score=0, status='unparsable', note='', side_match=None, multi_reason='')
        return dict(score=int(ok), status='correct' if ok else 'wrong', note=note, side_match=None, multi_reason='')
    gs = gv[0]
    pv, reason, pnote = _values(normalize(p0) or p0)
    if len(pv) >= 2:
        if not _parse(gs):
            raise Unparsable('gold')
        return dict(score=0, status='multi_value', note=pnote, side_match=_side(gs, pv), multi_reason=reason)
    if not pv:
        if not _parse(gs):
            raise Unparsable('gold')
        return dict(score=0, status='unparsable', note=pnote, side_match=None, multi_reason='')
    try:
        ok, note = same(gs, pv[0])
    except Unparsable as e:
        if e.side == 'gold':
            raise
        return dict(score=0, status='unparsable', note=pnote, side_match=None, multi_reason='')
    if not ok:
        for a in alts:
            a0 = clean(a)
            av, _, _ = _values(normalize(a0) or a0)
            if len(av) == 1:
                ok2, _ = same(av[0], pv[0])
                if ok2:
                    return dict(score=1, status='correct', note=' '.join(x for x in (pnote, 'alt_answer') if x),
                                side_match=None, multi_reason='')
    return dict(score=int(ok), status='correct' if ok else 'wrong', note=' '.join(x for x in (pnote, note) if x),
                side_match=None, multi_reason='')


def load_alt(path=ALT_PATH):
    """可接受答案表（规则 ④）：只收「确认人」confirmed_by 不为空的行 → {pid 文字: [答案, …]}；表不存在 → {}"""
    out = {}
    if not Path(path).exists():
        return out
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if (row.get('confirmed_by') or '').strip() and (row.get('accepted_answer') or '').strip():
                out.setdefault(str(row['pid']).strip(), []).append(row['accepted_answer'].strip())
    return out


ALT = load_alt()
ALT_SHA256 = hashlib.sha256(ALT_PATH.read_bytes()).hexdigest() if ALT_PATH.exists() else None


def grade(response, gold, finish_reason=None, pid=None, alt=None):
    """单条判定，规则见文件开头。pid 用来查可接受答案表；alt 只给测试用（{pid 文字: [答案]}），默认用 ALT"""
    boxes = extract_boxed(response or '')
    r = dict(score=None, status=None, pred=boxes[-1] if boxes else None, n_boxed=len(boxes), conflict=False,
             side_match=None, multi_reason='', note='', hedge='', error='')
    if finish_reason == 'length':
        r.update(score=0, status='truncated')
        return r
    if not boxes:
        r.update(score=0, status='no_boxed')
        return r
    alts = (ALT if alt is None else alt).get(str(pid), []) if pid is not None else []
    try:
        r.update(_judge(gold, boxes[-1], alts))
    except Unparsable:
        r.update(status='error', error='标准答案解析不出')
        return r
    except (Exception, TimeoutException) as e:               # 超时和其他报错
        r.update(status='error', error=f'{type(e).__name__}: {str(e)[:120]}')
        return r
    last = boxes[-1].strip()
    try:
        for b in dict.fromkeys(x.strip() for x in boxes[:-1]):
            if b == last:
                continue
            try:
                eq = _judge(last, b, [])['status'] == 'correct'
            except Unparsable:
                eq = False
            if not eq:
                r['conflict'] = True
                break
    except (Exception, TimeoutException):
        r['note'] = (r['note'] + ' conflict_check_error').strip()
    return r


def audit_agree(r):
    """答案审查用（规则 5）：判对，或 multi_value / hedged（7b）且有一个值和标准答案相等，都算「和标准答案一致」"""
    return r.get('score') == 1 or (r.get('status') in ('multi_value', 'hedged') and r.get('side_match') is True)


# ---------------- 批量：多进程 + 硬超时 ----------------

def _worker(conn, fn):
    while True:
        item = conn.recv()
        if item is None:
            break
        try:
            conn.send(fn(**item))
        except (Exception, TimeoutException) as e:
            conn.send(dict(score=None, status='error', error=f'{type(e).__name__}: {str(e)[:120]}'))


def grade_many(items, procs=4, limit=30, retries=1, fn=grade, log=print):
    """items：[dict(response=…, gold=…, finish_reason=…)]。每条限时 limit 秒，超时就杀掉那个进程、换新进程。
    结果是 error 的（超时、报错）重试 retries 次。返回 (结果列表, 失败清单 [(下标, 原因)])。
    fn 只为自检里模拟「判得很慢」而留，正式用 grade"""
    ctx = mp.get_context('spawn')
    res = [None] * len(items)
    tries = [0] * len(items)
    queue = list(range(len(items)))
    slots = {}
    t0 = time.time()

    def start():
        a, b = ctx.Pipe()
        p = ctx.Process(target=_worker, args=(b, fn), daemon=True)
        p.start()
        b.close()
        slots[a] = [p, None, None]
        feed(a)

    def feed(c):
        if queue:
            k = queue.pop(0)
            tries[k] += 1
            c.send(items[k])
            slots[c][1:] = [k, time.time()]
        else:
            c.send(None)
            p = slots.pop(c)[0]
            p.join()
            c.close()

    def done(k, r):
        res[k] = r
        if r['status'] == 'error' and tries[k] <= retries:
            queue.append(k)

    for _ in range(min(procs, max(1, len(items)))):
        start()
    while slots:
        for c in wait(list(slots), timeout=0.5):
            k = slots[c][1]
            try:
                r = c.recv()
            except EOFError:
                p = slots.pop(c)[0]
                p.join()
                c.close()
                done(k, dict(score=None, status='error', error=f'进程意外退出，exitcode {p.exitcode}'))
                start()
                continue
            done(k, r)
            feed(c)
        now = time.time()
        for c in [c for c, s in slots.items() if s[2] is not None and now - s[2] > limit]:
            p, k, _ = slots.pop(c)
            p.kill()
            p.join()
            c.close()
            done(k, dict(score=None, status='error', error=f'超过 {limit} 秒，杀掉进程'))
            start()
        if not slots and queue:                              # 重试的条目在所有进程退出后才排进来
            for _ in range(min(procs, len(queue))):
                start()
    failed = [(k, r['error']) for k, r in enumerate(res) if r['status'] == 'error']
    log(f'判定 {len(items)} 条，用时 {time.time() - t0:.1f} 秒，error {len(failed)} 条')
    return res, failed
