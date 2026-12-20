"""
A+ 第 2 步：答案判定（verifier）。训练奖励、答案审查、评测共用这一份。
12-20 由 Claude Code 写。原定是用户自己写的 5 段小逻辑之一（答案校验），用户 12-20 决定这次例外由 Claude Code 写；
用户之后不看这份代码独立复现，复算这里出的数。

判定规则（按顺序，先命中先返回）：
1. finish_reason == 'length'（被截断）→ 0，status = truncated。前面已经出现过 boxed 也一样。
2. 从回答里取全部「完整」的 \\boxed{...}：花括号按层数配对，\\{ \\} 不算层；没闭合的不算。一个都没有 → 0，no_boxed。
3. 多个 boxed：按最后一个判。前面某个 boxed 和最后一个判不相等（或解析不出）时另记 conflict = True，分数不变。
   （用户 12-20 的建议：取最后一个、另记 conflict。）
4. 比之前，标准答案和最后一个 boxed 做同样的清理：去掉 \\$ 和 $；整段是「数 + 纯英文单词」（8 dollars、3.5 hours）时
   只留数，单词是 percent 时换成 \\%。然后用 math-verify 0.9.0：parse('$' + 内容 + '$') 和 verify(标准答案, 回答)。
   - 回答解析不出 → 0，unparsable；标准答案解析不出 → error（不算 0 也不算 1）。
   - 百分号按数值算（用户 12-20 定）：8% = 0.08。标准答案 8、回答 8% → 错；标准答案 8%、回答 8 → 错；标准答案 8%、
     回答 0.08 → 对。math-verify 0.9.0 的 grader 对百分数是宽松的（8 和 8% 互判相等），所以只要任一边带百分号，
     就把两边都化成数值严格比（|差| ≤ 1e-6 × max(1, |标准答案|)）；有一边不是数时退回 verify，note 记 percent_fallback。
5. 超时或报错 → error，score = None（不算 0 也不算 1）。math-verify 默认把超时和异常吞掉，当成「解析不出」或「不相等」；
   这里 parse、verify 都打开 raise_on_error。批量判定（grade_many）时每条另有硬超时：超过就杀掉那个进程，
   换一个新进程重试；重试后仍失败的照样是 error，并在返回的失败清单里列出来。

grade() 返回 dict：
  score     1 / 0 / None
  status    correct / wrong / unparsable / no_boxed / truncated / error
  pred      最后一个 boxed 的原文（没有就是 None）
  n_boxed   完整 boxed 的个数
  conflict  多个 boxed 互相矛盾
  note      percent_by_value / percent_fallback / conflict_check_error / ''
  error     出错原因（只有 error 才有）
「可解析」= 没截断、有 boxed、最后一个 boxed 能解析，即 status ∈ {correct, wrong}。

用法：
  from verifier import grade, grade_many
  grade(回答, 标准答案, finish_reason)                    单条，在当前进程里判（只有 math-verify 自带的 signal 超时）
  grade_many([dict(response=…, gold=…, finish_reason=…), …], procs=4, limit=30, retries=1)
                                                          批量，多进程 + 硬超时，返回 (结果列表, 失败清单)
"""
import multiprocessing as mp
import re
import time
from multiprocessing.connection import wait

import sympy
from math_verify import parse, verify
from math_verify.errors import TimeoutException   # 注意：它继承 BaseException，except Exception 接不住

PARSE_TIMEOUT = 5      # math-verify 自带的超时（秒，signal，只在主线程有效）
VERIFY_TIMEOUT = 5
REL_TOL = 1e-6         # 百分数按数值比时的相对误差

PCT_RE = re.compile(r'%|\\percent\b')
NUM_WORDS_RE = re.compile(r'([-+−]?\s*\d[\d,]*(?:\.\d+)?)\s+([A-Za-z][A-Za-z.\s]*?)')
STATUSES = ('correct', 'wrong', 'unparsable', 'no_boxed', 'truncated', 'error')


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


def grade(response, gold, finish_reason=None):
    """单条判定，规则见文件开头"""
    boxes = extract_boxed(response or '')
    r = dict(score=None, status=None, pred=boxes[-1] if boxes else None, n_boxed=len(boxes), conflict=False,
             note='', error='')
    if finish_reason == 'length':
        r.update(score=0, status='truncated')
        return r
    if not boxes:
        r.update(score=0, status='no_boxed')
        return r
    pred = clean(boxes[-1])
    try:
        ok, note = same(clean(gold), pred)
    except Unparsable as e:
        if e.side == 'gold':
            r.update(status='error', error='标准答案解析不出')
        else:
            r.update(score=0, status='unparsable')
        return r
    except (Exception, TimeoutException) as e:               # 超时和其他报错
        r.update(status='error', error=f'{type(e).__name__}: {str(e)[:120]}')
        return r
    r.update(score=int(ok), status='correct' if ok else 'wrong', note=note)
    last = boxes[-1].strip()
    try:
        for b in dict.fromkeys(x.strip() for x in boxes[:-1]):
            if b == last:
                continue
            try:
                eq, _ = same(clean(b), pred)
            except Unparsable:
                eq = False
            if not eq:
                r['conflict'] = True
                break
    except (Exception, TimeoutException):
        r['note'] = (r['note'] + ' conflict_check_error').strip()
    return r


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
