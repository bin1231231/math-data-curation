"""
scripts/aplus/verifier.py 的边界用例（Claude Code 写，12-20）。每条写人工预期，「谁定」列注明是谁定的：
百分号三条是用户 12-20 定的（按数值算），其余是 Claude Code 按常规判法拟的，待用户过目。

用法（仓库根目录）：
  python tests/test_verifier.py            打印对照表（markdown），有任何一条不一致退出码 1
  pytest tests/test_verifier.py            同样的检查（环境里没装 pytest，目前用上一行跑）
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'aplus'))
import verifier                                    # noqa: E402
from verifier import grade, grade_many            # noqa: E402

U = '用户 12-20 定'
C = 'Claude 拟'
# (编号, 类别, 标准答案, 回答, finish_reason, 预期 score, 预期 status, 预期 conflict, 谁定)；status / conflict 为 None 表示不检查
CASES = [
    ('01', '分数和小数', r'\frac{1}{2}', r'So the answer is \boxed{0.5}.', 'stop', 1, 'correct', None, C),
    ('02', '分数和小数', '0.5', r'\boxed{\frac{1}{2}}', 'stop', 1, 'correct', None, C),
    ('03', '分数和小数', '0.5', r'\boxed{1/2}', 'stop', 1, 'correct', None, C),
    ('04', '负数', '-3', r'\boxed{-3}', 'stop', 1, 'correct', None, C),
    ('05', '负数', '-3', r'\boxed{3}', 'stop', 0, 'wrong', None, C),
    ('06', '负数', '-3', '\\boxed{\u22123}', 'stop', 1, 'correct', None, C),          # Unicode 减号
    ('07', '8 和 8.0', '8', r'\boxed{8.0}', 'stop', 1, 'correct', None, C),
    ('08', '8 和 8.0', '8.0', r'\boxed{8}', 'stop', 1, 'correct', None, C),
    ('09', '千分位', '1000', r'\boxed{1,000}', 'stop', 1, 'correct', None, C),
    ('10', '千分位', '1,000', r'\boxed{1000}', 'stop', 1, 'correct', None, C),
    ('11', '千分位', '1000', r'\boxed{1{,}000}', 'stop', 1, 'correct', None, C),
    ('12', '单位 / 美元', '8', r'\boxed{\$8}', 'stop', 1, 'correct', None, C),
    ('13', '单位 / 美元', '8', r'\boxed{$8}', 'stop', 1, 'correct', None, C),
    ('14', '单位 / 美元', '8', r'\boxed{8 \text{ dollars}}', 'stop', 1, 'correct', None, C),
    ('15', '单位 / 美元', '8', r'\boxed{8 dollars}', 'stop', 1, 'correct', None, C),
    ('16', '单位 / 美元', '8', r'\boxed{8 \text{ cm}}', 'stop', 1, 'correct', None, C),
    ('17', '单位 / 美元', '8', r'\boxed{8\,\mathrm{cm}}', 'stop', 1, 'correct', None, C),
    ('18', '百分号', '8', r'\boxed{8\%}', 'stop', 0, 'wrong', None, U),
    ('19', '百分号', r'8\%', r'\boxed{8}', 'stop', 0, 'wrong', None, U),
    ('20', '百分号', r'8\%', r'\boxed{0.08}', 'stop', 1, 'correct', None, U),
    ('21', '百分号', r'8\%', r'\boxed{8\%}', 'stop', 1, 'correct', None, C),
    ('22', '百分号', '8%', r'\boxed{8 percent}', 'stop', 1, 'correct', None, C),
    ('23', '差 100 倍、没有百分号', '0.08', r'\boxed{8}', 'stop', 0, 'wrong', None, C),
    ('24', '过程出现正确数字、结论错', '12',
     r'She has 3 \times 4 = 12 apples, then gives away 2, so \boxed{10}.', 'stop', 0, 'wrong', None, C),
    ('25', '空回答', '12', '', 'stop', 0, 'no_boxed', None, C),
    ('26', '没有 boxed', '12', 'The answer is 12.', 'stop', 0, 'no_boxed', None, C),
    ('27', '两个 boxed 矛盾', '5', r'First guess \boxed{5}. Wait, recheck: \boxed{7}.', 'stop', 0, 'wrong', True, C),
    ('28', '两个 boxed 矛盾', '5', r'\boxed{7}. Actually it is \boxed{5}.', 'stop', 1, 'correct', True, C),
    ('29', '两个 boxed 一致', '0.5', r'\boxed{\frac{1}{2}}, i.e. \boxed{0.5}', 'stop', 1, 'correct', False, C),
    ('30', '截断', '12', r'... so \boxed{12}. Let me double check this by', 'length', 0, 'truncated', None, C),
    ('31', '截断', '12', 'Let me compute 3 times 4, which', 'length', 0, 'truncated', None, C),
    ('32', '嵌套花括号', r'\frac{3}{4}', r'\boxed{\frac{3}{4}}', 'stop', 1, 'correct', None, C),
    ('33', '嵌套花括号', r'\{1, 2\}', r'\boxed{\{2, 1\}}', 'stop', 1, 'correct', None, C),
    ('34', 'boxed 没闭合', '12', r'so \boxed{12', 'stop', 0, 'no_boxed', None, C),
    ('35', '标准答案为空', '', r'\boxed{12}', 'stop', None, 'error', None, C),
    ('36', '数据里的标准答案写法', r'40\mathrm{~}', r'\boxed{40}', 'stop', 1, 'correct', None, C),
    ('37', '数据里的标准答案写法', '124:325', r'\boxed{\frac{124}{325}}', 'stop', 1, 'correct', None, C),
    ('38', '回答带变量名', '5', r'\boxed{x = 5}', 'stop', 1, 'correct', None, C),
]


def show(s, n=60):
    s = '' if s is None else str(s).replace('\n', ' ').replace('|', '\\|')
    return s if len(s) <= n else s[:n - 1] + '…'


def run_cases():
    rows = []
    for cid, kind, gold, resp, fr, want_s, want_st, want_c, by in CASES:
        r = grade(resp, gold, fr)
        ok = r['score'] == want_s and (want_st is None or r['status'] == want_st) and \
            (want_c is None or r['conflict'] == want_c)
        want = f'{want_s} {want_st or ""}' + (f' conflict={want_c}' if want_c is not None else '')
        got = f'{r["score"]} {r["status"]}' + (f' conflict={r["conflict"]}' if want_c is not None else '') + \
            (f' ({r["note"]})' if r['note'] else '') + (f' [{r["error"]}]' if r['error'] else '')
        rows.append((cid, kind, gold, resp, fr, want, got, ok, by))
    return rows


def slow_grade(response, gold, finish_reason=None):
    """模拟判得很慢（卡在 C 代码里）的那种：标准答案是 SLEEP 时睡 5 秒"""
    if gold == 'SLEEP':
        time.sleep(5)
    return grade(response, gold, finish_reason)


def check_error_paths():
    """超时 / 报错 → error：① math-verify 抛超时（打开 raise_on_error 后）；② 批量判定时硬超时杀进程、重试后仍失败"""
    out = []
    from math_verify.errors import TimeoutException
    real = verifier.verify

    def boom(*a, **k):
        raise TimeoutException('Timeout during comparison')
    verifier.verify = boom
    try:
        r = grade(r'\boxed{12}', '12', 'stop')
    finally:
        verifier.verify = real
    out.append(('E1', 'math-verify 超时', '12', r'\boxed{12}（verify 抛 TimeoutException）', 'stop', 'None error',
                f'{r["score"]} {r["status"]} [{r["error"]}]', r['score'] is None and r['status'] == 'error', C))
    items = [dict(response=r'\boxed{12}', gold='12', finish_reason='stop'),
             dict(response=r'\boxed{12}', gold='SLEEP', finish_reason='stop'),
             dict(response=r'\boxed{0.5}', gold=r'\frac12', finish_reason='stop')]
    res, failed = grade_many(items, procs=2, limit=1, retries=1, fn=slow_grade, log=lambda *_: None)
    ok = [x['status'] for x in res] == ['correct', 'error', 'correct'] and [k for k, _ in failed] == [1]
    out.append(('E2', '批量硬超时', 'SLEEP（另两条 12、1/2）', '每条限 1 秒，重试 1 次', 'stop',
                'correct / None error / correct，失败清单只有第 2 条',
                ' / '.join(f'{x["score"]} {x["status"]}' for x in res) + f'；失败清单 {failed}', ok, C))
    return out


def test_cases():
    bad = [r for r in run_cases() if not r[7]]
    assert not bad, bad


def test_error_paths():
    bad = [r for r in check_error_paths() if not r[7]]
    assert not bad, bad


if __name__ == '__main__':
    rows = run_cases() + check_error_paths()
    print('| 编号 | 类别 | 标准答案 | 回答 | finish_reason | 人工预期 | 实际结果 | 一致 | 谁定预期 |')
    print('|---|---|---|---|---|---|---|---|---|')
    for cid, kind, gold, resp, fr, want, got, ok, by in rows:
        print(f'| {cid} | {kind} | `{show(gold, 30)}` | `{show(resp)}` | {fr} | {want} | {show(got, 90)} | '
              f'{"是" if ok else "**否**"} | {by} |')
    n_bad = sum(not r[7] for r in rows)
    print(f'\n共 {len(rows)} 条，一致 {len(rows) - n_bad}，不一致 {n_bad}')
    sys.exit(1 if n_bad else 0)
