"""
scripts/aplus/verifier.py 的边界用例（Claude Code 写，12-20；12-21 加严格口径的用例）。每条写人工预期，「谁定」列注明是谁定的：
百分号三条是用户 12-20 定的（按数值算）；S01–S10 是用户 12-21 定的严格口径用例（GPT 12-21 的 4 条反例、2 条顺序反例、
x = 20、货币文字的正例和防误放、元组照旧）；其余是 Claude Code 拟的，待用户过目。
原有 40 条（01–38、E1、E2）的预期 12-21 没改。12-21 晚补 7a（变量名 = 值）、7b（限定词 → hedged）的用例 T01–T21：
用户在 7a、7b 里举的例子（AB = 5、x_1 = 3、\angle ABC = 30^\circ、2x = 10、x + y = 5，和 13 个限定词）标「用户 12-21 定」，
其余是 Claude Code 拟的边界。
12-22 用户改 7b（限定词看位置、加拒答词和条件词，PROJECT_STATE 决定 19）：T20、T21 的预期从「1 correct」改成「0 hedged」，其余 87 条
预期没动；新加 V01–V13，规则和预期都由用户 12-22 给，V01–V03 是第 2 步审查里 deepseek-flash 那 3 条回答的 boxed 原文。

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
U2 = '用户 12-21 定'
U3 = '用户 12-22 定'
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


# 12-21 严格口径：(编号, 类别, 标准答案, 最后一个 boxed 的内容, 预期 score, 预期 status, 预期 side_match, 谁定)
# side_match 为 None 表示不检查（非 multi_value、hedged 时 verifier 返回 None）
STRICT = [
    ('S01', 'GPT 反例：等式两边都是值', '5.4', r'5.4\text{ hours} = 5\text{ hours }34\text{ minutes}', 0, 'multi_value', True, U2),
    ('S02', 'GPT 反例：等式两边都是值', '20', r'20\ \text{m/s} = 82\ \text{km/h}', 0, 'multi_value', True, U2),
    ('S03', 'GPT 反例：≈ 两边', '70', r'70 \approx 12', 0, 'multi_value', True, U2),
    ('S04', 'GPT 反例：等式两边', '70', r'12 = 70', 0, 'multi_value', True, U2),
    ('S05', '顺序反例（S03 倒过来）', '70', r'12 \approx 70', 0, 'multi_value', True, U2),
    ('S06', '顺序反例（S04 倒过来）', '70', r'70 = 12', 0, 'multi_value', True, U2),
    ('S07', '单个字母变量 = 值', '20', r'x = 20', 1, 'correct', None, U2),
    ('S08', '货币文字：正例', '18', r'\text{Rs. }18', 1, 'correct', None, U2),
    ('S09', '货币文字：防误放（剩两个数）', '18', r'\text{Rs. }18\text{ per 2 books}', 0, 'multi_value', True, U2),
    ('S10', '标准答案是元组：照旧比', '(3, 4)', r'(3,4)', 1, 'correct', None, U2),
    ('S11', '单位带指数（m^2 一起去掉）', '759.36', r'759.36 \text{ m}^2', 1, 'correct', None, C),
    ('S12', '货币文字 + 千分位', '6500', r'\text{Rs. }6{,}500', 1, 'correct', None, C),
    ('S13', '两个数只隔着单位文字', '45', r'4 \text{ hours and } 4 \text{ minutes}', 0, 'multi_value', False, C),
    ('S14', '逗号列出两个值', '60', r'30, 60', 0, 'multi_value', True, C),
    ('S15', '值后面跟括号里的另一个值', '20', r'20\text{ m/s }(72\text{ km/h})', 0, 'multi_value', True, C),
    ('S16', '文字里的 or 连着两个值', '22.5', r'22.5\text{ km/h}\ \left(\text{or }\frac{45}{2}\text{ km/h}\right)', 0, 'multi_value', True, C),
    ('S17', '只有一个值、前面带 ≈', '5', r'\approx 5', 1, 'correct', None, C),
    ('S18', '标准答案是区间：照旧比', '[1, 2)', r'[1,2)', 1, 'correct', None, C),
    ('S19', '文字外的字母不当单位去掉（防误判对）', '2xy', r'2ab', 0, 'wrong', None, C),
    ('S20', 'percent 写在 \\text 里', r'50\%', r'50\text{ percent}', 1, 'correct', None, C),
    ('S21', '1\\,000 是千分位', '1000', r'1\,000', 1, 'correct', None, C),
    ('S22', '逗号后有空格不当千分位', '1000', r'1, 000', 0, 'multi_value', False, C),
    ('S23', '标准答案是 \\$ 千分位小数', r'\$56,067.31', r'56{,}067.31', 1, 'correct', None, C),
    ('S24', '没有数字的文字 = 值（只剩一个值）', '759.36', r'\text{Area} = 759.36', 1, 'correct', None, C),
    ('S25', '标准答案解析不出、回答多个值 → error', '', r'1, 2', None, 'error', None, C),
    # 7a：等号左边是名字（没有数字、运算符，只有字母、下标、撇号、\angle 这类命令）→ 按右边的值判
    ('T01', '7a 名字 = 值：两个字母', '5', r'AB = 5', 1, 'correct', None, U2),
    ('T02', '7a 名字 = 值：带下标', '3', r'x_1 = 3', 1, 'correct', None, U2),
    ('T03', '7a 名字 = 值：\\angle 命令', '30', r'\angle ABC = 30^\circ', 1, 'correct', None, U2),
    ('T04', '7a 反例：左边有数字', '5', r'2x = 10', 0, 'multi_value', False, U2),
    ('T05', '7a 反例：左边有运算符', '5', r'x + y = 5', 0, 'multi_value', True, U2),
    ('T06', '7a 名字 = 值：撇号', '5', r"a' = 5", 1, 'correct', None, C),
    ('T07', '7a 名字 = 值：\\overline', '5', r'\overline{AB} = 5', 1, 'correct', None, C),
    ('T08', '7a 反例：下标里有运算符', '5', r'a_{n+1} = 5', 0, 'multi_value', True, C),
    ('T09', '7a 反例：左边是分数', '5', r'\frac{a}{b} = 5', 0, 'multi_value', True, C),
    ('T10', '7a 边界：左边有括号（按字面规则算 multi_value）', '0.3', r'P(A) = 0.3', 0, 'multi_value', True, C),
    # 7b：改变数值含义的限定词 → hedged，0 分，side_match 看去掉限定词后的值
    ('T11', '7b 限定词写在 \\text 里', '5', r'\text{approximately } 5', 0, 'hedged', True, U2),
    ('T12', '7b 限定词不在 \\text 里', '5', r'about 5', 0, 'hedged', True, U2),
    ('T13', '7b 两个词的限定词、大写', '5', r'\text{At least } 5', 0, 'hedged', True, U2),
    ('T14', '7b more than', '12', r'\text{more than }12', 0, 'hedged', True, U2),
    ('T15', '7b up to + 单位', '5', r'\text{Up to } 5 \text{ people}', 0, 'hedged', True, U2),
    ('T16', '7b 限定词 + 错的值', '5', r'\text{approximately } 6', 0, 'hedged', False, C),
    ('T17', '7b 限定词 + 两个值（先判 hedged）', '57963.90', r'\$57{,}963.90\text{, approximately }\$58{,}000', 0, 'hedged', True, C),
    ('T18', '7b 反例：\\over 是分数命令，不是限定词', '0.5', r'{1 \over 2}', 1, 'correct', None, C),
    ('T19', '7b 反例：overall 不是 over', '5', r'5 \text{ hours overall}', 1, 'correct', None, C),
    ('T20', '7b approx.（12-22 用户改规则，原预期 1 correct）', '5', r'\text{approx. } 5', 0, 'hedged', True, U3),
    ('T21', '7b only if（12-22 用户改规则，原预期 1 correct）', '7', r'\text{It is }7\text{ mph only if equal times}', 0, 'hedged', True, U3),
    # 7b 12-22 版：(b) 拒答词、条件词出现就算；(a) 限定词后面紧跟着数才算
    ('V01', '7b 拒答词：pid 553778 原文', '50', r'\text{Cannot be determined uniquely as stated; requires a dollar–rupee conversion. '
     r'It would be }50\text{ ps only if “\$” was intended to mean rupees.}', 0, 'hedged', True, U3),
    ('V02', '7b 拒答词：pid 549663 原文', '133', r'\text{No solution under the literal wording; }133\text{ lb if “increases” is intended to '
     r'mean “changes/decreases” to }151\text{ lb}', 0, 'hedged', True, U3),
    ('V03', '7b 拒答词：pid 554395 原文', '7', r'\text{Running speed cannot be uniquely determined; every }r>4\text{ mph is possible. '
     r'(It is 7 mph only if the two events take equal times.)}', 0, 'hedged', True, U3),
    ('V04', '7b 拒答词：没有数', '3', r'\text{No solution exists under the given conditions}', 0, 'hedged', False, U3),
    ('V05', '7b 拒答词：no such', '5000', r'\text{No such capacity exists}', 0, 'hedged', False, U3),
    ('V06', '7b 拒答词 + 猜的值', '5', r'\text{The answer is not uniquely determined, but likely }5', 0, 'hedged', True, U3),
    ('V07', '7b 拒答词 + 猜的值', '5', r'\text{Insufficient information; }5\text{ is a guess}', 0, 'hedged', True, U3),
    ('V08', '7b 限定词和数之间隔货币符号', '5', r'\text{about } \$5', 0, 'hedged', True, U3),
    ('V09', '7b 限定词后面是 \\frac', '0.5', r'\text{at least } \frac{1}{2}', 0, 'hedged', True, U3),
    ('V10', '7b 反例：more than 后面不是数', '12', r'12 \text{ more than before}', 1, 'correct', None, U3),
    ('V11', '7b 反例：under 后面不是数', '20', r'20 \text{ years under the plan}', 1, 'correct', None, U3),
    ('V12', '7b 反例：over 后面不是数', '5', r'5 \text{ hours over the week}', 1, 'correct', None, U3),
    ('V13', '7b 已知代价：限定词写在数后面', '15', r'15 \text{ at most}', 1, 'correct', None, U3),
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


def run_strict():
    rows = []
    for cid, kind, gold, box, want_s, want_st, want_side, by in STRICT:
        r = grade('\\boxed{' + box + '}', gold, 'stop')
        ok = r['score'] == want_s and r['status'] == want_st and (want_side is None or r['side_match'] == want_side)
        want = f'{want_s} {want_st}' + (f' side_match={want_side}' if want_side is not None else '')
        got = f'{r["score"]} {r["status"]}' + (f' side_match={r["side_match"]} 依据 {r["multi_reason"]}'
                                               if r['status'] == 'multi_value' else '') + \
            (f' side_match={r["side_match"]} 限定词 {r["hedge"]}' if r['status'] == 'hedged' else '') + \
            (f' ({r["note"]})' if r['note'] else '') + (f' [{r["error"]}]' if r['error'] else '')
        rows.append((cid, kind, gold, r'\boxed{' + box + '}', 'stop', want, got, ok, by))
    return rows


def check_alt():
    """可接受答案表：没确认的行不生效；确认过的（这里用测试注入的表）才生效"""
    out = []
    gold, resp = '27.43', r'\boxed{\frac{192}{7}}'
    real = verifier.load_alt()
    r0 = grade(resp, gold, 'stop', pid=623492)
    out.append(('A1', '可接受答案表：确认人为空', gold, resp + '，pid 623492，用仓库里的表', 'stop',
                '0 wrong（表里两行确认人为空，不生效）', f'{r0["score"]} {r0["status"]}；生效条目 {real}',
                r0['status'] == 'wrong' and real == {}, C))
    r1 = grade(resp, gold, 'stop', pid=623492, alt={'623492': [r'\frac{192}{7}']})
    out.append(('A2', '可接受答案表：确认过的条目', gold, resp + '，pid 623492，注入确认过的表', 'stop',
                '1 correct (alt_answer)', f'{r1["score"]} {r1["status"]} ({r1["note"]})',
                r1['status'] == 'correct' and 'alt_answer' in r1['note'], C))
    r2 = grade(resp, gold, 'stop', pid=583019, alt={'623492': [r'\frac{192}{7}']})
    out.append(('A3', '可接受答案表：只对本题生效', gold, resp + '，pid 583019，同一张注入的表', 'stop',
                '0 wrong', f'{r2["score"]} {r2["status"]}', r2['status'] == 'wrong', C))
    return out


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


def test_strict():
    bad = [r for r in run_strict() + check_alt() if not r[7]]
    assert not bad, bad


if __name__ == '__main__':
    rows = run_cases() + check_error_paths() + run_strict() + check_alt()
    print('| 编号 | 类别 | 标准答案 | 回答 | finish_reason | 人工预期 | 实际结果 | 一致 | 谁定预期 |')
    print('|---|---|---|---|---|---|---|---|---|')
    for cid, kind, gold, resp, fr, want, got, ok, by in rows:
        print(f'| {cid} | {kind} | `{show(gold, 30)}` | `{show(resp)}` | {fr} | {want} | {show(got, 90)} | '
              f'{"是" if ok else "**否**"} | {by} |')
    n_bad = sum(not r[7] for r in rows)
    print(f'\n共 {len(rows)} 条，一致 {len(rows) - n_bad}，不一致 {n_bad}')
    sys.exit(1 if n_bad else 0)
