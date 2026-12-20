"""
A+ 第 2 步汇报拼装（Claude Code 写，12-20）：results/aplus/step2_report.md，按一到四的顺序。
能算的部分每次现算：清单和输入的 sha256、verifier 测试表（跑 tests/test_verifier.py）、百分号三条的 math-verify 默认结果、
API 余额差和按价目算的费用对照。叙述部分来自 data/aplus/step2_sections/ 下手写的 *_notes.md、head.md、issues.md；
各部分的统计来自 audit_report.py、presample_report.py、cost_estimate.py 的输出（同一目录）。
输出已存在就拒绝写。用法（仓库根目录）：python scripts/aplus/report2.py
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from math_verify import parse, verify  # noqa: E402
from verifier import grade  # noqa: E402

SEC = Path('data/aplus/step2_sections')
EV = Path('data/aplus/step2_evidence')
OUT = Path('results/aplus/step2_report.md')
FILES = [('results/aplus/test_pairs_v1.csv', '锁定测试清单（只核对，不读内容）'),
         ('results/aplus/dev_pairs_v1.csv', '锁定开发清单（只核对，不读内容）'),
         ('data/aplus/gsm8k_like_families_v1.csv', '36 个像 GSM8K 的训练侧题组（step2_lists.py）'),
         ('data/aplus/presample_200.csv', '预采样 100 个题组 × (j, i) = 200 道（step2_lists.py，种子 20261220）'),
         ('data/aplus/audit_pilot60.csv', '审查试跑 60 道（step2_lists.py，种子 20261221）'),
         ('data/aplus/audit_pilot60_raw.jsonl', '三个模型的原始回答（audit_pilot.py）'),
         ('data/aplus/audit_pilot60_graded.jsonl', '逐条判分（audit_report.py）'),
         ('results/aplus/audit_pilot60_review.csv', '人工核对表（audit_report.py）'),
         ('data/aplus/presample/presample_A.jsonl', '预采样 A 的 800 个回答（presample.py，AutoDL）'),
         ('data/aplus/presample/presample_B.jsonl', '预采样 B 的 800 个回答（presample.py，AutoDL）'),
         ('data/aplus/presample/graded.jsonl', '预采样逐条判分（presample_report.py）')]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(name, required=True):
    p = SEC / name
    if not p.exists():
        if required:
            sys.exit(f'缺 {p}')
        return ''
    return p.read_text(encoding='utf-8').rstrip() + '\n'


def files_table():
    L = ['## 清单、输入和产物', '', '| 文件 | sha256 | 说明 |', '|---|---|---|']
    for p, d in FILES:
        L.append(f'| `{p}` | `{sha(p)}` | {d} |' if Path(p).exists() else f'| `{p}` | （不存在） | {d} |')
    return '\n'.join(L) + '\n'


def percent_table():
    cases = [('8', r'\boxed{8\%}', '0（用户 12-20 定）'), (r'8\%', r'\boxed{8}', '0（用户 12-20 定）'),
             (r'8\%', r'\boxed{0.08}', '1（用户 12-20 定）')]
    L = ['| 标准答案 | 回答 | 人工预期 | math-verify 0.9.0 默认（parse 整段回答 + verify） | verifier.py |',
         '|---|---|---|---|---|']
    for g, r, e in cases:
        x = grade(r, g, 'stop')
        L.append(f'| `{g}` | `{r}` | {e} | {"相等" if verify(parse("$" + g + "$"), parse(r)) else "不等"} | '
                 f'{x["score"]} {x["status"]}（{x["note"]}） |')
    return '\n'.join(L) + '\n'


def verifier_tests():
    r = subprocess.run([sys.executable, 'tests/test_verifier.py'], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        sys.exit('tests/test_verifier.py 失败：\n' + r.stdout[-2000:] + r.stderr[-2000:])
    return r.stdout.rstrip() + '\n'


def balance_table():
    b0 = json.loads((EV / 'balance_before.json').read_text())
    bk = json.loads((EV / 'balance_before_kimi.json').read_text())
    b1 = json.loads((EV / 'balance_after.json').read_text())
    b2 = json.loads((EV / 'balance_recheck.json').read_text())   # 最后一次读数，用它算总费用
    ds = lambda b: float(b['deepseek']['balance_infos'][0]['total_balance'])  # noqa: E731
    ks = lambda b: float(b['moonshot']['data']['available_balance'])  # noqa: E731
    g = pd.read_json('data/aplus/audit_pilot60_graded.jsonl', lines=True)
    c = g.groupby('model')['cost_yuan'].sum()
    out_k = g[g['model'] == 'kimi-k3.1-pro']['completion_tokens'].sum()
    dk1, dk, dd = ks(bk) - ks(b1), ks(bk) - ks(b2), ds(b0) - ds(b2)
    L = ['| 模型 | 余额读数（UTC） | 余额差（元，到最后一次读数） | 按官网价算（元） | 说明 |', '|---|---|---:|---:|---|',
         f'| deepseek-flash | {b0["utc"][:19]} {ds(b0):.2f} → {b1["utc"][:19]} {ds(b1):.2f} → {b2["utc"][:19]} '
         f'{ds(b2):.2f} | {dd:.2f} | {c["deepseek-flash"]:.2f} | 余额只到分；窗口里只有这 60 次试跑（冒烟测试那 1 次在'
         f'第一次读数之前）；后两次读数相同 |',
         f'| kimi-k3.1-pro | {bk["utc"][:19]} {ks(bk):.5f} → {b1["utc"][:19]} {ks(b1):.5f} → {b2["utc"][:19]} '
         f'{ks(b2):.6f} | {dk:.6f} | {c["kimi-k3.1-pro"]:.5f}（只含输入） | 60 次调用最晚 12:12:21 返回，12:16:50 时只扣了 '
         f'{dk1:.5f}，之后又扣了 {dk - dk1:.6f}，应是扣费延迟入账。按最后一次读数反推输出价 ≈（{dk:.6f} − '
         f'{c["kimi-k3.1-pro"]:.5f}）÷ {out_k:,} × 1e6 = {(dk - c["kimi-k3.1-pro"]) / out_k * 1e6:.1f} 元 / 百万 token'
         f'（推算：假设输入价 13、这个 key 在窗口里没有别的调用、扣费已全部入账；不是官网价） |',
         f'| hy4 | 没有余额接口可查 | — | {c["hy4"]:.2f} | 这是按目录价 × 50% 全额计费时的价格，没有独立核对；用量在 TokenHub 新人免费额度（每个语言模型 100 万 token）以内，实际很可能没有扣费，见「对不上」第 9 条 |']
    return '\n'.join(L) + '\n'


def main():
    if OUT.exists():
        sys.exit(f'拒绝：{OUT} 已存在，不覆盖')
    parts = [read('head.md'), files_table(),
             '## 一、verifier\n', read('verifier_notes.md'),
             '### 百分号三条：math-verify 默认行为和 verifier 的处理\n', percent_table(),
             '### 边界用例（tests/test_verifier.py，人工预期 vs 实际）\n', verifier_tests(),
             read('audit.md'), '### 费用核对：余额差 vs 按价目算\n', balance_table(), read('audit_notes.md'),
             read('presample.md'), read('presample_excl.md', required=False), read('presample_notes.md'),
             read('cost.md'), read('cost_notes.md'),
             read('issues.md')]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('x', encoding='utf-8') as f:
        f.write('\n'.join(parts))
    print(f'写好 {OUT}，{sum(p.count(chr(10)) for p in parts)} 行')


if __name__ == '__main__':
    main()
