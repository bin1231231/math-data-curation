"""
用途：把各部分的 markdown 片段（data/aplus/sections/）拼成 results/aplus/step0_report.md，
      末尾单列「对不上 / 缺失 / 还未知」：从 data/aplus/checks_*.json 收集（对不上 = 没通过的检查项；
      缺失、还未知 = 各脚本记下的 note），再加几条只能人工说明的事。
用法：python scripts/aplus/report.py [--seconds 各脚本用时，形如 align=10.9,b=8.7]
"""
import argparse
import json
import os
from datetime import datetime

import pandas as pd
import pyarrow.parquet as pq

from common import DATA, RES, SECTIONS, md_table

ORDER = ['align', 'a_inventory', 'b_checks', 'c_funnel', 'd_components']
STEP0_CHECKS = ['align', 'b', 'c', 'd', 'gsm8k', 'inventory']
SCRIPTS = ['align.py', 'a_gsm8k.py', 'a_inventory.py', 'b_checks.py', 'c_funnel.py', 'd_components.py', 'report.py']
# 第 0 步写出的文件：从 12-19 13:28 那版 step0_report.md 的文件表里取出来的固定清单。
# 不用 glob，因为 data/aplus/、results/aplus/ 里后来还有第 1 步的文件和备份。
# step0_report.md 这一行在覆盖前读取，记的是上一版报告的大小和行数。
STEP0_FILES = [
    'data/aplus/checks_align.json',
    'data/aplus/checks_b.json',
    'data/aplus/checks_c.json',
    'data/aplus/checks_d.json',
    'data/aplus/checks_gsm8k.json',
    'data/aplus/checks_inventory.json',
    'data/aplus/components.parquet',
    'data/aplus/docs_meta.parquet',
    'data/aplus/gsm8k_revision.json',
    'data/aplus/item_state.parquet',
    'data/aplus/pair_state.parquet',
    'data/aplus/variant_pairs.parquet',
    'data/raw/gsm8k_train.parquet',
    'results/aplus/step0_report.md',
    'results/aplus/trace10.md',
]
MANUAL = [
    ('说明', 'data/judge_all_085_fixed.jsonl 比 fix_failed.py 的提交早：12-13 那次会话里，fix_failed.py 跑完生成这个文件以后'
            '没有再改过就提交了（9f75e5b），可以视为同一版本。'),
    ('说明', 'B 里 import 的 scripts/full_error_rate.py 是工作区版本：含 12-13 未提交的格式修改和一个 assert，计算逻辑没变。'),
    ('说明', '环境：这一轮往 mathdedup 装了 math-verify 0.9.0（antlr4-python3-runtime 4.13.2，sympy 1.14.0，'
            'latex2sympy2_extended 1.11.0）；其余没动。'),
    ('还未知', 'C 的 c1–c5、多个值、多小问规则、答案类型归类，以及 D 的遮数规则，都是我按你给的描述写的操作定义，'
              '不是定稿；数出来的数只用于你定方案。'),
]


def describe(p):
    if p.endswith('.parquet'):
        f = pq.ParquetFile(p)
        return f'{f.metadata.num_rows:,} 行', ', '.join(f.schema_arrow.names)
    if p.endswith('.json'):
        return '—', 'JSON'
    with open(p, encoding='utf-8') as f:
        return f'{sum(1 for _ in f):,} 行（文本）', '—'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', default='')
    args = ap.parse_args()

    parts = []
    for name in ORDER:
        with open(f'{SECTIONS}/{name}.md', encoding='utf-8') as f:
            parts.append(f.read().rstrip())

    bad, notes = [], []
    for p in [f'{DATA}/checks_{x}.json' for x in STEP0_CHECKS]:          # 只读第 0 步的；checks_e.json 是第 1 步的
        d = json.load(open(p, encoding='utf-8'))
        n_ok = sum(it['ok'] for it in d['items'])
        notes.append(('说明', f'{os.path.basename(p)}：{n_ok} / {len(d["items"])} 项检查通过'))
        bad += [f'- {d["part"]}：{it["name"]}：实际 {it["got"]}，期望 {it["want"]}（{it["src"]}）' for it in d['items'] if not it['ok']]
        notes += [(n['kind'], n['text']) for n in d['notes'] if n['kind'] != '说明' or '用时' not in n['text']]
    # judge_all_085_fixed.jsonl 早于脚本提交这一条，MANUAL 里已经说明了（同一会话里跑完没再改就提交）
    notes = [(k, t) for k, t in notes if not t.startswith('data/judge_all_085_fixed.jsonl（')]
    notes = sorted(notes, key=lambda kt: not kt[1].startswith('checks_')) + MANUAL

    file_rows = [(p, f'{os.path.getsize(p) / 1e6:.2f} MB', *describe(p)) for p in STEP0_FILES]

    head = ['# A+ 第 0 步：追溯和口径核对 + 数字变式「数数」', '',
            f'生成时间 {datetime.now():%Y-%m-%d %H:%M}。脚本在 `scripts/aplus/`（{", ".join(SCRIPTS)}），按顺序在仓库根目录跑：'
            '`python scripts/aplus/align.py` → `a_gsm8k.py` → `a_inventory.py` → `b_checks.py` → `c_funnel.py` → '
            '`d_components.py` → `report.py`。只读：没覆盖 data/、results/ 下已有的任何文件，没调 DeepSeek、没训练。',
            '编号：triggers、judge_all 里的 i、j 都是 load_docs() 的行号（精确去重后）；要拿 raw 的其他列一律经过 '
            '`data/aplus/docs_meta.parquet`（docs_row → raw_row）。每个数后面写了出处和分母。', '']
    if args.seconds:
        secs = dict(x.split('=') for x in args.seconds.split(','))
        head += ['各脚本用时（从头重跑一遍，秒）：' + '，'.join(f'{k} {float(v):.1f}' for k, v in secs.items())
                 + f'；合计 {sum(float(v) for v in secs.values()):.0f} 秒。', '']

    tail = ['## 对不上 / 缺失 / 还未知', '',
            '### 对不上', '', *(bad or ['- 没有：所有检查项都和期望值一致（期望值是之前报过的数；见各节）。']), '',
            '### 缺失', '', *([f'- {t}' for k, t in notes if k == '缺失'] or ['- 没有。']), '',
            '### 还未知（需要你定，或查不到）', '', *[f'- {t}' for k, t in notes if k == '还未知'], '',
            '### 其他说明', '', *[f'- {t}' for k, t in notes if k == '说明'], '',
            '## 这一轮新写的文件（都没提交）', '',
            md_table(['路径', '大小', '行数', '列'], file_rows), '']

    text = '\n\n'.join(['\n'.join(head)] + parts + ['\n'.join(tail)]) + '\n'
    text = text.replace(os.path.expanduser('~') + os.sep, '~/')       # 报告要提交，不留本机家目录
    with open(f'{RES}/step0_report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'写好 {RES}/step0_report.md，{len(text):,} 字；对不上 {len(bad)} 项')


if __name__ == '__main__':
    main()
