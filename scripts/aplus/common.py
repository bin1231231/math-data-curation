"""
A+ 第 0 步共用的东西：路径、检查记录、markdown 表格。
所有 aplus 脚本都在仓库根目录跑：python scripts/aplus/xxx.py
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # scripts/：exact_dedup、lsh_pairs、full_error_rate 等

DATA = 'data/aplus'
RES = 'results/aplus'
SECTIONS = f'{DATA}/sections'                       # 各部分的 markdown 片段，report.py 拼成 step0_report.md
META = f'{DATA}/docs_meta.parquet'                  # align.py 的输出：精确去重后每道题一行
TRIGGERS = 'data/triggers_085.parquet'
JUDGE = 'data/judge_all_085_fixed.jsonl'
NEAR = 'data/near_pairs.parquet'
RAW = 'data/raw/numinamath15.parquet'
SEED = 20261219

for d in (DATA, RES, SECTIONS):
    os.makedirs(d, exist_ok=True)


class Checks:
    """记下每个核对项（期望、实际、出处、分母）。对不上就先存盘再停下，不往下跑。"""

    def __init__(self, part):
        self.part = part
        self.path = f'{DATA}/checks_{part}.json'
        self.items = []
        self.notes = []
        self.t0 = time.time()

    def expect(self, name, got, want, src, denom=''):
        got, want = _plain(got), _plain(want)
        ok = got == want
        self.items.append({'name': name, 'got': got, 'want': want, 'ok': ok, 'src': src, 'denom': denom})
        self.save()
        print(f'  [{"OK" if ok else "对不上"}] {name}：实际 {got}，期望 {want}（{src}）', flush=True)
        if not ok:
            raise SystemExit(f'对不上，停下：{name}：实际 {got}，期望 {want}（{src}）')

    def note(self, kind, text):
        """kind：'缺失' / '还未知' / '说明'"""
        self.notes.append({'kind': kind, 'text': text})
        self.save()

    def save(self):
        with open(self.path, 'w', encoding='utf-8') as f:
            json.dump({'part': self.part, 'seconds': round(time.time() - self.t0, 1),
                       'items': self.items, 'notes': self.notes}, f, ensure_ascii=False, indent=1)


def _plain(x):
    """numpy 数字、集合、元组转成能写 json、能用 == 比的普通值"""
    if hasattr(x, 'item') and not isinstance(x, (list, tuple, dict)):
        return x.item()
    if isinstance(x, (set, frozenset)):
        return sorted(_plain(v) for v in x)
    if isinstance(x, tuple):
        return [_plain(v) for v in x]
    if isinstance(x, list):
        return [_plain(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    return x


def md_table(headers, rows):
    def cell(v):
        if isinstance(v, (bool, np.bool_)):
            return '是' if v else '否'
        if isinstance(v, (np.integer,)):
            v = int(v)
        if isinstance(v, float):
            return f'{v:.4g}'
        if isinstance(v, int):
            return f'{v:,}'
        return str(v).replace('|', '\\|').replace('\n', ' ')
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    out += ['| ' + ' | '.join(cell(v) for v in r) + ' |' for r in rows]
    return '\n'.join(out)


def write_section(name, text):
    with open(f'{SECTIONS}/{name}.md', 'w', encoding='utf-8') as f:
        f.write(text.rstrip() + '\n')


def clip(s, n):
    s = '' if s is None else str(s)
    return s if len(s) <= n else s[:n] + '…'
