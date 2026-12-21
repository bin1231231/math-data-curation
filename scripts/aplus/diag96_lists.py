"""
A+ 第 3 步 96 步诊断试跑的训练题评测题单（Claude Code 写，12-22；规则用户 12-21 定，docs/PROJECT_STATE.md 决定 18）。
从 data/aplus/lrpilot_1024.csv（先核 sha256）按 pid 排序后用 random.Random(20261225).sample 固定抽 128 道，输出按 pid 排序。
这 128 道都在训练题单里（96 步训练里每道会见 3 次），用来看「训练过的题」有没有变化；128 道来自 128 个不同题组。
输出（已存在就拒绝写；data/ 不提交，sha256 记进 PROJECT_STATE 和报告）：
  data/aplus/diag96_train128.csv          列同 lrpilot_1024.csv：family_id, pid, role, source, answer, answer_kind, text
  data/aplus/diag96_train128_manifest.json 输入、种子、数量、来源分布、sha256
用法（仓库根目录）：python scripts/aplus/diag96_lists.py
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

SRC = Path('data/aplus/lrpilot_1024.csv')
SRC_SHA = '3116cff875f360f0e5177c1dbc8dada8cee80cef19928e89c533766d7ebe9461'
SEED = 20261225
N = 128
OUT = Path('data/aplus/diag96_train128.csv')
OUT_MAN = Path('data/aplus/diag96_train128_manifest.json')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    for p in (OUT, OUT_MAN):
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    if sha(SRC) != SRC_SHA:
        sys.exit(f'{SRC} sha256 对不上')
    src = pd.read_csv(SRC, dtype={'answer': str})
    assert len(src) == 1024 and src['pid'].is_unique and src['family_id'].is_unique
    pids = sorted(int(x) for x in src['pid'])
    chosen = sorted(random.Random(SEED).sample(pids, N))
    out = src.set_index('pid').loc[chosen].reset_index()[list(src.columns)]
    assert len(out) == N and out['family_id'].is_unique
    out.to_csv(OUT, index=False, mode='x')
    man = dict(script='scripts/aplus/diag96_lists.py', written=time.strftime('%F %T'), input=str(SRC), input_sha256=SRC_SHA,
               seed=SEED, n=N, rule='按 pid 排序后 random.Random(20261225).sample(…, 128)，输出按 pid 排序',
               sources=out['source'].value_counts().to_dict(), answer_kinds=out['answer_kind'].value_counts().to_dict(),
               output=str(OUT), output_sha256=sha(OUT))
    with open(OUT_MAN, 'x', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    print(json.dumps(man, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
