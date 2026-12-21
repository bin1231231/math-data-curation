"""
A+ 第 3 步 GRPO 试跑的题单（Claude Code 写，12-21）。只读输入，输出已存在就拒绝写。

做法（用户 12-21 定）：presample_200.csv 去掉 4 道 —— 623492、583019（alt_answers_v1 里待确认的两道）、
题组 509576 的两道 645601、583211（题目要求面积和费用，标准答案只给了面积）—— 剩 196 道；
按 pid 排序后用 random.Random(20261222).sample 抽 128 道，输出按 pid 排序。
抽题单位是「道」不是题组，同一题组的 j、i 可能都进来；试跑权重只测流程和速度，不进正式实验。
测试、开发清单不读。

输入：data/aplus/presample_200.csv（先核 sha256）
输出：data/aplus/pilot_128.csv            列同 presample_200：family_id, j, i, role, pid, source, answer, answer_kind, text
      data/aplus/pilot_128_manifest.json  参数、各步数量、输入和输出的 sha256
用法（仓库根目录）：python scripts/aplus/pilot_list.py
"""
import hashlib
import json
import random
import sys
from pathlib import Path

import pandas as pd

SRC = Path('data/aplus/presample_200.csv')
SRC_SHA = '14655daf1b1e7a928f3a2072d374a036f182581653b8199f9d30bf5cc6b82f65'
OUT = Path('data/aplus/pilot_128.csv')
MANIFEST = Path('data/aplus/pilot_128_manifest.json')
DROP = {623492: 'alt_answers_v1 待确认', 583019: 'alt_answers_v1 待确认',
        645601: '题组 509576：标准答案缺费用', 583211: '题组 509576：标准答案缺费用'}
SEED, N = 20261222, 128


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    for p in (OUT, MANIFEST):
        if p.exists():
            sys.exit(f'{p} 已存在，不覆盖')
    if sha(SRC) != SRC_SHA:
        sys.exit(f'{SRC} sha256 对不上')
    d = pd.read_csv(SRC, dtype={'answer': str})
    assert len(d) == 200 and d.pid.is_unique, '输入不是 200 道不重复的题'
    for pid in DROP:
        assert (d.pid == pid).sum() == 1, f'{pid} 在输入里不是正好 1 道'
    rest = d[~d.pid.isin(DROP)]
    pids = sorted(rest.pid.tolist())
    assert len(pids) == 196
    picked = random.Random(SEED).sample(pids, N)
    out = rest[rest.pid.isin(picked)].sort_values('pid').reset_index(drop=True)
    assert len(out) == N
    out.to_csv(OUT, index=False)
    fam = out.groupby('family_id').size()
    man = {
        'script': 'scripts/aplus/pilot_list.py',
        'input': {'path': str(SRC), 'sha256': SRC_SHA, 'rows': 200},
        'dropped': {str(k): v for k, v in DROP.items()},
        'after_drop': len(pids),
        'seed': SEED, 'method': 'sorted(pid) 后 random.Random(seed).sample(pids, 128)，输出按 pid 排序',
        'output': {'path': str(OUT), 'sha256': sha(OUT), 'rows': len(out)},
        'families': int(len(fam)), 'families_with_both_j_i': int((fam == 2).sum()),
        'role_counts': out.role.value_counts().to_dict(),
        'source_counts': out.source.value_counts().to_dict(),
        'sample_order_first10': picked[:10],
    }
    MANIFEST.write_text(json.dumps(man, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(man, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
