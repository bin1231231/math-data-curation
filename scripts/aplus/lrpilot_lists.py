"""
A+ 第 3 步：学习率试跑用的两份题单（Claude Code 写，12-21；规则用户 12-21 定）。不是 U、V 清单；试跑权重评测完就删。

1. 训练题单 data/aplus/lrpilot_1024.csv
   训练侧候选 = split_v1 里 split = train 的题组（5,344 个）在 c9 合格题对里出现过的题（有标准答案的只有这些）。
   去掉：36 个像 GSM8K 的题组（gsm8k_like_families_v1.csv，决定 1）、题组 509576（决定 10：标准答案缺一问）、
   题 623492 和 583019（标准答案是四舍五入值，可接受答案表那两行；只去这两道题，所在题组的其他题保留）。
   每个题组取一道：rng = random.Random(20261223)；题组按 family_id 排序，每组在排好序的 pid 里 rng.choice 一道
   （「每组取哪一道」的取法用户没指定，这里由 Claude Code 定）；选出的题按 pid 排序，再用同一个 rng.sample 抽 1,024 道；
   输出按 pid 排序。
2. 开发集评测题单 data/aplus/dev_eval_80.csv
   results/aplus/dev_pairs_v1.csv（锁定，只读）的 40 对，每对 j、i 两道，共 80 道；题面取 split_input_v1。
   清单本身不改；这份只是把题面和标准答案拼到一起给评测用。
测试集：只用 split_v1 的分配排除测试题组；load_locked 按 v1.3 的保护读锁定清单做校验，不打印、不用测试题的内容。

输入（split_check.load_locked 先核 sha256、验分配表和锁定清单）：split_input_v1、split_v1、qualified_pairs_v1、
  test_pairs_v1、dev_pairs_v1、gsm8k_train；另读 gsm8k_like_families_v1.csv（核 sha256）。
输出（已存在就拒绝写）：
  data/aplus/lrpilot_1024.csv     family_id, pid, role（j / i：这道题在合格对里当过哪一边，两边都当过写 j+i）, source,
                                  answer, answer_kind, text
  data/aplus/dev_eval_80.csv      family_id, j, i, role, pid, source, answer, answer_kind, text
  data/aplus/lrpilot_manifest.json  规则、数量、来源分布、输入和输出的 sha256
用法（仓库根目录）：python scripts/aplus/lrpilot_lists.py
"""
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_check import LOCKED_V1, N_DEV, N_FAMILIES_V1, N_TEST, load_locked, sha256  # noqa: E402

SEED = 20261223
N = 1024
LIKE = Path('data/aplus/gsm8k_like_families_v1.csv')
DROP_FAMILIES = [509576]
DROP_PIDS = [623492, 583019]
OUT_TRAIN = Path('data/aplus/lrpilot_1024.csv')
OUT_DEV = Path('data/aplus/dev_eval_80.csv')
OUT_MAN = Path('data/aplus/lrpilot_manifest.json')


def pool_from_pairs(pairs):
    """合格对 → 每道题一行：pid, family_id, role, source, answer, answer_kind（同一道题两边的值要一致）"""
    a = pairs[['j', 'family_id', 'j_source', 'j_answer', 'j_answer_kind']].set_axis(
        ['pid', 'family_id', 'source', 'answer', 'answer_kind'], axis=1).assign(role='j')
    b = pairs[['i', 'family_id', 'i_source', 'i_answer', 'i_answer_kind']].set_axis(
        ['pid', 'family_id', 'source', 'answer', 'answer_kind'], axis=1).assign(role='i')
    x = pd.concat([a, b], ignore_index=True)
    k = x.drop_duplicates(['pid', 'family_id', 'source', 'answer', 'answer_kind'])
    if k['pid'].duplicated().any():
        raise SystemExit(f'同一道题在合格对里的题组、来源或答案不一致：{k[k["pid"].duplicated()]["pid"].head().tolist()}')
    role = x.groupby('pid')['role'].agg(lambda s: '+'.join(sorted(set(s), reverse=True)))
    return k.drop(columns='role').set_index('pid').assign(role=role).reset_index()


def main():
    for p in (OUT_TRAIN, OUT_DEV, OUT_MAN):
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    lk = load_locked(LOCKED_V1, N_FAMILIES_V1, N_TEST, N_DEV)
    like_sha = json.loads(Path('data/aplus/step2_lists_manifest.json').read_text())['outputs_sha256'][str(LIKE)]
    got = sha256(LIKE)
    if got != like_sha:
        sys.exit(f'{LIKE} sha256 对不上第 2 步 manifest：{got}')
    like = pd.read_csv(LIKE)
    assert len(like) == 36 and (like['split'] == 'train').all()

    split = dict(zip(lk.assign['family_id'], lk.assign['split']))
    text = dict(zip(lk.si['pid'], lk.si['text']))
    pool = pool_from_pairs(lk.pairs)
    pool['split'] = pool['family_id'].map(split)
    assert pool['split'].notna().all()
    tr = pool[pool['split'] == 'train']
    n0 = dict(problems=len(tr), families=tr['family_id'].nunique())
    tr = tr[~tr['family_id'].isin(set(like['family_id']))]
    n1 = dict(problems=len(tr), families=tr['family_id'].nunique())
    tr = tr[~tr['family_id'].isin(DROP_FAMILIES)]
    n2 = dict(problems=len(tr), families=tr['family_id'].nunique())
    assert set(DROP_PIDS) <= set(tr['pid']), '要去掉的两道题不在训练侧候选里'
    tr = tr[~tr['pid'].isin(DROP_PIDS)]
    n3 = dict(problems=len(tr), families=tr['family_id'].nunique())

    rng = random.Random(SEED)
    picked = []
    for f, g in sorted(tr.groupby('family_id'), key=lambda x: x[0]):
        picked.append(rng.choice(sorted(g['pid'])))
    picked = sorted(picked)
    chosen = sorted(rng.sample(picked, N))
    out = tr.set_index('pid').loc[chosen].reset_index()
    out['text'] = out['pid'].map(text)
    out = out[['family_id', 'pid', 'role', 'source', 'answer', 'answer_kind', 'text']]

    # 核对
    assert out['pid'].is_unique and out['family_id'].is_unique and len(out) == N
    assert out['text'].map(lambda t: isinstance(t, str) and t.strip() != '').all()
    assert set(out['family_id'].map(split)) == {'train'}
    assert not set(out['family_id']) & (set(like['family_id']) | set(DROP_FAMILIES))
    assert not set(out['pid']) & set(DROP_PIDS)
    assert not set(out['family_id']) & set(lk.dev_pairs['family_id']) and not set(out['family_id']) & set(lk.test_pairs['family_id'])

    # 开发集评测题单
    dp = lk.dev_pairs.sort_values('family_id')
    rows = []
    for r in dp.to_dict('records'):
        for role in ('j', 'i'):
            rows.append(dict(family_id=r['family_id'], j=r['j'], i=r['i'], role=role, pid=r[role], source=r[f'{role}_source'],
                             answer=r[f'{role}_answer'], answer_kind=r[f'{role}_answer_kind'], text=text[r[role]]))
    dev = pd.DataFrame(rows)
    assert len(dev) == 80 and dev['pid'].is_unique and set(dev['family_id'].map(split)) == {'dev'}
    assert not set(dev['pid']) & set(out['pid'])

    out.to_csv(OUT_TRAIN, index=False, mode='x')
    dev.to_csv(OUT_DEV, index=False, mode='x')
    man = dict(script='scripts/aplus/lrpilot_lists.py', written=time.strftime('%F %T'), seed=SEED, n=N,
               rule=__doc__.split('\n\n')[1].strip(), funnel=dict(train_side=n0, minus_gsm8k_like=n1, minus_family_509576=n2,
                                                                  minus_pids_623492_583019=n3, one_per_family=len(picked)),
               train_sources=out['source'].value_counts().to_dict(), train_roles=out['role'].value_counts().to_dict(),
               train_answer_kinds=out['answer_kind'].value_counts().to_dict(),
               dev=dict(n=len(dev), families=int(dev['family_id'].nunique()), sources=dev['source'].value_counts().to_dict()),
               inputs={k: v[1] for k, v in LOCKED_V1.items()} | {str(LIKE): got},
               outputs={str(OUT_TRAIN): sha256(OUT_TRAIN), str(OUT_DEV): sha256(OUT_DEV)})
    with open(OUT_MAN, 'x', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: man[k] for k in ('funnel', 'train_sources', 'train_roles', 'train_answer_kinds', 'outputs')},
                     ensure_ascii=False, indent=1))
    print('dev:', man['dev']['n'], '道，', man['dev']['families'], '个题组（内容不打印）')


if __name__ == '__main__':
    main()
