"""
A+ 第 3 步「按通过率分层的 96 步试跑」第一步：候选题对（Claude Code 写，12-22；规则用户 12-22 定，docs/PROJECT_STATE.md 决定 20）。
在 Mac 上跑，不用 GPU。产出的题面交给实例做预采样；测试集的内容不进输出、不上传。

规则：
  候选范围和 lrpilot_lists.py 完全一样：训练侧合格题，去掉 36 个像 GSM8K 的题组、题组 509576、题 623492 和 583019，
  应当是 24,703 道 / 5,307 个题组，对不上就停。
  每个题组固定抽一对合格题 (j, i)（j 是被去重删掉的，i 是触发它的保留题），两道都要在候选范围里。
  rng = random.Random(20261226)；题组按 family_id 排序，每组的合格对按 (j, i) 排序后 rng.choice 一对。
  两道不全在候选范围里、抽不出来的题组列进 manifest。
断言：抽出的题组都是训练侧；和开发、测试的题组及题都不相交；同一道题只出现一次；标准答案、题面不缺。

输出（已存在就拒绝写；data/ 不提交）：
  data/aplus/strat96_candidates.csv            每道题一行、每个题组两行（先 j 后 i，按 family_id 排）：
                                               family_id, pid, role（j / i）, source, answer, answer_kind, J（这一对的 Jaccard）, text
  data/aplus/strat96_candidates_manifest.json  种子、数量、抽不出来的题组、来源、输入和输出的 sha256
用法（仓库根目录）：python scripts/aplus/strat96_candidates.py
"""
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lrpilot_lists import DROP_FAMILIES, DROP_PIDS, LIKE, pool_from_pairs  # noqa: E402
from split_check import LOCKED_V1, N_DEV, N_FAMILIES_V1, N_TEST, load_locked, sha256  # noqa: E402

SEED = 20261226
EXPECT = (24703, 5307)
OUT = Path('data/aplus/strat96_candidates.csv')
OUT_MAN = Path('data/aplus/strat96_candidates_manifest.json')


def candidate_pool(lk):
    """训练侧候选（和 lrpilot_lists.py 同一套去除规则），每道题一行"""
    want = json.loads(Path('data/aplus/step2_lists_manifest.json').read_text())['outputs_sha256'][str(LIKE)]
    if sha256(LIKE) != want:
        sys.exit(f'{LIKE} sha256 对不上第 2 步 manifest')
    like = pd.read_csv(LIKE)
    assert len(like) == 36
    split = dict(zip(lk.assign['family_id'], lk.assign['split']))
    p = pool_from_pairs(lk.pairs)
    p = p[p['family_id'].map(split) == 'train']
    p = p[~p['family_id'].isin(set(like['family_id']) | set(DROP_FAMILIES))]
    assert set(DROP_PIDS) <= set(p['pid'])
    return p[~p['pid'].isin(DROP_PIDS)]


def main():
    for p in (OUT, OUT_MAN):
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    lk = load_locked(LOCKED_V1, N_FAMILIES_V1, N_TEST, N_DEV)
    pool = candidate_pool(lk)
    got = (len(pool), pool['family_id'].nunique())
    if got != EXPECT:
        sys.exit(f'候选范围是 {got}，不是 {EXPECT}，停')
    text = dict(zip(lk.si['pid'], lk.si['text']))
    cand = set(pool['pid'])
    ok = lk.pairs[lk.pairs['family_id'].isin(set(pool['family_id'])) & lk.pairs['j'].isin(cand) & lk.pairs['i'].isin(cand)]
    no_pair = sorted(set(pool['family_id']) - set(ok['family_id']))

    rng = random.Random(SEED)
    rows = []
    for f, g in sorted(ok.groupby('family_id'), key=lambda x: x[0]):
        r = rng.choice(g.sort_values(['j', 'i']).to_dict('records'))
        for role in ('j', 'i'):
            rows.append(dict(family_id=f, pid=r[role], role=role, source=r[f'{role}_source'], answer=r[f'{role}_answer'],
                             answer_kind=r[f'{role}_answer_kind'], J=r['J'], text=text[r[role]]))
    out = pd.DataFrame(rows)

    split = dict(zip(lk.assign['family_id'], lk.assign['split']))
    assert out['pid'].is_unique and (out.groupby('family_id').size() == 2).all()
    assert set(out['family_id'].map(split)) == {'train'} and set(out['pid']) <= cand
    for q in (lk.dev_pairs, lk.test_pairs):
        assert not set(out['family_id']) & set(q['family_id']) and not set(out['pid']) & (set(q['j']) | set(q['i']))
    assert out['text'].map(lambda t: isinstance(t, str) and t.strip() != '').all()

    out.to_csv(OUT, index=False, mode='x')
    back = pd.read_csv(OUT, dtype={'answer': str})       # 实例上就是这么读的：答案、题面读回来不能变
    assert back['answer'].notna().all() and (back['answer'] == out['answer'].astype(str)).all() and (back['text'] == out['text']).all()
    n_pairs = ok.groupby('family_id').size()
    man = dict(script='scripts/aplus/strat96_candidates.py', written=time.strftime('%F %T'), seed=SEED,
               pool=dict(problems=got[0], families=got[1]), families_without_pair=no_pair,
               families_with_pair=int(ok['family_id'].nunique()), qualified_pairs_in_pool=len(ok),
               families_with_one_pair=int((n_pairs == 1).sum()), problems=len(out),
               sources_by_role={r: g['source'].value_counts().to_dict() for r, g in out.groupby('role')},
               inputs={k: v[1] for k, v in LOCKED_V1.items()} | {str(LIKE): sha256(LIKE)},
               output=str(OUT), output_sha256=sha256(OUT))
    with open(OUT_MAN, 'x', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in man.items() if k != 'inputs'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
