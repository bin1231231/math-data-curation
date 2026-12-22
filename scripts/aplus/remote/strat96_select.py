"""
A+ 第 3 步「按通过率分层的 96 步试跑」第二步：判预采样 → 分三档 → 疑似错题清单 → 训练题单 1,024 道 + 评测题单 128 道
（Claude Code 写，12-22；规则用户 12-22 定，docs/PROJECT_STATE.md 决定 20）。在实例上由 run_strat96.sh 自动调用，不等人；
只用 CPU。同一份输入在 Mac 上重跑应当得到逐字节相同的两份题单（strat96_report.py 拷回后会重跑核对）。

判分：scripts/aplus/verifier.py 的 grade_many（先核 sha256）；finish_reason = 'length' 记截断、0 分，和 12-20 预采样一样。
分档（每题 4 个回答，k = 答对次数）：
  k = 0 → all_wrong（全错，含截断）；k = 1–3 → mid（中间）；k = 4 → all_right（全对）；4 个里只要有 error → error，不分档、单列。
疑似错题 suspect_gold：k = 0，并且 4 个回答里至少 3 个解析出互相相等、但不等于标准答案的值。只是疑似，模型也可能稳定地做错。
  「解析出不等于标准答案的值」= status 为 wrong（multi_value、hedged、unparsable、截断都不算）。
  「互相相等」= 用 verifier 自己比两个回答的那一步（grade 里查 conflict 用的 _judge，一个当标准答案、另一个当回答），两个方向都判相等；
  要有 3 个回答两两相等。比较超时或报错的当不相等，条数写进 manifest。
训练题单（rng = random.Random(20261227)，下面的顺序固定）：
  1. 题组按 family_id 排序，每组 rng.randrange(2) 取一道（0 = j，1 = i）；取到的是疑似错题或有 error 就换另一道；两道都不行就跳过这个题组。
     每个题组取好的那一道合起来叫「池子」。
  2. 中间档要 819 道，不够就全用；其余名额（1,024 − 中间档）给全对、全错，按池子里这两档的道数比例分（最大余数法）。
     中间档少于 614 道：不出题单，manifest 里 train = false。
  3. 每一档的名额按 orca_math 530、synthetic_math 441、其他来源 53 的比例分（最大余数法）。某个来源不够，缺的名额按同样的比例分给
     同一档里还有剩的来源，补了多少写进 manifest。每一格把 pid 排序后 rng.sample。抽取顺序：mid、all_right、all_wrong；
     每档里 orca_math、synthetic_math、其他。
  4. 输出按 pid 排序（和 lrpilot_1024.csv 一样）。
评测题单：rng = random.Random(20261228)；128 个名额按题单里三档的道数比例分（最大余数法），每档 pid 排序后 rng.sample，顺序同上，
  输出按 pid 排序。
断言：题单 1,024 道、1,024 个题组；没有疑似错题、没有 error；题组和题都不在开发集（dev_eval_80.csv）里；和测试集不相交由
  strat96_candidates.py 在 Mac 上断言（测试集不上传），拷回后再用 split_check.py --train_list 复查。

输出（--out 目录已存在就拒绝）：
  graded.jsonl            每个回答一行：pid, family_id, role, sample, status, score, pred, n_gen_tokens, finish_reason
  tiers.csv               每道题一行：family_id, pid, role, source, answer_kind, k, tier, suspect_gold, mean_tokens, 各 status 的个数,
                          suspect_pred（命中时那 3 个以上相等的值里的第一个）
  suspect_gold.csv        疑似错题清单：family_id, pid, role, source, answer, suspect_pred, n_equal, preds, other_pid（同组另一道）, text
  picked_pool.csv         池子：每个题组一行，取的是哪一道、有没有换
  strat96_1024.csv        训练题单，列同 lrpilot_1024.csv，另加 tier、k
  strat96_train128.csv    评测题单，列同上
  select_manifest.json    数量、名额分配、补了多少、train（true / false）、输入和输出的 sha256
用法：python strat96_select.py --repo <镜像> --cand <csv> --cand_sha … --presample <jsonl> --verifier_sha … --alt_sha … --dev_sha … --out <目录>
  （--n_list、--n_mid、--min_mid、--n_eval 只给冒烟测试用，正式跑用默认值 1024 / 819 / 614 / 128）
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from itertools import combinations
from pathlib import Path

import pandas as pd

SEED_LIST, SEED_EVAL = 20261227, 20261228
SRC_W = {'orca_math': 530, 'synthetic_math': 441, 'other': 53}
TIERS = ['mid', 'all_right', 'all_wrong']
STATUSES = ['correct', 'wrong', 'unparsable', 'multi_value', 'hedged', 'no_boxed', 'truncated', 'error']
COLS = ['family_id', 'pid', 'role', 'source', 'answer', 'answer_kind', 'text', 'tier', 'k']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def src_group(s):
    return s if s in ('orca_math', 'synthetic_math') else 'other'


def allot(n, weights):
    """最大余数法：把 n 个名额按权重分成整数，和恰好是 n；余数相同按 weights 里的先后"""
    tot = sum(weights.values())
    if tot == 0:
        return {k: 0 for k in weights}
    raw = {k: n * w / tot for k, w in weights.items()}
    out = {k: math.floor(v) for k, v in raw.items()}
    order = sorted(weights, key=lambda k: -(raw[k] - out[k]))      # sorted 是稳定排序
    for k in order[:n - sum(out.values())]:
        out[k] += 1
    return out


def fill(n, avail):
    """一档的 n 个名额按来源比例分；不够的缺口按同样比例分给还有剩的来源。返回 (名额, 原定名额)"""
    want = allot(n, SRC_W)
    got = {k: min(want[k], avail[k]) for k in SRC_W}
    while sum(got.values()) < n:
        room = {k: SRC_W[k] for k in SRC_W if avail[k] > got[k]}
        if not room:
            sys.exit(f'这一档一共只有 {sum(avail.values())} 道，不够 {n} 个名额')
        for k, v in allot(n - sum(got.values()), room).items():
            got[k] += min(v, avail[k] - got[k])
    return got, want


def same_pred(response, gold):
    """给 grade_many 的 fn 用：verifier 比两个 boxed 值。response、gold 都是 pred"""
    import verifier
    try:
        return dict(status=verifier._judge(gold, response, [])['status'], score=None)
    except verifier.Unparsable:
        return dict(status='unparsable', score=None)


def find_suspects(g, grade_many, procs):
    """g：每个回答一行（已判分）。返回 ({pid: (相等的个数, 第一个值)}, 比较出错的条数)"""
    cand = {}
    for pid, s in g.groupby('pid'):
        w = s[s['status'] == 'wrong']
        if (s['score'] == 1).sum() == 0 and not (s['status'] == 'error').any() and len(w) >= 3:
            cand[pid] = list(w.sort_values('sample')['pred'])
    items, keys = [], []
    for pid, ps in cand.items():
        for a, b in combinations(range(len(ps)), 2):
            if ps[a].strip() != ps[b].strip():
                for x, y in ((a, b), (b, a)):
                    items.append(dict(response=ps[y], gold=ps[x]))
                    keys.append((pid, x, y))
    res, failed = grade_many(items, procs=procs, fn=same_pred, log=print) if items else ([], [])
    ok = {k for k, r in zip(keys, res) if r['status'] == 'correct'}
    out = {}
    for pid, ps in cand.items():
        eq = lambda a, b: ps[a].strip() == ps[b].strip() or ((pid, a, b) in ok and (pid, b, a) in ok)
        for m in range(len(ps), 2, -1):
            c = next((c for c in combinations(range(len(ps)), m) if all(eq(a, b) for a, b in combinations(c, 2))), None)
            if c:
                out[pid] = (m, ps[c[0]])
                break
    return out, len(failed)


def main():
    ap = argparse.ArgumentParser()
    for a in ('repo', 'cand', 'cand_sha', 'presample', 'verifier_sha', 'alt_sha', 'dev_sha', 'out'):
        ap.add_argument('--' + a, required=True)
    ap.add_argument('--grade_procs', type=int, default=8)
    ap.add_argument('--n_list', type=int, default=1024)
    ap.add_argument('--n_mid', type=int, default=819)
    ap.add_argument('--min_mid', type=int, default=614)
    ap.add_argument('--n_eval', type=int, default=128)
    args = ap.parse_args()
    repo, out = Path(args.repo), Path(args.out)
    if out.exists():
        sys.exit(f'拒绝：{out} 已存在，不覆盖')
    ver, alt, dev_csv = repo / 'scripts/aplus/verifier.py', repo / 'data/aplus/alt_answers_v1.csv', repo / 'data/aplus/dev_eval_80.csv'
    for p, want in ((ver, args.verifier_sha), (alt, args.alt_sha), (dev_csv, args.dev_sha), (args.cand, args.cand_sha)):
        if sha(p) != want:
            sys.exit(f'{p} sha256 对不上：{sha(p)}')
    print('VERIFIER_SHA256', sha(ver))
    sys.path.insert(0, str(ver.parent))
    import verifier

    cand = pd.read_csv(args.cand, dtype={'answer': str})
    assert cand['pid'].is_unique and (cand.groupby('family_id').size() == 2).all() and cand['answer'].notna().all()
    pre = pd.read_json(args.presample, lines=True, dtype={'text': str})
    assert len(pre) == 4 * len(cand) and set(pre['pid']) == set(cand['pid'])
    assert (pre.groupby('pid')['sample'].agg(lambda s: sorted(s) == [0, 1, 2, 3])).all()
    out.mkdir(parents=True)

    # ---------- 判分、分档 ----------
    gold = dict(zip(cand['pid'], cand['answer']))
    items = [dict(response=r.text, gold=gold[r.pid], finish_reason=r.finish_reason, pid=int(r.pid)) for r in pre.itertuples()]
    graded, failed = verifier.grade_many(items, procs=args.grade_procs)
    role = dict(zip(cand['pid'], cand['role']))
    g = pre[['pid', 'family_id', 'sample', 'n_gen_tokens', 'finish_reason']].copy()
    g['role'] = g['pid'].map(role)
    for c in ('status', 'score', 'pred'):
        g[c] = [r[c] for r in graded]
    with open(out / 'graded.jsonl', 'x', encoding='utf-8') as f:
        for r in g.to_dict('records'):
            r['score'] = None if pd.isna(r['score']) else int(r['score'])
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    sus, n_cmp_err = find_suspects(g, verifier.grade_many, args.grade_procs)

    cnt = g.groupby(['pid', 'status']).size().unstack(fill_value=0).reindex(columns=STATUSES, fill_value=0)
    t = cand.set_index('pid').join(cnt)
    t['k'] = t['correct']
    t['mean_tokens'] = g.groupby('pid')['n_gen_tokens'].mean().round(1)
    t['tier'] = ['error' if e else ('all_wrong' if k == 0 else 'all_right' if k == 4 else 'mid') for e, k in zip(t['error'], t['k'])]
    t['suspect_gold'] = [p in sus for p in t.index]
    t['suspect_pred'] = [sus[p][1] if p in sus else '' for p in t.index]
    t = t.reset_index()
    t[['family_id', 'pid', 'role', 'source', 'answer_kind', 'k', 'tier', 'suspect_gold', 'mean_tokens', *STATUSES, 'suspect_pred']] \
        .to_csv(out / 'tiers.csv', index=False, mode='x')
    other = {}
    for _, s in t.groupby('family_id'):
        a, b = s['pid']
        other[a], other[b] = b, a
    preds = g.sort_values('sample').groupby('pid')['pred'].agg(lambda s: ' | '.join(str(x) for x in s))
    s = t[t['suspect_gold']].copy()
    s['n_equal'] = [sus[p][0] for p in s['pid']]
    s['preds'] = s['pid'].map(preds)
    s['other_pid'] = s['pid'].map(other)
    s[['family_id', 'pid', 'role', 'source', 'answer', 'suspect_pred', 'n_equal', 'preds', 'other_pid', 'text']] \
        .to_csv(out / 'suspect_gold.csv', index=False, mode='x')

    # ---------- 训练题单 ----------
    rng = random.Random(SEED_LIST)
    bad = set(t.loc[t['suspect_gold'] | (t['tier'] == 'error'), 'pid'])
    pool, skipped, swapped = [], [], 0
    for f, s in sorted(t.groupby('family_id'), key=lambda x: x[0]):
        pr = [int(s.loc[s['role'] == r, 'pid'].iloc[0]) for r in ('j', 'i')]
        c = rng.randrange(2)
        if pr[c] in bad:
            c = 1 - c
            if pr[c] in bad:
                skipped.append(int(f))
                continue
            swapped += 1
            pool.append((f, pr[c], True))
        else:
            pool.append((f, pr[c], False))
    pd.DataFrame(pool, columns=['family_id', 'pid', 'swapped']).to_csv(out / 'picked_pool.csv', index=False, mode='x')
    P = t[t['pid'].isin({p for _, p, _ in pool})].copy()
    P['sg'] = P['source'].map(src_group)
    have = {k: int((P['tier'] == k).sum()) for k in TIERS}
    n_mid = min(args.n_mid, have['mid'])
    quota = {'mid': n_mid} | allot(args.n_list - n_mid, {k: have[k] for k in ('all_right', 'all_wrong')})
    man = dict(script='scripts/aplus/remote/strat96_select.py', script_sha256=sha(__file__), written=time.strftime('%F %T'),
               args=dict(n_list=args.n_list, n_mid=args.n_mid, min_mid=args.min_mid, n_eval=args.n_eval),
               n_answers=len(g), grade_failed=len(failed), suspect_compare_errors=n_cmp_err,
               tiers={k: int(v) for k, v in t['tier'].value_counts().items()}, suspect_gold=len(sus),
               pool=dict(families=len(pool), swapped=swapped, skipped_families=skipped, tiers=have), quota=quota,
               inputs={'verifier.py': sha(ver), 'alt_answers_v1.csv': sha(alt), 'dev_eval_80.csv': sha(dev_csv),
                       'candidates': sha(args.cand), 'presample': sha(args.presample)})

    def finish(train, **kw):
        man.update(train=train, **kw)
        man['outputs'] = {p.name: sha(p) for p in sorted(out.iterdir())}
        (out / 'select_manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding='utf-8')
        print(json.dumps(man, ensure_ascii=False, indent=1))
        print(f'SELECT_DONE train={"yes" if train else "no"}', flush=True)

    if n_mid < args.min_mid:
        return finish(False, reason=f'中间档只有 {n_mid} 道，少于 {args.min_mid}，不训练')

    chosen, cells = [], {}
    for k in TIERS:
        q = P[P['tier'] == k]
        got, want = fill(quota[k], {s: int((q['sg'] == s).sum()) for s in SRC_W})
        cells[k] = dict(want=want, got=got, moved=sum(max(0, want[s] - got[s]) for s in SRC_W))
        for s in SRC_W:
            chosen += rng.sample(sorted(int(p) for p in q.loc[q['sg'] == s, 'pid']), got[s])
    L = P.set_index('pid').loc[sorted(chosen)].reset_index()[COLS]
    dev = pd.read_csv(dev_csv)
    assert len(L) == args.n_list and L['pid'].is_unique and L['family_id'].is_unique
    assert not set(L['pid']) & bad and set(L['tier']) <= set(TIERS)
    assert not set(L['family_id']) & set(dev['family_id']) and not set(L['pid']) & set(dev['pid'])
    L.to_csv(out / 'strat96_1024.csv', index=False, mode='x')

    rng = random.Random(SEED_EVAL)
    qe = allot(args.n_eval, {k: quota[k] for k in TIERS})
    ev = []
    for k in TIERS:
        ev += rng.sample(sorted(int(p) for p in L.loc[L['tier'] == k, 'pid']), qe[k])
    E = L.set_index('pid').loc[sorted(ev)].reset_index()[COLS]
    assert len(E) == args.n_eval and E['pid'].is_unique
    E.to_csv(out / 'strat96_train128.csv', index=False, mode='x')
    for p, d in (('strat96_1024.csv', L), ('strat96_train128.csv', E)):     # 训练、评测就是这么读的，读回来不能变
        b = pd.read_csv(out / p, dtype={'answer': str})
        assert (b['answer'] == d['answer']).all() and (b['text'] == d['text']).all()
    finish(True, cells=cells, eval_quota=qe, list_sources=L['source'].value_counts().to_dict(),
           list_roles=L['role'].value_counts().to_dict(), eval_sources=E['source'].value_counts().to_dict())


if __name__ == '__main__':
    main()
