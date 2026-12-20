"""
A+ 第 2 步三：两个起点模型预采样的判分和统计（Claude Code 写，12-20）。只读 presample.py 在 AutoDL 上的输出。
「每题 4 次里全对 / 全错 / 有对有错」三档计数属于用户自己写的第 4 段（按通过率分层）；用户 12-20 同意这次报告用的由
Claude Code 写，只用于本报告，之后训练选题用的分层仍由用户自己写。

输入：data/aplus/presample_200.csv（标准答案、来源）
      data/aplus/presample/presample_{A,B}.jsonl 和 .meta.json（从 AutoDL 拷回）
判分：scripts/aplus/verifier.py（grade_many）。可解析 = status ∈ {correct, wrong}；截断 = truncated（finish_reason = length）。
每题 k = 4 次里判对的次数：k = 4 全对，k = 0 全错（含解析不出、截断），其余有对有错；有 verifier error 的题单列。
选型规则：docs/PROJECT_STATE.md「已定决定」第 3 条（合格线：可解析率 ≥ 90%、截断率 ≤ 10%、混合组占比 ≥ 15%）。
--exclude_review：人工核对表填完后，去掉人工结论为「标准答案错」或「题有问题」的题（按 pid），重算一遍。
输出（已存在就拒绝写）：data/aplus/presample/graded{_后缀}.jsonl、data/aplus/step2_sections/presample{_后缀}.md
用法（仓库根目录）：python scripts/aplus/presample_report.py [--exclude_review results/aplus/audit_pilot60_review.csv]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verifier import grade_many  # noqa: E402

LIST = 'data/aplus/presample_200.csv'
DIR = Path('data/aplus/presample')
TAGS = {'A': 'Qwen/Qwen3-1.7B-Base（纯文本模板）', 'B': 'Qwen/Qwen3-1.7B 关思考（官方 chat template）'}
PARSE_MIN, TRUNC_MAX, MIXED_MIN, MIXED_GAP = 0.90, 0.10, 0.15, 0.15
SEED_SHOW = 20261220
BAD_LABELS = {'标准答案错', '题有问题'}


def pct(a, b):
    return f'{a} / {b} = {a / b:.1%}' if b else f'{a} / 0'


def per_problem(g):
    """每题 k（判对次数），含 error 的题 k = None"""
    out = {}
    for pid, s in g.groupby('pid'):
        out[pid] = None if (s['status'] == 'error').any() else int((s['score'] == 1).sum())
    return out


def choose(stats):
    """按「已定决定」第 3 条给结论（不锁定）"""
    ok = {t: s['parse'] >= PARSE_MIN and s['trunc'] <= TRUNC_MAX and s['mixed'] >= MIXED_MIN for t, s in stats.items()}
    a, b = stats['A']['mixed'], stats['B']['mixed']
    if ok['A'] and not ok['B']:
        return ok, '只有 A 合格 → 按规则选 A（Qwen3-1.7B-Base）'
    if ok['B'] and not ok['A']:
        return ok, '只有 B 合格 → 按规则选 B（Qwen3-1.7B 关思考）'
    if ok['A'] and ok['B']:
        if abs(a - b) >= MIXED_GAP:
            w = 'A' if a > b else 'B'
            return ok, f'两个都合格，混合组占比差 {abs(a - b) * 100:.1f} 个百分点 ≥ 15 → 选高的 {w}'
        return ok, f'两个都合格，混合组占比差 {abs(a - b) * 100:.1f} 个百分点 < 15 → 选 Base（A），并确认训练成本'
    return ok, '两个都不合格 → 先查模板和长度，再考虑第三候选 Qwen2.5-Math-1.5B-Instruct'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exclude_review', default=None)
    args = ap.parse_args()
    suffix = '_excl' if args.exclude_review else ''
    out_graded, out_md = DIR / f'graded{suffix}.jsonl', Path(f'data/aplus/step2_sections/presample{suffix}.md')
    for p in [out_graded, out_md]:
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    q = pd.read_csv(LIST)
    excluded = []
    if args.exclude_review:
        rv = pd.read_csv(args.exclude_review, encoding='utf-8-sig')
        col = [c for c in rv.columns if c.startswith('人工结论')][0]
        if rv[col].isna().all():
            sys.exit(f'拒绝：{args.exclude_review} 的人工结论列还是空的')
        excluded = sorted(int(p) for p, c in zip(rv['pid'], rv[col]) if str(c).strip() in BAD_LABELS)
        q = q[~q['pid'].isin(excluded)]
    gold = dict(zip(q['pid'], q['answer'].astype(str)))
    src = dict(zip(q['pid'], q['source']))
    metas, frames = {}, {}
    for t in TAGS:
        metas[t] = json.loads((DIR / f'presample_{t}.meta.json').read_text(encoding='utf-8'))
        rows = [json.loads(x) for x in (DIR / f'presample_{t}.jsonl').read_text(encoding='utf-8').splitlines()]
        rows = [r for r in rows if r['pid'] in gold]
        res, failed = grade_many([dict(response=r['text'], gold=gold[r['pid']], finish_reason=r['finish_reason'])
                                  for r in rows], procs=6, limit=60, retries=1)
        for r, x in zip(rows, res):
            r.update(score=x['score'], status=x['status'], pred=x.get('pred'), conflict=x.get('conflict'),
                     note=x.get('note'), error=x.get('error'), source=src[r['pid']])
        frames[t] = pd.DataFrame(rows)
        frames[t].attrs['failed'] = failed
    DIR.mkdir(parents=True, exist_ok=True)
    with out_graded.open('x', encoding='utf-8') as f:
        for t in TAGS:
            for r in frames[t].to_dict('records'):
                f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')

    n_prob = len(q)
    L = [f'## 三、两个起点模型预采样{"（去掉人工确认有问题的题之后）" if args.exclude_review else ""}', '']
    if args.exclude_review:
        L += [f'- 按 `{args.exclude_review}` 去掉 {len(excluded)} 道（人工结论为标准答案错或题有问题）：{excluded or "无"}；'
              f'剩 {n_prob} 道。', '']
    L += ['### 运行设置（来自各自的 meta.json）', '',
          '| | A | B |', '|---|---|---|']
    for k, name in [('model_name', '模型'), ('revision', 'revision（commit）'), ('gpu', 'GPU'), ('vllm', 'vLLM'),
                    ('torch', 'torch'), ('torch_cuda', 'torch 的 CUDA'), ('load_seconds', '加载用时（秒）'),
                    ('generate_seconds', f'{n_prob * 4 if not args.exclude_review else 800} 个回答的生成用时（秒）'),
                    ('total_gen_tokens', '生成 token 总数'), ('gen_tokens_per_second', '吞吐（生成 token / 秒）')]:
        L.append(f'| {name} | {metas["A"].get(k)} | {metas["B"].get(k)} |')
    L += ['', '吞吐和用时是 200 道 × 4 个回答一次性交给 vLLM 的数（不含加载、预热），去掉题之后不重算。', '',
          '采样参数（两者相同）：`' + json.dumps(metas['A']['sampling'], ensure_ascii=False) + '`', '']
    for t in TAGS:
        L += [f'模板 {t}（第一道题渲染后的原文，停止符 `{json.dumps(metas[t]["stop_tokens"], ensure_ascii=False)}`）：', '',
              '```', metas[t]['template_example'], '```', '']

    stats = {}
    L += ['### 主要指标', '', '| 指标 | A | B | 分母 |', '|---|---|---|---|']
    cells = {}
    for t, g in frames.items():
        n = len(g)
        parse = int(g['status'].isin(['correct', 'wrong']).sum())
        trunc = int((g['status'] == 'truncated').sum())
        corr = int((g['score'] == 1).sum())
        k = per_problem(g)
        ks = [v for v in k.values() if v is not None]
        allc, allw = sum(v == 4 for v in ks), sum(v == 0 for v in ks)
        mixed = len(ks) - allc - allw
        stats[t] = dict(parse=parse / n, trunc=trunc / n, mixed=mixed / n_prob)
        L_ = g['n_gen_tokens']
        pct_bad = int(sum(isinstance(p, str) and '%' in p and '%' not in gold[pid] for p, pid in zip(g['pred'], g['pid'])))
        cells[t] = [pct(parse, n), pct(trunc, n), pct(corr, n), pct(corr, parse), pct(allc, n_prob), pct(allw, n_prob),
                    pct(mixed, n_prob), str(sum(v is None for v in k.values())),
                    f'{np.percentile(L_, 50):.0f} / {np.percentile(L_, 95):.0f} / {L_.max()}',
                    str(int((g['status'] == 'no_boxed').sum())), str(int((g['status'] == 'unparsable').sum())),
                    str(int((g['status'] == 'error').sum())), str(int(g['conflict'].fillna(False).sum())), str(pct_bad)]
    names = [('可解析率', '回答数'), ('截断率', '回答数'), ('正确率（全部回答）', '回答数'), ('正确率（只算可解析的）', '可解析的回答数'),
             ('4 次全对的题', '题数'), ('4 次全错的题', '题数'), ('有对有错（混合奖励组）', '题数'),
             ('含 verifier error 的题（不进三档）', '题数'), ('回答长度 P50 / P95 / 最大（token）', '回答数'),
             ('其中：没有 boxed', '回答数'), ('其中：boxed 解析不出', '回答数'), ('verifier error', '回答数'),
             ('多个 boxed 矛盾', '回答数'), ('标准答案不带 %、回答带 %', '回答数')]
    for i, (nm, den) in enumerate(names):
        L.append(f'| {nm} | {cells["A"][i]} | {cells["B"][i]} | {den} |')

    ok, concl = choose(stats)
    L += ['', '### 按选型规则（「已定决定」第 3 条）', '',
          '| | 可解析率 ≥ 90% | 截断率 ≤ 10% | 混合组占比 ≥ 15% | 合格 |', '|---|---|---|---|---|']
    for t in TAGS:
        s = stats[t]
        L.append(f'| {t} | {s["parse"]:.1%} | {s["trunc"]:.1%} | {s["mixed"]:.1%} | {"是" if ok[t] else "否"} |')
    L += ['', f'**结论（未锁定，等用户确认）：{concl}。** 15% 和 15 个百分点是预先定的工程判断，不是公认标准。', '',
          '### 按来源拆', '', '| 来源 | 题数 | A 可解析 | A 截断 | A 正确率 | A 混合组 | B 可解析 | B 截断 | B 正确率 | B 混合组 |',
          '|---|---:|---|---|---|---|---|---|---|---|']
    for s_name, n_s in q['source'].value_counts().items():
        row = [s_name, str(n_s)]
        for t in TAGS:
            g = frames[t][frames[t]['source'] == s_name]
            k = [v for v in per_problem(g).values() if v is not None]
            row += [f'{g["status"].isin(["correct", "wrong"]).mean():.0%}', f'{(g["status"] == "truncated").mean():.0%}',
                    f'{(g["score"] == 1).mean():.0%}', f'{sum(0 < v < 4 for v in k)}/{n_s}']
        L.append('| ' + ' | '.join(row) + ' |')
    L += ['', '分母：A、B 的可解析、截断、正确率是这个来源的回答数（题数 × 4）；混合组是题数。', '']

    # 每个模型抽 10 个回答原文
    if not args.exclude_review:
        L += ['### 回答原文抽样（每个模型 10 个，固定种子；「人工看」列留给用户）', '']
        for t, g in frames.items():
            rng = random.Random(SEED_SHOW)
            want = [('correct', 3), ('wrong', 3), ('no_boxed', 1), ('unparsable', 1), ('truncated', 2)]
            picked = []
            for st, k in want:
                pool = sorted(g.index[g['status'] == st])
                picked += rng.sample(pool, min(k, len(pool)))
            rest = sorted(set(g.index) - set(picked))
            picked += rng.sample(rest, 10 - len(picked))
            L += [f'#### 模型 {t}', '', '| # | pid | 来源 | 标准答案 | 判定 | 最后一个 boxed | 生成 token | 人工看：判得对吗 |',
                  '|---|---|---|---|---|---|---|---|']
            for i, ix in enumerate(picked, 1):
                r = g.loc[ix]
                L.append(f'| {t}{i} | {r["pid"]} | {r["source"]} | `{gold[r["pid"]]}` | {r["status"]} | '
                         f'`{(r["pred"] if isinstance(r["pred"], str) else "—").replace("|", "/")}` | {r["n_gen_tokens"]} |  |')
            L.append('')
            for i, ix in enumerate(picked, 1):
                r = g.loc[ix]
                L += [f'<details><summary>{t}{i}：pid {r["pid"]}，{r["status"]}，finish_reason {r["finish_reason"]}</summary>',
                      '', '```text', r['text'].replace('```', "'''"), '```', '</details>', '']
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(x for x in L if not x.startswith(('<details', '```', '</details'))))
    print('verifier 重试后仍失败：', {t: frames[t].attrs['failed'] for t in TAGS})


if __name__ == '__main__':
    main()
