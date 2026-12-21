"""
A+ 第 3 步一（补）：verifier 补上 7a（变量名 = 值）、7b（限定词 → hedged）后，再重判第 2 步的全部回答
（Claude Code 写，12-21；规则用户 12-21 定）。不调 API、不重新采样，只读原始回答；只和严格口径第一版比。

输入：
  data/aplus/audit_pilot60_raw.jsonl、audit_pilot60.csv            审查试跑 180 次调用（取法同 regrade_strict.py）
  data/aplus/presample/presample_{A,B}.jsonl、presample_200.csv    预采样 1,600 个回答
  data/aplus/audit_pilot60_graded_strict.jsonl、presample/graded_strict.jsonl
                                                                   严格口径第一版（verifier sha256 7732d0b4…）的判定，
                                                                   regrade_strict.py 写的；还带着 ef26e99 的旧判定
  results/aplus/audit_pilot60_review.csv                           旧人工核对表 25 道，只读「序号」、pid
判分：scripts/aplus/verifier.py（补了 7a、7b 的版本）。「审查一致」= verifier.audit_agree：判对，或 multi_value / hedged
  且 side_match = True。
核对表「还要看」的规则（Claude Code 定，写在报告里）：三个模型里有任何一个审查口径不一致 → 要看；都一致但有模型的
  PROBLEM_STATUS 不是 OK → 要看；都一致、都 OK → 不用看。一致是靠 side_match 得来的另外标出（决定 9 ③）。
输出（任何一个已存在就拒绝写）：
  data/aplus/audit_pilot60_graded_strict2.jsonl    每次调用的新判定
  data/aplus/presample/graded_strict2.jsonl        每个回答的新判定（不含原文）
  data/aplus/step3_evidence/strict2_changes.csv    和第一版相比判定又变了的每一条
  data/aplus/step3_sections/strict2.md             汇报用的数
用法（仓库根目录）：python scripts/aplus/regrade_strict2.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier  # noqa: E402
from presample_report import per_problem  # noqa: E402
from regrade_strict import A_LIST, A_RAW, MODELS, P_DIR, P_LIST, REVIEW, TAGS, cell, pct, sha  # noqa: E402
from verifier import audit_agree, clean, grade_many, normalize  # noqa: E402

V1_SHA = '7732d0b469cac372cce13f92d3c3b189e4aed0dc4893b3fcd9e4d7ed51568883'
A_V1 = Path('data/aplus/audit_pilot60_graded_strict.jsonl')
P_V1 = P_DIR / 'graded_strict.jsonl'
OUT_A = Path('data/aplus/audit_pilot60_graded_strict2.jsonl')
OUT_P = P_DIR / 'graded_strict2.jsonl'
OUT_CH = Path('data/aplus/step3_evidence/strict2_changes.csv')
OUT_MD = Path('data/aplus/step3_sections/strict2.md')
HEDGE3 = [549663, 553778, 554395]      # 12-21 汇报里「带保留说法」的 3 条，都是 deepseek-flash
KEEP = ['score', 'status', 'pred', 'n_boxed', 'conflict', 'side_match', 'multi_reason', 'note', 'hedge', 'error']
PARSE_MIN, TRUNC_MAX, MIXED_MIN = 0.90, 0.10, 0.15


def nz(x):
    """None、NaN → ''（read_json 把 None 读成 NaN）"""
    return '' if x is None or (isinstance(x, float) and x != x) else x


def why(r):
    """又变了的原因（按新判定写）"""
    if r['status'] == 'hedged':
        return f'7b：限定词 {r["hedge"]!r} → hedged，side_match = {r["side_match"]}'
    if 'named_var' in (r['note'] or ''):
        norm = normalize(clean(r['pred'])) if isinstance(r['pred'], str) else ''
        return f'7a：等号左边是名字，按右边的值判；清理后 {norm!r}'
    return '其他（逐条看）'


def judge_str(status, side, score):
    side = None if side is None or side != side else bool(side)       # read_json 读成 1.0 / 0.0 / NaN
    s = f'{status}（{int(score) if score == score and score is not None else score}）'
    return s + (f'，side_match {side}' if status in ('multi_value', 'hedged') else '')


def main():
    for p in (OUT_A, OUT_P, OUT_CH, OUT_MD):
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    if sha(Path('data/aplus/step3_evidence/verifier_strict_v1.py')) != V1_SHA:
        sys.exit('第一版 verifier 的备份 sha256 对不上')

    # ---- 审查试跑 ----
    aq = pd.read_csv(A_LIST)
    agold = dict(zip(aq['pid'], aq['answer'].astype(str)))
    raw = {}
    for line in A_RAW.read_text(encoding='utf-8').splitlines():
        d = json.loads(line)
        if d['ok']:
            raw[(d['model'], d['pid'])] = d
    calls = [raw[(m, int(p))] for m in MODELS for p in aq['pid'] if (m, int(p)) in raw]
    assert len(calls) == 180, len(calls)
    ares, afail = grade_many([dict(response=d['content'], gold=agold[d['pid']], finish_reason=d['finish_reason'],
                                   pid=d['pid']) for d in calls], procs=4, limit=60, retries=1)
    a1 = pd.read_json(A_V1, lines=True).set_index(['model', 'pid'])
    arows = []
    for d, r in zip(calls, ares):
        o = a1.loc[(d['model'], d['pid'])]
        arows.append(dict(dataset='审查试跑', model=d['model'], pid=d['pid'], sample=None, gold=agold[d['pid']],
                          v0_status=o['old_status'], v0_score=o['old_score'],
                          v1_status=o['status'], v1_score=o['score'], v1_side=o['side_match'], v1_agree=bool(o['agree']),
                          agree=audit_agree(r), problem_status=o['problem_status'], **{k: r.get(k) for k in KEEP}))
    a = pd.DataFrame(arows)
    assert all(nz(x) == nz(a1.loc[(m, p)]['pred']) for m, p, x in zip(a['model'], a['pid'], a['pred'])), \
        '最后一个 boxed 和第一版对不上'

    # ---- 预采样 ----
    pq = pd.read_csv(P_LIST)
    pgold = dict(zip(pq['pid'], pq['answer'].astype(str)))
    praw = pd.concat([pd.read_json(P_DIR / f'presample_{t}.jsonl', lines=True) for t in TAGS], ignore_index=True)
    assert len(praw) == 1600, len(praw)
    pres, pfail = grade_many([dict(response=t, gold=pgold[p], finish_reason=f, pid=p) for t, p, f in
                              zip(praw['text'], praw['pid'], praw['finish_reason'])], procs=4, limit=60, retries=1)
    p1 = pd.read_json(P_V1, lines=True).set_index(['model', 'pid', 'sample'])
    prows = []
    for (_, x), r in zip(praw.iterrows(), pres):
        o = p1.loc[(x['model_tag'], x['pid'], x['sample'])]
        assert nz(o['pred']) == nz(r['pred']), '最后一个 boxed 和第一版对不上'
        prows.append(dict(dataset='预采样', model=x['model_tag'], pid=x['pid'], sample=x['sample'], gold=pgold[x['pid']],
                          family_id=x['family_id'], source=o['source'], finish_reason=x['finish_reason'],
                          n_gen_tokens=x['n_gen_tokens'], v0_status=o['old_status'], v0_score=o['old_score'],
                          v1_status=o['status'], v1_score=o['score'], v1_side=o['side_match'],
                          **{k: r.get(k) for k in KEEP}))
    p = pd.DataFrame(prows)

    with open(OUT_A, 'x', encoding='utf-8') as f:
        for r in arows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')
    with open(OUT_P, 'x', encoding='utf-8') as f:
        for r in prows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')

    # ---- 和第一版相比又变了的 ----
    ch = []
    for df in (a, p):
        for r in df.to_dict('records'):
            if r['status'] != r['v1_status'] or r['score'] != r['v1_score'] or \
                    (r['status'] in ('multi_value', 'hedged') and r['side_match'] != r['v1_side']):
                ch.append(dict(dataset=r['dataset'], model=r['model'], pid=r['pid'], sample=r['sample'], gold=r['gold'],
                               pred=r['pred'], v1=r['v1_status'], v1_score=r['v1_score'], v1_side=r['v1_side'],
                               v2=r['status'], v2_score=r['score'], v2_side=r['side_match'], hedge=r['hedge'],
                               note=r['note'], reason=why(r)))
    chd = pd.DataFrame(ch, columns=['dataset', 'model', 'pid', 'sample', 'gold', 'pred', 'v1', 'v1_score', 'v1_side',
                                    'v2', 'v2_score', 'v2_side', 'hedge', 'note', 'reason'])
    chd.to_csv(OUT_CH, index=False, mode='x')

    L = ['## 二（补）、7a、7b 补进 verifier 后的重判', '',
         f'- verifier：`scripts/aplus/verifier.py` sha256 `{sha("scripts/aplus/verifier.py")}`；上一版（严格口径第一版）'
         f'`{V1_SHA}`，备份在 `data/aplus/step3_evidence/verifier_strict_v1.py`（本地，不提交）。GRPO 试跑 pilot_run1 用的是第一版。',
         f'- 可接受答案表 sha256 `{verifier.ALT_SHA256}`，生效条目 {len(verifier.ALT)} 条（两行确认人都空）。',
         f'- 输入同 regrade_strict.py；对比对象：`{A_V1}`、`{P_V1}`（第一版）。输出（不提交）：`{OUT_A}`、`{OUT_P}`、`{OUT_CH}`。'
         f'verifier 重试后仍失败：审查 {len(afail)} 条、预采样 {len(pfail)} 条。', '']

    # 7b 那 3 条
    L += ['### 7b：12-21 汇报里「带保留说法」的 3 条（deepseek-flash）', '',
          '| pid | 标准答案 | ef26e99（严格口径前） | 严格口径第一版 | 这一版 | 这一版命中的限定词 | PROBLEM_STATUS |', '|---|---|---|---|---|---|---|']
    for pid in HEDGE3:
        r = a[(a['model'] == 'deepseek-flash') & (a['pid'] == pid)].iloc[0]
        L.append(f'| {pid} | {cell(r["gold"], 30)} | {judge_str(r["v0_status"], None, r["v0_score"])} | '
                 f'{judge_str(r["v1_status"], r["v1_side"], r["v1_score"])} | {judge_str(r["status"], r["side_match"], r["score"])} | '
                 f'{r["hedge"] or "—"} | {r["problem_status"]} |')
    L += ['', '原文（模型回答全文，回答都很短）：', '']
    for pid in HEDGE3:
        L += [f'**pid {pid}**', '', '```text', raw[('deepseek-flash', pid)]['content'], '```', '']

    # 又变了的
    L += ['### 和第一版相比判定又变了的回答（逐条）', '',
          f'共 {len(chd)} 条（审查试跑 {int((chd["dataset"] == "审查试跑").sum())} / 180，'
          f'预采样 {int((chd["dataset"] == "预采样").sum())} / 1,600）。', '',
          '| 数据 | 模型 | pid | 第几次 | 标准答案 | 最后一个 boxed 原文 | 第一版 | 这一版 | 原因 |', '|---|---|---|---|---|---|---|---|---|']
    for r in ch:
        L.append(f'| {r["dataset"]} | {r["model"]} | {r["pid"]} | {"" if r["sample"] is None else r["sample"]} | '
                 f'{cell(r["gold"], 30)} | {cell(r["pred"], 120)} | {judge_str(r["v1"], r["v1_side"], r["v1_score"])} | '
                 f'{judge_str(r["v2"], r["v2_side"], r["v2_score"])} | {cell(r["reason"], 120)} |')

    # 状态计数
    L += ['', '### multi_value、hedged 条数（这一版）', '', '| 模型 | 回答数 | multi_value | hedged | 其中 side_match = True |',
          '|---|---:|---:|---:|---:|']
    for name, df, keys in [('预采样', p, TAGS), ('审查试跑', a, MODELS)]:
        for m in keys:
            s = df[df['model'] == m]
            mh = s[s['status'].isin(['multi_value', 'hedged'])]
            L.append(f'| {name} {m} | {len(s)} | {int((s["status"] == "multi_value").sum())} | {int((s["status"] == "hedged").sum())} | '
                     f'{int((mh["side_match"] == True).sum())} |')  # noqa: E712

    # B 重报
    L += ['', '### B（Qwen3-1.7B 关思考）三项按这一版重报', '',
          '| 口径 | 可解析率（correct + wrong） | 可解析率（multi_value、hedged 也算） | 截断率 | 正确率 | 有对有错的题 | 合格（决定 3）？ |',
          '|---|---|---|---|---|---|---|']
    for lab, st, sc in [('严格口径第一版', 'v1_status', 'v1_score'), ('这一版', 'status', 'score')]:
        s = p[p['model'] == 'B'][['pid', st, sc]].set_axis(['pid', 'status', 'score'], axis=1)
        n = len(s)
        k = per_problem(s)
        ks = [v for v in k.values() if v is not None]
        mixed = sum(0 < v < 4 for v in ks)
        p1n = int(s['status'].isin(['correct', 'wrong']).sum())
        p2n = int(s['status'].isin(['correct', 'wrong', 'multi_value', 'hedged']).sum())
        tr = int((s['status'] == 'truncated').sum())
        ok = p1n / n >= PARSE_MIN and tr / n <= TRUNC_MAX and mixed / 200 >= MIXED_MIN
        L.append(f'| {lab} | {pct(p1n, n)} | {pct(p2n, n)} | {pct(tr, n)} | {pct(int((s["score"] == 1).sum()), n)} | '
                 f'{pct(mixed, 200)} | {"是" if ok else "否"}（按 correct + wrong 的可解析率） |')
    L += ['', '分母：可解析率、截断率、正确率是 B 的 800 个回答；有对有错的题是 200 道（含 error 的题不算有对有错）。', '']

    # 审查一致
    L += ['### 三个模型和标准答案的一致数（审查口径，分母 60）', '', '| 模型 | 第一版 | 这一版 | 这一版里靠 side_match 一致的 |',
          '|---|---:|---:|---:|']
    for m in MODELS:
        s = a[a['model'] == m]
        L.append(f'| {m} | {int(s["v1_agree"].sum())} | {int(s["agree"].sum())} | '
                 f'{int((s["agree"] & (s["score"] != 1)).sum())} |')

    # 核对表
    rv = pd.read_csv(REVIEW, encoding='utf-8-sig')[['序号', 'pid']]
    L += ['', '### 旧核对表 25 道：这一版下还要人工看的', '',
          '规则：三个模型里有任何一个审查口径不一致 → 要看；都一致但有模型的 PROBLEM_STATUS 不是 OK → 要看；都一致、都 OK → 不用看。'
          '一致是靠 side_match（multi_value / hedged 里有一个值等于标准答案）得来的，按决定 9 ③ 标出。', '']
    need, skip = [], []
    for sn, pid in zip(rv['序号'], rv['pid']):
        s = a[a['pid'] == pid]
        bad = [f'{m} {st}' + (f'（side_match {sd}）' if st in ('multi_value', 'hedged') else '')
               for m, st, sd, ag in zip(s['model'], s['status'], s['side_match'], s['agree']) if not ag]
        flag = [f'{m} {x}' for m, x in zip(s['model'], s['problem_status']) if x != 'OK']
        via = [f'{m} {st}' for m, st, ag, sc in zip(s['model'], s['status'], s['agree'], s['score']) if ag and sc != 1]
        extra = f'；靠 side_match 一致：{"、".join(via)}' if via else ''
        if bad:
            need.append(f'- 序号 {sn}（pid {pid}）：要看。不一致：{"；".join(bad)}'
                        + (f'；PROBLEM_STATUS：{"；".join(flag)}' if flag else '') + extra)
        elif flag:
            need.append(f'- 序号 {sn}（pid {pid}）：要看。三个模型判定都一致，但模型标了题目有问题（PROBLEM_STATUS：{"；".join(flag)}）'
                        + extra)
        else:
            skip.append(f'序号 {sn}（pid {pid}{"，" + extra[2:] if extra else ""}）')
    L += [f'要看 {len(need)} 道：', ''] + need + ['', f'不用看 {len(skip)} 道：' + ('；'.join(skip) or '无') + '。']
    old_in = set(rv['pid'])
    newly = sorted(pid for pid, s in a.groupby('pid') if pid not in old_in and not s['agree'].all())
    L += ['', f'不在旧核对表、这一版下三个模型不全一致的：{newly or "无"}。', '']
    OUT_MD.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
