"""
A+ 第 3 步一：用严格口径的 verifier 重判第 2 步的全部回答（Claude Code 写，12-21）。不调 API、不重新采样，只读原始回答。

输入：
  data/aplus/audit_pilot60_raw.jsonl、audit_pilot60.csv     审查试跑 180 次调用（同一 (model, pid) 有多行成功时取最后一行，
                                                            和 audit_report.py 一样）
  data/aplus/presample/presample_{A,B}.jsonl、presample_200.csv   预采样 1,600 个回答
  data/aplus/audit_pilot60_graded.jsonl、presample/graded.jsonl  旧判定（ef26e99 的 verifier），只用来对比
  results/aplus/audit_pilot60_review.csv                     旧人工核对表，只读「序号」和 pid
判分：scripts/aplus/verifier.py（严格口径；每条带 pid，可接受答案表只用确认过的行）。
「审查一致」= verifier.audit_agree：判对，或 multi_value 且 side_match = True。
选型三项（决定 3）：可解析率两种算法都给——旧口径 status ∈ {correct, wrong}；把 multi_value 也算可解析的口径另列。
输出（任何一个已存在就拒绝写）：
  data/aplus/audit_pilot60_graded_strict.jsonl   每次调用的新判定
  data/aplus/presample/graded_strict.jsonl       每个回答的新判定（不含原文）
  data/aplus/step3_evidence/strict_changes.csv   判定变了的每一条
  data/aplus/step3_sections/strict.md            汇报第二部分的数
B 的 multi_value 超过 16 条（800 的 2%）时在结尾打印「停止」，按任务要求不做 GRPO 试跑。
用法（仓库根目录）：python scripts/aplus/regrade_strict.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier  # noqa: E402
from presample_report import per_problem  # noqa: E402
from verifier import audit_agree, clean, grade_many, normalize  # noqa: E402

A_LIST, A_RAW, A_OLD = Path('data/aplus/audit_pilot60.csv'), Path('data/aplus/audit_pilot60_raw.jsonl'), \
    Path('data/aplus/audit_pilot60_graded.jsonl')
P_LIST, P_DIR = Path('data/aplus/presample_200.csv'), Path('data/aplus/presample')
P_OLD = P_DIR / 'graded.jsonl'
REVIEW = Path('results/aplus/audit_pilot60_review.csv')
OUT_A = Path('data/aplus/audit_pilot60_graded_strict.jsonl')
OUT_P = P_DIR / 'graded_strict.jsonl'
OUT_CH = Path('data/aplus/step3_evidence/strict_changes.csv')
OUT_MD = Path('data/aplus/step3_sections/strict.md')
MODELS = ['hy4', 'kimi-k3.1-pro', 'deepseek-flash']
TAGS = ['A', 'B']
B_MULTI_MAX = 16
HEDGE = r'(?i)cannot|can\'t|no solution|not possible|impossible|only if|inconsistent|undetermined|not determined'
PARSE_MIN, TRUNC_MAX, MIXED_MIN = 0.90, 0.10, 0.15
KEEP = ['score', 'status', 'pred', 'n_boxed', 'conflict', 'side_match', 'multi_reason', 'note', 'error']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pct(a, b):
    return f'{a} / {b} = {a / b:.1%}' if b else f'{a} / 0'


def cell(s, n=90):
    s = '' if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
    s = s if len(s) <= n else s[:n] + '…'
    return '`' + s.replace('|', '\\|').replace('`', "'").replace('\n', ' ') + '`' if s else '—'


def why(old, new):
    """判定变化的原因（按新判定的字段写）"""
    norm = (normalize(clean(new['pred'])) if isinstance(new['pred'], str) else '').replace('\x00', '‖')
    if new['status'] == 'multi_value':
        return f'多个值（依据 {new["multi_reason"]}），side_match = {new["side_match"]}；清理后 {norm!r}（‖ 是文字片段里的连接）'
    if 'alt_answer' in (new['note'] or ''):
        return '和可接受答案表里确认过的答案相等'
    if 'single_letter_var' in (new['note'] or ''):
        return f'单个字母 = 值，按右边的值判；清理后 {norm!r}'
    return f'清理（去文字片段、货币、千分位）后只剩一个值：{norm!r}'


def main():
    for p in (OUT_A, OUT_P, OUT_CH, OUT_MD):
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    for p in (OUT_CH, OUT_MD):
        p.parent.mkdir(parents=True, exist_ok=True)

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
    aold = pd.read_json(A_OLD, lines=True).set_index(['model', 'pid'])
    arows = []
    for d, r in zip(calls, ares):
        o = aold.loc[(d['model'], d['pid'])]
        arows.append(dict(dataset='审查试跑', model=d['model'], pid=d['pid'], sample=None, gold=agold[d['pid']],
                          old_score=o['score'], old_status=o['status'], old_pred=o['pred'],
                          agree=audit_agree(r), old_agree=o['score'] == 1, problem_status=o['problem_status'],
                          **{k: r.get(k) for k in KEEP}))
    a = pd.DataFrame(arows)
    assert (a['pred'].fillna('') == a['old_pred'].fillna('')).all(), '最后一个 boxed 和旧判定对不上'

    # ---- 预采样 ----
    pq = pd.read_csv(P_LIST)
    pgold = dict(zip(pq['pid'], pq['answer'].astype(str)))
    praw = pd.concat([pd.read_json(P_DIR / f'presample_{t}.jsonl', lines=True) for t in TAGS], ignore_index=True)
    assert len(praw) == 1600, len(praw)
    pres, pfail = grade_many([dict(response=t, gold=pgold[p], finish_reason=f, pid=p) for t, p, f in
                              zip(praw['text'], praw['pid'], praw['finish_reason'])], procs=4, limit=60, retries=1)
    pold = pd.read_json(P_OLD, lines=True).set_index(['model_tag', 'pid', 'sample'])
    prows = []
    for (_, x), r in zip(praw.iterrows(), pres):
        o = pold.loc[(x['model_tag'], x['pid'], x['sample'])]
        assert o['text'] == x['text']
        prows.append(dict(dataset='预采样', model=x['model_tag'], pid=x['pid'], sample=x['sample'], gold=pgold[x['pid']],
                          family_id=x['family_id'], source=o['source'], finish_reason=x['finish_reason'],
                          n_gen_tokens=x['n_gen_tokens'], old_score=o['score'], old_status=o['status'],
                          old_pred=o['pred'], **{k: r.get(k) for k in KEEP}))
    p = pd.DataFrame(prows)
    assert (p['pred'].fillna('') == p['old_pred'].fillna('')).all(), '最后一个 boxed 和旧判定对不上'

    with open(OUT_A, 'x', encoding='utf-8') as f:
        for r in arows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')
    with open(OUT_P, 'x', encoding='utf-8') as f:
        for r in prows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')

    # ---- 判定变了的 ----
    ch = []
    for df in (a, p):
        for r in df.to_dict('records'):
            if r['status'] != r['old_status'] or r['score'] != r['old_score']:
                ch.append(dict(dataset=r['dataset'], model=r['model'], pid=r['pid'], sample=r['sample'], gold=r['gold'],
                               pred=r['pred'], old=r['old_status'], new=r['status'], side_match=r['side_match'],
                               multi_reason=r['multi_reason'], reason=why(r, r)))
    chd = pd.DataFrame(ch)
    chd.to_csv(OUT_CH, index=False, mode='x')

    # ---- 汇报 ----
    L = ['## 二、verifier 严格口径和重判', '',
         f'- verifier：`scripts/aplus/verifier.py` sha256 `{sha("scripts/aplus/verifier.py")}`（旧版是提交 ef26e99）；'
         f'可接受答案表 `data/aplus/alt_answers_v1.csv` sha256 `{verifier.ALT_SHA256}`，生效条目 {len(verifier.ALT)} 条'
         '（两行确认人都空，不生效）。',
         f'- 输入：`{A_RAW}` sha256 `{sha(A_RAW)}`；`{P_DIR}/presample_A.jsonl` `{sha(P_DIR / "presample_A.jsonl")}`；'
         f'`{P_DIR}/presample_B.jsonl` `{sha(P_DIR / "presample_B.jsonl")}`。',
         f'- 输出（不提交）：`{OUT_A}`、`{OUT_P}`、`{OUT_CH}`。verifier 重试后仍失败：审查 {len(afail)} 条、预采样 {len(pfail)} 条。',
         '', '### 判定变了的回答（逐条）', '',
         f'共 {len(chd)} 条（审查试跑 {int((chd["dataset"] == "审查试跑").sum()) if len(chd) else 0} / 180，'
         f'预采样 {int((chd["dataset"] == "预采样").sum()) if len(chd) else 0} / 1,600）。', '',
         '| 数据 | 模型 | pid | 第几次 | 标准答案 | 最后一个 boxed 原文 | 旧判定 | 新判定 | 原因 |', '|---|---|---|---|---|---|---|---|---|']
    for r in ch:
        L.append(f'| {r["dataset"]} | {r["model"]} | {r["pid"]} | {"" if r["sample"] is None else r["sample"]} | '
                 f'{cell(r["gold"], 30)} | {cell(r["pred"], 110)} | {r["old"]} | {r["new"]} | {cell(r["reason"], 160)} |')

    L += ['', '### multi_value 条数', '', '| 模型 | 回答数 | multi_value | 其中 side_match = True | 旧判定是 correct 的 | 旧判定是 wrong 的 |',
          '|---|---:|---:|---:|---:|---:|']
    for name, df, col, keys in [('预采样', p, 'model', TAGS), ('审查试跑', a, 'model', MODELS)]:
        for m in keys:
            s = df[df[col] == m]
            mv = s[s['status'] == 'multi_value']
            L.append(f'| {name} {m} | {len(s)} | {len(mv)} | {int((mv["side_match"] == True).sum())} | '  # noqa: E712
                     f'{int((mv["old_status"] == "correct").sum())} | {int((mv["old_status"] == "wrong").sum())} |')
    b_multi = int((p[(p['model'] == 'B')]['status'] == 'multi_value').sum())
    stop = b_multi > B_MULTI_MAX
    L += ['', f'B 的 multi_value {b_multi} 条，停止线是超过 {B_MULTI_MAX} 条（800 的 2%）：'
          + ('**超过，停下，不做第二部分。**' if stop else '没超过，继续第二部分。'), '']

    # 选型三项
    L += ['### 选型三项按新口径重报（只报告，不改结论）', '',
          '| 模型 | 口径 | 可解析率（旧算法：correct + wrong） | 可解析率（multi_value 也算） | 截断率 | 正确率 | 有对有错的题 | '
          '4 次全对 | 4 次全错 | 含 error 的题 |', '|---|---|---|---|---|---|---|---|---|---|']
    for t in TAGS:
        for lab, st, sc in [('旧 verifier（报告第三节）', 'old_status', 'old_score'), ('严格口径', 'status', 'score')]:
            s = p[p['model'] == t].rename(columns={st: 'st_', sc: 'sc_'})[['pid', 'st_', 'sc_']]
            s = s.rename(columns={'st_': 'status', 'sc_': 'score'})
            n = len(s)
            k = per_problem(s)
            ks = [v for v in k.values() if v is not None]
            allc, allw = sum(v == 4 for v in ks), sum(v == 0 for v in ks)
            mixed = len(ks) - allc - allw
            parse1 = int(s['status'].isin(['correct', 'wrong']).sum())
            parse2 = int(s['status'].isin(['correct', 'wrong', 'multi_value']).sum())
            trunc = int((s['status'] == 'truncated').sum())
            L.append(f'| {t} | {lab} | {pct(parse1, n)} | {pct(parse2, n)} | {pct(trunc, n)} | '
                     f'{pct(int((s["score"] == 1).sum()), n)} | {pct(mixed, 200)} | {allc} | {allw} | '
                     f'{sum(v is None for v in k.values())} |')
            if lab == '严格口径':
                ok1 = parse1 / n >= PARSE_MIN and trunc / n <= TRUNC_MAX and mixed / 200 >= MIXED_MIN
                ok2 = parse2 / n >= PARSE_MIN and trunc / n <= TRUNC_MAX and mixed / 200 >= MIXED_MIN
                L.append(f'| {t} | 严格口径按决定 3 合格？ | {"是" if ok1 else "否"} | {"是" if ok2 else "否"} | | | | | | |')
    L += ['', '合格线（决定 3）：可解析率 ≥ 90%、截断率 ≤ 10%、有对有错的题占比 ≥ 15%（分母 200 道）。'
          '可解析率、截断率、正确率的分母是 800 个回答。', '']

    # 审查一致
    L += ['### 三个模型和标准答案的一致数（分母 60）', '',
          '| 模型 | 旧（score = 1） | 严格口径 score = 1 | 严格口径审查一致（含 multi_value 且 side_match） | 其中 multi_value 且 side_match |',
          '|---|---:|---:|---:|---:|']
    for m in MODELS:
        s = a[a['model'] == m]
        L.append(f'| {m} | {int((s["old_score"] == 1).sum())} | {int((s["score"] == 1).sum())} | {int(s["agree"].sum())} | '
                 f'{int(((s["status"] == "multi_value") & (s["side_match"] == True)).sum())} |')  # noqa: E712
    rv = pd.read_csv(REVIEW, encoding='utf-8-sig')[['序号', 'pid']]
    allagree = {pid for pid, s in a.groupby('pid') if len(s) == 3 and s['agree'].all()}
    drop = rv[rv['pid'].isin(allagree)]
    old_in = set(rv['pid'])
    newly = sorted(pid for pid, s in a.groupby('pid') if pid not in old_in and not s['agree'].all())
    L += ['', f'旧核对表 25 道里，新口径下三个模型都和标准答案一致（审查口径）、按判定不用人工看的：{len(drop)} 道——'
          + ('；'.join(f'序号 {x}（pid {y}）' for x, y in zip(drop['序号'], drop['pid'])) or '无') + '。',
          f'不在旧核对表、新口径下反而不全一致的：{newly or "无"}。不生成新的核对表。', '']
    for pid in drop['pid']:
        s = a[a['pid'] == pid]
        flag = [f'{m} {x}' for m, x in zip(s['model'], s['problem_status']) if x != 'OK']
        L.append(f'- pid {pid}（标准答案 {cell(s["gold"].iloc[0], 30)}）：' + '；'.join(
            f'{m} {r["old_status"]} → {r["status"]}' + (f'（side_match {r["side_match"]}）' if r['status'] == 'multi_value' else '')
            for m, r in zip(s['model'], s.to_dict('records')))
            + (f'。**但有模型认为题有问题（PROBLEM_STATUS：{"；".join(flag)}），这道仍建议人工看**' if flag else ''))
    hedge = a[a['agree'] & ~a['old_agree'] & a['pred'].fillna('').str.contains(HEDGE, regex=True)]
    L += ['', '回答的文字里有 cannot / no solution / only if / inconsistent 这类保留说法，但新口径下判对或审查一致的'
          f'（规则 ① 把没有数字的文字去掉了，保留说法也一起去掉；规则本身没改，单列给用户定）：{len(hedge)} 条', '']
    for r in hedge.to_dict('records'):
        L.append(f'- {r["model"]} pid {r["pid"]}：{r["old_status"]} → {r["status"]}，PROBLEM_STATUS {r["problem_status"]}，'
                 f'最后一个 boxed {cell(r["pred"], 200)}')
    OUT_MD.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    if stop:
        print(f'\n停止：B 的 multi_value {b_multi} 条 > {B_MULTI_MAX}')


if __name__ == '__main__':
    main()
