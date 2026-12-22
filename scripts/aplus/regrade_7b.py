"""
A+ 第 3 步：verifier 7b 改规则（限定词看位置、加拒答词和条件词，用户 12-22 定，PROJECT_STATE 决定 19）之后的重判
（Claude Code 写，12-22）。不调 API、不用 GPU、不重新采样，只读手上的原始回答；旧结果文件一个都不改。

做法：每条回答用两版 verifier 各判一次——
  旧版 = data/aplus/step3_evidence/verifier_strict_v2.py（sha256 592ffbd2…，和提交 3c60d9d 里的 scripts/aplus/verifier.py 逐字节相同）
  新版 = scripts/aplus/verifier.py
「变了」一律指 新版 和 旧版重跑 比；旧版重跑再和当时记录的判定比一遍（对不上说明变化可能来自机器或库，不是来自规则）。
批次（前 6 批是用户指令里列的；第 7 批是手上还有的其他回答，没列，一起判了单独报）：
  1 审查试跑 180          audit_pilot60_raw.jsonl，当时记录取 audit_pilot60_graded_strict2.jsonl
  2 预采样 1,600          presample/presample_{A,B}.jsonl，当时记录取 presample/graded_strict2.jsonl
  3 学习率试跑训练 12,288  lrpilot/train_lr*/completions.jsonl（自带标准答案和当时的判定）
  4 学习率试跑开发集 1,280 lrpilot/eval_*/completions.jsonl，标准答案取 dev_eval_80.csv
  5 诊断试跑训练 12,288    diag96/train96/completions.jsonl
  6 诊断试跑评测 4,992     diag96/eval_*/：开发集 1,920（dev_eval_80.csv）、训练题 3,072（diag96_train128.csv）
  7 其他                  pilot_run1（当时用第一版 7732d0b4… 判的，和记录可以不同）、error_test1（有 1 条人为造的 error）、
                          diag96_smoke、newinst_check
另外数标准答案（训练侧候选、开发、测试）里新加的词出现几次：只数个数，不打印题目。
用例对照表取自 data/aplus/step3_evidence/test_verifier_7b.log（python tests/test_verifier.py 的输出）。
输出（已存在就拒绝写）：
  data/aplus/step3_evidence/regrade_7b/graded_7b.jsonl       每条回答一行（不含原文）：batch, file, row, pid, sample, gold, pred,
                                                             rec_status, rec_score（当时记录）, old_*（旧版重跑）, new_*（新版）
  data/aplus/step3_evidence/regrade_7b/status_changes.csv    判定（status、score 或 side_match）变了的每一条
  data/aplus/step3_evidence/regrade_7b/score_changes.csv     其中分数变了的
  data/aplus/step3_sections/regrade7b.md                     第九部分的第一节（step3_report.py 整段放进报告）
用法（仓库根目录）：python scripts/aplus/regrade_7b.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

EV = Path('data/aplus/step3_evidence')
sys.path[:0] = [str(Path(__file__).resolve().parent), str(EV.resolve())]
import verifier  # noqa: E402
import verifier_strict_v2 as v2  # noqa: E402
from lrpilot_lists import pool_from_pairs  # noqa: E402
from regrade_strict import cell, pct, sha  # noqa: E402
from split_check import LOCKED_V1, N_DEV, N_FAMILIES_V1, N_TEST, load_locked  # noqa: E402

V2_SHA = '592ffbd2eae0872750acbdba13db93b23f0a635a43e9bbba2e779bf607f0c107'
OUT = EV / 'regrade_7b'
OUT_MD = Path('data/aplus/step3_sections/regrade7b.md')
TEST_LOG = EV / 'test_verifier_7b.log'
PROCS = 12
LISTED = ['审查试跑', '预采样', '学习率试跑·训练', '学习率试跑·开发集', '诊断试跑·训练', '诊断试跑·开发集', '诊断试跑·训练题']
EXPECT = dict(zip(LISTED, [180, 1600, 12288, 1280, 12288, 1920, 3072]))
NEW_WORDS = re.compile(r'(?<![\\A-Za-z])(?:approx\.?|' + verifier._REFUSE + r')(?![A-Za-z])', re.I)
TFRAC = re.compile(r'(?<![\\A-Za-z])(?:' + verifier._LIMIT + r')(?![A-Za-z])(?:\s|~|\\[ ,;:!]|[{}(\[]|\\text(?=\s*\{)|[-−])*\\[tc]frac', re.I)


def nz(x):
    return None if x is None or (isinstance(x, float) and x != x) else x


def b(x):
    """side_match：read_json 会把 True / False 读成 1.0 / 0.0"""
    x = nz(x)
    return None if x is None else bool(x)


def jl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(x) for x in f]


def collect():
    """→ 每条回答一个 dict：batch, file, row, pid, sample, gold, text, finish_reason, rec_*"""
    out = []

    def add(batch, file, rows, gold=None):
        for k, r in enumerate(rows):
            tr = r['truncated']
            out.append(dict(batch=batch, file=str(file), row=k, pid=int(r['pid']), sample=r.get('sample', r.get('k')), step=r.get('step'),
                            gold=str(gold[r['pid']]) if gold else str(r['gold']), text=r['text'],
                            finish_reason='length' if tr else 'stop', rec_status=r['status'], rec_score=nz(r['score']),
                            rec_side=b(r.get('side_match'))))

    ag = dict(pd.read_csv('data/aplus/audit_pilot60.csv', dtype={'answer': str})[['pid', 'answer']].values)
    raw = {(d['model'], d['pid']): d for d in jl('data/aplus/audit_pilot60_raw.jsonl') if d['ok']}
    for k, r in enumerate(jl('data/aplus/audit_pilot60_graded_strict2.jsonl')):
        d = raw[(r['model'], r['pid'])]
        out.append(dict(batch='审查试跑', file=r['model'], row=k, pid=r['pid'], sample=None, step=None, gold=ag[r['pid']], text=d['content'],
                        finish_reason=d['finish_reason'], rec_status=r['status'], rec_score=nz(r['score']), rec_side=b(r['side_match'])))
    pg = dict(pd.read_csv('data/aplus/presample_200.csv', dtype={'answer': str})[['pid', 'answer']].values)
    praw = {(d['model_tag'], d['pid'], d['sample']): d for t in 'AB' for d in jl(f'data/aplus/presample/presample_{t}.jsonl')}
    for k, r in enumerate(jl('data/aplus/presample/graded_strict2.jsonl')):
        d = praw[(r['model'], r['pid'], r['sample'])]
        out.append(dict(batch='预采样', file=r['model'], row=k, pid=r['pid'], sample=r['sample'], step=None, gold=pg[r['pid']], text=d['text'],
                        finish_reason=d['finish_reason'], rec_status=r['status'], rec_score=nz(r['score']), rec_side=b(r['side_match'])))
    dg = dict(pd.read_csv('data/aplus/dev_eval_80.csv', dtype={'answer': str})[['pid', 'answer']].values)
    tg = dict(pd.read_csv('data/aplus/diag96_train128.csv', dtype={'answer': str})[['pid', 'answer']].values)
    for lr in ('1e-6', '3e-6', '1e-5'):
        p = EV / f'lrpilot/train_lr{lr}/completions.jsonl'
        add('学习率试跑·训练', p, jl(p))
    for m in ('init', 'lr1e-6', 'lr3e-6', 'lr1e-5'):
        p = EV / f'lrpilot/eval_{m}/completions.jsonl'
        add('学习率试跑·开发集', p, jl(p), dg)
    p = EV / 'diag96/train96/completions.jsonl'
    add('诊断试跑·训练', p, jl(p))
    for m in ('init', '96'):
        for s in (20261220, 20261221, 20261222):
            for name, g, bt in (('completions', dg, '诊断试跑·开发集'), ('completions_train128', tg, '诊断试跑·训练题')):
                p = EV / f'diag96/eval_{m}_s{s}/{name}.jsonl'
                add(bt, p, jl(p), g)
    for bt, ps in [('其他·pilot_run1', ['pilot_run1/completions.jsonl']), ('其他·error_test1', ['error_test1/completions.jsonl']),
                   ('其他·冒烟测试', ['diag96_smoke/smoke96/A/completions.jsonl', 'diag96_smoke/smoke96/B/completions.jsonl']),
                   ('其他·新实例核对', ['newinst_check/newinst_check/T/completions.jsonl'])]:
        for q in ps:
            add(bt, EV / q, jl(EV / q))
    for bt, d in [('其他·冒烟测试', 'diag96_smoke/smoke96/C'), ('其他·新实例核对', 'newinst_check/newinst_check/E'),
                  ('其他·新实例核对', 'newinst_check/newinst_check/E2')]:
        for name, g in (('completions', dg), ('completions_train128', tg)):
            add(bt, EV / d / f'{name}.jsonl', jl(EV / d / f'{name}.jsonl'), g)
    return out


def word_counts():
    """标准答案里新加的词：训练侧候选 / 开发 / 测试各几道题、命中几道"""
    lk = load_locked(LOCKED_V1, N_FAMILIES_V1, N_TEST, N_DEV)
    pool = pool_from_pairs(lk.pairs)
    pool['split'] = pool['family_id'].map(dict(zip(lk.assign['family_id'], lk.assign['split'])))
    out = [(f'{n}（合格题对里出现过的题）', len(s), int(s['answer'].astype(str).map(lambda a: bool(NEW_WORDS.search(a))).sum()))
           for n, s in (('训练侧候选', pool[pool['split'] == 'train']), ('开发题组', pool[pool['split'] == 'dev']), ('测试题组', pool[pool['split'] == 'test']))]
    for n, t in (('开发锁定清单', lk.dev_pairs), ('测试锁定清单', lk.test_pairs)):
        a = list(t['j_answer'].astype(str)) + list(t['i_answer'].astype(str))
        out.append((f'{n}（{len(t)} 对，两边都算）', len(a), sum(bool(NEW_WORDS.search(x)) for x in a)))
    return out


def judge(st, sc, side):
    sc = 'None' if nz(sc) is None else int(sc)
    return f'{st}（{sc}）' + (f'，side_match {b(side)}' if st in ('multi_value', 'hedged') else '')


def main():
    for p in (OUT, OUT_MD):
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    if sha(EV / 'verifier_strict_v2.py') != V2_SHA:
        sys.exit('旧版 verifier 备份的 sha256 对不上')
    if verifier.ALT or v2.ALT:
        sys.exit('可接受答案表有生效的行，两版要用同一张表，先检查')
    tl = TEST_LOG.read_text(encoding='utf-8').splitlines()
    if tl[-1] != '共 102 条，一致 102，不一致 0':
        sys.exit(f'用例没有全部一致：{tl[-1]}')
    rows = collect()
    n = pd.Series([r['batch'] for r in rows]).value_counts().to_dict()
    for k, v in EXPECT.items():
        assert n[k] == v, (k, n[k], v)
    items = [dict(response=r['text'], gold=r['gold'], finish_reason=r['finish_reason'], pid=r['pid']) for r in rows]
    new, nf = verifier.grade_many(items, procs=PROCS, limit=60, retries=1)
    old, of = v2.grade_many(items, procs=PROCS, limit=60, retries=1)
    recs = []
    for r, x, y in zip(rows, old, new):
        assert x.get('pred') == y.get('pred')
        recs.append({**{k: r[k] for k in ('batch', 'file', 'row', 'pid', 'sample', 'step', 'gold')}, 'pred': y.get('pred'),
                     'rec_status': r['rec_status'], 'rec_score': r['rec_score'], 'rec_side': r['rec_side'],
                     **{f'old_{k}': x.get(k) for k in ('status', 'score', 'side_match', 'hedge', 'conflict')},
                     **{f'new_{k}': y.get(k) for k in ('status', 'score', 'side_match', 'hedge', 'conflict', 'note', 'error')}})
    OUT.mkdir()
    with open(OUT / 'graded_7b.jsonl', 'x', encoding='utf-8') as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    for r in recs:
        r['chg'] = (r['old_status'], r['old_score'], r['old_side_match']) != (r['new_status'], r['new_score'], r['new_side_match'])
        r['chg_st'] = r['old_status'] != r['new_status']
        r['chg_sc'] = r['old_score'] != r['new_score']
        r['rec_same'] = (r['rec_status'], r['rec_score'], r['rec_side']) == (r['old_status'], r['old_score'], b(r['old_side_match']))
        r['tfrac'] = bool(TFRAC.search(r['pred'] or ''))
    d = pd.DataFrame(recs)
    cols = [c for c in d.columns if c not in ('chg', 'chg_st', 'chg_sc', 'rec_same', 'tfrac')]
    d[d['chg']][cols].to_csv(OUT / 'status_changes.csv', index=False, mode='x')
    sc = d[d['chg_sc']]
    sc[cols].to_csv(OUT / 'score_changes.csv', index=False, mode='x')
    wc = word_counts()

    L = ['## 九、verifier 7b 新规则的重判，和 96 步训练回答的只读复算（12-22）', '',
         '### 9.1 7b 新规则重判', '',
         f'规则见 `scripts/aplus/verifier.py` 文件开头 4c 和 docs/PROJECT_STATE.md 决定 19（用户 12-22 定）。脚本 `scripts/aplus/regrade_7b.py`'
         '（Claude Code 写），不调 API、不用 GPU、不重新采样。', '',
         f'- 新版 verifier sha256 `{sha("scripts/aplus/verifier.py")}`；旧版 `{V2_SHA}`（本地备份 `data/aplus/step3_evidence/verifier_strict_v2.py`）。',
         '- 用例 `tests/test_verifier.py`：102 条全部一致。原来 89 条里只有 T20、T21 的预期改了（用户改规则），其余 87 条没动；新加 V01–V13。',
         '改了预期的 2 条和新加的 13 条：', '', tl[0], tl[1]] + [x for x in tl if x.startswith(('| T20', '| T21', '| V'))] + ['',
         '- 每条回答用新旧两版各判一次，「变了」是新版和旧版重跑比；旧版重跑再和当时记录的判定比，两者都一致才能把变化归到规则上。', '',
         '| 批次 | 回答数 | status 变了 | 分数变了 | 旧版重跑和当时记录一致 |', '|---|---:|---:|---:|---|']
    for k in LISTED:
        s = d[d['batch'] == k]
        L.append(f'| {k} | {len(s):,} | {int(s["chg_st"].sum())} | {int(s["chg_sc"].sum())} | {int(s["rec_same"].sum()):,} / {len(s):,} |')
    s = d[d['batch'].isin(LISTED)]
    L.append(f'| **合计** | {len(s):,} | {int(s["chg_st"].sum())} | {int(s["chg_sc"].sum())} | {int(s["rec_same"].sum()):,} / {len(s):,} |')
    L += ['', '手上还有的其他回答（指令没列，一起判了）：', '', '| 批次 | 回答数 | status 变了 | 分数变了 | 旧版重跑和当时记录一致 |', '|---|---:|---:|---:|---|']
    for k in [x for x in n if x not in LISTED]:
        s = d[d['batch'] == k]
        L.append(f'| {k[3:]} | {len(s):,} | {int(s["chg_st"].sum())} | {int(s["chg_sc"].sum())} | {int(s["rec_same"].sum()):,} / {len(s):,} |')
    L += ['', f'verifier 判不出（error）：新版 {len(nf)} 条、旧版 {len(of)} 条。只有 side_match 变、status 没变的：'
          f'{int((d["chg"] & ~d["chg_st"]).sum())} 条。', '']
    L += [f'**分数变了的逐条（{len(sc)} 条）：**', '', '| 批次 | 文件 / 模型 | 步 | pid | 标准答案 | 最后一个 boxed | 旧 | 新 | 命中的词 |', '|---|---|---|---|---|---|---|---|---|']
    for r in sc.to_dict('records'):
        L.append(f'| {r["batch"]} | {r["file"].replace(str(EV) + "/", "")} | {"" if nz(r["step"]) is None else int(r["step"])} | {r["pid"]} | {cell(r["gold"], 40)} | '
                 f'{cell(r["pred"], 200)} | {judge(r["old_status"], r["old_score"], r["old_side_match"])} | '
                 f'{judge(r["new_status"], r["new_score"], r["new_side_match"])} | {r["new_hedge"] or "—"} |')
    x = d[d['chg_st'] & ~d['chg_sc']]
    L += ['', f'status 变了、分数没变的（{len(x)} 条，分数都是 0），按「旧 → 新」数：'
          + ('；'.join(f'{a} → {c}：{v} 条' for (a, c), v in x.groupby(['old_status', 'new_status']).size().items()) or '无')
          + '。逐条在 `data/aplus/step3_evidence/regrade_7b/status_changes.csv`（本地）。', '']

    # 两次试跑评测的正确率
    L += ['**诊断试跑和学习率试跑评测的正确率，旧版 → 新版：**', '', '| 评测 | 模型 | 旧 verifier | 新 verifier |', '|---|---|---|---|']
    for bt, ms in (('诊断试跑·开发集', (('eval_init_s', '初始模型'), ('eval_96_s', '第 96 步'))),
                   ('诊断试跑·训练题', (('eval_init_s', '初始模型'), ('eval_96_s', '第 96 步'))),
                   ('学习率试跑·开发集', (('eval_init/', '初始模型'), ('eval_lr1e-6/', '1e-6'), ('eval_lr3e-6/', '3e-6'), ('eval_lr1e-5/', '1e-5')))):
        for m, lab in ms:
            s = d[(d['batch'] == bt) & d['file'].str.contains(m, regex=False)]
            L.append(f'| {bt} | {lab} | {pct(int((s["old_score"] == 1).sum()), len(s))} | {pct(int((s["new_score"] == 1).sum()), len(s))} |')
    # 诊断试跑开发集：配对差和可解析率在新口径下是多少（只列出来，不重新判定）
    fam = pd.read_csv('data/aplus/dev_eval_80.csv').set_index('pid')['family_id']
    s = d[d['batch'] == '诊断试跑·开发集']
    ini, end = s[s['file'].str.contains('eval_init_s')], s[s['file'].str.contains('eval_96_s')]
    t = []
    for v in ('old', 'new'):
        k0, k9 = (x[x[f'{v}_score'] == 1].groupby('pid').size().reindex(fam.index).fillna(0) for x in (ini, end))
        df = k9 - k0
        fm = df.groupby(fam).mean()
        pr = [x[f'{v}_status'].isin(['correct', 'wrong']).mean() for x in (ini, end)]
        t.append(f'配对差 {df.mean():+.4f}（聚类标准误 {fm.std(ddof=1) / len(fm) ** 0.5:.3f}），可解析率 {pr[0]:.1%} → {pr[1]:.1%}')
    L += ['', f'诊断试跑开发集按题配对（第 96 步 − 初始，次 / 12）和可解析率（初始 → 第 96 步）：旧版 {t[0]}；新版 {t[1]}。']
    L += ['', '预注册的判定（第八部分）仍以旧 verifier `592ffbd2…` 为准，不改。', '']

    # 第 2 步的两组数
    s = d[(d['batch'] == '预采样') & (d['file'] == 'B')]
    f = {}
    for v in ('old', 'new'):
        g = s.groupby('pid')[f'{v}_score'].sum()
        f[v] = (pct(int(s[f'{v}_status'].isin(['correct', 'wrong']).sum()), len(s)), pct(int(((g > 0) & (g < 4)).sum()), len(g)))
    L.append(f'- 起点模型 B 的预采样：可解析率（correct + wrong）{f["old"][0]} → {f["new"][0]}；有对有错的题 {f["old"][1]} → {f["new"][1]}。')
    ag = []
    for m in ('hy4', 'kimi-k3.1-pro', 'deepseek-flash'):
        s = d[(d['batch'] == '审查试跑') & (d['file'] == m)]
        k = [sum(verifier.audit_agree(dict(score=r[f'{v}_score'], status=r[f'{v}_status'], side_match=r[f'{v}_side_match'])) for r in s.to_dict('records'))
             for v in ('old', 'new')]
        ag.append(f'{m} {k[0]} → {k[1]}')
    L.append(f'- 审查试跑和标准答案的一致数（审查口径，分母 60）：{"；".join(ag)}。')
    L += ['', '**标准答案里新加的词出现几次**（approx / approx. 不看位置，加上全部拒答词、条件词；只数个数）：', '', '| 范围 | 标准答案数 | 命中 |', '|---|---:|---:|']
    L += [f'| {a} | {c:,} | {v} |' for a, c, v in wc]
    L += ['', f'规则没覆盖的写法：限定词后面是 `\\tfrac` 或 `\\cfrac`（用户列的是 `\\frac`、`\\dfrac`、`\\sqrt`，照字面实现），'
          f'这 {len(d):,} 条回答的最后一个 boxed 里出现 {int(d["tfrac"].sum())} 次。', '']
    OUT_MD.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
