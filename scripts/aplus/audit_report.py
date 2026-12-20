"""
A+ 第 2 步二：答案正确性审查试跑的判分、统计和人工核对表（Claude Code 写，12-20）。只读 audit_pilot.py 的原始结果。

输入：data/aplus/audit_pilot60.csv（标准答案）、data/aplus/audit_pilot60_raw.jsonl（每次调用一行；同一 (model, pid)
      有多行成功时取最后一行）
判分：scripts/aplus/verifier.py 的 grade_many（规则见那个文件开头）。
「和标准答案一致」= score 1；「不一致」= score 0（wrong / unparsable / no_boxed / truncated）；
verifier 的 error 和 API 调用失败单列，两边都不算。
两个模型的答案是否相同：把一个模型最后一个 boxed 的内容当标准答案，用同一个 verifier 判另一个模型的回答。
题目判断：回答里最后一行 PROBLEM_STATUS: XXX（没写记 MISSING）。
费用（元，按官网价，12-20 查；价格出处见报告）：
  hy4            输入 6、输出 18、缓存命中 0.3 元 / 百万 token，12-31 前按 50% 结算
  deepseek-flash 北京时间工作日 9–12、14–18 点为高峰：输入未命中 2、命中 0.04、输出 8；其余时段减半
  kimi-k3.1-pro  输入未命中 13、命中 1.3 元 / 百万 token；输出价官网没找到 → 只算输入，另看余额差
  三家 usage 里 completion_tokens 都已包含思考 token，按输出价算（官方没有单列思考 token 的价格）。
输出（已存在就拒绝写）：
  results/aplus/audit_pilot60_review.csv     人工核对表（只放三个模型和标准答案不全一致的题）
  data/aplus/audit_pilot60_graded.jsonl      每次调用的判分
  data/aplus/step2_sections/audit.md         报告第二部分
用法（仓库根目录）：python scripts/aplus/audit_report.py
"""
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verifier import grade_many  # noqa: E402

LIST = 'data/aplus/audit_pilot60.csv'
RAW = 'data/aplus/audit_pilot60_raw.jsonl'
OUT_REVIEW = 'results/aplus/audit_pilot60_review.csv'
OUT_GRADED = 'data/aplus/audit_pilot60_graded.jsonl'
OUT_MD = 'data/aplus/step2_sections/audit.md'
MODELS = ['hy4', 'kimi-k3.1-pro', 'deepseek-flash']
STATUS_RE = re.compile(r'PROBLEM_STATUS:\s*\**\s*([A-Z_]+)')
BJ = timezone(timedelta(hours=8))
REVIEW_NOTE = '先独立解题，再看标准答案和模型答案'
PROBLEM = ['INSUFFICIENT_CONDITIONS', 'NO_SOLUTION', 'MULTIPLE_ANSWERS']
CONCLUSION = f'人工结论（{REVIEW_NOTE}；填：标准答案对 / 标准答案错 / 题有问题 / 看不出）'


def ds_peak(utc_iso):
    t = datetime.fromisoformat(utc_iso).astimezone(BJ)
    return t.weekday() < 5 and (9 <= t.hour < 12 or 14 <= t.hour < 18)


def cost(model, u, started):
    """一次调用的费用（元）和说明；Kimi 输出价未知时返回 (只算输入的费用, 'kimi 输出价未知')"""
    p = u.get('prompt_tokens') or 0
    hit = (u.get('prompt_tokens_details') or {}).get('cached_tokens') or u.get('prompt_cache_hit_tokens') or 0
    miss, out = p - hit, u.get('completion_tokens') or 0
    if model == 'hy4':
        return 0.5 * (miss * 6 + hit * 0.3 + out * 18) / 1e6, ''
    if model == 'deepseek-flash':
        k = 2 if ds_peak(started) else 1
        return k * (miss * 1 + hit * 0.02 + out * 4) / 1e6, 'peak' if k == 2 else 'off-peak'
    return (miss * 13 + hit * 1.3) / 1e6, 'kimi 输出价未知'


def tail_lines(s, n=8):
    lines = [x for x in (s or '').splitlines() if x.strip()]
    return '\n'.join(lines[-n:])


def main():
    for p in [OUT_REVIEW, OUT_GRADED, OUT_MD]:
        if Path(p).exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    for p in [OUT_REVIEW, OUT_GRADED, OUT_MD]:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(LIST)
    raw = {}
    fails = []
    for line in Path(RAW).read_text(encoding='utf-8').splitlines():
        d = json.loads(line)
        if d['ok']:
            raw[(d['model'], d['pid'])] = d
        else:
            fails.append(d)
    missing = [(m, int(p)) for m in MODELS for p in q['pid'] if (m, int(p)) not in raw]
    calls = [raw[(m, int(p))] for m in MODELS for p in q['pid'] if (m, int(p)) in raw]
    gold = dict(zip(q['pid'], q['answer'].astype(str)))
    res, failed = grade_many([dict(response=d['content'], gold=gold[d['pid']], finish_reason=d['finish_reason'])
                              for d in calls], procs=4, limit=60, retries=1)
    rows = []
    for d, r in zip(calls, res):
        st = STATUS_RE.findall(d['content'] or '')
        c, cnote = cost(d['model'], d['usage'], d['started_utc'])
        u = d['usage']
        rows.append(dict(model=d['model'], pid=d['pid'], family_id=d['family_id'], score=r['score'],
                         status=r['status'], pred=r.get('pred'), n_boxed=r.get('n_boxed'), conflict=r.get('conflict'),
                         note=r.get('note'), error=r.get('error'), problem_status=st[-1] if st else 'MISSING',
                         finish_reason=d['finish_reason'], seconds=d['seconds'],
                         prompt_tokens=u.get('prompt_tokens'), completion_tokens=u.get('completion_tokens'),
                         reasoning_tokens=(u.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                         cached_tokens=(u.get('prompt_tokens_details') or {}).get('cached_tokens'),
                         cost_yuan=c, cost_note=cnote, returned_model=d['returned_model']))
    g = pd.DataFrame(rows)
    # 两两比较：都不一致的题里，两者答案是否相同（verifier 判）
    pair_items, pair_keys = [], []
    for a, b in combinations(MODELS, 2):
        for pid in q['pid']:
            ra = g[(g['model'] == a) & (g['pid'] == pid)]
            rb = g[(g['model'] == b) & (g['pid'] == pid)]
            if len(ra) and len(rb) and ra['score'].iloc[0] == 0 and rb['score'].iloc[0] == 0:
                pa, pb = ra['pred'].iloc[0], rb['pred'].iloc[0]
                if pa is not None and pb is not None:
                    pair_items.append(dict(response='\\boxed{' + pb + '}', gold=pa, finish_reason='stop'))
                pair_keys.append((a, b, int(pid), pa is not None and pb is not None))
    pres, _ = grade_many(pair_items, procs=4, limit=60, retries=1) if pair_items else ([], [])
    it = iter(pres)
    pair = [(a, b, pid, (next(it)['score'] == 1) if both else False) for a, b, pid, both in pair_keys]

    Path(OUT_GRADED).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_GRADED, 'x', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')

    # 人工核对表
    review = []
    for _, r in q.iterrows():
        sub = g[g['pid'] == r['pid']]
        if len(sub) == len(MODELS) and (sub['score'] == 1).all():
            continue
        row = {'序号': len(review) + 1, 'family_id': r['family_id'], 'pid': r['pid'], 'source': r['source'],
               f'题面全文（{REVIEW_NOTE}）': r['text'], '标准答案': r['answer']}
        for m in MODELS:
            s = sub[sub['model'] == m]
            if len(s):
                s = s.iloc[0]
                row[f'{m} 答案'] = s['pred'] if s['pred'] is not None else f'（{s["status"]}）'
                row[f'{m} 判定'] = f'{s["status"]}' + ('，多个 boxed 矛盾' if s['conflict'] else '')
                row[f'{m} 题目判断'] = s['problem_status']
                row[f'{m} 最后几行'] = tail_lines(raw[(m, int(r['pid']))]['content'])
            else:
                row[f'{m} 答案'] = '（调用失败）'
                row[f'{m} 判定'] = row[f'{m} 题目判断'] = row[f'{m} 最后几行'] = ''
        row[CONCLUSION] = ''
        review.append(row)
    pd.DataFrame(review).to_csv(OUT_REVIEW, index=False, encoding='utf-8-sig', mode='x')

    # 报告第二部分
    n = len(q)
    L = ['## 二、答案正确性审查试跑', '',
         f'- 题：`{LIST}`（60 个题组、每组 1 道；抽法和 sha256 见第三部分前的清单说明）。每个模型对每道题调 1 次。',
         f'- 原始结果 `{RAW}`；逐条判分 `{OUT_GRADED}`；人工核对表 `{OUT_REVIEW}`（{len(review)} 道）。',
         f'- 成功调用 {len(calls)} / {len(MODELS) * n}；缺：{missing or "无"}；失败记录 {len(fails)} 行（之后重跑成功的也算在里面）。',
         '', '### 每个模型和标准答案的一致情况（分母 60）', '',
         '| 模型 | 一致 | 不一致：wrong | unparsable | no_boxed | truncated | verifier error | 没有结果 | 认为题有问题 | 没写 PROBLEM_STATUS | 多个 boxed 矛盾 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in MODELS:
        s = g[g['model'] == m]
        vc = s['status'].value_counts()
        L.append(f'| {m} | {int((s["score"] == 1).sum())} | {vc.get("wrong", 0)} | {vc.get("unparsable", 0)} | '
                 f'{vc.get("no_boxed", 0)} | {vc.get("truncated", 0)} | {vc.get("error", 0)} | {n - len(s)} | '
                 f'{int(s["problem_status"].isin(PROBLEM).sum())} | {int((s["problem_status"] == "MISSING").sum())} | '
                 f'{int(s["conflict"].fillna(False).sum())} |')
    L += ['', '### 两两都和标准答案不一致', '', '| 两个模型 | 两者都不一致的题数（分母 60） | 其中两者答案相同 | 题 pid |', '|---|---:|---:|---|']
    for a, b in combinations(MODELS, 2):
        ps = [x for x in pair if x[0] == a and x[1] == b]
        L.append(f'| {a} / {b} | {len(ps)} | {sum(x[3] for x in ps)} | {", ".join(str(x[2]) for x in ps) or "—"} |')
    all3 = [pid for pid in q['pid'] if len(g[(g['pid'] == pid) & (g['score'] == 0)]) == len(MODELS)]
    L += ['', f'三个模型都和标准答案不一致：{len(all3)} 道（{", ".join(map(str, all3)) or "—"}）。', '',
          '### 模型认为题目有问题的题（PROBLEM_STATUS 不是 OK；MISSING = 没写这一行）', '', '| 模型 | pid：判断 |', '|---|---|']
    for m in MODELS:
        s = g[(g['model'] == m) & (g['problem_status'] != 'OK')]
        L.append(f'| {m} | {"；".join(f"{p}：{x}" for p, x in zip(s["pid"], s["problem_status"])) or "—"} |')
    L += ['', '### 解析失败、超时、出错', '']
    for m in MODELS:
        s = g[(g['model'] == m) & g['status'].isin(['unparsable', 'no_boxed', 'truncated', 'error'])]
        L.append(f'- {m}：' + ('；'.join(f'{p} {x}{("（" + e + "）") if e else ""}' for p, x, e in
                                        zip(s['pid'], s['status'], s['error'].fillna(''))) or '无'))
    L.append(f'- verifier 重试后仍失败：{failed or "无"}；API 调用失败（重试 3 次后）：'
             + ('；'.join(f'{d["model"]} {d["pid"]} {d["error"][:80]}' for d in fails) or '无'))
    L += ['', '### 每题平均 token、费用、耗时（分母：该模型成功调用的题数）', '',
          '| 模型 | 题数 | 平均输入 token | 平均输出 token（含思考） | 其中思考 token | 平均费用（元） | 60 题合计（元） | 平均耗时（秒） | P95 耗时 | 计价说明 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for m in MODELS:
        s = g[g['model'] == m]
        if not len(s):
            L.append(f'| {m} | 0 | — | — | — | — | — | — | — | 没有结果 |')
            continue
        note = {'hy4': '目录价 × 50%（12-31 前）', 'deepseek-flash': '按时段：' + '、'.join(
            f'{k} {v} 次' for k, v in s['cost_note'].value_counts().items()),
            'kimi-k3.1-pro': '只含输入；输出价官网未找到，见余额差'}[m]
        L.append(f'| {m} | {len(s)} | {s["prompt_tokens"].mean():.0f} | {s["completion_tokens"].mean():.0f} | '
                 f'{s["reasoning_tokens"].mean():.0f} | {s["cost_yuan"].mean():.4f} | {s["cost_yuan"].sum():.2f} | '
                 f'{s["seconds"].mean():.1f} | {s["seconds"].quantile(0.95):.1f} | {note} |')
    Path(OUT_MD).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
