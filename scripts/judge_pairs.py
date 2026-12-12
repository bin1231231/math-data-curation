"""
用途：用 DeepSeek 判 t = 0.85 抽样的被删题 j 和它每道触发题 i 的关系（SAME / VARIANT / DIFFERENT）。
      每对判两次：swapped=False 时 A = j（被删的题）、B = i（触发题）；swapped=True 时反过来，用来查位置偏差。
输入：
  results/labels_085.csv：只用 order、j；label、reason 只在最后打印对照，绝不进 prompt
  data/triggers_085.parquet：j, i, J
  load_docs() 的 problem 列（不给模型看 answer）
  prompts/judge_v1.txt：模板里 {A}、{B} 各出现一次
输出：results/judge_085.csv，每次调用一行
  order, j, i, J, swapped
  q1_changed, q2_changed, q3_equal, reason, label：模型原样返回
  rule_label：按规则推：q1 或 q2 为 true → DIFFERENT；否则 q3_equal true → SAME，false → VARIANT
  consistent：rule_label == label
  status：ok / failed（空内容、json 不合法、字段不合法、网络错误，重试 3 次都不行）
  prompt_tokens, completion_tokens, cache_hit_tokens：这一行所有尝试加起来（失败的尝试也花钱）
  raw：模型返回的原始 content（ok 行是成功那次的；failed 行是最后一次尝试的，没拿到返回则为空）
重跑：跳过 (order, i, swapped) 已经 ok 的行；failed 的会重跑。
      改了 prompt 一定要换 --out，否则旧 prompt 判过的行会被当成已完成跳过。
      --prompt 不是默认的 v1、--out 却还是默认文件时，脚本直接退出。
范围：默认 order 1–30；--final 跑 31–100（留出集，prompt 定稿后只跑一次）。--orders 1-3 可再缩小。
key：环境变量 DEEPSEEK_API_KEY，不打印、不落盘。
用法：
  python scripts/judge_pairs.py --orders 1-3 --dry-run   # 只拼 prompt、做检查，不调 API
  python scripts/judge_pairs.py --orders 1-3
  python scripts/judge_pairs.py
  python scripts/judge_pairs.py --final
  python scripts/judge_pairs.py --prompt prompts/judge_v2.txt --out results/judge_085_v2.csv
"""
import argparse
import json
import os
import sys
import time

import pandas as pd
from openai import APIConnectionError, APIStatusError, OpenAI

from lsh_pairs import load_docs

LABELS = 'results/labels_085.csv'
TRIGGERS = 'data/triggers_085.parquet'
PROMPT = 'prompts/judge_v1.txt'
OUT = 'results/judge_085.csv'

MODEL = 'deepseek-flash'
BASE_URL = 'https://api.deepseek.com'
MAX_TOKENS = 300
MAX_TRIES = 3
FATAL = {400, 401, 402, 403, 404, 422}     # 参数错、key 错、余额不足：每次都会失败，直接停
EXAMPLE_ORDERS = {2, 8, 9}                 # prompt 里当例子用的
LABEL_SET = {'SAME', 'VARIANT', 'DIFFERENT'}
BOOL_KEYS = ['q1_changed', 'q2_changed', 'q3_equal']
COLS = ['order', 'j', 'i', 'J', 'swapped', 'q1_changed', 'q2_changed', 'q3_equal', 'reason', 'label',
        'rule_label', 'consistent', 'status', 'prompt_tokens', 'completion_tokens', 'cache_hit_tokens', 'raw']
KEY = ['order', 'i', 'swapped']


def fill(template, a, b):
    """把 {A}、{B} 换成两道题。按位置切开再拼：题目 A 里如果有 {B}（LaTeX 很常见），不会被第二次替换误伤。"""
    assert template.count('{A}') == 1 and template.count('{B}') == 1 and template.index('{A}') < template.index('{B}')
    head, rest = template.split('{A}')
    mid, tail = rest.split('{B}')
    return head + a + mid + b + tail


def check(content):
    """返回 (dict, None)，或 (None, 出错原因)。"""
    if content is None or not content.strip():
        return None, '空内容'
    try:
        obj = json.loads(content)
    except json.JSONDecodeError as e:
        return None, f'json 解析失败：{e}'
    if not isinstance(obj, dict):
        return None, f'不是 json 对象：{type(obj).__name__}'
    for k in BOOL_KEYS:
        if not isinstance(obj.get(k), bool):
            return None, f'{k} 不是布尔值：{obj.get(k)!r}'
    if obj.get('label') not in LABEL_SET:
        return None, f'label 不合法：{obj.get("label")!r}'
    if not isinstance(obj.get('reason'), str):
        return None, f'reason 不是字符串：{obj.get("reason")!r}'
    return obj, None


def rule_label(o):
    if o['q1_changed'] or o['q2_changed']:
        return 'DIFFERENT'
    return 'SAME' if o['q3_equal'] else 'VARIANT'


def add_usage(acc, u):
    if u is None:
        return
    acc['prompt_tokens'] += u.prompt_tokens or 0
    acc['completion_tokens'] += u.completion_tokens or 0
    hit = getattr(u, 'prompt_cache_hit_tokens', None)
    if hit is None and getattr(u, 'prompt_tokens_details', None) is not None:
        hit = u.prompt_tokens_details.cached_tokens
    acc['cache_hit_tokens'] += hit or 0


def judge(client, prompt):
    """返回 (obj 或 None, token 用量, 最后一次的出错原因, 最后一次拿到的原始 content)。FATAL 状态码直接抛出。"""
    usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'cache_hit_tokens': 0}
    err = None
    raw = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{'role': 'user', 'content': prompt}],
                response_format={'type': 'json_object'},
                temperature=0,
                max_tokens=MAX_TOKENS,
                extra_body={'thinking': {'type': 'disabled'}},
            )
        except APIStatusError as e:
            if e.status_code in FATAL:
                raise
            err = f'HTTP {e.status_code}'
            time.sleep(2 ** attempt)
            continue
        except APIConnectionError as e:          # 含超时
            err = type(e).__name__
            time.sleep(2 ** attempt)
            continue
        add_usage(usage, resp.usage)
        choice = resp.choices[0]
        raw = choice.message.content
        obj, err = check(raw)
        if obj is not None:
            return obj, usage, None, raw
        if choice.finish_reason == 'length':
            err += f'（finish_reason=length，被 max_tokens={MAX_TOKENS} 截断）'
    return None, usage, err, raw


def parse_orders(s, lo, hi):
    a, b = (int(x) for x in s.split('-'))
    if not (lo <= a <= b <= hi):
        sys.exit(f'--orders {s} 超出范围 {lo}-{hi}' + ('' if lo == 31 else '（31–100 是留出集，要加 --final）'))
    return a, b


def save(df, path):
    tmp = path + '.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true', help='跑留出集 order 31–100')
    ap.add_argument('--orders', help='再缩小范围，如 1-3')
    ap.add_argument('--dry-run', action='store_true', help='只拼 prompt、做检查，不调 API')
    ap.add_argument('--prompt', default=PROMPT)
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()

    lo, hi = (31, 100) if args.final else (1, 30)
    if args.orders:
        lo, hi = parse_orders(args.orders, lo, hi)

    if os.path.abspath(args.prompt) != os.path.abspath(PROMPT) and os.path.abspath(args.out) == os.path.abspath(OUT):
        sys.exit(f'--prompt 换成了 {args.prompt}，--out 也要换（{OUT} 是 v1 的结果，会被当成已完成跳过）')

    key = os.environ.get('DEEPSEEK_API_KEY')
    if not args.dry_run and not key:
        sys.exit('没有环境变量 DEEPSEEK_API_KEY')

    labels = pd.read_csv(LABELS)
    sel = labels[labels['order'].between(lo, hi)].sort_values('order')
    trig = pd.read_parquet(TRIGGERS)
    with open(args.prompt, encoding='utf-8') as f:
        template = f.read()
    docs = load_docs()

    if os.path.exists(args.out):
        old = pd.read_csv(args.out)
        done = set(map(tuple, old.loc[old['status'] == 'ok', KEY].itertuples(index=False, name=None)))
    else:
        old = pd.DataFrame(columns=COLS)
        done = set()

    tasks = []                                       # (order, j, i, J, swapped, prompt)
    skipped = 0
    for order, j in sel[['order', 'j']].itertuples(index=False, name=None):
        g = trig[trig['j'] == j].sort_values('J', ascending=False, kind='stable')
        assert len(g) > 0, f'order {order} 的 j = {j} 在 triggers 里找不到'
        for i, J in g[['i', 'J']].itertuples(index=False, name=None):
            for swapped in (False, True):
                if (order, i, swapped) in done:
                    skipped += 1
                    continue
                a, b = (i, j) if swapped else (j, i)
                tasks.append((order, j, i, J, swapped, fill(template, docs.loc[a, 'problem'], docs.loc[b, 'problem'])))

    print(f'order {lo}–{hi}：{len(sel)} 道被删的题，待调用 {len(tasks)} 次（已成功跳过 {skipped} 个）')
    if args.dry_run:
        ids = {x for t in tasks for x in (t[1], t[2])}
        n_brace = sum('{A}' in docs.loc[x, 'problem'] or '{B}' in docs.loc[x, 'problem'] for x in ids)
        n_fence = sum('````' in docs.loc[x, 'problem'] for x in ids)
        print(f'dry run：涉及 {len(ids)} 道题，含 {{A}} 或 {{B}} 的 {n_brace} 道，含 ```` 的 {n_fence} 道')
        if tasks:
            p = tasks[0][5]
            print(f'第一个 prompt 共 {len(p)} 字，结尾 400 字：\n{p[-400:]}')
        return

    client = OpenAI(api_key=key, base_url=BASE_URL, timeout=60)
    new_rows = []
    run_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'cache_hit_tokens': 0}
    for n, (order, j, i, J, swapped, prompt) in enumerate(tasks, 1):
        try:
            obj, usage, err, raw = judge(client, prompt)
        except APIStatusError as e:
            sys.exit(f'HTTP {e.status_code}，停止（401 key 错 / 402 余额不足 / 400、422 参数错）。'
                     f'已完成的 {len(new_rows)} 行已写入 {args.out}')
        for k in run_usage:
            run_usage[k] += usage[k]
        row = {'order': order, 'j': j, 'i': i, 'J': J, 'swapped': swapped, **usage, 'raw': raw}
        if obj is None:
            row['status'] = 'failed'
            print(f'  [{n}/{len(tasks)}] order {order} i={i} swapped={swapped} 失败：{err}')
        else:
            rl = rule_label(obj)
            row.update({k: obj[k] for k in BOOL_KEYS + ['reason', 'label']},
                       rule_label=rl, consistent=(rl == obj['label']), status='ok')
            print(f'  [{n}/{len(tasks)}] order {order} i={i} swapped={swapped} → {obj["label"]}')
        new_rows.append(row)

        new = pd.DataFrame(new_rows, columns=COLS)
        new_keys = set(map(tuple, new[KEY].itertuples(index=False, name=None)))
        keep = old[[k not in new_keys for k in old[KEY].itertuples(index=False, name=None)]] if len(old) else old
        out = pd.concat([keep.astype(object), new.astype(object)], ignore_index=True)
        out = out.sort_values(KEY, kind='stable')[COLS]
        save(out, args.out)

    report(args.out, sel, lo, hi, run_usage)


def report(path, sel, lo, hi, run_usage):
    res = pd.read_csv(path)
    res = res[res['order'].between(lo, hi)]
    ok = res[res['status'] == 'ok']

    print(f'\n对照表（order {lo}–{hi}；★ = prompt 里的例子；j→i 是 A=j、B=i，i→j 是 A=i、B=j）')
    for order, lab, rea in sel[['order', 'label', 'reason']].itertuples(index=False, name=None):
        mark = '★' if order in EXAMPLE_ORDERS else ' '
        human = f'{lab if isinstance(lab, str) else "-"} / {rea if isinstance(rea, str) else "-"}'
        rows = res[res['order'] == order].sort_values('J', ascending=False, kind='stable')
        left = f'{mark}{order:>3}  {human:<24}'
        if rows.empty:
            print(f'{left}  （还没有结果）')
            continue
        for i, r in rows.groupby('i', sort=False):
            got = {sw: (x['label'] if x['status'] == 'ok' else 'FAILED') for sw, x in
                   ((x['swapped'], x) for _, x in r.iterrows())}
            print(f'{left}  i={i:<7} J={r["J"].iloc[0]:.3f}  j→i {got.get(False, "-"):<9}  i→j {got.get(True, "-")}')
            left = ' ' * len(left)

    pairs = ok.groupby(['order', 'i'])
    both = [g for _, g in pairs if set(g['swapped']) == {False, True}]
    n_flip = sum(g['label'].nunique() > 1 for g in both)
    print(f'\n两种顺序都成功的 {len(both)} 对里，模型 label 不一样的 {n_flip} 对')
    print(f'consistent=False（rule_label 和模型 label 不一致）的 {int((ok["consistent"] == False).sum())} 行')
    print(f'status=failed 的 {int((res["status"] == "failed").sum())} 行')
    tot = {k: int(res[k].sum()) for k in ['prompt_tokens', 'completion_tokens', 'cache_hit_tokens']}
    print(f'\n本次运行 token：prompt {run_usage["prompt_tokens"]}（缓存命中 {run_usage["cache_hit_tokens"]}），'
          f'completion {run_usage["completion_tokens"]}，合计 {run_usage["prompt_tokens"] + run_usage["completion_tokens"]}')
    print(f'文件里 order {lo}–{hi} 累计 token：prompt {tot["prompt_tokens"]}（缓存命中 {tot["cache_hit_tokens"]}），'
          f'completion {tot["completion_tokens"]}，合计 {tot["prompt_tokens"] + tot["completion_tokens"]}')


if __name__ == '__main__':
    main()
