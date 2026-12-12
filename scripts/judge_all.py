"""
用途：用 judge_v3 判 t = 0.85 的全部触发对（data/triggers_085.parquet，约 71,405 对）。
      模型、参数、prompt、解析都和 judge_pairs.py 完全一样：直接 import 它的 fill、judge、rule_label、COLS。
两遍：
  第一遍：所有对判 A = j（被删的题）、B = i（触发题），swapped=False
  第二遍：只对第一遍 ok 且 rule_label 是 SAME 的对，判 A = i、B = j，swapped=True
  一对算 SAME，要两遍都是 SAME（删错率怎么算不在这个脚本里）。
输出：data/judge_all_085.jsonl，一次调用一行，字段和 judge_085_v3.csv 一样、去掉 order：
  j, i, J, swapped, q1_changed, q2_changed, q3_equal, reason, label, rule_label, consistent, status,
  prompt_tokens, completion_tokens, cache_hit_tokens, raw（failed 行的判定字段是 null）
  只追加、不重写；只在主线程写，每写一行就 flush。
重跑：按 (j, i, swapped) 跳过已经 ok 的；failed 的重跑。
并发：ThreadPoolExecutor，默认 32 线程，在途最多 64 个请求。
  judge() 自己对 429 / 5xx / 连接错误退避重试 3 次；还是这类临时错误时，这里再退避重试 4 轮（30/60/120/240 秒）。
  400、401、402、403、404、422 这类致命错误：不再开新请求，等在途的写完，退出（退出码 2）。
保护：
  北京时间工作日 9–12 点、14–18 点不开新请求，过了再继续（在途的照常写完）。
  估算花费（文件里已有的加上这次的）超过 --budget 元就不再开新请求，等在途的写完，退出（退出码 3）。
  花费按非高峰价估：缓存命中输入 0.02 元/百万 token，未命中输入 1 元/百万，输出 4 元/百万。
校验：--check 只判 results/labels_085.csv 里 100 道题的触发对（110 对），写到 data/judge_all_check.jsonl；
  判完逐题算删不删（两遍都 SAME 才算 SAME，一道题有一对 SAME 就算 same），和 results/judge_085_v3.csv
  按同样规则算出的比，打印对不上的题；超过 2 道退出码 1。
key：环境变量 DEEPSEEK_API_KEY，只检查有没有，不打印、不落盘。
用法（仓库根目录）：
  python scripts/judge_all.py --check
  python -u scripts/judge_all.py            # 全量；断了用同一条命令续跑
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone

import pandas as pd
from openai import APIStatusError, OpenAI

from judge_pairs import BASE_URL, COLS, MODEL, fill, judge, rule_label
from lsh_pairs import load_docs

TRIGGERS = 'data/triggers_085.parquet'
PROMPT = 'prompts/judge_v3.txt'
OUT = 'data/judge_all_085.jsonl'
CHECK_OUT = 'data/judge_all_check.jsonl'
LABELS = 'results/labels_085.csv'
V3 = 'results/judge_085_v3.csv'

FIELDS = [c for c in COLS if c != 'order']
MODEL_FIELDS = ['q1_changed', 'q2_changed', 'q3_equal', 'reason', 'label']
USAGE = ['prompt_tokens', 'completion_tokens', 'cache_hit_tokens']
PRICE = {'miss': 1.0, 'hit': 0.02, 'out': 4.0}          # 元 / 百万 token，非高峰价
TRANSIENT_WAITS = [30, 60, 120, 240]                     # judge() 重试完还是临时错误时，外层再等这么久重试
BJ = timezone(timedelta(hours=8))
PEAK = [(9, 12), (14, 18)]                               # 北京时间工作日不开新请求的时段
REPORT_EVERY = 1000
MAX_CHECK_MISMATCH = 2
EXIT_FATAL, EXIT_BUDGET, EXIT_CHECK = 2, 3, 1


def cost(prompt_tokens, completion_tokens, cache_hit_tokens):
    miss = prompt_tokens - cache_hit_tokens
    return (miss * PRICE['miss'] + cache_hit_tokens * PRICE['hit'] + completion_tokens * PRICE['out']) / 1e6


def now_bj():
    return datetime.now(BJ)


def peak_until(now):
    """now（北京时间）在工作日 9–12、14–18 点里 → 返回这一段结束的时刻；不在 → None"""
    if now.weekday() >= 5:
        return None
    for a, b in PEAK:
        if a <= now.hour < b:
            return now.replace(hour=b, minute=0, second=0, microsecond=0)
    return None


def is_transient(err):
    return err is not None and (err.startswith('HTTP') or err in ('APIConnectionError', 'APITimeoutError'))


def read_rows(path):
    """读 jsonl；写了一半的坏行跳过并计数。返回 (行的列表, 坏行数)"""
    rows, bad = [], 0
    if not os.path.exists(path):
        return rows, bad
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def open_for_append(path):
    """追加打开；文件末尾不是换行（上次写到一半被杀）就先补一个换行，让半行自成一行、读的时候跳过"""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, 'rb') as f:
            f.seek(-1, os.SEEK_END)
            tail = f.read(1)
        if tail != b'\n':
            with open(path, 'a', encoding='utf-8') as g:
                g.write('\n')
    return open(path, 'a', encoding='utf-8')


def ok_keys(rows):
    return {(r['j'], r['i'], r['swapped']) for r in rows if r.get('status') == 'ok'}


def call(client, task):
    """在工作线程里跑。task = (j, i, J, swapped, prompt) → (一行, 最后的出错原因)。致命错误由 judge() 抛出。"""
    j, i, J, swapped, prompt = task
    usage = dict.fromkeys(USAGE, 0)
    for k in range(len(TRANSIENT_WAITS) + 1):
        obj, u, err, raw = judge(client, prompt)
        for key in USAGE:
            usage[key] += u[key]
        if obj is not None or not is_transient(err) or k == len(TRANSIENT_WAITS):
            break
        time.sleep(TRANSIENT_WAITS[k])
    row = dict.fromkeys(FIELDS)
    row.update(j=j, i=i, J=J, swapped=swapped, status='failed', raw=raw, **usage)
    if obj is not None:
        rl = rule_label(obj)
        row.update({k: obj[k] for k in MODEL_FIELDS}, rule_label=rl, consistent=(rl == obj['label']), status='ok')
    return row, err


class Runner:
    def __init__(self, client, template, docs, out, threads, budget, prev_rows):
        self.client, self.template, self.docs = client, template, docs
        self.f = open_for_append(out)
        self.threads, self.budget = threads, budget
        self.tok = dict.fromkeys(USAGE, 0)
        for r in prev_rows:
            for k in USAGE:
                self.tok[k] += r.get(k) or 0
        self.prev_cost = self.spent()
        self.done = self.failed = 0          # 这次运行写出的调用数（含 failed）、其中 failed 的
        self.p1_ok = self.p1_same = 0        # 这次运行第一遍 ok 的、其中 rule_label 是 SAME 的（用来估第二遍）
        self.active = 0.0                    # 这次运行实际在跑的秒数（不含高峰暂停）
        self.stop = None                     # (退出码, 原因)

    def spent(self):
        return cost(**self.tok)

    def prompt(self, j, i, swapped):
        a, b = (i, j) if swapped else (j, i)
        return fill(self.template, self.docs.loc[a, 'problem'], self.docs.loc[b, 'problem'])

    def write(self, row):
        self.f.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.f.flush()
        for k in USAGE:
            self.tok[k] += row[k]
        self.done += 1
        self.failed += row['status'] != 'ok'
        if row['status'] == 'ok' and not row['swapped']:
            self.p1_ok += 1
            self.p1_same += row['rule_label'] == 'SAME'

    def progress(self, name, left_here, extra_left):
        rate = self.done / self.active if self.active > 0 else 0
        left = left_here + extra_left
        eta = (now_bj() + timedelta(seconds=left / rate)).strftime('%m-%d %H:%M') if rate > 0 else '?'
        print(f'[{now_bj():%m-%d %H:%M:%S}] {name}：这次已完成 {self.done} 次（failed {self.failed}），'
              f'这一遍还剩 {left_here} 次，连第二遍估计总共还剩 {left} 次；'
              f'累计 token：prompt {self.tok["prompt_tokens"]}（缓存命中 {self.tok["cache_hit_tokens"]}）、'
              f'completion {self.tok["completion_tokens"]}；估算累计花费 {self.spent():.2f} 元；'
              f'{rate:.1f} 次/秒，预计 {eta} 跑完（北京时间，不含高峰暂停）', flush=True)

    def run(self, name, keys, extra_left_fn=lambda: 0):
        """keys：[(j, i, J, swapped)]。逐个提交，在途最多 threads*2 个。停下时 self.stop 不是 None。"""
        total, submitted = len(keys), 0
        it = iter(keys)
        inflight = {}
        paused = False
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=self.threads) as ex:
            while True:
                until = peak_until(now_bj())
                while self.stop is None and until is None and len(inflight) < self.threads * 2:
                    if self.spent() > self.budget:
                        self.stop = (EXIT_BUDGET, f'估算花费 {self.spent():.2f} 元，超过上限 {self.budget} 元')
                        break
                    k = next(it, None)
                    if k is None:
                        break
                    j, i, J, swapped = k
                    inflight[ex.submit(call, self.client, (j, i, J, swapped, self.prompt(j, i, swapped)))] = k
                    submitted += 1
                if not inflight:
                    if self.stop is not None or submitted == total:
                        break
                    # 只剩一种可能：高峰时段、在途的都写完了 → 睡到时段结束
                    if not paused:
                        print(f'[{now_bj():%m-%d %H:%M}] 北京时间工作日高峰时段，不开新请求，{until:%H:%M} 后继续',
                              flush=True)
                        paused = True
                    self.active += time.time() - t0
                    time.sleep(min(60, max(1, (until - now_bj()).total_seconds())))
                    t0 = time.time()
                    continue
                paused = False
                done, _ = wait(inflight, timeout=30, return_when=FIRST_COMPLETED)
                for fut in done:
                    k = inflight.pop(fut)
                    try:
                        row, err = fut.result()
                    except APIStatusError as e:
                        if self.stop is None:
                            self.stop = (EXIT_FATAL, f'HTTP {e.status_code}（致命：401 key 错 / 402 余额不足 / 400、422 参数错）')
                        continue
                    except Exception as e:     # 意料之外的错误也当致命处理，不悄悄吞掉
                        if self.stop is None:
                            self.stop = (EXIT_FATAL, f'{type(e).__name__}: {e}')
                        continue
                    self.write(row)
                    if row['status'] != 'ok':
                        print(f'  failed：j={k[0]} i={k[1]} swapped={k[3]}：{err}', flush=True)
                    if self.done % REPORT_EVERY == 0:
                        self.active += time.time() - t0
                        t0 = time.time()
                        self.progress(name, total - submitted + len(inflight), extra_left_fn())
        self.active += time.time() - t0


def same_pairs(df):
    """df 有 j, i, swapped, status, rule_label。两种顺序都 ok 且都是 SAME 的 (j, i) 集合"""
    ok = df[(df['status'] == 'ok') & (df['rule_label'] == 'SAME')].drop_duplicates(['j', 'i', 'swapped'])
    n = ok.groupby(['j', 'i'])['swapped'].nunique()
    return set(n[n == 2].index)


def compare_with_v3(out, trig):
    """--check 判完以后：逐题删不删，和 judge_085_v3.csv 按同样规则算出的比。返回对不上的道数。"""
    labels = pd.read_csv(LABELS)[['order', 'j']]
    mine = pd.DataFrame(read_rows(out)[0])
    v3 = pd.read_csv(V3)
    s_mine, s_v3 = same_pairs(mine), same_pairs(v3)
    last = mine.drop_duplicates(['j', 'i', 'swapped'], keep='last').set_index(['j', 'i', 'swapped'])
    v3i = v3.set_index(['j', 'i', 'swapped'])
    print(f'\n校验：{len(labels)} 道题、{len(trig)} 对；check 文件里最后仍 failed 的调用 '
          f'{int((last["status"] != "ok").sum())} 次（按不算 SAME 处理）')
    bad = []
    for order, j in labels.itertuples(index=False, name=None):
        tr = trig.loc[trig['j'] == j, 'i']
        a, b = any((j, i) in s_mine for i in tr), any((j, i) in s_v3 for i in tr)
        if a != b:
            bad.append((order, j, a, b, tr))
    print(f'逐题删不删和 judge_085_v3.csv 对不上的：{len(bad)} 道')

    def lab(df, j, i, s):
        return df.loc[(j, i, s), 'rule_label'] if (j, i, s) in df.index else '—'
    for order, j, a, b, tr in bad:
        print(f'  order {order} j={j}：judge_all 算 {"same" if a else "非 same"}，v3 算 {"same" if b else "非 same"}')
        for i in tr:
            print(f'    i={i}：judge_all 第一遍 {lab(last, j, i, False)} / 第二遍 {lab(last, j, i, True)}；'
                  f'v3 j→i {lab(v3i, j, i, False)} / i→j {lab(v3i, j, i, True)}')
    return len(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='只判 labels_085.csv 里 100 道题的 110 对，和 v3 比')
    ap.add_argument('--out')
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--budget', type=float, default=120.0, help='估算花费上限（元）')
    args = ap.parse_args()
    out = args.out or (CHECK_OUT if args.check else OUT)

    key = os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        sys.exit('环境变量 DEEPSEEK_API_KEY：没读到，退出')
    print(f'[{now_bj():%m-%d %H:%M:%S}] 环境变量 DEEPSEEK_API_KEY：读到了（不打印）。model={MODEL}，prompt={PROMPT}，'
          f'out={out}，threads={args.threads}，budget={args.budget} 元', flush=True)

    with open(PROMPT, encoding='utf-8') as f:
        template = f.read()
    trig = pd.read_parquet(TRIGGERS)
    if args.check:
        trig = trig[trig['j'].isin(pd.read_csv(LABELS)['j'])]
        assert len(trig) == 110, f'labels 里 100 道题的触发对应该是 110 对，实际 {len(trig)}'
    trig = trig.sort_values(['j', 'J', 'i'], ascending=[True, False, True], kind='stable')
    docs = load_docs()

    prev, n_bad = read_rows(out)
    if n_bad:
        print(f'{out} 里有 {n_bad} 行没写完整，已跳过（会重判）', flush=True)
    done = ok_keys(prev)
    client = OpenAI(api_key=key, base_url=BASE_URL, timeout=60)
    runner = Runner(client, template, docs, out, args.threads, args.budget, prev)
    print(f'共 {len(trig)} 对；{out} 里已有 {len(prev)} 行、其中 ok {len(done)} 次；已花约 {runner.prev_cost:.2f} 元',
          flush=True)

    def finish_or_exit():
        if runner.stop is not None:
            runner.f.close()
            code, why = runner.stop
            print(f'[{now_bj():%m-%d %H:%M:%S}] 停下：{why}。已完成的都在 {out}，用同一条命令续跑。', flush=True)
            sys.exit(code)

    # 第一遍：全部对，A = j、B = i
    rows1 = [(int(j), int(i), float(J), False) for j, i, J in trig[['j', 'i', 'J']].itertuples(index=False, name=None)]
    todo1 = [r for r in rows1 if (r[0], r[1], False) not in done]
    p2_done = sum(1 for (j, i, s) in done if s)
    print(f'第一遍：{len(rows1)} 对，待判 {len(todo1)}（已 ok 跳过 {len(rows1) - len(todo1)}）', flush=True)

    def est_left_pass2():          # 按这次第一遍的 SAME 比例估第二遍还要几次
        if runner.p1_ok == 0:
            return 0
        return max(0, round(runner.p1_same / runner.p1_ok * len(rows1)) - p2_done)
    runner.run('第一遍', todo1, est_left_pass2)
    finish_or_exit()

    # 第二遍：第一遍 ok 且 rule_label 是 SAME 的，A = i、B = j
    all_rows, _ = read_rows(out)
    first = {(r['j'], r['i']): r['rule_label'] for r in all_rows if r['status'] == 'ok' and not r['swapped']}
    done = ok_keys(all_rows)
    rows2 = [(j, i, J, True) for j, i, J, _ in rows1 if first.get((j, i)) == 'SAME']
    todo2 = [r for r in rows2 if (r[0], r[1], True) not in done]
    print(f'[{now_bj():%m-%d %H:%M:%S}] 第一遍结束：仍 failed 的 {sum((j, i) not in first for j, i, _, _ in rows1)} 对'
          f'（续跑会重判）。第二遍：{len(rows2)} 对，待判 {len(todo2)}', flush=True)
    runner.run('第二遍', todo2)
    finish_or_exit()
    runner.f.close()

    last = {}
    for r in read_rows(out)[0]:
        last[(r['j'], r['i'], r['swapped'])] = r['status']
    print(f'[{now_bj():%m-%d %H:%M:%S}] 两遍都跑完：这次完成 {runner.done} 次（failed {runner.failed}）；'
          f'文件里最后仍 failed 的 {sum(s != "ok" for s in last.values())} 次（续跑会重判）；'
          f'估算累计花费 {runner.spent():.2f} 元', flush=True)

    if args.check:
        n = compare_with_v3(out, trig)
        if n > MAX_CHECK_MISMATCH:
            print(f'对不上 {n} 道，超过 {MAX_CHECK_MISMATCH} 道：不要跑全量', flush=True)
            sys.exit(EXIT_CHECK)
        print(f'对不上 {n} 道，不超过 {MAX_CHECK_MISMATCH} 道：校验通过', flush=True)


if __name__ == '__main__':
    main()
