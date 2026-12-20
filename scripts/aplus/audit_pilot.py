"""
A+ 第 2 步二：答案正确性审查试跑——三个模型各盲解一次（Claude Code 写，12-20）。只调 API，不判分（判分见 audit_report.py）。

题：data/aplus/audit_pilot60.csv（step2_lists.py 生成；先核 sha256 和 manifest 一致）。
模型（接入地址、参数名都按各家官方文档，12-20 查）：
  hy4             腾讯混元 TokenHub  https://tokenhub.tencentmaas.com/v1   reasoning_effort=high、thinking enabled
  kimi-k3.1-pro   Kimi               https://api.moonshot.cn/v1            reasoning_effort=high（思考关不掉）
                  （12-20 起初的 key 是国际站的、余额 0 被暂停；用户决定换国内站 key，地址用国内站）
  deepseek-flash  DeepSeek           https://api.deepseek.com              thinking enabled、reasoning_effort=high
  三家都不传任何联网搜索的工具或参数（官方文档里联网都要显式传 tools / web_search_options 才开）；
  都不传 temperature（Kimi 固定 1.0、传别的值报错；DeepSeek 思考模式下不生效；混元用默认）。
  max_tokens 统一 60000（hy4 输出上限 64k）。
盲解：只给题面，不给标准答案，也不给别的模型的结果；每个请求只有这一条 user 消息。
key：只从环境变量 HUNYUAN_API_KEY、MOONSHOT_API_KEY、DEEPSEEK_API_KEY 读，不打印、不写文件。
输出：data/aplus/audit_pilot60_raw.jsonl，每行一次调用（已有的行不动，只补没跑成功的 (model, pid)）。

用法（仓库根目录）：
  set -a; . ~/.config/math-api.env; set +a
  python scripts/aplus/audit_pilot.py --smoke      每个模型只跑第 1 道，写到 data/aplus/audit_pilot60_smoke.jsonl
  python scripts/aplus/audit_pilot.py              正式：60 道 × 3 个模型
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from openai import OpenAI

LIST = 'data/aplus/audit_pilot60.csv'
MANIFEST = 'data/aplus/step2_lists_manifest.json'
MAX_TOKENS = 60000
TIMEOUT = 1200          # 每次请求的客户端超时（秒）；Kimi 服务端 900 秒，DeepSeek 10 分钟没开始推理会断
RETRIES = 3
WORKERS = 4             # 每个模型的并发数

MODELS = {
    'hy4': dict(base_url='https://tokenhub.tencentmaas.com/v1', key='HUNYUAN_API_KEY', max_param='max_tokens',
                extra={'reasoning_effort': 'high', 'thinking': {'type': 'enabled'}}),
    'kimi-k3.1-pro': dict(base_url='https://api.moonshot.cn/v1', key='MOONSHOT_API_KEY',
                          max_param='max_completion_tokens', extra={'reasoning_effort': 'high'}),
    'deepseek-flash': dict(base_url='https://api.deepseek.com', key='DEEPSEEK_API_KEY', max_param='max_tokens',
                           extra={'thinking': {'type': 'enabled'}, 'reasoning_effort': 'high'}),
}

PROMPT = """Solve the following math problem.

{problem}

Reason step by step. Before your final answer, write one line in exactly this format, saying whether you think the problem itself is flawed:
PROBLEM_STATUS: OK | INSUFFICIENT_CONDITIONS | NO_SOLUTION | MULTIPLE_ANSWERS
(use OK if the problem is well-posed with a unique answer). Then give your final answer at the very end within \\boxed{{}}. If there are several answers, put all of them in one \\boxed{{}}, separated by commas."""

lock = threading.Lock()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def call(client, model, cfg, row):
    msg = PROMPT.format(problem=row['text'])
    last_err = ''
    for attempt in range(1, RETRIES + 1):
        t0 = time.time()
        try:
            r = client.chat.completions.create(model=model, messages=[{'role': 'user', 'content': msg}],
                                               extra_body={cfg['max_param']: MAX_TOKENS, **cfg['extra']},
                                               timeout=TIMEOUT)
            ch = r.choices[0]
            u = r.usage.model_dump() if r.usage else {}
            return dict(model=model, pid=int(row['pid']), family_id=int(row['family_id']), ok=True,
                        attempt=attempt, seconds=round(time.time() - t0, 2),
                        started_utc=datetime.fromtimestamp(t0, timezone.utc).isoformat(),
                        returned_model=r.model, finish_reason=ch.finish_reason, content=ch.message.content,
                        reasoning_content=getattr(ch.message, 'reasoning_content', None)
                        or (ch.message.model_extra or {}).get('reasoning_content'),
                        usage=u, request=dict(prompt=msg, params={cfg['max_param']: MAX_TOKENS, **cfg['extra']}))
        except Exception as e:                              # 网络、429、5xx：退避后重试
            last_err = f'{type(e).__name__}: {str(e)[:300]}'
            time.sleep(min(60, 5 * 2 ** attempt) + random.random())
    return dict(model=model, pid=int(row['pid']), family_id=int(row['family_id']), ok=False, attempt=RETRIES,
                error=last_err, request=dict(prompt=msg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--models', default=','.join(MODELS), help='只跑这几个模型（逗号分隔），默认三个都跑')
    args = ap.parse_args()
    run_models = args.models.split(',')
    if not set(run_models) <= set(MODELS):
        sys.exit(f'拒绝：不认识的模型 {set(run_models) - set(MODELS)}')
    man = json.loads(Path(MANIFEST).read_text(encoding='utf-8'))
    if sha256(LIST) != man['outputs_sha256'][LIST]:
        sys.exit(f'拒绝：{LIST} 的 sha256 和 manifest 不一致')
    missing = [cfg['key'] for cfg in MODELS.values() if not os.environ.get(cfg['key'])]
    if missing:
        sys.exit(f'拒绝：环境变量没设置 {missing}')
    rows = pd.read_csv(LIST)
    assert len(rows) == 60 and rows['family_id'].is_unique
    if args.smoke:
        rows = rows.head(1)
    out = Path('data/aplus/audit_pilot60_smoke.jsonl' if args.smoke else 'data/aplus/audit_pilot60_raw.jsonl')
    done = set()
    if out.exists():
        for line in out.read_text(encoding='utf-8').splitlines():
            d = json.loads(line)
            if d.get('ok'):
                done.add((d['model'], d['pid']))
    todo = [(m, r) for m in run_models for _, r in rows.iterrows() if (m, int(r['pid'])) not in done]
    print(f'{out}：已有成功 {len(done)} 条，这次要跑 {len(todo)} 条', flush=True)
    clients = {m: OpenAI(base_url=c['base_url'], api_key=os.environ[c['key']], max_retries=0) for m, c in MODELS.items()}
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=WORKERS * len(MODELS)) as ex, out.open('a', encoding='utf-8') as f:
        futs = [ex.submit(call, clients[m], m, MODELS[m], r) for m, r in todo]
        for n, fu in enumerate(cf.as_completed(futs), 1):
            d = fu.result()
            with lock:
                f.write(json.dumps(d, ensure_ascii=False) + '\n')
                f.flush()
            u = d.get('usage') or {}
            print(f'  [{n}/{len(todo)}] {d["model"]} pid {d["pid"]} '
                  f'{"ok " + str(d.get("finish_reason")) if d["ok"] else "失败 " + d["error"][:120]} '
                  f'out {u.get("completion_tokens")} {d.get("seconds", "")} 秒，累计 {time.time() - t0:.0f} 秒', flush=True)


if __name__ == '__main__':
    main()
