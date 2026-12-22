"""
A+ 第 3 步学习率试跑的开发集评测（Claude Code 写，12-21；评测设计用户 12-21 定）。在实例的 grpo312 环境里跑。
题：data/aplus/dev_eval_80.csv（开发集 40 对 × 2 = 80 道，lrpilot_lists.py 从锁定的 dev_pairs_v1 拼出来的）；不碰测试集。
每题 4 个回答，采样参数和 GRPO 训练时 TRL 交给 vLLM 的一样（pilot_run1 的 run_meta 里记下的那份）：
  temperature 1.0、top_p 1.0、top_k 0（不限）、min_p 0、repetition_penalty 1.0、max_tokens 2048、
  stop_token_ids [151645, 151643]、skip_special_tokens True；只是把「同一题重复 4 次、n = 1」换成 n = 4。
  vLLM：dtype bfloat16（训练时 vLLM 里的权重也是 bf16）、max_model_len 4096、generation_config='vllm'（不读模型自带的）、
  LLM(seed=20261220)（和预采样一样；4 次评测用同一个 seed）。
  prompt：和训练同一个套模板调用（apply_chat_template(tokenize=True, enable_thinking=False)），直接把 token id 交给 vLLM；
  tokenizer 一律用初始模型目录里的。
判分：scripts/aplus/verifier.py 的 grade_many（严格口径，和训练奖励同一份）；截断 = 最后一个 token 不是停止符。
输出（--out 已存在就拒绝）：
  completions.jsonl   每个回答一行：pid、family_id、role、sample、status、score、side_match、n_tokens、truncated、text
  eval_meta.json      版本、输入 sha256、模型目录里各文件的 sha256、采样参数、用时
12-22 加（96 步诊断试跑要用，不给参数时行为不变）：
  --seed：LLM(seed=…)，默认 20261220。
  --train_list / --train_sha / --n_train：开发集生成、判分完之后，在同一个 vLLM 引擎里接着生成这份题单
    （开发集仍是加载后的第一次生成，和学习率试跑的评测顺序一样），每题 4 个回答，写 completions_train128.jsonl。
12-22 晚加（按通过率分层的 96 步试跑要用）：--no_dev：不生成开发集，只生成 --train_list（初始模型的开发集回答直接用 diag96
  存下的，不重新采样）。这时训练题是加载后的第一次生成，不写 completions.jsonl。
用法：见 run_lrpilot.sh、run_diag96.sh、run_strat96.sh
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

INSTR = 'Please reason step by step, and put your final answer within \\boxed{}.'
STOP_IDS = [151645, 151643]
SEED = 20261220


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--model_dir', required=True, help='要评测的权重')
    ap.add_argument('--tokenizer_dir', required=True, help='初始模型目录（tokenizer 用它的）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dev_sha', required=True)
    ap.add_argument('--verifier_sha', required=True)
    ap.add_argument('--alt_sha', required=True)
    ap.add_argument('--gpu_mem', type=float, default=0.85)
    ap.add_argument('--grade_procs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--train_list', default=None, help='第二份题单（相对 --repo）')
    ap.add_argument('--train_sha', default=None)
    ap.add_argument('--n_train', type=int, default=128)
    ap.add_argument('--no_dev', action='store_true')
    args = ap.parse_args()
    if args.no_dev and not args.train_list:
        sys.exit('--no_dev 要和 --train_list 一起给')

    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} 已存在，不覆盖')
    repo = Path(args.repo)
    dev_csv = repo / 'data/aplus/dev_eval_80.csv'
    ver_py = repo / 'scripts/aplus/verifier.py'
    alt_csv = repo / 'data/aplus/alt_answers_v1.csv'
    checks = [(dev_csv, args.dev_sha), (ver_py, args.verifier_sha), (alt_csv, args.alt_sha)]
    if args.train_list:
        checks.append((repo / args.train_list, args.train_sha))
    for p, want in checks:
        if sha(p) != want:
            sys.exit(f'{p} sha256 对不上')
    out.mkdir(parents=True)

    import pandas as pd
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0, str(ver_py.parent))
    import verifier

    dev = pd.read_csv(dev_csv, dtype={'answer': str})
    assert len(dev) == 80 and dev['pid'].is_unique
    tr = None
    if args.train_list:
        tr = pd.read_csv(repo / args.train_list, dtype={'answer': str})
        assert len(tr) == args.n_train and tr['pid'].is_unique
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)

    def render(df):
        return [tok.apply_chat_template(conversation=[[{'role': 'user', 'content': f'{t}\n{INSTR}'}]], add_generation_prompt=True,
                                        tokenize=True, return_dict=True, return_tensors=None,
                                        enable_thinking=False)['input_ids'][0] for t in df['text']]

    meta = dict(script='scripts/aplus/remote/lr_eval.py', script_sha256=sha(__file__), argv=sys.argv[1:], seed=args.seed,
                started=time.strftime('%F %T'), versions=dict(torch=torch.__version__, vllm=vllm.__version__),
                inputs={str(p.relative_to(repo)): sha(p) for p, _ in checks},
                verifier_alt_effective=len(verifier.ALT), model_dir=args.model_dir,
                model_files={f.name: sha(f) for f in sorted(Path(args.model_dir).iterdir())
                             if f.suffix in ('.safetensors', '.json') and f.is_file()},
                env={k: os.environ.get(k) for k in ('VLLM_USE_FLASHINFER_SAMPLER', 'HF_HUB_OFFLINE')})
    t0 = time.perf_counter()
    llm = LLM(model=args.model_dir, tokenizer=args.tokenizer_dir, seed=args.seed, dtype='bfloat16',
              gpu_memory_utilization=args.gpu_mem, max_model_len=4096, generation_config='vllm')
    meta['load_seconds'] = round(time.perf_counter() - t0, 1)
    sp = SamplingParams(n=4, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, max_tokens=2048,
                        stop_token_ids=STOP_IDS, skip_special_tokens=True)
    meta['sampling_params'] = repr(sp)

    def run(name, df, fname):
        ids = render(df)
        t1 = time.perf_counter()
        res = llm.generate([dict(prompt_token_ids=x) for x in ids], sp)
        gen_s = round(time.perf_counter() - t1, 1)
        rows, items = [], []
        for r, o in zip(df.to_dict('records'), res):
            assert len(o.outputs) == 4 and list(o.prompt_token_ids) == ids[len(rows) // 4]
            for k, c in enumerate(o.outputs):
                tid = list(c.token_ids)
                trunc = not (len(tid) > 0 and tid[-1] in STOP_IDS)
                rows.append(dict(pid=int(r['pid']), family_id=int(r['family_id']), role=r.get('role'), sample=k,
                                 n_tokens=len(tid), truncated=trunc, finish_reason=c.finish_reason, text=c.text))
                items.append(dict(response=c.text, gold=r['answer'], finish_reason='length' if trunc else 'stop',
                                  pid=int(r['pid'])))
        t2 = time.perf_counter()
        graded, failed = verifier.grade_many(items, procs=args.grade_procs, log=lambda s: None)
        with open(out / fname, 'x', encoding='utf-8') as f:
            for row, g in zip(rows, graded):
                row.update(status=g['status'], score=g['score'], side_match=g.get('side_match'), pred=g.get('pred'))
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        st = pd.Series([g['status'] for g in graded]).value_counts().to_dict()
        acc = sum(g['score'] == 1 for g in graded) / len(graded)
        return dict(file=fname, n=len(rows), generate_seconds=gen_s, grade_seconds=round(time.perf_counter() - t2, 1),
                    grade_failed=len(failed), status_counts=st, gen_tokens=sum(r['n_tokens'] for r in rows), acc=round(acc, 4))

    meta['lists'] = {}
    if not args.no_dev:
        d = run('dev', dev, 'completions.jsonl')
        # 学习率试跑时 eval_meta 的这几项是开发集的，保持同名
        meta.update(generate_seconds=d['generate_seconds'], grade_seconds=d['grade_seconds'], grade_failed=d['grade_failed'],
                    n=d['n'], status_counts=d['status_counts'], gen_tokens=d['gen_tokens'], lists=dict(dev=d))
    if tr is not None:
        meta['lists']['train128'] = run('train128', tr, 'completions_train128.jsonl')
    meta['finished'] = time.strftime('%F %T')
    (out / 'eval_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    print('EVAL_DONE', json.dumps({k: dict(n=v['n'], acc=v['acc'], status=v['status_counts'], gen_s=v['generate_seconds'])
                                   for k, v in meta['lists'].items()}), flush=True)


if __name__ == '__main__':
    main()
