"""
A+ 第 2 步三：两个起点模型的预采样（Claude Code 写，12-20）。在 AutoDL 的 80GB 卡上跑，只生成、不判分
（判分在本地用 scripts/aplus/verifier.py，见 presample_report.py）。

模型（revision 由下载时记下，跑的时候传进来写进元信息）：
  A = Qwen/Qwen3-1.7B-Base：不用 ChatML（11-06 发现 Base 的 <|im_end|> 欠训练，ChatML 类模板会停不下来）。
      纯文本：题面 + 换行 + INSTR；只在 <|endoftext|> 停。
  B = Qwen/Qwen3-1.7B，关思考：官方 chat template，enable_thinking=False，user 内容 = 题面 + 换行 + INSTR；
      在 <|im_end|>、<|endoftext|> 停。
采样（之后正式训练沿用）：vLLM，n = 4，temperature 1.0，top_p 1.0，top_k 不限，max_tokens 2048（显式设），
  LLM(seed=20261220)。不读模型自带的 generation_config（generation_config='vllm'）：11-08 发现 Base 的
  generation_config.json 自带的 max_new_tokens 会覆盖外面的设置，这里所有采样参数都显式给。
  没有给每个请求单独设 seed（那样会拖慢吞吐，和训练时的生成不一样）；同一机器、同一版本下全局 seed 可复现。

输入：presample_200.csv（step2_lists.py 生成；先核 sha256）
输出（--out 必须还不存在）：
  <out>.jsonl       每个回答一行：model_tag, pid, family_id, sample, text, finish_reason, n_gen_tokens, n_prompt_tokens
  <out>.meta.json   GPU、版本、revision、模板原文（第一道题渲染后的样子）、采样参数、加载用时、生成用时、吞吐
用法：
  python presample.py --tag A --model_dir /root/autodl-tmp/models/Qwen3-1.7B-Base --revision <commit> \
      --input presample_200.csv --input_sha256 <sha> --out presample_A
12-22 加（按通过率分层的 96 步试跑要用，不给参数时行为不变）：--seed（LLM 的 seed，默认 20261220）、--expect_n（输入应有几道题，默认 200）；
  元信息多记脚本自己的 sha256。
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import pandas as pd

INSTR = 'Please reason step by step, and put your final answer within \\boxed{}.'
SEED = 20261220
N, TEMPERATURE, TOP_P, MAX_TOKENS = 4, 1.0, 1.0, 2048


def build_prompts(tag, tok, texts):
    if tag == 'A':
        return [f'{t}\n{INSTR}' for t in texts], ['<|endoftext|>']
    return [tok.apply_chat_template([{'role': 'user', 'content': f'{t}\n{INSTR}'}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False) for t in texts], \
        ['<|im_end|>', '<|endoftext|>']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', choices=['A', 'B'], required=True)
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--model_name', default=None, help='写进元信息的仓库名，默认按 tag')
    ap.add_argument('--revision', required=True)
    ap.add_argument('--input', required=True)
    ap.add_argument('--input_sha256', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpu_mem', type=float, default=0.85)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--expect_n', type=int, default=200)
    args = ap.parse_args()
    out_jsonl, out_meta = Path(args.out + '.jsonl'), Path(args.out + '.meta.json')
    if out_jsonl.exists() or out_meta.exists():
        sys.exit(f'拒绝：{out_jsonl} 或 {out_meta} 已存在，不覆盖')
    got = hashlib.sha256(Path(args.input).read_bytes()).hexdigest()
    if got != args.input_sha256:
        sys.exit(f'拒绝：{args.input} 的 sha256 是 {got}，和记录不符')
    df = pd.read_csv(args.input)
    assert len(df) == args.expect_n and df['pid'].is_unique

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    prompts, stop_strs = build_prompts(args.tag, tok, list(df['text']))
    stop_ids = [tok.convert_tokens_to_ids(s) for s in stop_strs]
    assert all(isinstance(i, int) and i >= 0 for i in stop_ids), stop_ids
    t_load = time.time()
    llm = LLM(model=args.model_dir, seed=args.seed, dtype='bfloat16', gpu_memory_utilization=args.gpu_mem,
              max_model_len=4096, generation_config='vllm')
    load_s = time.time() - t_load
    sp = SamplingParams(n=N, temperature=TEMPERATURE, top_p=TOP_P, top_k=-1, min_p=0.0, repetition_penalty=1.0,
                        max_tokens=MAX_TOKENS, stop_token_ids=stop_ids, skip_special_tokens=False)
    llm.generate(prompts[:2], SamplingParams(n=1, max_tokens=8, temperature=0.0))      # 预热，不计时
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    gen_s = time.time() - t0

    rows, n_gen = [], 0
    for (_, r), o in zip(df.iterrows(), outs):
        assert len(o.outputs) == N
        for k, c in enumerate(o.outputs):
            n_gen += len(c.token_ids)
            rows.append(dict(model_tag=args.tag, pid=int(r['pid']), family_id=int(r['family_id']), sample=k,
                             text=c.text, finish_reason=c.finish_reason, n_gen_tokens=len(c.token_ids),
                             n_prompt_tokens=len(o.prompt_token_ids)))
    with out_jsonl.open('x', encoding='utf-8') as f:
        for d in rows:
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
    meta = dict(
        model_tag=args.tag, model_name=args.model_name or ('Qwen/Qwen3-1.7B-Base' if args.tag == 'A' else 'Qwen/Qwen3-1.7B'),
        revision=args.revision, model_dir=args.model_dir, input=args.input, input_sha256=got,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(0), gpu_count=torch.cuda.device_count(), torch=torch.__version__,
        torch_cuda=torch.version.cuda, vllm=vllm.__version__, python=platform.python_version(),
        template_example=prompts[0], stop_tokens=dict(zip(stop_strs, stop_ids)),
        tokenizer_eos={str(tok.eos_token): tok.eos_token_id},   # vLLM 在 stop_token_ids 之外还会在这个 eos 停
        all_stop_token_ids=sorted(getattr(sp, 'all_stop_token_ids', None) or []),
        sampling=dict(n=N, temperature=TEMPERATURE, top_p=TOP_P, top_k=-1, min_p=0.0, repetition_penalty=1.0,
                      max_tokens=MAX_TOKENS, seed=args.seed, generation_config='vllm（不读模型自带的）'),
        max_model_len=4096, gpu_memory_utilization=args.gpu_mem,
        env={k: v for k, v in os.environ.items() if k.startswith('VLLM_')},
        n_prompts=len(prompts), n_responses=len(rows), total_gen_tokens=n_gen,
        total_prompt_tokens=int(sum(len(o.prompt_token_ids) for o in outs)),
        load_seconds=round(load_s, 1), generate_seconds=round(gen_s, 2),
        gen_tokens_per_second=round(n_gen / gen_s, 1),
    )
    with out_meta.open('x', encoding='utf-8') as f:
        f.write(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != 'template_example'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
