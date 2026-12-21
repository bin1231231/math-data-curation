"""
A+ 第 3 步 GRPO 训练脚本（Claude Code 写，12-21）：由 grpo_pilot.py（pilot_run1 用的那份，sha256 b586ccf4…，保持原样）
派生，训练逻辑不变，只加三样（用户 12-21 定的 error 测试和学习率试跑要用）：
  1) 题单、轮数、学习率、最多几步可以从命令行换（--list / --list_sha、--epochs、--expect_steps、--max_steps、--lr）；
     不给就和 pilot_run1 一样（pilot_128.csv、2 轮、8 步、TRL 默认学习率 1e-6）。
  2) --inject_error_step N：第 N 步里第一个「没截断、有完整 boxed」的回答，判分时把它的标准答案换成空串交给
     verifier——verifier 真的走「标准答案解析不出 → error」那条路，奖励是 None。只用来测 error 路径。
  3) error_check.jsonl：每个有 error 的步记 error 回答在 completion_mask 置 0 前后的 token 数、loss 分母
     num_items_in_batch 前后的值、TRL 给的优势，以及同组其他回答的奖励和优势。
  --no_save：不存最终权重（error 测试用）。
12-22 加（用户 12-21 定的 96 步诊断试跑要用，不给参数时行为不变）：
  --scheduler constant：lr_scheduler_type 改成 constant，warmup_steps 显式设 0。
  --require_const_lr：开训时把调度器在第 0 … max_steps−1 步的学习率逐步算出来，不全等于 --lr 就不训练；训练中每步日志的
    learning_rate 不等于 --lr 就停（停止原因写进 run_meta.json）。
  run_meta_start.json：Trainer 建好、开训前先写一份（版本、生效配置、调度核对），中途被杀也有记录。
下面是 grpo_pilot.py 原来的说明（「试跑」「pilot_128.csv」「8 步」指不加参数时的默认值）：

A+ 第 3 步 GRPO 试跑（Claude Code 写，12-21）。只测流程和速度；权重不进正式实验，正式实验重新从初始权重开始。
在 AutoDL 实例的 grpo312 环境里跑（setup_grpo.sh）：TRL 1.20.0 GRPOTrainer，vLLM 0.31.0 colocate，单卡，全参数。

起点模型（用户 12-21 锁定）：Qwen/Qwen3-1.7B，revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e，enable_thinking=False；
模板、停止符、指令句和预采样 B 一样（presample.py）。采样和预采样一样：每题 4 个回答，temperature 1.0、top_p 1.0、
top_k 不限（TRL 的 0 = vLLM 的「不限」）、max_tokens 2048；VLLM_USE_FLASHINFER_SAMPLER=0（run_pilot.sh 里设）。

我们定的（其余全用 TRL 1.20.0 默认值，生效值写进 run_meta.json 的 effective_config）：
  每步 32 题 × 4 = 128 个回答：per_device_train_batch_size 8 × gradient_accumulation_steps 16；
  TRL 默认 steps_per_generation = gradient_accumulation_steps = 16，generation_batch_size = 128（每个优化步生成一次）。
  128 题 × 2 轮 = 8 步。bf16（autocast；模型按 float32 加载，optimizer 状态 float32）、梯度检查点。
  截断的回答记 0 并进 loss（mask_truncated_completions=False）。停止符显式给 [151645, 151643]（<|im_end|>、
  <|endoftext|>），vLLM max_model_len 4096，和预采样 B 一样。seed 20261222（数据打乱用；vLLM 引擎的 seed 是 TRL 写死的 0）。
  不存中间 checkpoint，只在最后存一次权重（不带 optimizer 状态）。

奖励：scripts/aplus/verifier.py 的 grade_many（严格口径，和审查、评测同一个 verifier）。回答文本用 tokenizer 自己从
  completion_ids 解码（skip_special_tokens=True，和 vLLM 默认的 output.text 一致），不用 TRL 转好的 completions。
  截断 = 最后一个 token 不是停止符（和 TRL 的 is_truncated 同一个判法）→ finish_reason='length' → truncated、0 分。
  verifier 判 error 的回答奖励给 None，不算 0：
    1) TRL 1.20.0 自带：全部奖励函数都返回 None 的回答记 NaN，组内均值、std 用 nanmean / nanstd，不算它；
       它自己的优势强制为 0（grpo_trainer.py「unscorable_mask」那段）。
    2) 我们另加（PilotTrainer）：把它的 completion_mask 整行置 0，并按新的 mask 重算 num_items_in_batch，
       这样它的 token 也不进 dapo loss 的分母。做法和 TRL 自己的 mask_truncated_completions 是同一条路。
记录（全部写在 --out 下，--out 已存在就拒绝运行）：
  run_meta.json          版本、输入 sha256、模板核对、生效配置、vLLM 实际采样参数、停止符
  prompt_first.txt       试跑第一道题（pilot_128.csv 第一行）渲染后的原文
  completions.jsonl      每个回答一行：step、组号、pid、gold、status、score、reward、advantage（TRL 算的）、token 数、截断、文本
  timing.jsonl           每步一行：各段耗时、峰值显存
  trainer_log.jsonl      TRL 每步的日志（logging_steps=1）
  weight_diff.json       验收 a：第 0 步和最后一步 3 层参数（以及全部参数）差的范数
  final/                 最后一步的权重（float32 safetensors）
用法：见 run_error_test.sh、run_lrpilot.sh
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

INSTR = 'Please reason step by step, and put your final answer within \\boxed{}.'
STOP_IDS = [151645, 151643]
SEED = 20261222
LAYERS = ['model.layers.0.self_attn.q_proj.weight', 'model.layers.14.mlp.down_proj.weight',
          'model.layers.27.self_attn.o_proj.weight']


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True, help='实例上的仓库镜像目录（scripts/aplus、data/aplus 结构不变）')
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--list', default='data/aplus/pilot_128.csv', help='训练题单（相对 --repo）')
    ap.add_argument('--list_sha', required=True)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--expect_steps', type=int, default=8, help='Trainer 算出的总步数必须等于它，否则不训练')
    ap.add_argument('--max_steps', type=int, default=None, help='只给 error 测试用（1 步）')
    ap.add_argument('--lr', type=float, default=None, help='不给就用 TRL 默认（1e-6）')
    ap.add_argument('--inject_error_step', type=int, default=None)
    ap.add_argument('--no_save', action='store_true')
    ap.add_argument('--scheduler', default=None, help='不给就用 TRL 默认（linear）')
    ap.add_argument('--require_const_lr', action='store_true')
    ap.add_argument('--verifier_sha', required=True)
    ap.add_argument('--alt_sha', required=True)
    ap.add_argument('--presample_sha', required=True)
    ap.add_argument('--gpu_mem', type=float, default=None, help='vllm_gpu_memory_utilization；不给就用 TRL 默认')
    ap.add_argument('--sleep', action='store_true', help='vllm_enable_sleep_mode（OOM 时第二步才开）')
    ap.add_argument('--grade_procs', type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        sys.exit(f'{out} 已存在，不覆盖')
    repo = Path(args.repo)
    pilot_csv = repo / args.list
    pre_csv = repo / 'data/aplus/presample_200.csv'
    pre_meta = repo / 'data/aplus/presample/presample_B.meta.json'
    ver_py = repo / 'scripts/aplus/verifier.py'
    alt_csv = repo / 'data/aplus/alt_answers_v1.csv'
    for p, want in [(pilot_csv, args.list_sha), (ver_py, args.verifier_sha), (alt_csv, args.alt_sha),
                    (pre_csv, args.presample_sha)]:
        got = sha(p)
        if got != want:
            sys.exit(f'{p} sha256 对不上：{got}')
    out.mkdir(parents=True)

    import pandas as pd
    import torch
    import transformers
    import trl
    import vllm
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    sys.path.insert(0, str(ver_py.parent))
    import verifier

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    meta = dict(script='scripts/aplus/remote/grpo_run.py', script_sha256=sha(__file__), argv=sys.argv[1:],
                started=time.strftime('%F %T'),
                versions=dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                              vllm=vllm.__version__, transformers=transformers.__version__, trl=trl.__version__),
                gpu=torch.cuda.get_device_name(0),
                inputs={str(p.relative_to(repo)): sha(p) for p in (pilot_csv, ver_py, alt_csv, pre_csv, pre_meta)},
                verifier_alt_effective=len(verifier.ALT), model_dir=args.model_dir,
                model_files={f.name: sha(f) for f in sorted(Path(args.model_dir).iterdir())
                             if f.suffix in ('.safetensors', '.json', '.txt') and f.is_file()},
                env={k: os.environ.get(k) for k in ('VLLM_USE_FLASHINFER_SAMPLER', 'HF_HUB_OFFLINE')})

    # ---------- 模板核对：TRL 的套模板路径 vs 预采样 B ----------
    def render_trl(conv):        # 和 GRPOTrainer._tokenize_prompts 同一个调用（chat_template=None，因为没有 tools）
        return tok.apply_chat_template(conversation=[conv], add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors=None, enable_thinking=False)['input_ids'][0]

    def render_pre(text):        # presample.py 的写法
        return tok.apply_chat_template([{'role': 'user', 'content': f'{text}\n{INSTR}'}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    conv = lambda t: [{'role': 'user', 'content': f'{t}\n{INSTR}'}]
    pre = pd.read_csv(pre_csv, dtype={'answer': str})
    example = json.loads(pre_meta.read_text())['template_example']
    ids0 = render_trl(conv(pre.text.iloc[0]))
    chk = dict(presample_first_pid=int(pre.pid.iloc[0]),
               presample_render_equals_meta=render_pre(pre.text.iloc[0]) == example,
               trl_decode_equals_meta=tok.decode(ids0) == example,
               trl_ids_equal_meta_ids=list(ids0) == tok(example, add_special_tokens=False)['input_ids'],
               trl_ids_equal_meta_ids_with_special=list(ids0) == tok(example)['input_ids'])
    pilot = pd.read_csv(pilot_csv, dtype={'answer': str})
    s_first = render_pre(pilot.text.iloc[0])
    ids_first = render_trl(conv(pilot.text.iloc[0]))
    chk.update(pilot_first_pid=int(pilot.pid.iloc[0]), pilot_first_trl_equals_presample_style=tok.decode(ids_first) == s_first,
               pilot_first_sha256=hashlib.sha256(s_first.encode('utf-8')).hexdigest(),
               pilot_first_prompt_tokens=len(ids_first))
    (out / 'prompt_first.txt').write_text(s_first, encoding='utf-8')
    meta['template_check'] = chk
    if not all(v for k, v in chk.items() if isinstance(v, bool)):
        (out / 'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        sys.exit(f'模板对不上：{chk}')
    expect_ids = {int(p): list(render_trl(conv(t))) for p, t in zip(pilot.pid, pilot.text)}

    ds = Dataset.from_list([dict(prompt=conv(t), pid=int(p), gold=a) for p, t, a in zip(pilot.pid, pilot.text, pilot.answer)])

    # ---------- 奖励 ----------
    S = dict(batch=None, err_idx=[], t=dict(), sampling=None, step1_prompt_check=None, stop=None, injected=None)
    rec_f = open(out / 'completions.jsonl', 'w', encoding='utf-8')
    err_f = open(out / 'error_check.jsonl', 'w', encoding='utf-8')

    def verifier_reward(prompts, completions, completion_ids, pid, gold, trainer_state=None, **kw):
        t0 = time.perf_counter()
        step = trainer_state.global_step + 1
        texts = [tok.decode(ids, skip_special_tokens=True) for ids in completion_ids]
        trunc = [not (len(ids) > 0 and ids[-1] in STOP_IDS) for ids in completion_ids]
        items = [dict(response=t, gold=g, finish_reason='length' if tr else 'stop', pid=p)
                 for t, g, tr, p in zip(texts, gold, trunc, pid)]
        if step == args.inject_error_step:          # 只测 error 路径：标准答案换成空串，verifier 自己判出 error
            k = next(k for k, (t, tr) in enumerate(zip(texts, trunc)) if not tr and verifier.extract_boxed(t))
            items[k] = dict(items[k], gold='')
            S['injected'] = dict(step=step, k=k, group=k // 4, pid=int(pid[k]), real_gold=gold[k])
        res, failed = verifier.grade_many(items, procs=args.grade_procs, log=lambda s: None)
        rewards = [None if r['status'] == 'error' else float(r['score']) for r in res]
        S['err_idx'] = [k for k, r in enumerate(rewards) if r is None]
        S['batch'] = [dict(step=step, k=k, group=k // 4, pid=int(p), gold=g, status=r['status'], score=r['score'],
                           reward=rw, pred=r.get('pred'), n_boxed=r.get('n_boxed'), side_match=r.get('side_match'),
                           error=r.get('error', ''), n_tokens=len(ids), truncated=tr,
                           last_id=int(ids[-1]) if len(ids) else None, text=t)
                      for k, (p, g, r, rw, ids, tr, t) in enumerate(zip(pid, gold, res, rewards, completion_ids, trunc, texts))]
        S['t']['reward'] = S['t'].get('reward', 0) + time.perf_counter() - t0
        return rewards

    class PilotTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            o = super()._generate_and_score_completions(inputs)
            if S['err_idx']:                     # 第 2 层：error 的回答整行退出 loss（含分母）
                idx = torch.tensor(S['err_idx'], device=o['completion_mask'].device)
                before = dict(row_tokens=o['completion_mask'][idx].sum(dim=1).tolist(),
                              num_items_in_batch=float(o['num_items_in_batch']),
                              mask_total=float(o['completion_mask'].sum()))
                o['completion_mask'][idx] = 0
                assert 'tool_mask' not in o
                o['num_items_in_batch'] = o['completion_mask'].sum().to(o['num_items_in_batch'].dtype)
                advl = o['advantages'].tolist()
                grp = [dict(k=k, rows=[dict(k=j, reward=S['batch'][j]['reward'], status=S['batch'][j]['status'],
                                            advantage=advl[j], mask_tokens_after=float(o['completion_mask'][j].sum()))
                                       for j in range(4 * (k // 4), 4 * (k // 4) + 4)]) for k in S['err_idx']]
                err_f.write(json.dumps(dict(step=S['batch'][0]['step'], err_idx=S['err_idx'], injected=S['injected'],
                                            before=before,
                                            after=dict(row_tokens=o['completion_mask'][idx].sum(dim=1).tolist(),
                                                       num_items_in_batch=float(o['num_items_in_batch'])),
                                            error_text=[S['batch'][k]['error'] for k in S['err_idx']],
                                            groups=grp), ensure_ascii=False) + '\n')
                err_f.flush()
                print('ERROR_CHECK', json.dumps(dict(step=S['batch'][0]['step'], err_idx=S['err_idx'], before=before,
                                                     after_num_items=float(o['num_items_in_batch']),
                                                     adv=[advl[k] for k in S['err_idx']])), flush=True)
            adv = o['advantages'].tolist()
            assert len(adv) == len(S['batch'])
            for r, a in zip(S['batch'], adv):
                r['advantage'] = a
                r['excluded_from_loss'] = r['k'] in S['err_idx']
                rec_f.write(json.dumps(r, ensure_ascii=False) + '\n')
            rec_f.flush()
            torch.cuda.synchronize()
            S['t']['gen_and_score'] = S['t'].get('gen_and_score', 0) + time.perf_counter() - t0
            return o

    # ---------- 配置 ----------
    kw = dict(output_dir=str(out / 'trainer'), seed=SEED,
              num_generations=4, per_device_train_batch_size=8, gradient_accumulation_steps=16,
              num_train_epochs=args.epochs, max_completion_length=2048,
              temperature=1.0, top_p=1.0, top_k=0,
              generation_kwargs={'stop_token_ids': STOP_IDS},
              chat_template_kwargs={'enable_thinking': False},
              use_vllm=True, vllm_mode='colocate', vllm_max_model_length=4096,
              mask_truncated_completions=False,
              bf16=True, gradient_checkpointing=True, model_init_kwargs={'dtype': 'float32'},
              logging_steps=1, save_strategy='no', report_to='none', disable_tqdm=True)
    if args.gpu_mem is not None:
        kw['vllm_gpu_memory_utilization'] = args.gpu_mem
    if args.sleep:
        kw['vllm_enable_sleep_mode'] = True
    if args.lr is not None:
        kw['learning_rate'] = args.lr
    if args.max_steps is not None:
        kw['max_steps'] = args.max_steps
    if args.scheduler is not None:
        kw['lr_scheduler_type'] = args.scheduler
        kw['warmup_steps'] = 0
    if args.require_const_lr and args.lr is None:
        sys.exit('--require_const_lr 要和 --lr 一起给')
    cfg = GRPOConfig(**kw)
    meta['ours'] = {k: v for k, v in kw.items() if k != 'output_dir'}

    t_init = time.perf_counter()
    trainer = PilotTrainer(model=args.model_dir, reward_funcs=[verifier_reward], args=cfg, train_dataset=ds)
    meta['init_seconds'] = round(time.perf_counter() - t_init, 1)

    eff = cfg.to_dict()
    meta['effective_config'] = {k: (v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else str(v))
                                for k, v in eff.items()}
    meta['trainer_derived'] = dict(eos_token_ids=list(trainer.eos_token_ids), model_dtype=str(trainer.model.dtype),
                                   steps_per_generation=cfg.steps_per_generation,
                                   generation_batch_size=cfg.generation_batch_size,
                                   chat_template=('tokenizer 自带' if trainer.chat_template is None else 'TRL 替换'),
                                   loss_type=trainer.loss_type, scale_rewards=trainer.scale_rewards,
                                   beta=trainer.beta, num_iterations=trainer.num_iterations)

    (out / 'run_meta_start.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str))

    # ---------- 计时钩子 ----------
    vg = trainer.vllm_generation
    orig_sync, orig_gen, orig_ts = vg.sync_weights, vg.llm.generate, trainer.training_step

    def timed_sync(*a, **k):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = orig_sync(*a, **k)
        torch.cuda.synchronize()
        S['t']['sync_weights'] = S['t'].get('sync_weights', 0) + time.perf_counter() - t0
        return r

    def timed_gen(prompts, *a, **k):
        sp = k.get('sampling_params')
        if S['sampling'] is None:
            S['sampling'] = repr(sp)
            got = [list(p['prompt_token_ids']) for p in prompts]
            S['step1_prompt_check'] = dict(n=len(got), n_match_some_pilot_prompt=sum(g in expect_ids.values() for g in got))
        t0 = time.perf_counter()
        r = orig_gen(prompts, *a, **k)
        S['t']['vllm_generate'] = S['t'].get('vllm_generate', 0) + time.perf_counter() - t0
        S['t']['gen_tokens'] = S['t'].get('gen_tokens', 0) + sum(len(o.token_ids) for x in r for o in x.outputs)
        return r

    def timed_ts(*a, **k):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = orig_ts(*a, **k)
        torch.cuda.synchronize()
        S['t']['training_step_calls'] = S['t'].get('training_step_calls', 0) + time.perf_counter() - t0
        return r

    vg.sync_weights, vg.llm.generate, trainer.training_step = timed_sync, timed_gen, timed_ts

    try:
        import pynvml
        pynvml.nvmlInit()
        nv = pynvml.nvmlDeviceGetHandleByIndex(0)
        nvml_used = lambda: pynvml.nvmlDeviceGetMemoryInfo(nv).used / 2**30
    except Exception:
        nvml_used = lambda: None

    tim_f = open(out / 'timing.jsonl', 'w')
    log_f = open(out / 'trainer_log.jsonl', 'w')
    snap = {}

    class PilotCB(TrainerCallback):
        def on_train_begin(self, a, state, control, model=None, **k):
            meta['max_steps'] = state.max_steps
            sch = k.get('lr_scheduler')
            inner = getattr(sch, 'scheduler', sch)
            lams = getattr(inner, 'lr_lambdas', None)
            base = [g.get('initial_lr', g['lr']) for g in inner.optimizer.param_groups] if inner is not None else []
            lrs = [base[0] * lams[0](t) for t in range(state.max_steps)] if lams and base else None
            meta['lr_schedule_check'] = dict(lr_scheduler_type=a.lr_scheduler_type, warmup_steps=a.warmup_steps,
                                             scheduler_class=type(inner).__name__, n_steps=state.max_steps,
                                             lr_first=lrs[0] if lrs else None, lr_last=lrs[-1] if lrs else None,
                                             lr_min=min(lrs) if lrs else None, lr_max=max(lrs) if lrs else None,
                                             all_equal_lr=(lrs is not None and all(abs(x - args.lr) <= 1e-15 for x in lrs))
                                             if args.lr is not None else None)
            (out / 'run_meta_start.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
            print('LR_SCHEDULE_CHECK', json.dumps(meta['lr_schedule_check']), flush=True)
            if args.require_const_lr and not meta['lr_schedule_check']['all_equal_lr']:
                S['stop'] = f'学习率调度不是常数 {args.lr}：{meta["lr_schedule_check"]}'
                control.should_training_stop = True
            if state.max_steps != args.expect_steps:
                S['stop'] = f'max_steps = {state.max_steps}，不是 {args.expect_steps}'
                control.should_training_stop = True
            snap.update({n: p.detach().float().cpu().clone() for n, p in model.named_parameters()})

        def on_step_begin(self, a, state, control, **k):
            torch.cuda.synchronize()
            S['t'] = {}
            S['t0'] = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()

        def on_pre_optimizer_step(self, a, state, control, **k):
            torch.cuda.synchronize()
            S['t_opt'] = time.perf_counter()

        def on_optimizer_step(self, a, state, control, **k):
            torch.cuda.synchronize()
            S['t']['optimizer'] = time.perf_counter() - S['t_opt']

        def on_step_end(self, a, state, control, **k):
            torch.cuda.synchronize()
            t = dict(S['t'])
            t['total'] = time.perf_counter() - S['t0']
            row = dict(step=state.global_step, **{kk: round(v, 3) if isinstance(v, float) else v for kk, v in t.items()},
                       peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2),
                       nvml_used_gib_at_end=nvml_used())
            tim_f.write(json.dumps(row) + '\n')
            tim_f.flush()
            print('TIMING', json.dumps(row), flush=True)

        def on_log(self, a, state, control, logs=None, **k):
            logs = dict(logs or {}, step=state.global_step)
            log_f.write(json.dumps(logs) + '\n')
            log_f.flush()
            print('LOG', json.dumps(logs), flush=True)
            for key in ('loss', 'grad_norm'):
                v = logs.get(key)
                if v is not None and not math.isfinite(v):
                    S['stop'] = f'第 {state.global_step} 步 {key} = {v}'
                    control.should_training_stop = True
            v = logs.get('learning_rate')
            if args.require_const_lr and v is not None and abs(v - args.lr) > 1e-15:
                S['stop'] = f'第 {state.global_step} 步日志的学习率 {v} 不等于 {args.lr}'
                control.should_training_stop = True

    trainer.add_callback(PilotCB())
    t_train = time.perf_counter()
    trainer.train()
    meta['train_seconds'] = round(time.perf_counter() - t_train, 1)
    meta['sampling_params_seen_by_vllm'] = S['sampling']
    meta['step1_prompt_check'] = S['step1_prompt_check']
    meta['stop_reason'] = S['stop']
    meta['global_step'] = trainer.state.global_step
    opt = getattr(trainer.optimizer, 'optimizer', trainer.optimizer)
    meta['trainer_derived'].update(optimizer=type(opt).__name__, optimizer_defaults={k: str(v) for k, v in opt.defaults.items()},
                                   lr_scheduler=type(trainer.lr_scheduler).__name__)

    # ---------- 验收 a：参数差 ----------
    diffs, tot2 = {}, 0.0
    for n, p in trainer.model.named_parameters():
        d = (p.detach().float().cpu() - snap[n])
        tot2 += float(d.double().pow(2).sum())
        if n in LAYERS:
            diffs[n] = dict(diff_norm=float(d.norm()), init_norm=float(snap[n].norm()), numel=d.numel())
    diffs['all_parameters'] = dict(diff_norm=math.sqrt(tot2), n_tensors=len(snap))
    (out / 'weight_diff.json').write_text(json.dumps(diffs, indent=1))
    if not args.no_save:
        trainer.save_model(str(out / 'final'))
    meta['injected_error'] = S['injected']
    meta['finished'] = time.strftime('%F %T')
    (out / 'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    rec_f.close(); tim_f.close(); log_f.close(); err_f.close()
    print('WEIGHT_DIFF', json.dumps(diffs))
    print('PILOT_DONE' if S['stop'] is None else f'PILOT_STOPPED {S["stop"]}', flush=True)


if __name__ == '__main__':
    main()
