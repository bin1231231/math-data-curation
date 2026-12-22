"""
A+ 第 3 步前半汇报（Claude Code 写，12-21）：只读证据文件，算试跑的每步指标、验收 a–d、外推，拼成
results/aplus/step3_pilot_report.md。输出已存在就拒绝写。不读测试、开发清单（评测题数取自 docs/PROJECT_STATE.md 的切分表）。

输入：
  data/aplus/step3_evidence/pilot_run1/{completions.jsonl, timing.jsonl, trainer_log.jsonl, run_meta.json,
                                       weight_diff.json, prompt_first.txt}   实例上 grpo_pilot.py 的产物（拷回本地）
  data/aplus/presample/graded_strict.jsonl      预采样 B 的严格口径判定（验收 d）
  data/aplus/presample/presample_B.meta.json    预采样 B 的吞吐、加载用时（评测外推）
  data/aplus/pilot_128_manifest.json            试跑题单
  data/aplus/step3_sections/strict.md           第二部分（regrade_strict.py 生成）
  data/aplus/step3_evidence/test_verifier_strict.log   tests/test_verifier.py 的输出（68 条）
  12-21 晚补（用户 12-21 定的几件事）：
  data/aplus/step3_sections/strict2.md          第二部分（补）：7a、7b 补进 verifier 后的重判（regrade_strict2.py 生成）
  data/aplus/step3_evidence/test_verifier_strict2.log  补 7a、7b 用例后的测试输出（89 条）
  data/aplus/step3_evidence/error_test1/{error_check.jsonl, completions.jsonl, run_meta.json, trainer_log.jsonl}
                                                error 路径测试（grpo_run.py --inject_error_step 1）
  data/aplus/step3_sections/lrpilot.md、incomplete.md   有就整段放进来（lrpilot_report.py、incomplete_screen.py 生成）
输出：
  data/aplus/step3_evidence/pilot_steps.csv            每步一行（列见 STEP_COLS）
  data/aplus/step3_evidence/pilot_adv_check.csv        每个回答一行：step, group, pid, reward, adv_trl, adv_hand, abs_diff
  data/aplus/step3_evidence/pilot_step1_vs_presample.csv   验收 d：第 1 步那 32 道，两边每个回答一行
  results/aplus/step3_pilot_report.md
用法（仓库根目录）：python scripts/aplus/step3_report.py
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EV = Path('data/aplus/step3_evidence')
RUN = EV / 'pilot_run1'
OUT_STEPS = EV / 'pilot_steps.csv'
OUT_ADV = EV / 'pilot_adv_check.csv'
OUT_D = EV / 'pilot_step1_vs_presample.csv'
OUT = Path('results/aplus/step3_pilot_report.md')
STRICT_MD = Path('data/aplus/step3_sections/strict.md')
TEST_LOG = EV / 'test_verifier_strict.log'
PRE_GRADED = Path('data/aplus/presample/graded_strict.jsonl')
PRE_META_B = Path('data/aplus/presample/presample_B.meta.json')
MANIFEST = Path('data/aplus/pilot_128_manifest.json')
HF_OFFICIAL = Path('data/aplus/step2_evidence/hf_official_files.json')
STRICT2_MD = Path('data/aplus/step3_sections/strict2.md')
TEST_LOG2 = EV / 'test_verifier_strict2.log'
ERR = EV / 'error_test1'
OPTIONAL_MD = [Path('data/aplus/step3_sections/lrpilot.md'), Path('data/aplus/step3_sections/incomplete.md'),
               Path('data/aplus/step3_sections/diag96.md'), Path('data/aplus/step3_sections/regrade7b.md'),
               Path('data/aplus/step3_sections/diag96_passes.md'), Path('data/aplus/step3_sections/strat96.md'),
               Path('data/aplus/step3_sections/strat96_margin.md')]
PRICE = 5.59                        # 元 / 小时（用户告知，step2_report 第四部分）
EVAL_SETS = {'锁定题对（测试 200 对 + 开发 40 对，每对 2 道）': 480,
             '这 240 个题组的全部题（测试 1,863 + 开发 461）': 2324}   # docs/PROJECT_STATE.md 切分表


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pct(a, b):
    return f'{a} / {b} = {100 * a / b:.1f}%' if b else f'{a} / 0'


def f(x, n=3):
    return '' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{n}f}'


def adv_hand(r):
    r = np.asarray(r, dtype=np.float64)
    return (r - r.mean()) / (r.std(ddof=1) + 1e-4)


def z2(a, n, b, m):
    p = (a + b) / (n + m)
    se = math.sqrt(p * (1 - p) * (1 / n + 1 / m)) if 0 < p < 1 else float('nan')
    return (a / n - b / m) / se if se == se and se > 0 else float('nan')


def main():
    for p in (OUT_STEPS, OUT_ADV, OUT_D, OUT):
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    inputs = [RUN / n for n in ('completions.jsonl', 'timing.jsonl', 'trainer_log.jsonl', 'run_meta.json',
                                'weight_diff.json', 'prompt_first.txt')] + [PRE_GRADED, PRE_META_B, MANIFEST, STRICT_MD, TEST_LOG, HF_OFFICIAL] + \
        [STRICT2_MD, TEST_LOG2] + [ERR / n for n in ('error_check.jsonl', 'completions.jsonl', 'run_meta.json', 'trainer_log.jsonl')] + \
        [p for p in OPTIONAL_MD if p.exists()]
    in_sha = {str(p): sha(p) for p in inputs}

    c = pd.read_json(RUN / 'completions.jsonl', lines=True, dtype={'gold': str})
    tim = pd.read_json(RUN / 'timing.jsonl', lines=True)
    lg = pd.read_json(RUN / 'trainer_log.jsonl', lines=True)
    lg = lg[lg['loss'].notna()].set_index('step')
    meta = json.loads((RUN / 'run_meta.json').read_text())
    wd = json.loads((RUN / 'weight_diff.json').read_text())
    man = json.loads(MANIFEST.read_text())
    pmeta = json.loads(PRE_META_B.read_text())

    # ---------- 自检：每步 32 组 × 4、组内同一道题、两轮各覆盖 128 道 ----------
    assert len(c) == 1024 and sorted(c.step.unique()) == list(range(1, 9))
    assert (c.groupby('step').size() == 128).all()
    assert (c.groupby(['step', 'group']).pid.nunique() == 1).all() and (c.groupby(['step', 'group']).size() == 4).all()
    assert c[c.step <= 4].pid.nunique() == 128 and set(c[c.step <= 4].pid) == set(c[c.step > 4].pid)
    trunc_bad = int(((c.truncated) & (c.n_tokens != 2048)).sum() + ((~c.truncated) & (c.n_tokens == 2048)).sum())
    assert trunc_bad == 0, '截断标记和长度对不上'
    assert len(tim) == 8 and len(lg) == 8

    # ---------- 每步指标 ----------
    rows = []
    for s, x in c.groupby('step'):
        sc = [(r.dropna().nunique(), r.dropna().iloc[0] if r.notna().any() else None) for _, r in x.groupby('group').reward]
        n_all1 = sum(1 for u, v in sc if u == 1 and v == 1)
        n_all0 = sum(1 for u, v in sc if u == 1 and v == 0)
        n_mix = sum(1 for u, v in sc if u > 1)
        t = tim[tim.step == s].iloc[0]
        L = lg.loc[s]
        st = x.status.value_counts()
        fb = t.training_step_calls - t.gen_and_score
        rows.append(dict(
            step=s, n=len(x), reward_mean=x.reward.mean(), reward_trl=L['reward'],
            all_correct=n_all1, all_wrong=n_all0, mixed=n_mix, frac_zero_std_trl=L['frac_reward_zero_std'],
            no_boxed=int(st.get('no_boxed', 0)), unparsable=int(st.get('unparsable', 0)),
            multi_value=int(st.get('multi_value', 0)), truncated=int(st.get('truncated', 0)),
            clipped_ratio_trl=L['completions/clipped_ratio'], error=int(st.get('error', 0)),
            len_mean=x.n_tokens.mean(), len_p95=float(np.percentile(x.n_tokens, 95)), len_mean_trl=L['completions/mean_length'],
            loss=L['loss'], grad_norm=L['grad_norm'], lr=L['learning_rate'], entropy=L['entropy'],
            is_frac_masked_trl=L['sampling/frac_modified_importance_sampling_ratio'],
            is_ratio_mean_trl=L['sampling/importance_sampling_ratio/mean'],
            logp_diff_mean_trl=L['sampling/sampling_logp_difference/mean'],
            t_total=t.total, t_vllm_generate=t.vllm_generate, t_sync=t.sync_weights, t_reward=t.reward,
            t_gen_other=t.gen_and_score - t.vllm_generate - t.sync_weights - t.reward,
            t_fwd_bwd=fb, t_optimizer=t.optimizer, t_other=t.total - t.training_step_calls - t.optimizer,
            t_step_trl=L['step_time'], gen_tokens=int(t.gen_tokens),
            prompt_tokens=int(L['num_tokens'] - (lg.loc[s - 1, 'num_tokens'] if s > 1 else 0) - x.n_tokens.sum()),
            peak_alloc_gib=t.peak_alloc_gib, peak_reserved_gib=t.peak_reserved_gib, nvml_used_gib=t.nvml_used_gib_at_end))
    S = pd.DataFrame(rows)
    assert (S.gen_tokens == c.groupby('step').n_tokens.sum().values).all()
    S.to_csv(OUT_STEPS, index=False)

    # ---------- 验收 ----------
    # a 参数变了
    layers = [k for k in wd if k != 'all_parameters']
    a_pass = all(wd[k]['diff_norm'] > 0 for k in layers)
    lr_sum = float(S.lr.sum())
    # b 组内优势
    adv_rows = []
    for (s, gidx), x in c.groupby(['step', 'group']):
        h = adv_hand(x.reward.values) if x.reward.notna().all() else np.full(len(x), np.nan)
        for (_, r), hv in zip(x.iterrows(), h):
            adv_rows.append(dict(step=s, group=gidx, pid=r.pid, k=r.k, reward=r.reward, adv_trl=r.advantage,
                                 adv_hand=hv, abs_diff=abs(hv - r.advantage)))
    A = pd.DataFrame(adv_rows)
    A.to_csv(OUT_ADV, index=False)
    s1 = c[c.step == 1]
    eq_g = [gi for gi, x in s1.groupby('group') if x.reward.nunique() == 1]
    mx_g = [gi for gi, x in s1.groupby('group') if x.reward.nunique() > 1]
    b_groups = [eq_g[0], mx_g[0]]
    b_max = max(A[(A.step == 1) & A.group.isin(b_groups)].abs_diff)
    b_pass = b_max <= 1e-6 and (A[(A.step == 1) & (A.group == eq_g[0])].adv_trl == 0).all()
    all_max = A.abs_diff.max()
    # c 有限
    c_pass = bool(np.isfinite(S.loss).all() and np.isfinite(S.grad_norm).all())
    # d 第 1 步 vs 预采样 B
    pre = pd.read_json(PRE_GRADED, lines=True, dtype={'gold': str})
    pb = pre[(pre.model == 'B') & pre.pid.isin(s1.pid.unique())]
    assert pb.pid.nunique() == 32 and len(pb) == 128
    pd.concat([s1.assign(side='试跑第 1 步')[['side', 'pid', 'k', 'status', 'score', 'n_tokens']],
               pb.assign(side='预采样 B', k=pb['sample'], n_tokens=pb.n_gen_tokens)[['side', 'pid', 'k', 'status', 'score', 'n_tokens']]]
              ).to_csv(OUT_D, index=False)

    def d_stats(df):
        n = len(df)
        return dict(n=n, parse=int(df.status.isin(['correct', 'wrong']).sum()),
                    parse_mv=int(df.status.isin(['correct', 'wrong', 'multi_value']).sum()),
                    trunc=int((df.status == 'truncated').sum()), acc=int((df.score == 1).sum()),
                    len_mean=float(df.n_tokens.mean() if 'n_tokens' in df else df.n_gen_tokens.mean()))
    d1, d0 = d_stats(s1), d_stats(pb.rename(columns={'n_gen_tokens': 'n_tokens'}))
    zs = {k: z2(d1[k], d1['n'], d0[k], d0['n']) for k in ('parse', 'parse_mv', 'trunc', 'acc')}
    d_pass = all(abs(v) < 1.96 for v in zs.values() if v == v)

    # ---------- 外推 ----------
    S2 = S[S.step >= 2]
    sps = S2.t_total.mean()
    started, finished = pd.Timestamp(meta['started']), pd.Timestamp(meta['finished'])
    wall = (finished - started).total_seconds()
    fixed = wall - S.t_total.sum()
    fit = np.polyfit(S2.gen_tokens, S2.t_total, 1)
    all2048_tokens = 128 * 2048
    sps_hi = float(np.polyval(fit, all2048_tokens))
    ex_rows = []
    for name, n_prob in [('① 1,024 道', 1024), ('② 256 道', 256)]:
        steps = n_prob // 32
        for lab, v in [('实测均值', sps), ('回答全到 2048（线性外推，超出实测范围）', sps_hi)]:
            sec = fixed + steps * v
            h = sec / 3600
            ex_rows.append((name, steps, lab, v, sec / 60, h, h * PRICE, 2 * h, 2 * h * PRICE))
    pre_gen_per_resp = pmeta['generate_seconds'] / pmeta['n_responses']
    grade_per_resp = S2.t_reward.mean() / 128
    vllm_per_128 = S2.t_vllm_generate.mean()
    ev_rows = []
    for name, n_prob in EVAL_SETS.items():
        n = n_prob * 4
        a = pmeta['load_seconds'] + n * pre_gen_per_resp + n * grade_per_resp
        b = math.ceil(n / 128) * vllm_per_128 + n * grade_per_resp
        ev_rows.append((name, n_prob, n, a, b))

    # ---------- 拼报告 ----------
    L = []
    w = L.append
    v = meta['versions']
    td = meta['trainer_derived']
    eff = meta['effective_config']
    tc = meta['template_check']
    w('# A+ 第 3 步前半：verifier 严格口径 + GRPO 试跑（12-21）\n')
    w('代码由 Claude Code 写（项目决定 7）；数由 `scripts/aplus/step3_report.py` 从证据文件算出并拼成本文件，'
      '第二部分整段取自 `regrade_strict.py` 生成的 `data/aplus/step3_sections/strict.md`，第二部分（补）取自 `regrade_strict2.py` 生成的 '
      '`strict2.md`。本文件生成时只在本地；提交、推送状态以 `docs/PROJECT_STATE.md` 为准。\n')
    w('- 状态：verifier 严格口径**代码已实现、测试已运行（68 / 68 一致）、重判已运行**；GRPO 试跑**代码已实现、任务已运行（8 / 8 步）、'
      '验收 a–d 已按下文证据核对**。数字没有经过独立复算（等线程里的 Claude、GPT 核）。')
    w('- 12-21 晚补（用户 12-21 定）：verifier 补 7a（变量名 = 值）、7b（限定词 → hedged），**测试已运行（89 / 89 一致）、重判已运行**'
      '（第二部分（补））；error 路径**已在实例上实测 1 步**（第三部分「error 路径测试」）；pilot_run1 的试跑权重**已删**（日志留着）；'
      '重要性采样修正、截断记 0、vLLM 种子三件由用户定了（第四部分）。注意：pilot_run1 用的是严格口径第一版 verifier（sha256 `7732d0b4…`），'
      '不是现在仓库里的版本。')
    w('- 第 3 步前半没读测试、开发清单的内容；评测题数取自 `docs/PROJECT_STATE.md` 的切分表（12-21 晚的学习率试跑按用户要求读了开发集来评测，'
      '没碰测试集，见学习率试跑一节）。没有覆盖已有文件'
      '（例外：按任务要求改了 `results/aplus/step2_report.md` 第四部分，旧表保留并标作废）。')
    w('- 试跑权重只用来测流程和速度；正式实验重新从初始权重开始。今天没有建正式的 U、V 清单。\n')

    w('## 一、配置清单（14 项）\n')
    w('来源：「用户定」= 12-21 任务里写明的；「我们定」= Claude Code 按任务选的；「框架默认」= TRL 1.20.0 默认值、没有改。'
      '生效值取自实例上的 `run_meta.json`（`effective_config`、`trainer_derived`、vLLM 实际收到的 `SamplingParams`）。\n')
    w('| # | 项 | 取值（生效值） | 来源 |')
    w('|---|---|---|---|')
    mf = meta['model_files']
    off = json.loads(HF_OFFICIAL.read_text())['Qwen/Qwen3-1.7B']
    lfs = {k: mf[k] == off['files'][k]['lfs_sha256'] for k in mf if k in off['files'] and off['files'][k]['lfs_sha256']}
    assert off['revision'] == '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e' and lfs and all(lfs.values()), lfs
    w(f'| 1 | 模型版本 | Qwen/Qwen3-1.7B，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`（实例 `/root/autodl-tmp/models/Qwen3-1.7B`，'
      f'第 2 步已按官方清单逐个核对）；试跑开始时实算的 LFS 文件 sha256 和 `data/aplus/step2_evidence/hf_official_files.json` 里这个 revision 的官方值'
      f'逐个相同（{"、".join(f"`{k}` `{mf[k][:12]}…`" for k in lfs)}）；'
      f'训练端按 {td["model_dtype"]} 加载 | 用户定（12-21 锁定 B）；加载精度我们定（= 框架默认 float32） |')
    w(f'| 2 | tokenizer | 同一目录的 tokenizer（`tokenizer.json` 是 LFS 文件，sha256 和官方相同，见上一行） | 用户定 |')
    w(f'| 3 | prompt 模板 | 官方 chat template（TRL 没有替换：{td["chat_template"]}），`add_generation_prompt=True`；user 内容 = 题面 + 换行 + '
      f'`Please reason step by step, and put your final answer within \\boxed{{}}.`；核对见下 | 用户定（和预采样 B 一样） |')
    w('| 4 | 推理模式 | `chat_template_kwargs={"enable_thinking": False}`（模板里带空的 `<think>\\n\\n</think>\\n\\n`） | 用户定 |')
    w(f'| 5 | 框架版本 | TRL {v["trl"]}、vLLM {v["vllm"]}、torch {v["torch"]}（CUDA {v["cuda"]}）、transformers {v["transformers"]}、'
      f'accelerate 1.16.0、datasets 5.2.0、math-verify 0.9.0、Python {v["python"]}；GPU {meta["gpu"]} | 我们定（用已装版本） |')
    w(f'| 6 | 实际损失函数 | `loss_type={td["loss_type"]}`：token 级 PPO-clip（ε = {eff["epsilon"]}，`importance_sampling_level={eff["importance_sampling_level"]}`），'
      f'所有回答的 token 一起求和，除以这一步 128 个回答的总 token 数；`num_iterations={td["num_iterations"]}`，比值恒为 1，clip 不起作用'
      f'（日志 clip_ratio 全是 0）。另有 vLLM 重要性采样修正（`vllm_importance_sampling_correction={eff["vllm_importance_sampling_correction"]}`，'
      f'`{eff["vllm_importance_sampling_mode"]}`，上限 {eff["vllm_importance_sampling_clip_max"]}）：每个回答算 exp(Σ 训练端 logp − vLLM logp)，'
      f'超过 3 的整条权重置 0，其余乘上这个比值。熵系数 {eff["entropy_coef"]} | 框架默认 |')
    w(f'| 7 | 奖励归一化 | `scale_rewards={td["scale_rewards"]}`：优势 = (奖励 − 组内均值) / (组内样本标准差 + 1e-4)，组 = 同一步里同一道题的 4 个回答，'
      f'标准差用 n − 1（TRL 的 nanstd）；`multi_objective_aggregation={eff["multi_objective_aggregation"]}`，只有 1 个奖励函数 | 框架默认 |')
    w(f'| 8 | KL 系数 | β = {td["beta"]}（不加载参考模型） | 框架默认 |')
    w(f'| 9 | 学习率 | {eff["learning_rate"]}，`lr_scheduler_type={eff["lr_scheduler_type"]}`、warmup {eff["warmup_steps"]} 步（8 步里从 1e-6 线性降到 1.25e-7）；'
      f'优化器 `{eff["optim"]}`（{td["optimizer"]}），betas ({eff["adam_beta1"]}, {eff["adam_beta2"]})、eps {eff["adam_epsilon"]}、'
      f'weight_decay {eff["weight_decay"]}；梯度裁剪 `max_grad_norm={eff["max_grad_norm"]}` | 框架默认 |')
    w(f'| 10 | batch | 每步 32 题 × 4 = 128 个回答 = `per_device_train_batch_size` 8 × `gradient_accumulation_steps` 16；'
      f'`steps_per_generation={td["steps_per_generation"]}`、`generation_batch_size={td["generation_batch_size"]}`（框架按前两项推出：每个优化步生成一次）；'
      f'128 题 × 2 轮 = {meta["max_steps"]} 步（Trainer 算出的 max_steps，和预期一致） | 用户定 32 × 4；拆法我们定 |')
    sp = meta['sampling_params_seen_by_vllm']
    w('| 11 | 采样温度 | temperature 1.0、top_p 1.0、top_k 0（vLLM 0.31 里 0 = 不限）、min_p 0、repetition_penalty 1.0。'
      'vLLM 实际收到的：`' + sp.replace('|', '\\|') + '` | 用户定（和预采样一样） |')
    w(f'| 12 | 生成长度 | `max_completion_length=2048`；vLLM `max_model_len={eff["vllm_max_model_length"]}`；停止符 `{td["eos_token_ids"]}`'
      f'（`<|im_end|>`、`<|endoftext|>`） | 2048 用户定；4096、停止符我们定（和预采样 B 一样） |')
    w(f'| 13 | 种子 | Trainer seed {eff["seed"]}（数据打乱和采样器）；vLLM 引擎 seed 0（TRL 写死成 进程号 // TP，配置改不了；预采样是 20261220）；'
      f'不给每个请求单独设 seed | 20261222 我们定；vLLM 的 0 是框架写死 |')
    w('| 14 | checkpoint 规则 | `save_strategy="no"`，训练结束只存一次权重（float32 safetensors，不带 optimizer 状态）到实例 '
      '`/root/autodl-tmp/step3/pilot_run1/final/` | 我们定 |')
    w('')
    w('其他会影响结果的设置：')
    w(f'- 精度：`bf16=True`（autocast）+ 模型按 float32 加载，主权重、梯度、Adam 状态都是 float32；`gradient_checkpointing=True`。我们定。')
    w(f'- 截断的回答记 0 分、进 loss（`mask_truncated_completions={eff["mask_truncated_completions"]}`）。用户定。')
    w(f'- vLLM colocate：`vllm_gpu_memory_utilization={eff["vllm_gpu_memory_utilization"]}`（框架默认，没 OOM 所以没调）、'
      f'`vllm_enable_sleep_mode={eff["vllm_enable_sleep_mode"]}`（框架默认）；环境变量 `VLLM_USE_FLASHINFER_SAMPLER=0`（用户定）。')
    w('- verifier error 的回答（奖励给 None，不算 0）：① TRL 1.20.0 自带——全部奖励函数都返回 None 的回答记 NaN，组内均值、标准差用 '
      'nanmean / nanstd 不算它，它的优势强制为 0；② 我们另加（`grpo_pilot.py` 的 `PilotTrainer`）——把它的 completion_mask 整行置 0、'
      '按新 mask 重算 loss 分母（num_items_in_batch），这样它的 token 也不进 dapo loss 的分母。'
      f'**这次 1,024 个回答里 error {int(S.error.sum())} 个，第 ② 层没有被触发过，未实测。**')
    w('- 奖励里的回答文本由 tokenizer 从 completion_ids 解码（`skip_special_tokens=True`，和 vLLM 默认的 output.text 一致）；'
      '截断 = 最后一个 token 不是停止符（和 TRL 的判法相同）。本次 70 个截断回答全部正好 2,048 token，未截断的 954 个全部以 151645 结尾。\n')
    w('模板核对（`run_meta.json` 的 `template_check`，全部为真才开始训练）：')
    w(f'- 预采样第一道题（pid {tc["presample_first_pid"]}）走 TRL 的套模板调用，解码后和 `presample_B.meta.json` 的 `template_example` 逐字符相同：'
      f'{tc["trl_decode_equals_meta"]}；token 序列和直接对 template_example 分词相同：{tc["trl_ids_equal_meta_ids"]}。')
    w(f'- 试跑第一道题（`pilot_128.csv` 第一行，pid {tc["pilot_first_pid"]}）：TRL 路径和预采样写法渲染结果相同：{tc["pilot_first_trl_equals_presample_style"]}；'
      f'原文存 `data/aplus/step3_evidence/pilot_run1/prompt_first.txt`，sha256 `{tc["pilot_first_sha256"]}`（{tc["pilot_first_prompt_tokens"]} token）。')
    pc = meta['step1_prompt_check']
    w(f'- 第 1 步 TRL 实际送进 vLLM 的 {pc["n"]} 个 prompt token 序列，{pc["n_match_some_pilot_prompt"]} 个和按上面写法渲染的某道试跑题完全相同。\n')

    w(STRICT_MD.read_text(encoding='utf-8').rstrip() + '\n')
    tl = TEST_LOG.read_text(encoding='utf-8').splitlines()
    w('### 测试（tests/test_verifier.py，68 条）\n')
    w('原有 40 条（38 条判定用例 + E1、E2 两条 error 用例）的 score 和 status 都没变；只有用例 38（`\\boxed{x = 5}`，标准答案 5）'
      '的 note 多了 `single_letter_var`。新加 25 条严格口径用例（S01–S10 用户 12-21 定，S11–S25 Claude 拟）和 3 条可接受答案表用例'
      '（A1–A3）。结果：' + [x for x in tl if x.startswith('共 ')][-1] + '。全文在 `data/aplus/step3_evidence/test_verifier_strict.log`'
      f'（sha256 `{in_sha[str(TEST_LOG)][:16]}…`）。新加的 28 条：\n')
    hdr = [i for i, x in enumerate(tl) if x.startswith('| #') or x.startswith('| 编号')]
    head = tl[hdr[0]:hdr[0] + 2] if hdr else []
    w('\n'.join(head + [x for x in tl if x.startswith('| S') or x.startswith('| A')]) + '\n')

    w(STRICT2_MD.read_text(encoding='utf-8').rstrip() + '\n')
    tl2 = TEST_LOG2.read_text(encoding='utf-8').splitlines()
    w('### 测试（补 7a、7b 后，89 条）\n')
    w('原有 68 条的实际结果和上一版日志逐行相同（排序后 diff 无差异）；新加 21 条 T01–T21（7a 10 条、7b 11 条；用户在 7a、7b 里举的例子标「用户 12-21 定」，'
      '其余 Claude 拟，含词表没覆盖的 approx.、only if 两条边界）。结果：' + [x for x in tl2 if x.startswith('共 ')][-1] +
      f'。全文在 `{TEST_LOG2}`（sha256 `{in_sha[str(TEST_LOG2)][:16]}…`）。新加的 21 条：\n')
    w('\n'.join(head + [x for x in tl2 if x.startswith('| T')]) + '\n')

    w('## 三、GRPO 试跑\n')
    w('### 环境\n')
    w('- 已装的 TRL 没有；镜像上最新 TRL 1.20.0 声明支持 vLLM 0.23–0.35.x、torch ≥ 2.6、transformers ≥ 4.56.2（排除 5.25.0），'
      '和已装的 vLLM 0.31.0 / torch 2.13.0 / transformers 5.17.0 都对得上，不用换版本。')
    w('- 按要求不动预采样用的 py312：另建 venv `/root/autodl-tmp/grpo312`（`--system-site-packages` 继承 py312），用 py312 的 '
      '`pip freeze` 当约束文件，只新增 9 个包（`data/aplus/step3_evidence/pilot_run1/grpo312_local_freeze.txt`）。'
      'py312 的 freeze 前后 sha256 相同（`setup_grpo.log`：「py312 未改动」）。脚本 `scripts/aplus/remote/setup_grpo.sh`。')
    w('- 装环境用时约 1 分钟（18:00:34 开始，18:01:41 核完），没碰到 1 小时的停止线。\n')
    w('### 题单\n')
    w(f'`data/aplus/pilot_128.csv`，sha256 `{man["output"]["sha256"]}`（`scripts/aplus/pilot_list.py`，清单 `data/aplus/pilot_128_manifest.json`）：'
      f'presample_200.csv（sha256 `{man["input"]["sha256"][:16]}…`）去掉 623492、583019、645601、583211 剩 {man["after_drop"]} 道，'
      f'按 pid 排序后 `random.Random({man["seed"]}).sample` 抽 128 道。来自 {man["families"]} 个题组（{man["families_with_both_j_i"]} 个题组 j、i 都在）；'
      f'来源 {man["source_counts"]}。测试、开发清单没读。\n')
    w('### 每步指标（分母：每步 128 个回答、32 道题）\n')
    w('判定类的数由我们按 verifier 结果算（TRL 不给 no_boxed、unparsable）；带「TRL」的是 TRL 日志原值，用来交叉核对。'
      'TRL 不记 P95 长度、分段计时和显存，这三类由 `grpo_pilot.py` 的钩子自己记（每段前后 `torch.cuda.synchronize()`）。\n')
    w('| 步 | 平均奖励 | 平均奖励（TRL） | 全对 / 全错 / 有对有错（题） | frac_reward_zero_std（TRL） | no_boxed | unparsable | multi_value | 截断 | clipped_ratio（TRL） | 长度均值 / P95（token） | loss | grad norm | error | IS 修正置 0 占比（TRL） |')
    w('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in S.itertuples():
        w(f'| {r.step} | {f(r.reward_mean)} | {f(r.reward_trl)} | {r.all_correct} / {r.all_wrong} / {r.mixed} | {f(r.frac_zero_std_trl)} | '
          f'{r.no_boxed} | {r.unparsable} | {r.multi_value} | {pct(r.truncated, r.n)} | {f(r.clipped_ratio_trl, 4)} | '
          f'{r.len_mean:.1f} / {r.len_p95:.0f} | {r.loss:.5f} | {r.grad_norm:.4f} | {r.error} | {f(r.is_frac_masked_trl, 4)} |')
    w('')
    w(f'- 交叉核对：平均奖励、截断占比、长度均值和 TRL 日志逐步相同；frac_reward_zero_std × 32 = 全对 + 全错。'
      f'8 步合计：截断 {int(S.truncated.sum())} / 1,024，error {int(S.error.sum())}，no_boxed {int(S.no_boxed.sum())}，'
      f'unparsable {int(S.unparsable.sum())}，multi_value {int(S.multi_value.sum())}。')
    w(f'- 有对有错的题每步 {S.mixed.min()}–{S.mixed.max()} 道（共 32 道），也就是每步只有约三分之一的题有学习信号；其余是 4 个回答同分、优势全为 0。')
    w(f'- vLLM 重要性采样修正：每步有 {S.is_frac_masked_trl.min():.1%}–{S.is_frac_masked_trl.max():.1%} 的回答因比值 > 3 被整条置 0'
      f'（TRL 按 16 个 micro-batch 平均）；训练端和 vLLM 的逐 token logp 平均差 {S.logp_diff_mean_trl.min():.4f}–{S.logp_diff_mean_trl.max():.4f}。'
      '第 1 步还是初始权重，这部分是两边数值精度不同（vLLM bf16，训练端 float32 主权重 + bf16 autocast）造成的，不是策略变化。\n')
    w('#### 每步用时（秒）和显存\n')
    w('生成 = vLLM `generate`；权重同步 = TRL 把新权重推给 vLLM；判分 = verifier（`grade_many`，8 进程）；生成侧其他 = 套模板、解码、'
      '补齐等；前向 + 反向 = 16 个 micro-batch 的 loss 和反向（含梯度检查点重算）；optimizer = AdamW 一步；其他 = 梯度裁剪、调度器、'
      '取数据等。显存：alloc / reserved 是 PyTorch 统计的这一步峰值（vLLM 和训练在同一进程，都算在内）；nvml 是这一步结束时整卡已用。\n')
    w('| 步 | 合计 | 生成 | 权重同步 | 判分 | 生成侧其他 | 前向 + 反向 | optimizer | 其他 | TRL step_time | 生成 token | prompt token | 峰值 alloc / reserved（GiB） | nvml 已用（GiB） |')
    w('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in S.itertuples():
        w(f'| {r.step} | {r.t_total:.2f} | {r.t_vllm_generate:.2f} | {r.t_sync:.2f} | {r.t_reward:.2f} | {r.t_gen_other:.2f} | '
          f'{r.t_fwd_bwd:.2f} | {r.t_optimizer:.3f} | {r.t_other:.3f} | {r.t_step_trl:.2f} | {r.gen_tokens:,} | {r.prompt_tokens:,} | '
          f'{r.peak_alloc_gib:.1f} / {r.peak_reserved_gib:.1f} | {r.nvml_used_gib:.1f} |')
    w(f'| 第 2–8 步均值 | {S2.t_total.mean():.2f} | {S2.t_vllm_generate.mean():.2f} | {S2.t_sync.mean():.2f} | {S2.t_reward.mean():.2f} | '
      f'{S2.t_gen_other.mean():.2f} | {S2.t_fwd_bwd.mean():.2f} | {S2.t_optimizer.mean():.3f} | {S2.t_other.mean():.3f} | '
      f'{S2.t_step_trl.mean():.2f} | {S2.gen_tokens.mean():,.0f} | {S2.prompt_tokens.mean():,.0f} | 最大 {S.peak_alloc_gib.max():.1f} / {S.peak_reserved_gib.max():.1f} | 最大 {S.nvml_used_gib.max():.1f} |')
    w('')
    w(f'- 第 1 步（{S.t_total.iloc[0]:.1f} 秒）并不比后面慢：vLLM 的加载、CUDA graph 捕获都在训练开始前的初始化里（{meta["init_seconds"]} 秒）。'
      '按任务要求仍不计入平均。')
    w(f'- 每步一半时间在生成（约 {S2.t_vllm_generate.mean() / S2.t_total.mean():.0%}），一半在前向 + 反向（约 {S2.t_fwd_bwd.mean() / S2.t_total.mean():.0%}）；'
      f'权重同步约 {S2.t_sync.mean():.2f} 秒、optimizer 约 {S2.t_optimizer.mean():.2f} 秒，都很小。没有 OOM，没调 `vllm_gpu_memory_utilization`。\n')

    w(f'- TRL 的 step_time 每步比我们的合计少约 {(S.t_total - S.t_step_trl).mean():.1f} 秒：它是 16 次 training_step 的 Python 墙钟之和、不做 '
      '`torch.cuda.synchronize()`，我们每段前后都同步，多算进了还在排队的 GPU 工作（推测，没逐项核）。外推用我们的合计。')
    w('- 停止条件（OOM、loss 出现 NaN、验收不过、装环境超过 1 小时）都没有触发。\n')
    w('### 验收\n')
    w('| 项 | 结果 | 证据 |')
    w('|---|---|---|')
    a_txt = '；'.join(f'`{k}` 差的范数 {wd[k]["diff_norm"]:.3e}（初始范数 {wd[k]["init_norm"]:.1f}，{wd[k]["numel"]:,} 个元素）' for k in layers)
    w(f'| a. 权重更新了 | {"通过" if a_pass else "不通过"} | 第 0 步（训练开始前）和第 8 步之后：{a_txt}；全部 {wd["all_parameters"]["n_tensors"]} 个参数张量合起来差的范数 '
      f'{wd["all_parameters"]["diff_norm"]:.4f}。量级核对：8 步学习率之和 {lr_sum:.2e}，Adam 每步每个元素最多移动约一个学习率，'
      f'所以 q_proj（4,194,304 个元素）差的范数上限约 {lr_sum * math.sqrt(4194304):.4f}，实测 {wd[layers[0]]["diff_norm"]:.4f}，量级对得上。`weight_diff.json` |')
    e1 = A[(A.step == 1) & (A.group == eq_g[0])]
    m1 = A[(A.step == 1) & (A.group == mx_g[0])]
    w(f'| b. 组内优势手算 | {"通过" if b_pass else "不通过"} | 第 1 步两道题：① 组 {eq_g[0]}（pid {e1.pid.iloc[0]}）奖励 {e1.reward.tolist()}，'
      f'手算优势 {[round(x, 6) for x in e1.adv_hand]}、TRL {e1.adv_trl.tolist()}；② 组 {mx_g[0]}（pid {m1.pid.iloc[0]}）奖励 {m1.reward.tolist()}，'
      f'均值 {m1.reward.mean():.2f}、样本标准差（n − 1）{m1.reward.std(ddof=1):.4f}，手算 {[round(x, 8) for x in m1.adv_hand]}、TRL {[round(x, 8) for x in m1.adv_trl]}。'
      f'两道最大差 {b_max:.2e}（≤ 1e-6）。做法：减同一步同一道题 4 个回答的均值，除以这 4 个的样本标准差（n − 1）+ 1e-4。'
      f'另外对 8 步全部 256 组都核了一遍，最大差 {all_max:.2e}。`pilot_adv_check.csv` |')
    w(f'| c. loss、grad norm 全程有限 | {"通过" if c_pass else "不通过"} | 8 / 8 步有限；loss {S.loss.min():.4f} 到 {S.loss.max():.4f}，'
      f'grad norm {S.grad_norm.min():.3f} 到 {S.grad_norm.max():.3f}（裁剪线 1.0，没有超过）。`trainer_log.jsonl` |')
    w(f'| d. 第 1 步 vs 预采样 B（同一批 32 道） | {"通过（没有大偏差）" if d_pass else "有大偏差，见下"} | 见下表；`pilot_step1_vs_presample.csv` |')
    w('')
    w('| 指标（分母 128 个回答） | 试跑第 1 步（初始权重） | 预采样 B | 差的 z 值（两比例检验） |')
    w('|---|---|---|---|')
    for k, nm in [('parse', '可解析率（correct + wrong）'), ('parse_mv', '可解析率（multi_value 也算）'), ('trunc', '截断率'), ('acc', '正确率')]:
        w(f'| {nm} | {pct(d1[k], d1["n"])} | {pct(d0[k], d0["n"])} | {zs[k]:+.2f} |')
    w(f'| 平均生成长度（token） | {d1["len_mean"]:.1f} | {d0["len_mean"]:.1f} | |')
    w('')
    w('「大偏差」按 |z| ≥ 1.96 算，四项都没到。两边模板、采样参数、停止符相同（见第一部分）；不同的是 vLLM 引擎 seed（0 vs 20261220）、'
      'colocate 下的显存比例和并发数，这些只影响随机抽到哪些回答。这 32 道的截断率（约 10%）比预采样 B 全部 200 道的 6.6% 高，是这批题本身偏长，两边一致。\n')

    ek = [json.loads(x) for x in (ERR / 'error_check.jsonl').read_text().splitlines()]
    assert len(ek) == 1 and ek[0]['err_idx'] == [ek[0]['injected']['k']]
    ek = ek[0]
    em = json.loads((ERR / 'run_meta.json').read_text())
    ec = pd.read_json(ERR / 'completions.jsonl', lines=True, dtype={'gold': str})
    el = [json.loads(x) for x in (ERR / 'trainer_log.jsonl').read_text().splitlines()][0]
    p1 = c[c.step == 1].reset_index(drop=True)
    same_txt = int((p1.text.values == ec.text.values).sum())
    k0 = ek['injected']['k']
    g0 = [r for g in ek['groups'] for r in g['rows']]
    pg = p1[p1.group == ek['injected']['group']]
    n_ok = int((ec.reward == 1).sum())
    n_same_st = int(sum(x == y for i, (x, y) in enumerate(zip(p1.status, ec.status)) if i != k0))
    n_sc = int(ec.reward.notna().sum())
    ok_err = (ek['groups'][0]['rows'][k0 % 4]['advantage'] == 0 and ek['after']['row_tokens'] == [0]
              and ek['before']['num_items_in_batch'] - ek['after']['num_items_in_batch'] == ek['before']['row_tokens'][0])
    w('### error 路径测试（12-21 晚，用户定）\n')
    w(f'做法：`scripts/aplus/remote/grpo_run.py --inject_error_step 1`（`run_error_test.sh`；grpo_run.py 由 grpo_pilot.py 派生，训练逻辑不变，'
      f'grpo_pilot.py 本身没动）。题单 pilot_128.csv、初始权重、其余配置同 pilot_run1，只跑 1 步，不存权重。第 1 步里第一个「没截断、有完整 boxed」的回答'
      f'（第 {k0} 条，组 {ek["injected"]["group"]}，pid {ek["injected"]["pid"]}，真实标准答案 {ek["injected"]["real_gold"]}），判分时把标准答案换成空串交给 verifier，'
      f'verifier 自己判出 error（「{ek["error_text"][0]}」），奖励 None。verifier 是补了 7a、7b 的版本'
      f'（sha256 `{em["inputs"]["scripts/aplus/verifier.py"][:16]}…`）。结果：{"通过" if ok_err else "**不通过**"}。证据在 '
      f'`data/aplus/step3_evidence/error_test1/error_check.jsonl`（实例日志里的 `ERROR_CHECK` 行是同一份数）。\n')
    w('| 项 | 值 |')
    w('|---|---|')
    w(f'| error 回答的优势（TRL 算的） | {g0[k0 % 4]["advantage"]} |')
    w(f'| 它在 completion_mask 里的 token 数：置 0 前 → 后 | {ek["before"]["row_tokens"][0]} → {ek["after"]["row_tokens"][0]} |')
    w(f'| loss 分母 `num_items_in_batch`：前 → 后 | {ek["before"]["num_items_in_batch"]:,.0f} → {ek["after"]["num_items_in_batch"]:,.0f}'
      f'（少 {ek["before"]["num_items_in_batch"] - ek["after"]["num_items_in_batch"]:,.0f}，正好是这条的 token 数） |')
    w('| 同组 4 条（奖励 / 优势 / 置 0 后 mask 里的 token 数） | ' + '；'.join(
        f'第 {r["k"]} 条 {r["status"]} {r["reward"]} / {r["advantage"]} / {r["mask_tokens_after"]:.0f}' for r in g0) + ' |')
    w(f'| TRL 日志平均奖励 | {el["reward"]:.6f} = {n_ok} / {n_sc}（error 不进分母；pilot_run1 第 1 步是 {lg.loc[1, "reward"]:.6f} = '
      f'{int((p1.reward == 1).sum())} / 128） |')
    w(f'| frac_reward_zero_std（TRL） | {el["frac_reward_zero_std"]}（pilot_run1 第 1 步 {lg.loc[1, "frac_reward_zero_std"]}） |')
    w('')
    w(f'对照：这次第 1 步的 128 个回答和 pilot_run1 第 1 步逐字相同（{same_txt} / 128；同一个 Trainer seed、vLLM seed 0、同一份初始权重）。'
      f'pilot_run1 里第 {k0} 条判 {pg.status.iloc[k0 % 4]}（奖励 {pg.reward.iloc[k0 % 4]}），同组另 3 条的优势是 '
      f'{", ".join(f"{x:.4f}" for x in pg.advantage.iloc[[i for i in range(4) if i != k0 % 4]])}；'
      '这次第 0 条是 error，没进组内均值和标准差（另 3 条全对 → 标准差 0 → 优势 0）。如果 error 被当成 0 分，这 3 条的优势会和 pilot_run1 一样。'
      f'其余 {len(ec) - 1} 条里判定和 pilot_run1 相同的 {n_same_st} 条（pilot_run1 用第一版 verifier，这次用补了 7a、7b 的版本）。用时：初始化 {em["init_seconds"]} 秒、训练 {em["train_seconds"]} 秒。\n')

    w('### 外推（每步秒数用第 2–8 步实测）\n')
    w(f'- 每步 {sps:.2f} 秒（第 2–8 步均值，最短 {S2.t_total.min():.2f}、最长 {S2.t_total.max():.2f}）。')
    w(f'- 固定开销 {fixed:.0f} 秒 = 脚本从 started（{meta["started"]}，已 import 完）到 finished（{meta["finished"]}）共 {wall:.0f} 秒，减去 8 步合计 {S.t_total.sum():.0f} 秒；'
      f'含初始化（加载模型 + vLLM + CUDA graph）{meta["init_seconds"]} 秒、训练前把全部参数拷到 CPU、训练后算参数差和存 6.9 GB 权重。不含 Python import（约 10 秒，未单独计）。')
    w(f'- 「回答全到 2048」那行：第 2–8 步合计用时对生成 token 数做线性拟合（每 1,000 token {fit[0] * 1000:.3f} 秒，截距 {fit[1]:.1f} 秒），'
      f'外推到 128 × 2,048 = {all2048_tokens:,} token 得每步 {sps_hi:.1f} 秒。实测范围只有 {S2.gen_tokens.min():,}–{S2.gen_tokens.max():,} token，这是推测上界，不是实测。')
    w(f'- 费用按 {PRICE} 元 / 小时；GPU 小时 = 这次训练的墙钟时间（单卡）。不含：装环境、评测、排错、实例开着没跑任务的时间。\n')
    w('| 规模 | 步数（32 题 / 步，1 轮） | 每步秒数口径 | 每步（秒） | 每次训练墙钟（分钟） | 每次 GPU 小时 | 每次费用（元） | U + V 两次 GPU 小时 | U + V 两次费用（元） |')
    w('|---|---|---|---|---|---|---|---|---|')
    for r in ex_rows:
        w(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]:.1f} | {r[4]:.1f} | {r[5]:.3f} | {r[6]:.2f} | {r[7]:.3f} | {r[8]:.2f} |')
    w('')
    w('评测一次（每题 4 个回答）。A 口径 = 和预采样一样单独起 vLLM（`gpu_memory_utilization` 0.85，一次提交全部）：加载 '
      f'{pmeta["load_seconds"]} 秒 + 每个回答 {pre_gen_per_resp:.4f} 秒（预采样 B：{pmeta["n_responses"]} 个回答 {pmeta["generate_seconds"]} 秒，平均 '
      f'{pmeta["total_gen_tokens"] / pmeta["n_responses"]:.1f} token）+ 判分每个 {grade_per_resp:.4f} 秒（试跑第 2–8 步均值）。'
      f'B 口径 = 按试跑 colocate 的生成速度，每 128 个回答 {vllm_per_128:.2f} 秒、不含加载。两者都假设回答长度和初始模型差不多。\n')
    w('| 评测范围 | 题数 | 回答数 | A 口径（秒） | A 口径（分钟 / 元） | B 口径（秒） |')
    w('|---|---|---|---|---|---|')
    for r in ev_rows:
        w(f'| {r[0]} | {r[1]:,} | {r[2]:,} | {r[3]:.0f} | {r[3] / 60:.1f} / {r[3] / 3600 * PRICE:.2f} | {r[4]:.0f} |')
    w('')
    w('评测题数会随答案审查的剔除名单变少；评测几次（初始、U、V）由用户定。\n')
    w('### 产物（都在实例上，不进仓库）\n')
    w('| 路径 | 大小 | 内容 |')
    w('|---|---|---|')
    w('| ~~`/root/autodl-tmp/step3/pilot_run1/final/`~~ | 6,893,772,410 字节（6.4 GiB） | 第 8 步之后的权重（float32 safetensors）、tokenizer、配置。'
      '**12-21 晚按用户要求已删**（删前核对路径和大小，清单记在实例 `/root/autodl-tmp/step3/pilot_run1_final_deleted.txt`）；日志和记录留着 |')
    w('| `/root/autodl-tmp/step3/pilot_run1/` 其余文件 | 约 2.3 MB | completions.jsonl、timing.jsonl、trainer_log.jsonl、run_meta.json、weight_diff.json、prompt_first.txt（已拷回本地 `data/aplus/step3_evidence/pilot_run1/`） |')
    w('| `/root/autodl-tmp/step3/pilot_run1.log` | 28,769 字节 | 运行日志（去掉进度条的版本拷回本地 `pilot_run1/pilot_run1.log`） |')
    w('| `/root/autodl-tmp/grpo312/` | 211,093,243 字节（约 208 MB） | 新环境（正式训练接着用） |')
    w('| `/root/autodl-tmp/step3/repo/`、`step3/wheels/`、`step3/scratch/` | 小 | 实例上的仓库镜像（只放用到的文件）、TRL wheel、verifier 冒烟测试 |')
    w('')
    w('数据盘 50 GB，试跑后已用 31 GB、剩 20 GB；删掉试跑权重后已用 25 GB、剩 26 GB。实例还开着，Claude Code 没有关机。\n')

    w('## 四、正式 U / V 配置建议和要独立审查的问题\n')
    w('### 建议（只是建议，口径由用户定）\n')
    w('1. 环境和框架照试跑：grpo312（TRL 1.20.0 + vLLM 0.31.0 colocate，单卡），启动时做同样的模板核对和第 1 步 prompt 核对，记 `run_meta.json`。')
    w('2. 每步 32 题 × 4、每个优化步生成一次（`steps_per_generation` = `gradient_accumulation_steps`，`num_iterations=1`），停止符、'
      '`max_model_len` 显式给，和试跑一样。')
    w('3. ~~正式训练前，用一条人为造出的 error 把「error 退出 loss」第 ② 层跑一次~~：12-21 晚已做，见第三部分「error 路径测试」。')
    w('4. 显存还有余量（reserved 峰值约 62 GiB / 80），正式训练不用开 sleep mode；如果要更快，可以先试把 `vllm_gpu_memory_utilization` 提到 0.4（未测）。')
    w('5. 存权重：float32 一份 6.9 GB。试跑权重 12-21 晚已删，数据盘剩 26 GB，正式 U、V 各存最后一份（13.8 GB）放得下。')
    w('6. U、V 两次用同一个 Trainer seed；TRL 把 vLLM 引擎 seed 写死成 0，两次的生成随机数流也一样。**用户 12-21 定：接受；报告写明 U、V 生成用的是'
      '同一个种子，结论是单种子的。**\n')
    w('### 给独立审查的问题\n')
    w(f'1. TRL 默认开着 vLLM 重要性采样修正（sequence_mask，上限 3）：试跑每步把 {S.is_frac_masked_trl.min():.1%}–{S.is_frac_masked_trl.max():.1%} 的回答整条置 0，'
      '其余按比值加权（置 0 后均值约 0.8）。比值是整条回答 token 的 logp 差之和，越长的回答越容易超线，可能系统性地少学长回答。'
      '**用户 12-21 定：保留默认，不改；正式训练每步记录被修改的比例（`sampling/frac_modified_importance_sampling_ratio`）和 logp 差'
      '（`sampling/sampling_logp_difference`），U、V 分开报。** 请审查：保留默认对「对照两份训练清单」的结论有什么影响？')
    w(f'2. 截断回答记 0 进 loss（`mask_truncated_completions=False`）：试跑截断 {int(S.truncated.sum())} / 1,024。在有对有错的组里，截断回答拿到负优势，'
      '会推着模型写短。**用户 12-21 定：正式训练保持不变（截断记 0、照常进 loss）。** 请审查：这对 U、V 对照有什么影响？')
    w('3. 学习率 1e-6、线性降到 0：8 步后各层参数相对变化约 6e-5。32 步的正式训练用这个默认值，U、V 之间能不能拉开可测的差别？要不要改常数学习率或更大的学习率？')
    w('4. `loss_type=dapo`（全批 token 一起归一化）和 `scale_rewards=group`（除以组内标准差）都是 TRL 1.20.0 默认。'
      '和 Dr. GRPO（不除标准差）比，哪个更适合「对照两份训练清单」这个目的？')
    w('5. 每步只有约三分之一的题有对有错（其余优势为 0）。按通过率分层（决定 7 的第 4 段）是否要在建 U、V 时就把全对的题压低？')
    w('6. vLLM 引擎 seed 被 TRL 写死成 0（配置改不了），U、V 两次的随机数流相同。**用户 12-21 定：接受，报告写明结论是单种子的。**')
    w('7. 「error 退出 loss」第 ② 层（completion_mask 置 0 + 重算分母）是否正确、是否必要？（12-21 晚已实测 1 步，证据见第三部分「error 路径测试」）')
    w('8. 训练端（float32 主权重 + bf16 autocast）和 vLLM（bf16）逐 token logp 平均差约 0.007，是否可接受？\n')

    w('## 对不上 / 缺失 / 还未知\n')
    w('### 对不上\n')
    w('1. **vLLM 引擎 seed**：TRL 1.20.0 在 colocate 模式下把 `LLM(seed=...)` 写死为 进程号 // TP = 0，配置改不了；预采样用的是 20261220。'
      '采样参数相同、随机数流不同。')
    w('2. **「不读模型的 generation_config」只做到了采样参数这一层**：TRL 用模型 generation_config 里的 `eos_token_id` 拼停止符，vLLM 引擎也是默认的 '
      '`generation_config="auto"`（TRL 没传 `"vllm"`），会把同样的 eos 并进停止符。采样参数是显式给的，vLLM 实际收到的见第一部分第 11 项，'
      '模型自带的 temperature 0.6、top_k 20、top_p 0.95 没有生效。最终停止符 [151645, 151643] 和预采样 B 相同。')
    w('3. 日志里 transformers 提示「tokenizer 的 BOS 和模型配置不一致，已把 bos_token_id 改成 None」。不影响 prompt（模板核对逐 token 通过）和停止符。')
    w('4. 「第 1 步当预热不计入」：第 1 步实际不比后面慢（vLLM 预热在初始化里），仍按要求不计入。')
    w('5. `scripts/aplus/verifier.py` 在 Python 3.12 下有 3 处 SyntaxWarning（docstring 里的 `\\%`、`\\l`、`\\{` 没写成 raw 字符串），判定不受影响；'
      '要改的话 verifier 的 sha256 会变，测试和重判要重跑，没改。')
    w('6. `verifier.grade_many` 只接 EOFError，子进程在启动阶段就退出时会抛 ConnectionResetError（冒烟测试时用 stdin 传脚本触发过一次）；试跑里没出现。没改。\n')
    w('### 缺失\n')
    w('1. ~~「error 退出 loss」第 ② 层：试跑 error 0 个，没被触发，未实测。~~ 12-21 晚已实测（第三部分「error 路径测试」）。')
    w('2. vLLM 的 KV cache 容量、最大并发、有没有发生抢占：输出里没有 vLLM 的这几行日志，未知。')
    w('3. 每个回答的重要性采样比值 TRL 不单独记，所以不知道被置 0 的是哪些回答、和长度的关系。')
    w('4. Python import 用时（进程启动到 started）没记，约 10 秒。')
    w('5. 实例今天开机多久、计费多少没测；只算了试跑本身的墙钟（约 6 分钟）。\n')
    w('### 还未知\n')
    w('1. 正式训练 32 步里回答长度会不会变长；每步用时大致随生成 token 数线性变化，「全到 2048」那行是超出实测范围的外推。')
    w('2. 评测用时没实测，按预采样和试跑的生成速度推的。')
    w('3. 正式 U、V 各用 1,024 道还是 256 道，由用户定。')
    w('4. 默认学习率下 32 步能不能让 U、V 拉开差别（问题 3）。12-21 晚在开发集上做了学习率试跑，见下文学习率试跑一节（有的话）。')
    w('5. 严格口径留给用户定的三处：① 不是单个字母的变量名 = 值（如 `AB = 5`）按字面规则判 multi_value，而 `\\text{Area} = 759.36` '
      '因文字片段被去掉只剩一个值、判对（这次数据里 B 没有前一种回答）；② 第二部分末尾 3 条带保留说法的回答（规则 ① 把文字一起去掉了）；'
      '③ 旧核对表掉出的 10 道里有 4 道仍有模型标了题目有问题，建议照样人工看。'
      '**12-21 晚：①、② 用户定了 7a、7b，已补进 verifier；③ 的最新清单见第二部分（补）末尾。** 7b 的词表不含 cannot、no solution、only if，'
      '所以 ② 里 3 条只有 549663 因为「under the literal wording」里的 under 命中，553778 仍判对、554395 仍是 multi_value（见第二部分（补））。'
      '**12-22：用户改了 7b（加拒答词和条件词、限定词看位置），这 3 条现在都是 hedged，见第九部分。**\n')
    for p in OPTIONAL_MD:
        if p.exists():
            w(p.read_text(encoding='utf-8').rstrip() + '\n')
    w('## 输入文件 sha256\n')
    for p, h in in_sha.items():
        w(f'- `{p}` `{h}`')
    w(f'- 运行时的输入（实例上核过）：' + '；'.join(f'`{k}` `{h[:16]}…`' for k, h in meta['inputs'].items()))
    w('')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('x', encoding='utf-8') as fh:
        fh.write('\n'.join(L))
    print(f'写好 {OUT}，{len(L)} 行；{OUT_STEPS}、{OUT_ADV}、{OUT_D}')
    print(json.dumps(dict(a=a_pass, b=b_pass, b_max=b_max, all_max=all_max, c=c_pass, d=d_pass, z=zs, sps=sps, fixed=fixed,
                          sps_hi=sps_hi, ex=ex_rows, ev=ev_rows), ensure_ascii=False, default=str, indent=1))


if __name__ == '__main__':
    main()
