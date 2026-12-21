"""
A+ 第 3 步「96 步诊断试跑」的汇总和判定（Claude Code 写，12-22）。只读证据文件，生成 step3_pilot_report.md 的第八部分。
设置和判定规则由用户 12-21 定（约 23:57 定 1e-6 常数学习率、96 步；其余照 GPT 12-21 的建议），在开跑之前原样写进这里和
docs/PROJECT_STATE.md 决定 18，并本地提交（预注册），跑完不改。下面是原文：

### 设置
- 起点：B 的初始权重（Qwen/Qwen3-1.7B，revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e，enable_thinking=False）。
- 训练题单：data/aplus/lrpilot_1024.csv（sha256 3116cff8…，先核 sha256），3 遍（num_train_epochs=3）= 96 步，每步 32 道 × 4，
  每步重新生成。
- 学习率 1e-6，lr_scheduler_type="constant"，warmup 0。启动时核 run_meta.json 里的调度确实是常数，并在第 1、48、96 步的日志里
  确认学习率都是 1e-6，不是就停。
- 其余全部和学习率试跑一样：dapo、scale_rewards=group、β = 0、vLLM 重要性采样修正保持默认并每步记录、截断记 0 进 loss、
  bf16 + float32 主权重、梯度检查点、max_completion_length 2048、temperature 1.0 / top_p 1.0 / top_k 0、停止符 [151645, 151643]、
  Trainer seed 20261222、模板核对和第 1 步 prompt 核对。
- 只存第 96 步一份权重，不存中间 checkpoint，不评中间步（96 步是唯一观察点）。

### 评测（初始模型和第 96 步各评一次）
- 开发集：data/aplus/dev_eval_80.csv（80 道，sha256 50bdf39a…），每题 4 个回答，3 个评测种子 20261220、20261221、20261222，
  两个模型用同样的 3 个种子。采样参数同学习率试跑的评测。初始模型种子 20261220 那次如果和学习率试跑的 180 / 320 不一样，
  照实记下（说明 vLLM 不是逐位可复现），不影响判定。
- 训练题：从 lrpilot_1024.csv 按 pid 排序后用 random.Random(20261225).sample 固定抽 128 道，题单存下来、算 sha256；
  每题 4 个回答，同样 3 个种子。
- 每个模型报：正确率、可解析率（correct + wrong）、截断率、平均长度、error 数；分母写清楚。
- 配对：每道题把 3 个种子 × 4 个回答合成「12 次里答对几次」，算 第 96 步 − 初始 的均值。开发集报按 80 道算的标准误和
  按 40 个题组聚类的标准误；训练题 128 道各自一个题组，按 128 道算。

### 判定规则（跑之前定，跑完不改）
- 稳定（全部满足）：① loss、grad norm 没有 NaN / inf；② grad norm 最大值 ≤ 前 4 步中位数的 10 倍；③ 每步平均长度相对
  第 1 步的变化 ≤ 50%（和学习率试跑同一条，照算照报）；④ 开发集可解析率（3 个种子合起来 960 个回答）比初始掉不到 5 个点；
  ⑤ 开发集截断率比初始高不到 5 个点。
- 开发集涨：配对差的均值 > 2 × 聚类标准误（40 个题组）。
- 训练题涨：配对差的均值 > 2 × 标准误（128 道）。
- 结果对应哪一行，汇报里只写这一行，不要自己往下做：
  | 结果 | 下一步（用户定） |
  | 稳定，开发集涨 | 可以按这个配置推进 U、V |
  | 稳定，训练题涨、开发集不涨 | 查泛化和重复训练的影响 |
  | 稳定，两边都不涨 | 转向按通过率分层，提高训练信号密度 |
  | 不稳定 | 停，查奖励和长度的关系 |
  | 其他组合 | 如实报告 |

### 实现时的口径（Claude Code 定，开跑前写好）
- 可解析 = status ∈ {correct, wrong}；截断 = 最后一个 token 不是停止符；正确 = score = 1；平均长度 = 生成 token 数均值。
- 配对：一道题在某个模型的 12 个回答里只要有 error，这道题不进配对（题数照实写）；差 = k96 − k初始（k 是 12 次里答对几次）。
- 标准误 = 差的样本标准差（n − 1）/ √题数；聚类标准误 = 先在题组内对差取平均，再按题组算样本标准差 / √题组数。
- ③ 按第 2–96 步每一步算 |第 s 步平均长度 / 第 1 步 − 1|，取最大值；平均长度用 TRL 日志的 completions/mean_length。
- ②「前 4 步中位数」= 第 1–4 步 grad_norm 的中位数；最大值取全部 96 步。
- ④ 掉的点数 = 初始可解析率 − 第 96 步可解析率（百分点）；⑤ 高的点数 = 第 96 步截断率 − 初始截断率；都要 < 5 才算满足。
- 训练没跑满 96 步（没有 NaN、是别的原因）或评测不全：①–③ 能算的照算；已经判出不稳定就落「不稳定」，否则落「其他组合」。

输入：data/aplus/step3_evidence/diag96/（实例 /root/autodl-tmp/step3/diag96/ 拷回，不含权重）、
  data/aplus/step3_evidence/lrpilot/eval_init/completions.jsonl（复现核对）、data/aplus/dev_eval_80.csv、
  data/aplus/diag96_train128.csv、data/aplus/diag96_train128_manifest.json
输出（已存在就拒绝写）：
  data/aplus/step3_evidence/diag96/diag96_steps.csv     每步一行
  data/aplus/step3_evidence/diag96/diag96_paired.csv    每题一行：set, pid, family_id, k_init, k_96, diff
  data/aplus/step3_sections/diag96.md                   第八部分（step3_report.py 整段放进报告）
用法（仓库根目录）：python scripts/aplus/diag96_report.py [--prereg 提交号]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

EV = Path('data/aplus/step3_evidence/diag96')
LR_INIT = Path('data/aplus/step3_evidence/lrpilot/eval_init/completions.jsonl')
DEV = Path('data/aplus/dev_eval_80.csv')
T128 = Path('data/aplus/diag96_train128.csv')
T128_MAN = Path('data/aplus/diag96_train128_manifest.json')
OUT_STEPS = EV / 'diag96_steps.csv'
OUT_PAIR = EV / 'diag96_paired.csv'
OUT_MD = Path('data/aplus/step3_sections/diag96.md')
SEEDS = [20261220, 20261221, 20261222]
PRICE = 5.59
LR = 1e-6
ROWS = {'s_dev': ('稳定，开发集涨', '可以按这个配置推进 U、V'),
        's_train': ('稳定，训练题涨、开发集不涨', '查泛化和重复训练的影响'),
        's_none': ('稳定，两边都不涨', '转向按通过率分层，提高训练信号密度'),
        'unstable': ('不稳定', '停，查奖励和长度的关系'),
        'other': ('其他组合', '如实报告')}


def pct(a, b):
    return f'{a:,} / {b:,} = {a / b:.1%}' if b else f'{a} / 0'


def load_eval(tag):
    """tag = init / 96 → {seed: (dev DataFrame, train DataFrame, meta)}，缺的种子不在里面"""
    out = {}
    for s in SEEDS:
        d = EV / f'eval_{tag}_s{s}'
        if (d / 'eval_meta.json').exists() and (d / 'completions_train128.jsonl').exists():
            out[s] = (pd.read_json(d / 'completions.jsonl', lines=True), pd.read_json(d / 'completions_train128.jsonl', lines=True),
                      json.loads((d / 'eval_meta.json').read_text()))
    return out


def stats(d):
    n = len(d)
    st = d['status'].value_counts()
    return dict(n=n, correct=int((d['score'] == 1).sum()), parse=int(d['status'].isin(['correct', 'wrong']).sum()),
                trunc=int(d['truncated'].sum()), len_mean=float(d['n_tokens'].mean()), error=int(st.get('error', 0)),
                multi=int(st.get('multi_value', 0)), hedged=int(st.get('hedged', 0)), no_boxed=int(st.get('no_boxed', 0)),
                unparsable=int(st.get('unparsable', 0)))


def k12(frames):
    """几个种子的回答合起来：每题答对次数；有 error 的题记 None"""
    d = pd.concat(frames, ignore_index=True)
    return {pid: (None if (s['status'] == 'error').any() else int((s['score'] == 1).sum())) for pid, s in d.groupby('pid')}, \
        d.groupby('pid').size().to_dict()


def paired(ki, k9, fam):
    ok = [p for p in sorted(fam) if ki.get(p) is not None and k9.get(p) is not None]
    df = pd.DataFrame(dict(pid=ok, family_id=[fam[p] for p in ok], k_init=[ki[p] for p in ok], k_96=[k9[p] for p in ok]))
    df['diff'] = df['k_96'] - df['k_init']
    n = len(df)
    mean = df['diff'].mean()
    se = df['diff'].std(ddof=1) / math.sqrt(n) if n > 1 else float('nan')
    fm = df.groupby('family_id')['diff'].mean()
    se_f = fm.std(ddof=1) / math.sqrt(len(fm)) if len(fm) > 1 else float('nan')
    return df, dict(n=n, n_fam=len(fm), mean=mean, se=se, se_fam=se_f, up=int((df['diff'] > 0).sum()),
                    down=int((df['diff'] < 0).sum()), same=int((df['diff'] == 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prereg', default='（未给）', help='预注册提交号')
    args = ap.parse_args()
    if not EV.is_dir():
        sys.exit(f'没有 {EV}（实例上的输出还没拷回）')
    for p in (OUT_STEPS, OUT_PAIR, OUT_MD):
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    done = (EV / 'DONE').read_text().split('\n') if (EV / 'DONE').exists() else ['（没有 DONE）']
    stages = pd.read_csv(EV / 'stages.tsv', sep='\t') if (EV / 'stages.tsv').exists() else pd.DataFrame()
    runlog = (EV / 'run_diag96.log').read_text(errors='replace') if (EV / 'run_diag96.log').exists() else ''
    dev_fam = dict(pd.read_csv(DEV)[['pid', 'family_id']].values)
    t_fam = dict(pd.read_csv(T128)[['pid', 'family_id']].values)
    tman = json.loads(T128_MAN.read_text())

    # ---------- 训练 ----------
    T = EV / 'train96'
    meta = json.loads((T / 'run_meta.json').read_text()) if (T / 'run_meta.json').exists() else \
        (json.loads((T / 'run_meta_start.json').read_text()) if (T / 'run_meta_start.json').exists() else None)
    lg = pd.read_json(T / 'trainer_log.jsonl', lines=True) if (T / 'trainer_log.jsonl').exists() else pd.DataFrame()
    if len(lg) and 'train_runtime' in lg:   # 去掉 TRL 最后那行汇总（有 train_runtime）；loss 是 NaN 的步要留着给 ① 判
        lg = lg[lg['train_runtime'].isna()]
    tim = pd.read_json(T / 'timing.jsonl', lines=True) if (T / 'timing.jsonl').exists() else pd.DataFrame()
    rows = []
    for r in lg.to_dict('records'):
        t = tim[tim['step'] == r['step']] if len(tim) else []
        rows.append(dict(step=int(r['step']), learning_rate=r['learning_rate'], reward=r['reward'],
                         mixed_frac=1 - r['frac_reward_zero_std'], mean_length=r['completions/mean_length'],
                         clipped_ratio=r['completions/clipped_ratio'], entropy=r['entropy'], grad_norm=r['grad_norm'],
                         loss=r['loss'], is_frac_modified=r['sampling/frac_modified_importance_sampling_ratio'],
                         logp_diff_mean=r['sampling/sampling_logp_difference/mean'],
                         step_seconds=float(t['total'].iloc[0]) if len(t) else float('nan')))
    steps = pd.DataFrame(rows)
    steps.to_csv(OUT_STEPS, index=False, mode='x')
    n_steps = len(steps)

    # ---------- 评测 ----------
    E0, E9 = load_eval('init'), load_eval('96')
    res = {}
    for tag, E in (('init', E0), ('96', E9)):
        for s, (dv, tr, _) in E.items():
            assert len(dv) == 320 and set(dv['pid']) == set(dev_fam) and len(tr) == 512 and set(tr['pid']) == set(t_fam)
            res[(tag, s, 'dev')] = stats(dv)
            res[(tag, s, 'train')] = stats(tr)
        if len(E) == 3:
            res[(tag, 'all', 'dev')] = stats(pd.concat([E[s][0] for s in SEEDS]))
            res[(tag, 'all', 'train')] = stats(pd.concat([E[s][1] for s in SEEDS]))
    have_all = len(E0) == 3 and len(E9) == 3
    pr, pdf = {}, []
    if have_all:
        for name, idx, fam in (('dev', 0, dev_fam), ('train', 1, t_fam)):
            ki, ni = k12([E0[s][idx] for s in SEEDS])
            k9, n9 = k12([E9[s][idx] for s in SEEDS])
            assert set(ni.values()) == {12} and set(n9.values()) == {12}
            df, st = paired(ki, k9, fam)
            pr[name] = st
            pdf.append(df.assign(set=name))
    (pd.concat(pdf, ignore_index=True)[['set', 'pid', 'family_id', 'k_init', 'k_96', 'diff']] if pdf else
     pd.DataFrame(columns=['set', 'pid', 'family_id', 'k_init', 'k_96', 'diff'])).to_csv(OUT_PAIR, index=False, mode='x')

    # ---------- 复现核对：初始模型种子 20261220 的开发集 vs 学习率试跑 ----------
    rep = None
    if 20261220 in E0 and LR_INIT.exists():
        a = pd.read_json(LR_INIT, lines=True).sort_values(['pid', 'sample']).reset_index(drop=True)
        b = E0[20261220][0].sort_values(['pid', 'sample']).reset_index(drop=True)
        rep = dict(lr_correct=int((a['score'] == 1).sum()), now_correct=int((b['score'] == 1).sum()),
                   same_text=int((a['text'].values == b['text'].values).sum()), n=len(a))

    # ---------- 判定 ----------
    c = {}
    if n_steps:
        fin = all(math.isfinite(x) for x in list(steps['loss']) + list(steps['grad_norm']))
        med4 = float(steps[steps['step'] <= 4]['grad_norm'].median())
        gmax = float(steps['grad_norm'].max())
        len1 = float(steps[steps['step'] == 1]['mean_length'].iloc[0])
        lch = (steps['mean_length'] / len1 - 1).abs()
        c['1'] = (fin, f'loss、grad norm 全部有限：{"是" if fin else "否"}（{n_steps} 步）')
        c['2'] = (gmax <= 10 * med4, f'grad norm 最大 {gmax:.4f}，前 4 步中位数 {med4:.4f}，{gmax / med4:.2f} 倍（上限 10 倍）')
        c['3'] = (float(lch.max()) <= 0.5, f'平均长度相对第 1 步（{len1:.1f}）最大变化 {lch.max():.1%}，在第 {int(steps.loc[lch.idxmax(), "step"])} 步（上限 50%）')
    if ('init', 'all', 'dev') in res and ('96', 'all', 'dev') in res:
        a0, a9 = res[('init', 'all', 'dev')], res[('96', 'all', 'dev')]
        dp = (a0['parse'] / a0['n'] - a9['parse'] / a9['n']) * 100
        dt = (a9['trunc'] / a9['n'] - a0['trunc'] / a0['n']) * 100
        c['4'] = (dp < 5, f'开发集可解析率 初始 {a0["parse"] / a0["n"]:.1%} → 第 96 步 {a9["parse"] / a9["n"]:.1%}（第 96 步 − 初始 = {-dp:+.1f} 个点；要求掉得 < 5 个点）')
        c['5'] = (dt < 5, f'开发集截断率 初始 {a0["trunc"] / a0["n"]:.1%} → 第 96 步 {a9["trunc"] / a9["n"]:.1%}（第 96 步 − 初始 = {dt:+.1f} 个点；要求高得 < 5 个点）')
    full = n_steps == 96 and meta is not None and meta.get('global_step') == 96 and not meta.get('stop_reason')
    any_false = any(not v[0] for v in c.values())
    all_known = all(k in c for k in '12345')
    if any_false:
        row = 'unstable'
    elif not (full and all_known and have_all):
        row = 'other'
    else:
        dev_up = pr['dev']['mean'] > 2 * pr['dev']['se_fam']
        tr_up = pr['train']['mean'] > 2 * pr['train']['se']
        row = 's_dev' if dev_up else ('s_train' if tr_up else 's_none')

    # ---------- 写 ----------
    src_txt = '、'.join(f'{k} {v}' for k, v in tman['sources'].items())
    L = ['## 八、96 步诊断试跑（12-22 凌晨；设置和判定规则用户 12-21 定）', '',
         f'代码由 Claude Code 写：`scripts/aplus/diag96_lists.py`（训练题评测题单）、`scripts/aplus/remote/grpo_run.py`（训练）、'
         '`scripts/aplus/remote/lr_eval.py`（评测）、`scripts/aplus/remote/run_diag96.sh`（实例上的总脚本：看门狗、顺序、2.5 小时预算、'
         '删权重、DONE、关机）、`scripts/aplus/diag96_report.py`（本节）。**设置和判定规则在开跑前原样写进 docs/PROJECT_STATE.md 决定 18 和 '
         f'diag96_report.py 文件开头，本地提交 `{args.prereg}`（预注册），跑完没改。** verifier 没改（sha256 `592ffbd2…`，和学习率试跑同一份；'
         '7b 的漏洞 12-22 白天定规则再补）。只用开发集和训练题，没碰测试集。', '',
         f'运行结果：DONE 里的状态 `{done[0]}`（{done[1] if len(done) > 1 else ""}）。', '']
    L += ['### 设置', '',
          '- 起点：B 的初始权重（Qwen/Qwen3-1.7B，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，enable_thinking=False）。',
          '- 训练：`data/aplus/lrpilot_1024.csv`（sha256 `3116cff8…`），3 遍 = 96 步，每步 32 道 × 4、每步重新生成；学习率 1e-6 常数、warmup 0；'
          '其余和学习率试跑一样（dapo、scale_rewards=group、β = 0、vLLM 重要性采样修正默认、截断记 0 进 loss、bf16 + float32 主权重、梯度检查点、'
          'max_completion_length 2048、temperature 1.0 / top_p 1.0 / top_k 0、停止符 [151645, 151643]、Trainer seed 20261222、vLLM 引擎 seed 0）。'
          '只存第 96 步权重；' + ('3 次评测都完成后已删（见用时和费用里的日志行）。' if 'DELETED ' in runlog else
                               '**没有删**（见用时和费用里的日志行）。'),
          f'- 评测：开发集 `data/aplus/dev_eval_80.csv`（80 道 / 40 个题组，sha256 `50bdf39a…`）和训练题 `data/aplus/diag96_train128.csv`'
          f'（{tman["n"]} 道 / {tman["n"]} 个题组，sha256 `{tman["output_sha256"]}`，从 lrpilot_1024.csv 按 pid 排序后 '
          f'`random.Random({tman["seed"]}).sample`；来源 {src_txt}）。每题 4 个回答，评测种子 20261220、20261221、20261222，'
          '两个模型同样 3 个种子；采样参数同学习率试跑的评测（vLLM bf16、不读模型自带的 generation_config）；每个种子一个 vLLM 进程，'
          '先生成开发集、再生成训练题。', '']
    L += ['### 启动核对（`train96/run_meta.json`）', '']
    if meta:
        tc = meta.get('template_check', {})
        eff = meta.get('effective_config', {})
        lsc = meta.get('lr_schedule_check', {})
        pc = meta.get('step1_prompt_check') or {}
        lr_at = {s: steps.loc[steps['step'] == s, 'learning_rate'].iloc[0] for s in (1, 48, 96) if s in set(steps['step'])}
        all_lr = bool(len(steps)) and bool((steps['learning_rate'] == LR).all())
        L += [f'- 模板核对：{"全部通过" if tc and all(v for v in tc.values() if isinstance(v, bool)) else "**没通过或缺**"}；'
              f'第 1 步送进 vLLM 的 prompt：{pc.get("n_match_some_pilot_prompt")} / {pc.get("n")} 和题单渲染结果相同。',
              f'- 生效配置：`lr_scheduler_type={eff.get("lr_scheduler_type")}`、`warmup_steps={eff.get("warmup_steps")}`、'
              f'`learning_rate={eff.get("learning_rate")}`、`num_train_epochs={eff.get("num_train_epochs")}`；Trainer 算出的 max_steps {meta.get("max_steps")}。',
              f'- 开训时按调度器逐步算的学习率（第 0–{(lsc.get("n_steps") or 0) - 1} 步）：类 {lsc.get("scheduler_class")}，最小 {lsc.get("lr_min")}、'
              f'最大 {lsc.get("lr_max")}，全部等于 1e-6：{lsc.get("all_equal_lr")}。',
              f'- 日志里的学习率：第 1 步 {lr_at.get(1)}、第 48 步 {lr_at.get(48)}、第 96 步 {lr_at.get(96)}；{n_steps} 步全部等于 1e-6：{all_lr}。',
              f'- 停止原因：{meta.get("stop_reason") or "无"}；跑到第 {meta.get("global_step")} 步。verifier sha256 '
              f'`{meta["inputs"]["scripts/aplus/verifier.py"][:16]}…`；grpo_run.py sha256 `{meta.get("script_sha256", "")[:16]}…`。', '']
    else:
        L += ['- 没有 run_meta.json，训练可能没开始。', '']

    if n_steps:
        L += ['### 每步日志（TRL；每步 32 道、128 个回答；3 遍里每道题会见 3 次）', '',
              '| 步 | 学习率 | 平均奖励 | 有对有错占比 | 平均长度 | 截断占比 | 熵 | grad norm | loss | IS 修改比例 | logp 差 | 用时（秒） |',
              '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in steps.itertuples():
            L.append(f'| {r.step} | {r.learning_rate:.3g} | {r.reward:.3f} | {r.mixed_frac:.3f} | {r.mean_length:.1f} | {r.clipped_ratio:.3f} | '
                     f'{r.entropy:.4f} | {r.grad_norm:.4f} | {r.loss:.4f} | {r.is_frac_modified:.4f} | {r.logp_diff_mean:.4f} | {r.step_seconds:.1f} |')
        a, b = steps[steps['step'] <= 8], steps[steps['step'] >= 89]
        L += ['', '汇总（第 1–8 步均值 → 第 89–96 步均值）：', '',
              '| 指标 | 第 1–8 步 | 第 89–96 步 |', '|---|---:|---:|']
        for k, lab, fmt in [('reward', '平均奖励', '.3f'), ('mean_length', '平均长度（token）', '.1f'), ('entropy', '熵', '.4f'),
                            ('is_frac_modified', 'IS 修改比例', '.4f'), ('mixed_frac', '有对有错占比', '.3f'),
                            ('clipped_ratio', '截断占比', '.3f'), ('grad_norm', 'grad norm', '.4f')]:
            L.append(f'| {lab} | {format(a[k].mean(), fmt) if len(a) else "—"} | {format(b[k].mean(), fmt) if len(b) else "—"} |')
        L += ['', '按遍看（每遍 32 步，同一批 1,024 道题）：', '', '| 遍 | 步 | 平均奖励 | 平均长度 | 熵 | IS 修改比例 |', '|---|---|---:|---:|---:|---:|']
        for e in range(3):
            x = steps[(steps['step'] > 32 * e) & (steps['step'] <= 32 * (e + 1))]
            if len(x):
                L.append(f'| 第 {e + 1} 遍 | {32 * e + 1}–{32 * (e + 1)} | {x.reward.mean():.3f} | {x.mean_length.mean():.1f} | {x.entropy.mean():.4f} | '
                         f'{x.is_frac_modified.mean():.4f} |')
        L.append('')
        L.append('每步是不同的 32 道题，题目难度本身会让这些数上下跳。')
        L.append('')
        if (T / 'weight_diff.json').exists():
            wd = json.loads((T / 'weight_diff.json').read_text())
            L += ['参数变化（第 96 步 − 初始）：' + '；'.join(f'`{k}` 差的范数 / 初始范数 = {v["diff_norm"] / v["init_norm"]:.2e}'
                                               for k, v in wd.items() if 'init_norm' in v) +
                  f'；全部参数差的范数 {wd["all_parameters"]["diff_norm"]:.4f}。', '']

    for name, lab, denom in (('dev', '开发集（80 道 × 4 = 每个种子 320 个回答，3 个种子合起来 960）', 320),
                             ('train', '训练题（128 道 × 4 = 每个种子 512 个回答，3 个种子合起来 1,536）', 512)):
        L += [f'### {lab}', '', '| 模型 | 种子 | 正确率 | 可解析率（correct + wrong） | 截断率 | 平均长度（token） | error | multi_value / hedged |',
              '|---|---|---|---|---|---:|---:|---|']
        for tag, tl in (('init', '初始模型'), ('96', '第 96 步')):
            for s in SEEDS + ['all']:
                k = (tag, s, name)
                if k in res:
                    e = res[k]
                    L.append(f'| {tl} | {"3 个合起来" if s == "all" else s} | {pct(e["correct"], e["n"])} | {pct(e["parse"], e["n"])} | '
                             f'{pct(e["trunc"], e["n"])} | {e["len_mean"]:.1f} | {e["error"]} | {e["multi"]} / {e["hedged"]} |')
                elif s != 'all':
                    L.append(f'| {tl} | {s} | 缺 | | | | | |')
        L.append('')
    if rep:
        L += [f'复现核对：初始模型、种子 20261220 的开发集答对 {rep["now_correct"]} / 320，学习率试跑同一设置是 {rep["lr_correct"]} / 320；'
              f'320 个回答里逐字相同的 {rep["same_text"]} 个。' + ('（不一样，说明 vLLM 在这里不是逐位可复现；不影响判定。）'
                                                                if rep['same_text'] != rep['n'] or rep['now_correct'] != rep['lr_correct'] else ''), '']
    L += ['### 按题配对（第 96 步 − 初始；每题 3 个种子 × 4 = 12 次里答对几次）', '']
    if pr:
        L += ['| 题 | 题数 | 差的均值（次 / 12） | 标准误（按题） | 聚类标准误（按题组） | 折合正确率（百分点） | 变好 / 变差 / 不变（题） |',
              '|---|---:|---:|---:|---:|---:|---|']
        for name, lab in (('dev', '开发集'), ('train', '训练题')):
            p = pr[name]
            sef = f'{p["se_fam"]:.3f}（{p["n_fam"]} 个题组）' if name == 'dev' else f'—（{p["n_fam"]} 个题组，各一道，同按题）'
            L.append(f'| {lab} | {p["n"]} | {p["mean"]:+.3f} | {p["se"]:.3f} | {sef} | {p["mean"] / 12 * 100:+.1f} | '
                     f'{p["up"]} / {p["down"]} / {p["same"]} |')
        L.append('')
    else:
        L += ['评测不全，没有配对。', '']
    L += ['### 按事先定的规则判定', '', '| 条件 | 满足？ | 数 |', '|---|---|---|']
    for k, lab in (('1', '① 没有 NaN / inf'), ('2', '② grad norm ≤ 前 4 步中位数 × 10'), ('3', '③ 平均长度变化 ≤ 50%'),
                   ('4', '④ 开发集可解析率掉 < 5 个点'), ('5', '⑤ 开发集截断率高 < 5 个点')):
        L.append(f'| {lab} | {("是" if c[k][0] else "**否**") if k in c else "算不了"} | {c[k][1] if k in c else "缺数据"} |')
    if pr:
        L.append(f'| 开发集涨：均值 > 2 × 聚类标准误 | {"是" if pr["dev"]["mean"] > 2 * pr["dev"]["se_fam"] else "否"} | '
                 f'{pr["dev"]["mean"]:+.3f} vs 2 × {pr["dev"]["se_fam"]:.3f} = {2 * pr["dev"]["se_fam"]:.3f} |')
        L.append(f'| 训练题涨：均值 > 2 × 标准误 | {"是" if pr["train"]["mean"] > 2 * pr["train"]["se"] else "否"} | '
                 f'{pr["train"]["mean"]:+.3f} vs 2 × {pr["train"]["se"]:.3f} = {2 * pr["train"]["se"]:.3f} |')
    L += ['', f'**落在这一行：{ROWS[row][0]} → 下一步（用户定）：{ROWS[row][1]}。**', '']

    L += ['### 用时和费用', '']
    if len(stages):
        sec = int(pd.to_numeric(stages['seconds'], errors='coerce').fillna(0).sum())
        L += [f'各段相加的 GPU 墙钟 {sec:,} 秒 = {sec / 3600:.2f} 小时，按 {PRICE} 元 / 小时约 {sec / 3600 * PRICE:.2f} 元（2.5 小时预算内'
              f'{"" if sec <= 9000 else "——**超了**"}）。拷回的 `run_diag96.log` 停在 DONE 那行；'
              '之后的 PULL_WAIT、SHUTDOWN 两行是 Mac 写 PULLED 之后实例上才写的，没拷回，关机由 Mac 端确认（ssh 连不上），见 docs/PROJECT_STATE.md。', '', '| 段 | 开始 | 结束 | 秒 | 退出码 |', '|---|---|---|---:|---:|']
        for r in stages.itertuples():
            L.append(f'| {r.stage} | {r.start} | {r.end} | {r.seconds} | {r.exit} |')
        L.append('')
    for ln in runlog.splitlines():
        if ln.startswith(('START', 'WATCHDOG_STARTED', 'DELETED', 'KEPT', 'NOT_DELETED', 'STATUS', 'DONE', 'BUDGET_EXCEEDED')):
            L.append(f'- 日志：`{ln}`')
    if (EV / 'deleted_weights.txt').exists():
        L.append('- 权重处理记录（`deleted_weights.txt`）：' + ' '.join(x.strip() for x in (EV / 'deleted_weights.txt').read_text().splitlines()
                                                                     if x.strip() and not x.startswith(('-', 'd', 't'))))
    L += ['', '### 局限', '',
          '- 只有一个训练种子（Trainer seed 20261222、vLLM 引擎 seed 0），没法分开「训练本身的随机性」和「配置的效果」。',
          '- 3 遍里同一道训练题会见 3 次；训练题那张表测的是「训练过的题」，不代表没见过的题。',
          '- 开发集只有 80 道（40 个题组），聚类标准误按 40 个题组算；评测的 3 个种子只覆盖采样的随机性。',
          '- 96 步是唯一观察点，没有中间步的评测，看不出变化发生在哪一段。',
          '- verifier 还有 7b 的已知漏洞（boxed 里写「cannot be determined … only if …」仍可能判对），训练奖励和评测都用同一份，两个模型受同样影响。', '']
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MD, 'x', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print(f'ROW {ROWS[row][0]}')
    print('\n'.join(x for x in L if not x.startswith('| ') or x.startswith(('| 初始', '| 第 96', '| 开发集', '| 训练题', '| ①', '| ②', '| ③', '| ④', '| ⑤'))))


if __name__ == '__main__':
    main()
