"""
A+ 第 3 步学习率试跑的汇总（Claude Code 写，12-21；设计和选学习率的规则用户 12-21 定，在看结果之前定好）。只读证据文件。
输入：data/aplus/step3_evidence/lrpilot/（从实例 /root/autodl-tmp/step3/lrpilot/ 拷回，不含权重）
  stages.tsv、deleted_weights.txt、eval_{init, lr1e-6, lr3e-6, lr1e-5}/{completions.jsonl, eval_meta.json}、
  train_lr{1e-6, 3e-6, 1e-5}/{trainer_log.jsonl, timing.jsonl, run_meta.json, weight_diff.json, completions.jsonl}
  data/aplus/lrpilot_manifest.json、data/aplus/dev_eval_80.csv（只用 pid、family_id）
口径：
  开发集评测：80 道 × 4 = 320 个回答。正确率 = score = 1 的回答 / 320；可解析率 = status ∈ {correct, wrong} / 320
  （决定 3 的算法；multi_value、hedged 也算的另列）；截断率 = truncated / 320；平均长度 = 生成 token 数的均值。
  按题配对：每题 k = 4 次里答对的次数（有 error 的题这一对不算），差 = k(训练后) − k(初始)；报均值和标准误
  （样本标准差 / √题数，按 80 道题算——这是用户定的算法）；另附按题组聚类的标准误（先在题组内平均，再按 40 个题组算），
  因为同一题组的 j、i 两道不独立，只作参考、不进规则。
  训练曲线：TRL 每步日志——平均奖励、有对有错占比（1 − frac_reward_zero_std）、平均长度、熵、梯度范数、
  重要性采样修改比例（sampling/frac_modified_importance_sampling_ratio）、logp 差（sampling/sampling_logp_difference/mean）。
选学习率的规则（用户 12-21 定，原样实现）：
  1. 排除不稳定的配置：出现 NaN（loss 或梯度范数不是有限数）；任何一步梯度范数超过前 4 步中位数的 10 倍；
     任何一步平均长度比第 1 步变化超过 50%（|第 s 步 / 第 1 步 − 1| > 0.5）；开发集可解析率比初始模型掉 5 个百分点以上。
  2. 剩下的配置里，选开发集正确率提升（配对差的均值）最大的。
  3. 如果剩下的配置提升都在 2 个标准误以内（均值 < 2 × 标准误），报告「32 步看不出变化」，停下等用户定。
输出（已存在就拒绝写）：
  data/aplus/step3_evidence/lrpilot/lr_steps.csv       每个学习率每步一行
  data/aplus/step3_evidence/lrpilot/lr_paired.csv      每个学习率每题一行：pid, family_id, k_init, k_model, diff
  data/aplus/step3_sections/lrpilot.md                 汇报的一节（step3_report.py 整段放进报告）
用法（仓库根目录）：python scripts/aplus/lrpilot_report.py
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

EV = Path('data/aplus/step3_evidence/lrpilot')
LRS = ['1e-6', '3e-6', '1e-5']
OUT_STEPS = EV / 'lr_steps.csv'
OUT_PAIR = EV / 'lr_paired.csv'
OUT_MD = Path('data/aplus/step3_sections/lrpilot.md')
PRICE = 5.59
LAYERS = ['model.layers.0.self_attn.q_proj.weight', 'model.layers.14.mlp.down_proj.weight',
          'model.layers.27.self_attn.o_proj.weight']


def ok_txt(c):
    if not c['bad'] and c['steps'] == 32:
        return '是'
    return '否：' + '；'.join(c['bad'] or [f"只跑了 {c['steps']} 步"])


def pct(a, b):
    return f'{a} / {b} = {a / b:.1%}'


def eval_stats(d):
    n = len(d)
    st = d['status'].value_counts()
    k = {}
    for pid, s in d.groupby('pid'):
        k[pid] = None if (s['status'] == 'error').any() else int((s['score'] == 1).sum())
    return dict(n=n, correct=int((d['score'] == 1).sum()), parse=int(d['status'].isin(['correct', 'wrong']).sum()),
                parse2=int(d['status'].isin(['correct', 'wrong', 'multi_value', 'hedged']).sum()),
                trunc=int(d['truncated'].sum()), len_mean=d['n_tokens'].mean(), error=int(st.get('error', 0)),
                multi=int(st.get('multi_value', 0)), hedged=int(st.get('hedged', 0)), no_boxed=int(st.get('no_boxed', 0)),
                unparsable=int(st.get('unparsable', 0)), k=k)


def main():
    for p in (OUT_STEPS, OUT_PAIR, OUT_MD):
        if p.exists():
            sys.exit(f'拒绝：{p} 已存在，不覆盖')
    stages = pd.read_csv(EV / 'stages.tsv', sep='\t')
    man = json.loads(Path('data/aplus/lrpilot_manifest.json').read_text())
    fam = dict(pd.read_csv('data/aplus/dev_eval_80.csv')[['pid', 'family_id']].values)
    have = [lr for lr in LRS if (EV / f'eval_lr{lr}' / 'completions.jsonl').exists()]

    ev = {'init': pd.read_json(EV / 'eval_init' / 'completions.jsonl', lines=True)}
    em = {'init': json.loads((EV / 'eval_init' / 'eval_meta.json').read_text())}
    for lr in have:
        ev[lr] = pd.read_json(EV / f'eval_lr{lr}' / 'completions.jsonl', lines=True)
        em[lr] = json.loads((EV / f'eval_lr{lr}' / 'eval_meta.json').read_text())
    for d in ev.values():
        assert len(d) == 320 and d['pid'].nunique() == 80 and set(d['pid']) == set(fam)
    es = {k: eval_stats(d) for k, d in ev.items()}

    # ---- 训练曲线 ----
    rows, meta, wd, tim = [], {}, {}, {}
    for lr in [x for x in LRS if (EV / f'train_lr{x}' / 'trainer_log.jsonl').exists()]:
        tdir = EV / f'train_lr{lr}'
        lg = pd.read_json(tdir / 'trainer_log.jsonl', lines=True)
        lg = lg[lg['loss'].notna()]
        meta[lr] = json.loads((tdir / 'run_meta.json').read_text())
        wd[lr] = json.loads((tdir / 'weight_diff.json').read_text())
        tim[lr] = pd.read_json(tdir / 'timing.jsonl', lines=True)
        for r in lg.to_dict('records'):
            rows.append(dict(lr=lr, step=int(r['step']), learning_rate=r['learning_rate'], reward=r['reward'],
                             mixed_frac=1 - r['frac_reward_zero_std'], mean_length=r['completions/mean_length'],
                             clipped_ratio=r['completions/clipped_ratio'], entropy=r['entropy'], grad_norm=r['grad_norm'],
                             loss=r['loss'], is_frac_modified=r['sampling/frac_modified_importance_sampling_ratio'],
                             logp_diff_mean=r['sampling/sampling_logp_difference/mean'],
                             step_seconds=float(tim[lr].loc[tim[lr]['step'] == r['step'], 'total'].iloc[0])))
    steps = pd.DataFrame(rows)
    steps.to_csv(OUT_STEPS, index=False, mode='x')

    # ---- 配对 ----
    prs, pair = [], {}
    for lr in have:
        ki, km = es['init']['k'], es[lr]['k']
        ok = [p for p in sorted(fam) if ki[p] is not None and km[p] is not None]
        df = pd.DataFrame(dict(lr=lr, pid=ok, family_id=[fam[p] for p in ok], k_init=[ki[p] for p in ok],
                               k_model=[km[p] for p in ok]))
        df['diff'] = df['k_model'] - df['k_init']
        prs.append(df)
        n = len(df)
        mean, sd = df['diff'].mean(), df['diff'].std(ddof=1)
        se = sd / math.sqrt(n) if n > 1 else float('nan')
        fm = df.groupby('family_id')['diff'].mean()
        se_f = fm.std(ddof=1) / math.sqrt(len(fm))
        pair[lr] = dict(n=n, mean=mean, se=se, se_fam=se_f, n_fam=len(fm), up=int((df['diff'] > 0).sum()),
                        down=int((df['diff'] < 0).sum()), same=int((df['diff'] == 0).sum()))
    pd.concat(prs, ignore_index=True).to_csv(OUT_PAIR, index=False, mode='x') if prs else None

    # ---- 规则 ----
    chk = {}
    for lr in have:
        s = steps[steps['lr'] == lr].sort_values('step')
        nan = not all(math.isfinite(x) for x in list(s['loss']) + list(s['grad_norm']))
        med4 = s[s['step'] <= 4]['grad_norm'].median()
        gmax = s['grad_norm'].max()
        len1 = float(s[s['step'] == 1]['mean_length'].iloc[0])
        lch = (s['mean_length'] / len1 - 1).abs()
        dparse = es['init']['parse'] / 320 - es[lr]['parse'] / 320
        bad = []
        if nan:
            bad.append('NaN')
        if gmax > 10 * med4:
            bad.append(f'梯度范数 {gmax:.3f} > 10 × 前 4 步中位数 {med4:.3f}')
        if lch.max() > 0.5:
            bad.append(f'平均长度第 {int(s.loc[lch.idxmax(), "step"])} 步比第 1 步变化 {lch.max():.1%}')
        if dparse > 0.05:
            bad.append(f'可解析率掉 {dparse * 100:.1f} 个点')
        chk[lr] = dict(nan=nan, med4=med4, gmax=gmax, ratio=gmax / med4, len1=len1, lmax=lch.max(),
                       lmax_step=int(s.loc[lch.idxmax(), 'step']), dparse=dparse, bad=bad, steps=len(s))
    stable = [lr for lr in have if not chk[lr]['bad'] and chk[lr]['steps'] == 32]
    if not stable:
        verdict, chosen = '没有稳定（且跑满 32 步）的配置，按规则不选学习率，停下等用户定。', None
    else:
        best = max(stable, key=lambda x: pair[x]['mean'])
        if all(pair[x]['mean'] < 2 * pair[x]['se'] for x in stable):
            verdict, chosen = ('**32 步看不出变化**：稳定的配置里，开发集正确率的配对提升都在 2 个标准误以内'
                               f'（提升最大的是 {best}：{pair[best]["mean"]:+.3f} 次 / 题，2 × 标准误 = {2 * pair[best]["se"]:.3f}）。'
                               '按规则停下等用户定，不加步数、不换学习率。'), None
        else:
            verdict, chosen = (f'按规则选 **{best}**：稳定的配置里开发集正确率配对提升最大（{pair[best]["mean"]:+.3f} 次 / 题，'
                               f'标准误 {pair[best]["se"]:.3f}，{"超过" if pair[best]["mean"] >= 2 * pair[best]["se"] else "没超过"} 2 个标准误）。'), best

    # ---- 用时 ----
    gpu_s = int(pd.to_numeric(stages['seconds'], errors='coerce').fillna(0).sum())

    L = ['## 六、学习率试跑（开发集；12-21 晚，用户定）', '',
         '代码由 Claude Code 写：`scripts/aplus/lrpilot_lists.py`（题单）、`scripts/aplus/remote/grpo_run.py`（训练，和 pilot_run1 同一套训练逻辑）、'
         '`scripts/aplus/remote/lr_eval.py`（评测）、`scripts/aplus/remote/run_lrpilot.sh`（顺序、2 小时预算、评测完删权重）、'
         '`scripts/aplus/lrpilot_report.py`（本节）。选学习率的规则在看结果之前由用户定好，原样写在 lrpilot_report.py 开头。'
         '只用开发集，没碰测试集；这不是 U、V 实验，试跑权重评测完已删。', '',
         '### 设置', '',
         f'- 训练题单 `data/aplus/lrpilot_1024.csv`（sha256 `{man["outputs"]["data/aplus/lrpilot_1024.csv"]}`，不提交）：训练侧候选 '
         f'{man["funnel"]["train_side"]["problems"]:,} 道 / {man["funnel"]["train_side"]["families"]:,} 个题组 → 去掉 36 个像 GSM8K 的题组 → '
         f'去掉题组 509576 → 去掉题 623492、583019 → {man["funnel"]["minus_pids_623492_583019"]["problems"]:,} 道 / '
         f'{man["funnel"]["minus_pids_623492_583019"]["families"]:,} 个题组 → 每组用 rng.choice 取一道（取法 Claude Code 定）→ 排序后 '
         f'`random.Random({man["seed"]})` 抽 {man["n"]:,} 道（{man["n"]:,} 个题组各一道）。来源 {man["train_sources"]}。',
         f'- 开发集评测题单 `data/aplus/dev_eval_80.csv`（sha256 `{man["outputs"]["data/aplus/dev_eval_80.csv"]}`，不提交）：锁定的 '
         'dev_pairs_v1 的 40 对 × 2 = 80 道，题面取自 split_input_v1；清单本身没改。和训练题单没有重合的题、题组。',
         '- 训练：学习率 1e-6、3e-6、1e-5 各一次，都从 B 的初始权重开始；每步 32 道 × 4，1 遍 = 32 步；其余和 pilot_run1 一样'
         '（TRL 默认的线性降到 0、warmup 0、β = 0、dapo、scale_rewards=group、bf16 + float32 主权重、梯度检查点、截断记 0 进 loss、'
         'Trainer seed 20261222，vLLM seed 0）。三次的数据顺序相同。verifier 是补了 7a、7b 的版本。',
         '- 评测：每题 4 个回答，采样参数和训练时 TRL 交给 vLLM 的一样（temperature 1.0、top_p 1.0、top_k 0、max_tokens 2048、'
         '停止符 [151645, 151643]），vLLM bf16、`LLM(seed=20261220)`、不读模型自带的 generation_config；同一个 verifier 判分。'
         '初始模型测 1 次，三个最终权重各测 1 次（每个模型只测 1 次，没有重复采样，评测本身的随机波动没有单独估）。',
         '- 启动核对（各次训练的 `run_meta.json`）：' + '；'.join(
             f'{lr}：模板核对 {"全部通过" if all(v for v in meta[lr]["template_check"].values() if isinstance(v, bool)) else "**没通过**"}、'
             f'第 1 步 prompt {meta[lr]["step1_prompt_check"]["n_match_some_pilot_prompt"]} / {meta[lr]["step1_prompt_check"]["n"]} 和题单渲染结果相同、'
             f'max_steps {meta[lr]["max_steps"]}、学习率 {meta[lr]["effective_config"]["learning_rate"]}、停止原因 {meta[lr]["stop_reason"] or "无"}'
             for lr in LRS if lr in meta) + '。', '',
         '### 开发集结果（分母：80 道 × 4 = 320 个回答）', '',
         '| 模型 | 正确率 | 可解析率（correct + wrong） | 可解析率（multi_value、hedged 也算） | 截断率 | 平均长度（token） | error |',
         '|---|---|---|---|---|---:|---:|']
    for k in ['init'] + have:
        e = es[k]
        L.append(f'| {"初始模型" if k == "init" else "lr " + k} | {pct(e["correct"], 320)} | {pct(e["parse"], 320)} | {pct(e["parse2"], 320)} | '
                 f'{pct(e["trunc"], 320)} | {e["len_mean"]:.1f} | {e["error"]} |')
    L += ['', '### 按题配对（训练后 − 初始，每题 4 次里答对的次数）', '',
          '| 学习率 | 题数 | 差的均值（次 / 题） | 标准误（按 80 道） | 均值 / 标准误 | 折合正确率（百分点） | 变好 / 变差 / 不变（题） | 参考：按 40 个题组聚类的标准误 |',
          '|---|---:|---:|---:|---:|---:|---|---:|']
    for lr in have:
        p = pair[lr]
        L.append(f'| {lr} | {p["n"]} | {p["mean"]:+.3f} | {p["se"]:.3f} | {p["mean"] / p["se"]:+.2f} | {p["mean"] / 4 * 100:+.1f} ± {p["se"] / 4 * 100:.1f} | '
                 f'{p["up"]} / {p["down"]} / {p["same"]} | {p["se_fam"]:.3f}（{p["n_fam"]} 个题组） |')
    L += ['', '### 训练曲线（TRL 每步日志；每步 32 道、128 个回答，每步的题都不同）', '']
    for lr in [x for x in LRS if x in meta]:
        s = steps[steps['lr'] == lr].sort_values('step')
        L += [f'**lr {lr}**（{len(s)} 步）', '',
              '| 步 | 学习率 | 平均奖励 | 有对有错占比 | 平均长度 | 熵 | 梯度范数 | IS 修改比例 | logp 差 | 用时（秒） |',
              '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in s.itertuples():
            L.append(f'| {r.step} | {r.learning_rate:.3g} | {r.reward:.3f} | {r.mixed_frac:.3f} | {r.mean_length:.1f} | {r.entropy:.4f} | '
                     f'{r.grad_norm:.4f} | {r.is_frac_modified:.4f} | {r.logp_diff_mean:.4f} | {r.step_seconds:.1f} |')
        L.append('')
    L += ['各学习率汇总（第 1–32 步）：', '',
          '| 学习率 | 平均奖励：第 1–8 步 → 第 25–32 步 | 平均长度：第 1–8 步 → 第 25–32 步 | 熵：第 1–8 步 → 第 25–32 步 | '
          'IS 修改比例（均值 / 最大） | logp 差（均值） | 3 层参数相对变化（差的范数 / 初始范数） | 每步用时（第 2–32 步均值） |',
          '|---|---|---|---|---|---|---|---|']
    for lr in [x for x in LRS if x in meta]:
        s = steps[steps['lr'] == lr]
        a, b = s[s['step'] <= 8], s[s['step'] >= 25]
        rel = '、'.join(f'{wd[lr][k]["diff_norm"] / wd[lr][k]["init_norm"]:.2e}' for k in LAYERS)
        L.append(f'| {lr} | {a.reward.mean():.3f} → {b.reward.mean():.3f} | {a.mean_length.mean():.0f} → {b.mean_length.mean():.0f} | '
                 f'{a.entropy.mean():.4f} → {b.entropy.mean():.4f} | {s.is_frac_modified.mean():.4f} / {s.is_frac_modified.max():.4f} | '
                 f'{s.logp_diff_mean.mean():.4f} | {rel} | {s[s.step >= 2].step_seconds.mean():.1f} |')
    L += ['', '平均奖励、长度按步比较时要注意：每步是不同的 32 道题，题目难度本身会让这些数上下跳。', '',
          '### 按事先定的规则选学习率', '',
          '| 学习率 | NaN | 梯度范数最大 / 前 4 步中位数 | 平均长度相对第 1 步的最大变化（第几步） | 开发集可解析率比初始掉了多少（百分点；正数 = 掉，负数 = 升） | 稳定？ |',
          '|---|---|---|---|---|---|']
    for lr in have:
        c = chk[lr]
        L.append(f'| {lr} | {"有" if c["nan"] else "无"} | {c["gmax"]:.4f} / {c["med4"]:.4f} = {c["ratio"]:.2f} 倍 | {c["lmax"]:.1%}（第 {c["lmax_step"]} 步） | '
                 f'{c["dparse"] * 100:+.1f} | {ok_txt(c)} |')
    L += ['', f'结论：{verdict}', '']
    L += ['### 用时和产物', '', f'- GPU 墙钟（`stages.tsv` 各段相加，从第一次评测开始到最后一次评测结束）：{gpu_s:,} 秒 = {gpu_s / 3600:.2f} 小时，'
          f'按 {PRICE} 元 / 小时约 {gpu_s / 3600 * PRICE:.2f} 元；没到 2 小时的停止线。' if gpu_s <= 7200 else
          f'- GPU 墙钟 {gpu_s:,} 秒，超过 2 小时，按规则停了。', '',
          '| 段 | 开始 | 结束 | 秒 | 退出码 |', '|---|---|---|---:|---:|']
    for r in stages.itertuples():
        L.append(f'| {r.stage} | {r.start} | {r.end} | {r.seconds} | {r.exit} |')
    dw = (EV / 'deleted_weights.txt').read_text().split('\n') if (EV / 'deleted_weights.txt').exists() else []
    L += ['', f'- 权重：三次训练的最终权重都在评测完后删了（实例 `deleted_weights.txt` 记了 {len([x for x in dw if x.strip()])} 条）。'
          '日志、每步记录、评测回答拷回本地 `data/aplus/step3_evidence/lrpilot/`（不提交）。',
          f'- 评测用时：' + '；'.join(f'{"初始" if k == "init" else k} 加载 {em[k]["load_seconds"]} 秒、生成 {em[k]["generate_seconds"]} 秒、'
                                  f'判分 {em[k]["grade_seconds"]} 秒' for k in em) + '。',
          '- 版本：verifier sha256 `' + meta[LRS[0]]['inputs']['scripts/aplus/verifier.py'][:16] + '…`；grpo_run.py sha256 `'
          + meta[LRS[0]]['script_sha256'][:16] + '…`；lr_eval.py sha256 `' + em['init']['script_sha256'][:16] + '…`。', '']
    L += ['### 局限', '',
          '- 每个配置只训练 1 次、每个模型只评测 1 次（单种子）；80 道题来自 40 个题组，同组两道不独立，按 80 道算的标准误偏乐观（聚类的标准误另列）。',
          '- 开发集只有 80 道，能测出的差别有限；「看不出变化」不等于没有变化。',
          '- 学习率线性降到 0，32 步里后半段学习率很小；三个学习率之间的比较也受这个调度影响。',
          '- 训练题单没有用 split_check 的训练清单复查（--train_list）重新查和开发集的重叠；排除靠的是切分时按题组隔离（开发集选入前已做重叠检查）。', '']
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MD, 'x', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
