"""
A+ 第 3 步：96 步诊断试跑的训练回答只读复算（Claude Code 写，12-22；要看哪几项由用户 12-22 定）。
探索性分析，看过第八部分的结果之后才加的，没有预注册，不改变第八部分的判定。不用 GPU、不调 API、不重新采样。

输入：
  data/aplus/step3_evidence/diag96/train96/completions.jsonl   96 步 × 32 道 × 4 = 12,288 个训练回答（score = 当时的训练奖励，
                                                               verifier 592ffbd2…）
  data/aplus/step3_evidence/regrade_7b/graded_7b.jsonl         新 verifier 的重判：这一批分数变了的必须是 0 条，否则停
  data/aplus/lrpilot_1024.csv                                  1,024 道训练题（pid、source）
  {diag96/train96, lrpilot/train_lr*}/{weight_diff.json, trainer_log.jsonl}
口径：
  遍：第 1 遍 = 第 1–32 步，第 2 遍 = 第 33–64 步，第 3 遍 = 第 65–96 步。先核每遍是不是 1,024 道各一次（4 个回答同在一步），不是就停。
  k = 一道题在某一遍 4 个回答里答对的次数。全对 k = 4，全错 k = 0，有对有错 0 < k < 4。截断按 0 分算，所以全错里含截断。
  配对差 = 第 3 遍的 k − 第 1 遍的 k；标准误 = 样本标准差（n − 1）/ √1024（每道题各自一个题组，不用聚类）。
输出（已存在就拒绝写）：
  data/aplus/step3_evidence/diag96/diag96_passes.csv    每题一行：pid, source, k1, k2, k3, trunc1, trunc2, trunc3, tok1, tok2, tok3
  data/aplus/step3_sections/diag96_passes.md            第九部分的第二节（step3_report.py 整段放进报告）
用法（仓库根目录）：python scripts/aplus/diag96_passes.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

EV = Path('data/aplus/step3_evidence')
COMP = EV / 'diag96/train96/completions.jsonl'
GRADED = EV / 'regrade_7b/graded_7b.jsonl'
LIST = Path('data/aplus/lrpilot_1024.csv')
OUT_CSV = EV / 'diag96/diag96_passes.csv'
OUT_MD = Path('data/aplus/step3_sections/diag96_passes.md')
LAYERS = ['model.layers.0.self_attn.q_proj.weight', 'model.layers.14.mlp.down_proj.weight', 'model.layers.27.self_attn.o_proj.weight']
SMALL = 30      # 来源题数少于这个数时在表下提醒


def p(a, n):
    return f'{a:,}（{a / n:.1%}）' if n else '0'


def main():
    for q in (OUT_CSV, OUT_MD):
        if q.exists():
            sys.exit(f'拒绝：{q} 已存在，不覆盖')
    c = pd.read_json(COMP, lines=True)[['step', 'pid', 'status', 'score', 'truncated', 'n_tokens']]
    src = pd.read_csv(LIST).set_index('pid')['source']
    c['pas'] = (c['step'] - 1) // 32 + 1
    # 1. 每遍是不是同样的 1,024 道各一次
    n_ans = c.groupby(['pas', 'pid']).size()
    n_step = c.groupby(['pas', 'pid'])['step'].nunique()
    for k in (1, 2, 3):
        if set(n_ans[k].index) != set(src.index) or not (n_ans[k] == 4).all() or not (n_step[k] == 1).all():
            sys.exit(f'第 {k} 遍不是 1,024 道各恰好一次，后面几项不做，先看数据')
    if c['score'].isna().any():
        sys.exit('有 error 的回答，先定怎么算')
    g = pd.read_json(GRADED, lines=True)
    g = g[g['batch'] == '诊断试跑·训练']
    if len(g) != len(c) or (g['new_score'] != g['rec_score']).any():
        sys.exit('新 verifier 下这一批的分数有变化，要先定用哪一版')

    x = c.groupby(['pid', 'pas']).agg(k=('score', 'sum'), tr=('truncated', 'sum'), tok=('n_tokens', 'sum')).unstack('pas')
    t = pd.DataFrame({'source': src} | {f'{b}{i}': x[(a, i)].astype(int) for a, b in (('k', 'k'), ('tr', 'trunc'), ('tok', 'tok')) for i in (1, 2, 3)})
    t.index.name = 'pid'
    t.sort_index().to_csv(OUT_CSV, mode='x')
    n = len(t)

    L = ['### 9.2 96 步训练回答的只读复算（探索性，事后加的）', '',
         '**这一节是看过第八部分的结果之后才加的探索性分析，没有预注册，不改变第八部分的判定。** 脚本 `scripts/aplus/diag96_passes.py`（Claude Code 写），'
         '只读训练时存下的 12,288 个回答；分数是当时的训练奖励（verifier `592ffbd2…`），新 verifier 在这一批上分数变了 0 条，两版结果相同。', '',
         '**1. 三遍是不是同一批题：** 是。第 1–32、33–64、65–96 步各把 `lrpilot_1024.csv` 的 1,024 道过了一遍，每遍每道恰好一次（4 个回答在同一步）。', '',
         '**2. 按遍：**', '',
         '| 遍（步） | 平均奖励 | 全对（4 / 4） | 全错（0 / 4） | 有对有错 | 截断率 | 平均长度 | 生成 token |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for i in (1, 2, 3):
        s, k = c[c['pas'] == i], t[f'k{i}']
        L.append(f'| 第 {i} 遍（{32 * i - 31}–{32 * i}） | {s["score"].mean():.4f} | {p(int((k == 4).sum()), n)} | {p(int((k == 0).sum()), n)} | '
                 f'{p(int(k.between(1, 3).sum()), n)} | {s["truncated"].mean():.1%} | {s["n_tokens"].mean():.1f} | {int(s["n_tokens"].sum()):,} |')
    L.append(f'| 合计 | {c["score"].mean():.4f} | | | | {c["truncated"].mean():.1%} | {c["n_tokens"].mean():.1f} | {int(c["n_tokens"].sum()):,} |')
    L += ['', '分母：平均奖励、截断率、平均长度是每遍 4,096 个回答；全对、全错、有对有错是每遍 1,024 道题。截断记 0 分，所以全错里含截断。', '']

    d = t['k3'] - t['k1']
    m, se = d.mean(), d.std(ddof=1) / n ** 0.5
    L += ['**3. 同一道题配对（第 3 遍答对次数 − 第 1 遍答对次数，各 4 次）：**', '',
          '| 题数 | 差的均值（次 / 4） | 标准误（按 1,024 道） | 折合百分点（± 标准误） | 变好 / 变差 / 不变 |', '|---:|---:|---:|---:|---|',
          f'| {n:,} | {m:+.4f} | {se:.4f} | {m / 4 * 100:+.2f} ± {se / 4 * 100:.2f} | {int((d > 0).sum())} / {int((d < 0).sum())} / {int((d == 0).sum())} |', '',
          '第 1 遍采样时权重也在变（第 1 步是初始权重，第 32 步已经更新了 31 次），所以第 1 遍不等于初始模型，这个差也不是「训练后 − 训练前」。'
          '第八部分的训练题评测（128 道、每题 12 次、初始权重和第 96 步权重直接比）才是训练前后的对比。', '']

    L += ['**4. 转移表：第 1 遍答对几次的题，后面两遍还有没有对有错（用来定预采样 4 次够不够、怎么分层）：**', '',
          '| 第 1 遍答对 | 题数 | 第 2 遍有对有错 | 第 3 遍有对有错 | 第 2、3 遍至少一遍有对有错 | 第 3 遍全错 / 全对 |', '|---:|---:|---:|---:|---:|---:|']
    mix = t[['k2', 'k3']].apply(lambda s: s.between(1, 3))
    for v in [0, 1, 2, 3, 4]:
        q = t['k1'] == v
        L.append(f'| {v} | {int(q.sum())} | {p(int(mix["k2"][q].sum()), int(q.sum()))} | {p(int(mix["k3"][q].sum()), int(q.sum()))} | '
                 f'{p(int(mix.any(axis=1)[q].sum()), int(q.sum()))} | {int((t["k3"][q] == 0).sum())} / {int((t["k3"][q] == 4).sum())} |')
    q = t['k1'].between(1, 3)
    L.append(f'| 1–3 小计 | {int(q.sum())} | {p(int(mix["k2"][q].sum()), int(q.sum()))} | {p(int(mix["k3"][q].sum()), int(q.sum()))} | '
             f'{p(int(mix.any(axis=1)[q].sum()), int(q.sum()))} | {int((t["k3"][q] == 0).sum())} / {int((t["k3"][q] == 4).sum())} |')
    L.append(f'| 合计 | {n:,} | {p(int(mix["k2"].sum()), n)} | {p(int(mix["k3"].sum()), n)} | {p(int(mix.any(axis=1).sum()), n)} | '
             f'{int((t["k3"] == 0).sum())} / {int((t["k3"] == 4).sum())} |')
    L += ['', '括号里的占比以这一行的题数为分母。三遍的权重不同，所以这张表里混着「4 次采样的随机性」和「权重变化」，分不开。', '']

    tot, tr = t[['k1', 'k2', 'k3']].sum(axis=1), t[['trunc1', 'trunc2', 'trunc3']].sum(axis=1)
    L += ['**5. 按来源：**', '',
          '| 来源 | 题数 | 12 次全对 | 12 次全错 | 12 次里有对有错 | 单遍 4 次：全对 / 全错 / 有对有错（三遍合计，分母 = 题数 × 3） | 截断率（分母 = 题数 × 12） |',
          '|---|---:|---:|---:|---:|---|---|']
    order = list(t['source'].value_counts().index)
    for s in order + ['合计']:
        q = t['source'] == s if s != '合计' else t['source'].notna()
        k = int(q.sum())
        ks = t.loc[q, ['k1', 'k2', 'k3']]
        a4, a0 = int((ks == 4).sum().sum()), int((ks == 0).sum().sum())
        L.append(f'| {s} | {k:,} | {p(int((tot[q] == 12).sum()), k)} | {p(int((tot[q] == 0).sum()), k)} | {p(int(tot[q].between(1, 11).sum()), k)} | '
                 f'{a4 / k / 3:.1%} / {a0 / k / 3:.1%} / {1 - (a4 + a0) / k / 3:.1%} | {int(tr[q].sum())} / {k * 12:,} = {tr[q].sum() / k / 12:.1%} |')
    few = [f'{s}（{int((t["source"] == s).sum())} 道）' for s in order if (t['source'] == s).sum() < SMALL]
    L += ['', f'题数很少的来源占比不稳：{"、".join(few)}。', '']

    L += ['**6. 参数相对变化（最终权重 − 初始权重）：**', '',
          '| 训练 | 步数 | 学习率调度 | 学习率累加（逐步相加） | 第 0 层 q_proj | 第 14 层 down_proj | 第 27 层 o_proj | 全部参数差的范数 |',
          '|---|---:|---|---:|---:|---:|---:|---:|']
    for lab, q in [('诊断试跑 1e-6', 'diag96/train96')] + [(f'学习率试跑 {lr}', f'lrpilot/train_lr{lr}') for lr in ('1e-6', '3e-6', '1e-5')]:
        w = json.loads((EV / q / 'weight_diff.json').read_text())
        cfg = json.loads((EV / q / 'run_meta.json').read_text())['effective_config']
        lg = pd.read_json(EV / q / 'trainer_log.jsonl', lines=True)
        lg = lg[lg['train_runtime'].isna()]
        L.append(f'| {lab} | {len(lg)} | {cfg["lr_scheduler_type"]} | {lg["learning_rate"].sum():.2e} | '
                 + ' | '.join(f'{w[k]["diff_norm"] / w[k]["init_norm"]:.2e}' for k in LAYERS) + f' | {w["all_parameters"]["diff_norm"]:.4f} |')
    L += ['', '三层的数是「差的范数 / 初始范数」；全部参数只存了差的范数，没存初始范数，所以没有整体的相对值。学习率试跑用的是默认 linear 调度（逐步降到 0），'
          '诊断试跑是常数，所以同样 1e-6 的两次，每步的平均学习率也不同。', '']
    OUT_MD.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
