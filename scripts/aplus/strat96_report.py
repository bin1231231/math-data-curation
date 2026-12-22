"""
A+ 第 3 步「按通过率分层的 96 步试跑」（strat96）的汇总和判定（Claude Code 写，12-22）。只读证据文件，生成 step3_pilot_report.md 第十部分。
设置和判定规则由用户 12-22 定，下面「原文开始」到「原文结束」之间是用户指令第一、四、五、六、七部分的原样文字（docs/PROJECT_STATE.md
决定 20 里是同一份），在任何 GPU 任务之前本地提交（预注册），跑完不改。

===== 原文开始 =====
## 一、要检验什么

假设：训练预算不变，把「4 次里有对有错」的题的比例提高，能提高有效训练信号，并让正确率可测地上升。对照是昨晚的 96 步诊断（下面叫 diag96）：同样的学习率、步数、每步 32 道 × 4，只换题单的难度构成。

**这是最后一轮试跑。** 不论结果如何，之后不再调学习率、步数或分层比例。

## 四、分层训练题单（1,024 道，1,024 个题组）

1. 每个题组从那一对里随机取一道（种子 20261227）。取到的那道如果是疑似错题或有 error，换同组另一道；两道都不行就跳过这个题组。
2. **中间档 819 道（80%）**；全对、全错合计 205 道，两档按它们在这个池子里的原有比例分。
3. 每一档里，来源比例向 `lrpilot_1024.csv` 靠齐（orca_math 530、synthetic_math 441、其余 53）；某个来源不够就用同一档的其他来源补，写明补了多少。
4. 中间档不够 819 道就有多少用多少，总数仍是 1,024，报告实际比例；中间档少于 614 道（60%）就不训练，写 DONE、关机。
5. 报告：各档道数、来源、题长分布，和 `lrpilot_1024.csv` 并排比；两份题单重合几道。
6. 题组和开发、测试不相交（程序里断言）；拷回 Mac 后再用 `split_check.py --train_list` 完整复查一次。

80% 是工程取值，没有实验证明它最好。GPT 建议 60%；取 80% 是为了让这次和 diag96 的差别足够大，更容易看出信号密度有没有用。

## 五、训练

除了题单和 verifier，全部和 diag96 一样：常数学习率 1e-6、warmup 0、3 遍 = 96 步、每步 32 道 × 4、同样的 Trainer seed、dapo、scale_rewards=group、β = 0、重要性采样修正默认开、截断记 0 进 loss、max_completion_length 2048。启动核对照旧（模板、第 1 步 prompt、96 步学习率）。只存第 96 步，不评中间步。

## 六、评测

- 开发集 80 道 × 4 × 3 个种子（20261220、20261221、20261222）。初始模型直接用 diag96 存下的回答、按新 verifier 重判，不重新采样；第 96 步新采。
- 训练题：从新题单里按三档比例抽 128 道（种子 20261228），初始模型和第 96 步**都重新采样** 4 × 3 个种子。
- **不许拿预采样的 4 次当「训练前成绩」**：题是按那 4 次挑出来的，直接拿来比会有均值回归。

## 七、判定规则（开跑前写死，跑完不改）

把第一、四、五、六、七部分原样写进 PROJECT_STATE 决定 20 和报告脚本开头，**在任何 GPU 任务之前本地提交**，提交号写进汇报。

- **稳定**：和 diag96 同样五条。
- **信号密度提高了**：96 步合计的有对有错题次 ÷ 3,072 ≥ 35%（diag96 是 675 / 3,072 = 22.0%）。
- **开发集涨**（主要看这个）：配对差的均值 > 2 × 按 40 个题组聚类的标准误。
- **训练题涨**：配对差的均值 > 2 × 按 128 道算的标准误。

| 结果 | 对应的话 |
|---|---|
| 稳定，信号提高，开发集涨 | 用这套分层规则建 U、V |
| 稳定，信号提高，只有训练题涨 | 训练有作用，没看到泛化；U、V 怎么做由用户定 |
| 稳定，信号提高，两边都不涨 | 停止调信号密度；这个预算下看不到提升，U、V 还训不训由用户定 |
| 稳定，信号没提高 | 查预采样的分档为什么没延续到训练里 |
| 不稳定，或其他组合 | 如实报告 |

另外报两项，都不参与判定：
- 开发集去掉题组 616547 后的配对差（见第九部分第 2 条）。
- 同一道题第 3 遍 − 第 1 遍的答对次数，和 diag96 的 +0.0762 ± 0.0208 次（+1.90 ± 0.52 个百分点）并排。这次的题是按预采样挑的，但第 1、3 遍都是挑完以后新采的，所以可以这样比；写明第 1 遍采样时权重也在变。
===== 原文结束 =====

### 实现时的口径（Claude Code 定，开跑前写好）
- 分档、疑似错题、题单抽取的细口径写在 scripts/aplus/remote/strat96_select.py 文件开头；候选题对的写在 strat96_candidates.py 文件开头。
- 稳定五条的算法和 diag96_report.py「实现时的口径」一样；④⑤ 的「初始」= diag96 存下的初始模型开发集回答（960 个）按新 verifier 重判。
- 有对有错题次：一步里一道题的 4 个回答（去掉 error）里既有 1 分又有 0 分，截断算 0 分；分母 = 96 步 × 32 道 = 3,072。
- 配对：一道题在某个模型的 12 个回答里只要有 error，这道题不进配对（题数照实写）；差 = k96 − k初始；标准误 = 差的样本标准差（n − 1）/ √题数；
  聚类标准误 = 先在题组内取平均，再按题组算样本标准差 / √题组数（和 diag96_report.py 同一个函数）。
- 判定的先后：任何一条稳定条件不满足 → 「不稳定，或其他组合」；没跑满 96 步或评测不全 → 同一行；信号密度 < 35% → 「稳定，信号没提高」
  （不管两边涨没涨）；开发集涨 → 第一行（不管训练题涨没涨）；只有训练题涨 → 第二行；都不涨 → 第三行。
- 去掉 616547 的配对差：开发集去掉这个题组的 2 道，其余 78 道 / 39 个题组，算法不变。
- 第 3 遍 − 第 1 遍：第 1 遍 = 第 1–32 步，第 3 遍 = 第 65–96 步，每遍同样 1,024 道各一次；差 = k3 − k1（各 4 次），标准误按题数算；
  diag96 的数从 diag96_passes.csv 现算。
- 另外加一张描述性的表（不参与判定）：预采样分到各档的题，训练三遍里每遍有对有错的比例。用来回答「分档延续到训练里没有」。
- 初始模型的训练题评测是引擎加载后的第一次生成；第 96 步的训练题评测排在开发集后面，随机数的起点不同，不影响期望。

输入：data/aplus/step3_evidence/strat96/（实例 /root/autodl-tmp/step3/strat96/ 拷回，不含权重；split_check_train_list.log 是拷回后在 Mac 上
  跑 split_check.py --train_list 的输出）、data/aplus/step3_evidence/diag96/（对照）、data/aplus/strat96_candidates.csv、lrpilot_1024.csv、dev_eval_80.csv
输出（已存在就拒绝写）：
  data/aplus/step3_evidence/strat96/strat96_steps.csv       每步一行（strat96 和 diag96 并排）
  data/aplus/step3_evidence/strat96/strat96_paired.csv      每题一行：set, pid, family_id, k_init, k_96, diff
  data/aplus/step3_evidence/strat96/strat96_tier_stats.csv  三档统计：题对来源 × j / i
  data/aplus/step3_sections/strat96.md                      第十部分（step3_report.py 整段放进报告）
用法（仓库根目录）：python scripts/aplus/strat96_report.py --prereg <提交号>
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier  # noqa: E402
from diag96_report import k12, paired, pct, stats  # noqa: E402
from split_check import LOCKED_V1, N_DEV, N_FAMILIES_V1, N_TEST, load_locked, sha256  # noqa: E402

E3 = Path('data/aplus/step3_evidence')
EV, D96 = E3 / 'strat96', E3 / 'diag96'
CAND, OLD, DEV = Path('data/aplus/strat96_candidates.csv'), Path('data/aplus/lrpilot_1024.csv'), Path('data/aplus/dev_eval_80.csv')
ALT = Path('data/aplus/alt_answers_v1.csv')
VER_SHA = '3b5c5c49e5fe8004c8df354d2960728aa48b24656eb5e218624b60d281881c23'
OUT_STEPS, OUT_PAIR, OUT_TIER = EV / 'strat96_steps.csv', EV / 'strat96_paired.csv', EV / 'strat96_tier_stats.csv'
OUT_MD = Path('data/aplus/step3_sections/strat96.md')
SEEDS = [20261220, 20261221, 20261222]
PRICE, LR, DROP_FAM = 5.59, 1e-6, 616547
TIER_ZH = {'all_wrong': '全错（k = 0）', 'mid': '中间（k = 1–3）', 'all_right': '全对（k = 4）'}
ROWS = {'s_dev': ('稳定，信号提高，开发集涨', '用这套分层规则建 U、V'),
        's_train': ('稳定，信号提高，只有训练题涨', '训练有作用，没看到泛化；U、V 怎么做由用户定'),
        's_none': ('稳定，信号提高，两边都不涨', '停止调信号密度；这个预算下看不到提升，U、V 还训不训由用户定'),
        's_nosig': ('稳定，信号没提高', '查预采样的分档为什么没延续到训练里'),
        'other': ('不稳定，或其他组合', '如实报告')}


def p(a, n):
    return f'{a:,}（{a / n:.1%}）' if n else '0'


def jl(path):
    return pd.read_json(path, lines=True)


def pair_src(a, b):
    return a if a == b and a in ('orca_math', 'synthetic_math') else '其他'


def train_tables(d):
    """训练目录 → (每步一行, 每题每遍 k, 每个回答)。有对有错只看没 error 的回答"""
    c = jl(d / 'completions.jsonl')[['step', 'group', 'pid', 'status', 'score', 'truncated', 'n_tokens']]
    c['pas'] = (c['step'] - 1) // 32 + 1
    q = c.groupby(['step', 'group']).agg(lo=('score', 'min'), hi=('score', 'max'))
    q['mixed'] = (q['lo'] == 0) & (q['hi'] == 1)
    s = c.groupby('step').agg(reward=('score', 'mean'), mean_len=('n_tokens', 'mean'), trunc=('truncated', 'mean'), tokens=('n_tokens', 'sum'))
    s['mixed'] = q.groupby('step')['mixed'].sum()
    return s, c


def by_pass(c):
    """每题每遍答对几次；先核每遍是同样的题各一次。有 error 的题记 NaN"""
    n = c.groupby(['pas', 'pid']).size().unstack('pas')
    if n.isna().any().any() or not (n == 4).all().all() or n.shape[1] != 3:
        return None
    k = c.assign(k=(c['score'] == 1).astype(int)).groupby(['pid', 'pas'])['k'].sum().unstack('pas').astype(float)
    err = c.assign(e=c['status'] == 'error').groupby('pid')['e'].any()
    k[err.reindex(k.index)] = float('nan')
    return k


def p31(k1, k3):
    d = (k3 - k1).dropna()
    return dict(n=len(d), mean=d.mean(), se=d.std(ddof=1) / math.sqrt(len(d)), up=int((d > 0).sum()), down=int((d < 0).sum()), same=int((d == 0).sum()))


def quant(s):
    return f'{s.mean():.0f} | ' + ' | '.join(f'{s.quantile(x):.0f}' for x in (0, .25, .5, .75, .9, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prereg', required=True, help='预注册提交号')
    args = ap.parse_args()
    if not EV.is_dir():
        sys.exit(f'没有 {EV}（实例上的输出还没拷回）')
    for q in (OUT_STEPS, OUT_PAIR, OUT_TIER, OUT_MD):
        if q.exists():
            sys.exit(f'拒绝：{q} 已存在，不覆盖')
    if sha256('scripts/aplus/verifier.py') != VER_SHA:
        sys.exit('本地 verifier.py 不是 3b5c5c49…')
    done = (EV / 'DONE').read_text().split('\n') if (EV / 'DONE').exists() else ['（没有 DONE）', '']
    stages = pd.read_csv(EV / 'stages.tsv', sep='\t') if (EV / 'stages.tsv').exists() else pd.DataFrame()
    runlog = (EV / 'run_strat96.log').read_text(errors='replace') if (EV / 'run_strat96.log').exists() else ''
    logged = {ln.split()[0]: ln.split()[1] for ln in runlog.splitlines() if ln.startswith(('VERIFIER_SHA256', 'TRAIN_LIST_SHA256', 'EVAL_LIST_SHA256'))}
    man = json.loads((EV / 'select/select_manifest.json').read_text())
    pm = json.loads((EV / 'presample/presample_B.meta.json').read_text())
    L = ['## 十、按通过率分层的 96 步试跑（strat96，12-22 晚；规则用户 12-22 定）', '',
         '代码由 Claude Code 写：`scripts/aplus/strat96_candidates.py`（候选题对）、`scripts/aplus/presample.py`（预采样，加了种子和题数两个选项）、'
         '`scripts/aplus/remote/strat96_select.py`（分档、疑似清单、选题单）、`scripts/aplus/remote/grpo_run.py`（训练，没改）、'
         '`scripts/aplus/remote/lr_eval.py`（评测，加了 `--no_dev`）、`scripts/aplus/remote/run_strat96.sh`（实例上的总脚本）、'
         f'`scripts/aplus/strat96_report.py`（本节）。**设置和判定规则在任何 GPU 任务之前原样写进 docs/PROJECT_STATE.md 决定 20 和 strat96_report.py '
         f'文件开头，本地提交 `{args.prereg}`（预注册），跑完没改。** 判分用 verifier `{logged.get("VERIFIER_SHA256", "（日志里没有）")}`（7b 新规则）。没碰测试集。', '',
         f'运行结果：DONE 里的状态 `{done[0]}`（{done[1]}）。', '']

    # ==================== 1. 预采样三档 ====================
    t = pd.read_csv(EV / 'select/tiers.csv')
    cand = pd.read_csv(CAND, dtype={'answer': str})
    assert set(t['pid']) == set(cand['pid']) and len(t) == len(cand)
    fs = cand.pivot(index='family_id', columns='role', values='source')
    ps = {f: pair_src(a, b) for f, a, b in zip(fs.index, fs['j'], fs['i'])}
    t['pair_source'] = t['family_id'].map(ps)
    st_cols = ['correct', 'wrong', 'unparsable', 'multi_value', 'hedged', 'no_boxed', 'truncated', 'error']
    n_ans = 4 * len(t)
    L += ['### 10.1 预采样', '',
          f'候选 24,703 道 / 5,307 个题组；抽得出一对的题组 {t["family_id"].nunique():,} 个（{len(t):,} 道），抽不出的 2 个：500473、505039'
          '（它们唯一的合格对里有一道是去掉的 623492 或 583019）。初始权重每题 4 次，种子 20261226，'
          f'共 {n_ans:,} 个回答、{pm["total_gen_tokens"]:,} 个生成 token，生成用时 {pm["generate_seconds"]:,.0f} 秒（{pm["gen_tokens_per_second"]:,.0f} token / 秒）。', '',
          '回答的判定（分母 ' + f'{n_ans:,}）：' + '、'.join(f'{c} {p(int(t[c].sum()), n_ans)}' for c in st_cols) + '。', '',
          '三档（k = 4 次里答对几次；截断算没答对）。来源按题对分：两道都是 orca_math、两道都是 synthetic_math、其他组合。', '',
          '| 题对来源 | 哪一道 | 题数 | 全错（k = 0） | 中间（k = 1–3） | 全对（k = 4） | 有 error | 疑似错题 | 平均长度（token） | 截断率 |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    tr = []
    for s in ('全部', 'orca_math', 'synthetic_math', '其他'):
        for r in ('j', 'i', '合计'):
            q = t[((t['pair_source'] == s) | (s == '全部')) & ((t['role'] == r) | (r == '合计'))]
            n, c = len(q), q['tier'].value_counts()
            tr.append(dict(pair_source=s, role=r, n=n, all_wrong=int(c.get('all_wrong', 0)), mid=int(c.get('mid', 0)), all_right=int(c.get('all_right', 0)),
                           error=int(c.get('error', 0)), suspect_gold=int(q['suspect_gold'].sum()), mean_tokens=round(q['mean_tokens'].mean(), 1),
                           truncated=int(q['truncated'].sum()), n_answers=4 * n))
            z = tr[-1]
            L.append(f'| {s} | {r} | {n:,} | {p(z["all_wrong"], n)} | {p(z["mid"], n)} | {p(z["all_right"], n)} | {z["error"]} | {p(z["suspect_gold"], n)} | '
                     f'{z["mean_tokens"]:.1f} | {z["truncated"] / (4 * n):.1%} |')
    tdf = pd.DataFrame(tr)
    kd = t[t['tier'] != 'error']['k'].value_counts()
    L += ['', 'j 是被去重删掉的那道，i 是触发它的保留题。k 的分布：' + '、'.join(f'k = {v}：{int(kd.get(v, 0)):,}' for v in range(5)) + '。', '']

    # ==================== 2. 疑似错题 ====================
    w = t.pivot(index='family_id', columns='role', values='suspect_gold').astype(bool)
    w['src'] = [ps[f] for f in w.index]
    L += ['### 10.2 疑似错题（只列清单，不下结论）', '',
          '规则：k = 0，并且 4 个回答里至少 3 个解析出互相相等、但不等于标准答案的值。模型也可能稳定地做错，所以这只是疑似；没有调 API 复核。', '',
          '| 题对来源 | 题对数 | 只有 j 命中 | 只有 i 命中 | 两边都命中 | 都没命中 |', '|---|---:|---:|---:|---:|---:|']
    for s in ('全部', 'orca_math', 'synthetic_math', '其他'):
        q = w[(w['src'] == s) | (s == '全部')]
        n = len(q)
        L.append(f'| {s} | {n:,} | {p(int((q.j & ~q.i).sum()), n)} | {p(int((q.i & ~q.j).sum()), n)} | {p(int((q.i & q.j).sum()), n)} | {p(int((~q.i & ~q.j).sum()), n)} |')
    L += ['', f'清单共 {int(t["suspect_gold"].sum())} 道，在 `data/aplus/step3_evidence/strat96/select/suspect_gold.csv`（仅本地，不提交）。今晚的训练题单去掉了命中的题，候选池没删。'
          f'比较两个回答是否相等时出错 {man["suspect_compare_errors"]} 次（出错当不相等）。', '']

    # ==================== 3. 题单 ====================
    pool = man['pool']
    L += ['### 10.3 分层训练题单', '',
          f'每个题组从那一对里随机取一道（种子 20261227）：{pool["families"]:,} 个题组取到了题，其中 {pool["swapped"]} 个因为疑似错题或 error 换成了另一道；'
          f'两道都不行、跳过的 {len(pool["skipped_families"])} 个。这个池子里三档的道数：' + '、'.join(f'{TIER_ZH[k]} {pool["tiers"][k]:,}' for k in TIER_ZH) + '。', '']
    trained = bool(man['train'])
    if not trained:
        L += [f'**没有训练：{man["reason"]}。**', '']
    lst = ev = None
    if trained:
        lst = pd.read_csv(EV / 'select/strat96_1024.csv', dtype={'answer': str})
        ev = pd.read_csv(EV / 'select/strat96_train128.csv', dtype={'answer': str})
        old = pd.read_csv(OLD, dtype={'answer': str})
        lk = load_locked(LOCKED_V1, N_FAMILIES_V1, N_TEST, N_DEV)
        split = dict(zip(lk.assign['family_id'], lk.assign['split']))
        assert len(lst) == 1024 and lst['pid'].is_unique and lst['family_id'].is_unique and set(lst['family_id'].map(split)) == {'train'}
        for q in (lk.dev_pairs, lk.test_pairs):
            assert not set(lst['family_id']) & set(q['family_id']) and not set(lst['pid']) & (set(q['j']) | set(q['i']))
        assert not lst['pid'].isin(t.loc[t['suspect_gold'] | (t['tier'] == 'error'), 'pid']).any() and set(ev['pid']) <= set(lst['pid'])
        l_sha, e_sha = sha256(EV / 'select/strat96_1024.csv'), sha256(EV / 'select/strat96_train128.csv')
        # 同一份输入在 Mac 上重跑选题单，逐字节比
        with tempfile.TemporaryDirectory() as td:
            i = man['inputs']
            subprocess.run([sys.executable, 'scripts/aplus/remote/strat96_select.py', '--repo', '.', '--cand', str(CAND), '--cand_sha', i['candidates'],
                            '--presample', str(EV / 'presample/presample_B.jsonl'), '--verifier_sha', VER_SHA, '--alt_sha', i['alt_answers_v1.csv'],
                            '--dev_sha', i['dev_eval_80.csv'], '--out', td + '/sel'], check=True, stdout=subprocess.DEVNULL)
            same = {f: sha256(f'{td}/sel/{f}') == sha256(EV / 'select' / f) for f in ('strat96_1024.csv', 'strat96_train128.csv', 'tiers.csv', 'suspect_gold.csv')}
        old_k = pd.read_csv(D96 / 'diag96_passes.csv').set_index('pid')['k1']
        L += ['| | strat96 题单 | lrpilot_1024（diag96 用的） |', '|---|---:|---:|', '| 题数 / 题组数 | 1,024 / 1,024 | 1,024 / 1,024 |']
        for k in ('mid', 'all_right', 'all_wrong'):
            o = {'mid': old_k.between(1, 3), 'all_right': old_k == 4, 'all_wrong': old_k == 0}[k]
            L.append(f'| {TIER_ZH[k]} | {p(int((lst["tier"] == k).sum()), 1024)} | {p(int(o.sum()), 1024)}（按训练第 1 遍的 4 次分，不是预采样） |')
        for s in ('orca_math', 'synthetic_math', 'olympiads', 'cn_k12', 'amc_aime', 'aops_forum'):
            L.append(f'| 来源 {s} | {p(int((lst["source"] == s).sum()), 1024)} | {p(int((old["source"] == s).sum()), 1024)} |')
        L.append(f'| role = j / i / j+i | {int((lst.role == "j").sum())} / {int((lst.role == "i").sum())} / 0 | '
                 f'{int((old.role == "j").sum())} / {int((old.role == "i").sum())} / {int((old.role == "j+i").sum())} |')
        L += ['', '题长（题面字符数）：', '', '| 题单 | 均值 | 最小 | 25% | 中位数 | 75% | 90% | 最大 |', '|---|---:|---:|---:|---:|---:|---:|---:|',
              f'| strat96 | {quant(lst.text.str.len())} |', f'| lrpilot_1024 | {quant(old.text.str.len())} |']
        for k in ('mid', 'all_right', 'all_wrong'):
            L.append(f'| strat96 {TIER_ZH[k]} | {quant(lst[lst.tier == k].text.str.len())} |')
        zh = {'orca_math': 'orca_math', 'synthetic_math': 'synthetic_math', 'other': '其他'}
        L += ['', '每一档的来源名额（按 530 : 441 : 53 分 → 实际）：' + '；'.join(
              f'{TIER_ZH[k]} ' + '、'.join(f'{zh[s]} {man["cells"][k]["want"][s]} → {man["cells"][k]["got"][s]}' for s in zh) +
              f'，用别的来源补了 {man["cells"][k]["moved"]} 道' for k in ('mid', 'all_right', 'all_wrong')) + '。', '',
              f'两份题单重合：同一道题 {len(set(lst.pid) & set(old.pid))} 道；同一个题组 {len(set(lst.family_id) & set(old.family_id))} 个。', '',
              f'题单 sha256：训练 `{l_sha}`（日志里开训前记的{"相同" if logged.get("TRAIN_LIST_SHA256") == l_sha else "**不同**"}），'
              f'评测 128 道 `{e_sha}`（{"相同" if logged.get("EVAL_LIST_SHA256") == e_sha else "**不同**"}；三档 '
              + '、'.join(f'{TIER_ZH[k]} {int((ev.tier == k).sum())}' for k in ('mid', 'all_right', 'all_wrong')) + '）。'
              + '在 Mac 上用同一份预采样回答重跑选题单，' + '、'.join(f'{f} {"逐字节相同" if v else "**不同**"}' for f, v in same.items()) + '。', '']
        sc = EV / 'split_check_train_list.log'
        L += ['和开发、测试不相交：报告脚本里断言通过（题组、题都不相交，题组都在训练侧）。`split_check.py --train_list` 完整复查：'
              + (f'`{[x for x in sc.read_text().splitlines() if x.strip()][-1].strip()}`（日志 `{sc}`）' if sc.exists() else '**还没跑**') + '。', '']

    # ==================== 4. 训练 ====================
    T = EV / 'train96'
    meta = next((json.loads((T / f).read_text()) for f in ('run_meta.json', 'run_meta_start.json') if (T / f).exists()), None)
    c, sig, n_steps, steps, k_new, res, pr, pdf = {}, None, 0, None, None, {}, {}, []
    ds, dc = train_tables(D96 / 'train96')
    if trained and (T / 'completions.jsonl').exists():
        lg = jl(T / 'trainer_log.jsonl')
        if 'train_runtime' in lg:                          # 去掉 TRL 最后那行汇总；loss 是 NaN 的步要留着给 ① 判
            lg = lg[lg['train_runtime'].isna()]
        lg = lg.set_index('step')
        ss, sc_ = train_tables(T)
        tim = jl(T / 'timing.jsonl').set_index('step')
        steps = ss.join(lg[['learning_rate', 'loss', 'grad_norm', 'entropy']]).join(lg['completions/mean_length'].rename('trl_len')) \
            .join(tim['total'].rename('seconds')).join(ds.add_prefix('diag96_'))
        steps.to_csv(OUT_STEPS, mode='x')
        n_steps = len(lg)
        sig = int(ss['mixed'].sum())
        tc, eff, lsc, pc = meta.get('template_check', {}), meta.get('effective_config', {}), meta.get('lr_schedule_check', {}), meta.get('step1_prompt_check') or {}
        L += ['### 10.4 训练', '', '启动核对（`train96/run_meta.json`）：', '',
              f'- 模板核对{"全部通过" if tc and all(v for v in tc.values() if isinstance(v, bool)) else "**没通过或缺**"}；第 1 步送进 vLLM 的 prompt '
              f'{pc.get("n_match_some_pilot_prompt")} / {pc.get("n")} 和题单渲染结果相同。',
              f'- 开训时逐步算的 {lsc.get("n_steps")} 个学习率：最小 {lsc.get("lr_min")}、最大 {lsc.get("lr_max")}，全部等于 1e-6：{lsc.get("all_equal_lr")}；'
              f'日志里 {n_steps} 步全部等于 1e-6：{bool((lg["learning_rate"] == LR).all())}；warmup_steps {eff.get("warmup_steps")}。',
              f'- 停止原因：{meta.get("stop_reason") or "无"}；跑到第 {meta.get("global_step")} 步。verifier `{meta["inputs"]["scripts/aplus/verifier.py"][:16]}…`，'
              f'题单 `{next(v for k, v in meta["inputs"].items() if k.endswith("_1024.csv"))[:16]}…`，grpo_run.py `{meta.get("script_sha256", "")[:16]}…`。']
        md = json.loads((D96 / 'train96/run_meta.json').read_text())
        diff = sorted(k for k in set(eff) | set(md['effective_config']) if eff.get(k) != md['effective_config'].get(k) and k not in ('output_dir', 'logging_dir', 'run_name'))
        L += [f'- 生效配置和 diag96 逐项比：{"完全一样（除输出目录）" if not diff else "不同的项 " + "、".join(diff)}；'
              f'训练脚本{"同一份" if md.get("script_sha256") == meta.get("script_sha256") else "**不同**"}；版本 {"相同" if md["versions"] == meta["versions"] else "**不同**"}。', '']
        L += ['按遍和 diag96 并排（每遍 32 步、1,024 道、4,096 个回答；diag96 用旧 verifier 判分，新 verifier 在那批训练回答上分数变了 0 条）：', '',
              '| 遍（步） | 有对有错：strat96 | diag96 | 平均奖励：strat96 | diag96 | 平均长度：strat96 | diag96 | 截断率：strat96 | diag96 | 生成 token：strat96 | diag96 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for e in (1, 2, 3, 0):
            f = (lambda x: x[(x.index > 32 * (e - 1)) & (x.index <= 32 * e)]) if e else (lambda x: x)
            a, b = f(ss), f(ds)
            if not len(a):
                continue
            L.append(f'| {f"第 {e} 遍（{32 * e - 31}–{32 * e}）" if e else "合计"} | {p(int(a.mixed.sum()), 32 * len(a))} | {p(int(b.mixed.sum()), 32 * len(b))} | '
                     f'{a.reward.mean():.4f} | {b.reward.mean():.4f} | {a.mean_len.mean():.1f} | {b.mean_len.mean():.1f} | {a.trunc.mean():.1%} | {b.trunc.mean():.1%} | '
                     f'{int(a.tokens.sum()):,} | {int(b.tokens.sum()):,} |')
        L += ['', '每步（每步 32 道、128 个回答；「/」左边 strat96、右边 diag96；两次的题单不同，同一步不是同样的题）：', '',
              '| 步 | 有对有错（道 / 32） | 平均奖励 | 平均长度 | 截断率 | 生成 token | grad norm | loss | 用时（秒） |', '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for s, r in steps.iterrows():
            L.append(f'| {s} | {int(r.mixed)} / {int(r.diag96_mixed)} | {r.reward:.3f} / {r.diag96_reward:.3f} | {r.mean_len:.0f} / {r.diag96_mean_len:.0f} | '
                     f'{r.trunc:.3f} / {r.diag96_trunc:.3f} | {int(r.tokens):,} / {int(r.diag96_tokens):,} | {r.grad_norm:.4f} | {r.loss:.4f} | {r.seconds:.1f} |')
        L.append('')
        k_new = by_pass(sc_)
        if k_new is not None:
            tier = lst.set_index('pid')['tier']
            L += ['预采样的分档延续到训练里没有（描述性，不参与判定；每格 = 这一档的题在这一遍有对有错的道数）：', '',
                  '| 预采样的档 | 题数 | 第 1 遍 | 第 2 遍 | 第 3 遍 | 三遍合计 |', '|---|---:|---:|---:|---:|---:|']
            for k in ('mid', 'all_right', 'all_wrong'):
                q = k_new[tier.reindex(k_new.index) == k]
                m = q.apply(lambda s: s.between(1, 3))
                L.append(f'| {TIER_ZH[k]} | {len(q)} | ' + ' | '.join(p(int(m[i].sum()), len(q)) for i in (1, 2, 3)) + f' | {p(int(m.sum().sum()), 3 * len(q))} |')
            L.append('')
        else:
            L += ['三遍不是同样的 1,024 道各一次（或没跑满），第 3 遍 − 第 1 遍和分档延续表没算。', '']
        if (T / 'weight_diff.json').exists():
            wd, wo = (json.loads((x / 'weight_diff.json').read_text()) for x in (T, D96 / 'train96'))
            L += ['参数变化（第 96 步 − 初始，差的范数 / 初始范数；括号里是 diag96）：' + '；'.join(
                  f'`{k}` {v["diff_norm"] / v["init_norm"]:.2e}（{wo[k]["diff_norm"] / wo[k]["init_norm"]:.2e}）' for k, v in wd.items() if 'init_norm' in v)
                  + f'；全部参数差的范数 {wd["all_parameters"]["diff_norm"]:.4f}（{wo["all_parameters"]["diff_norm"]:.4f}）。', '']
        g = lg['grad_norm']
        med4, gmax = float(g[g.index <= 4].median()), float(g.max())
        fin = all(math.isfinite(x) for x in list(lg['loss']) + list(g))
        ln = lg['completions/mean_length']
        lch = (ln / ln.loc[1] - 1).abs()
        c['1'] = (fin, f'{n_steps} 步的 loss、grad norm 全部有限：{"是" if fin else "否"}')
        c['2'] = (gmax <= 10 * med4, f'最大 {gmax:.4f}，前 4 步中位数 {med4:.4f}，{gmax / med4:.2f} 倍')
        c['3'] = (float(lch.max()) <= .5, f'相对第 1 步（{ln.loc[1]:.1f}）最大变化 {lch.max():.1%}，在第 {int(lch.idxmax())} 步')

    # ==================== 5. 评测 ====================
    dev = pd.read_csv(DEV, dtype={'answer': str})
    dfam = dict(zip(dev['pid'], dev['family_id']))
    if trained:
        gold = dict(zip(dev['pid'], dev['answer']))
        E = {}
        for s in SEEDS:                                    # 初始模型开发集：diag96 的回答按新 verifier 重判
            d = jl(D96 / f'eval_init_s{s}/completions.jsonl')
            r, bad = verifier.grade_many([dict(response=x.text, gold=gold[x.pid], finish_reason='length' if x.truncated else 'stop', pid=int(x.pid))
                                          for x in d.itertuples()], procs=6, log=lambda m: None)
            assert not bad
            d['old_score'] = d['score']
            d['status'], d['score'] = [x['status'] for x in r], [x['score'] for x in r]
            E[('init', s, 'dev')] = d
            for tag in ('init', '96'):
                q = EV / f'eval_{tag}_s{s}'
                if (q / 'eval_meta.json').exists():
                    E[(tag, s, 'train')] = jl(q / 'completions_train128.jsonl')
                    if tag == '96':
                        E[(tag, s, 'dev')] = jl(q / 'completions.jsonl')
        for k, d in E.items():
            want = set(dev['pid']) if k[2] == 'dev' else set(ev['pid'])
            assert len(d) == 4 * len(want) and set(d['pid']) == want
            res[k] = stats(d)
        full_ = {(tag, nm) for tag in ('init', '96') for nm in ('dev', 'train') if all((tag, s, nm) in E for s in SEEDS)}
        for tag, nm in full_:
            res[(tag, 'all', nm)] = stats(pd.concat([E[(tag, s, nm)] for s in SEEDS]))
        L += ['### 10.5 评测', '',
              '初始模型的开发集没有重新采样：用 diag96 存下的 960 个回答按新 verifier 重判（重判前答对 '
              f'{int(sum((E[("init", s, "dev")]["old_score"] == 1).sum() for s in SEEDS))}）。其余都是这次新采的。预采样的 4 次没有当训练前成绩。', '']
        efam = dict(zip(ev['pid'], ev['family_id']))
        for nm, lab in (('dev', '开发集（80 道 × 4 = 每个种子 320 个回答，合起来 960）'), ('train', '训练题（128 道 × 4 = 每个种子 512 个回答，合起来 1,536）')):
            L += [f'{lab}：', '', '| 模型 | 种子 | 正确率 | 可解析率（correct + wrong） | 截断率 | 平均长度（token） | error | multi_value / hedged |',
                  '|---|---|---|---|---|---:|---:|---|']
            for tag, tl in (('init', '初始模型'), ('96', '第 96 步')):
                for s in SEEDS + ['all']:
                    e = res.get((tag, s, nm))
                    if e:
                        L.append(f'| {tl} | {"3 个合起来" if s == "all" else s} | {pct(e["correct"], e["n"])} | {pct(e["parse"], e["n"])} | {pct(e["trunc"], e["n"])} | '
                                 f'{e["len_mean"]:.1f} | {e["error"]} | {e["multi"]} / {e["hedged"]} |')
                    elif s != 'all':
                        L.append(f'| {tl} | {s} | 缺 | | | | | |')
            L.append('')
            if {('init', nm), ('96', nm)} <= full_:
                ki, ni = k12([E[('init', s, nm)] for s in SEEDS])
                k9, n9 = k12([E[('96', s, nm)] for s in SEEDS])
                assert set(ni.values()) == {12} and set(n9.values()) == {12}
                fam = dfam if nm == 'dev' else efam
                df, pr[nm] = paired(ki, k9, fam)
                pdf.append(df.assign(set=nm))
                if nm == 'dev':
                    _, pr['dev_x'] = paired(ki, k9, {q: f for q, f in fam.items() if f != DROP_FAM})
        if {('init', 'dev'), ('96', 'dev')} <= full_:
            a0, a9 = res[('init', 'all', 'dev')], res[('96', 'all', 'dev')]
            dp, dt = (a0['parse'] / a0['n'] - a9['parse'] / a9['n']) * 100, (a9['trunc'] / a9['n'] - a0['trunc'] / a0['n']) * 100
            c['4'] = (dp < 5, f'{a0["parse"] / a0["n"]:.1%} → {a9["parse"] / a9["n"]:.1%}（{-dp:+.1f} 个点）')
            c['5'] = (dt < 5, f'{a0["trunc"] / a0["n"]:.1%} → {a9["trunc"] / a9["n"]:.1%}（{dt:+.1f} 个点）')
        if pdf:
            pd.concat(pdf)[['set', 'pid', 'family_id', 'k_init', 'k_96', 'diff']].to_csv(OUT_PAIR, index=False, mode='x')
        L += ['按题配对（第 96 步 − 初始；每题 12 次里答对几次）：', '',
              '| 题 | 题数 / 题组数 | 差的均值（次 / 12） | 标准误（按题） | 聚类标准误（按题组） | 折合百分点 | 变好 / 变差 / 不变（题） | 参与判定 |',
              '|---|---:|---:|---:|---:|---:|---|---|']
        for nm, lab, j in (('dev', '开发集', '是'), ('train', '训练题', '是'), ('dev_x', f'开发集去掉题组 {DROP_FAM}', '否，只报')):
            if nm in pr:
                x = pr[nm]
                L.append(f'| {lab} | {x["n"]} / {x["n_fam"]} | {x["mean"]:+.4f} | {x["se"]:.4f} | {x["se_fam"]:.4f} | {x["mean"] / 12 * 100:+.2f} | '
                         f'{x["up"]} / {x["down"]} / {x["same"]} | {j} |')
        L.append('')
        if k_new is not None:
            o = pd.read_csv(D96 / 'diag96_passes.csv')
            L += ['同一道题第 3 遍 − 第 1 遍的答对次数（各 4 次；不参与判定）：', '',
                  '| 试跑 | 题数 | 差的均值（次 / 4） | 标准误 | 折合百分点（± 标准误） | 变好 / 变差 / 不变 |', '|---|---:|---:|---:|---:|---|']
            for lab, x in (('strat96', p31(k_new[1], k_new[3])), ('diag96', p31(o['k1'], o['k3']))):
                L.append(f'| {lab} | {x["n"]:,} | {x["mean"]:+.4f} | {x["se"]:.4f} | {x["mean"] / 4 * 100:+.2f} ± {x["se"] / 4 * 100:.2f} | {x["up"]} / {x["down"]} / {x["same"]} |')
            L += ['', '这次的题是按预采样挑的，但第 1、3 遍都是挑完以后新采的，所以可以这样比。第 1 遍采样时权重也在变（第 1 步是初始权重，第 32 步已经更新了 31 次），'
                  '所以这个差不是「训练后 − 训练前」。', '']

    # ==================== 6. 判定 ====================
    row = None
    if trained:
        full = n_steps == 96 and meta is not None and meta.get('global_step') == 96 and not meta.get('stop_reason')
        dev_up = 'dev' in pr and pr['dev']['mean'] > 2 * pr['dev']['se_fam']
        tr_up = 'train' in pr and pr['train']['mean'] > 2 * pr['train']['se']
        if any(not v[0] for v in c.values()) or not (full and all(k in c for k in '12345') and 'dev' in pr and 'train' in pr):
            row = 'other'
        elif sig / 3072 < 0.35:
            row = 's_nosig'
        else:
            row = 's_dev' if dev_up else ('s_train' if tr_up else 's_none')
        L += ['### 10.6 按事先定的规则判定', '', '| 条件 | 满足？ | 数 |', '|---|---|---|']
        for k, lab in (('1', '稳定 ① 没有 NaN / inf'), ('2', '稳定 ② grad norm ≤ 前 4 步中位数 × 10'), ('3', '稳定 ③ 平均长度变化 ≤ 50%'),
                       ('4', '稳定 ④ 开发集可解析率掉 < 5 个点'), ('5', '稳定 ⑤ 开发集截断率高 < 5 个点')):
            L.append(f'| {lab} | {("是" if c[k][0] else "**否**") if k in c else "算不了"} | {c[k][1] if k in c else "缺数据"} |')
        if sig is not None:
            L.append(f'| 信号密度提高：有对有错题次 ÷ 3,072 ≥ 35% | {"是" if sig / 3072 >= .35 else "否"} | {sig:,} / 3,072 = {sig / 3072:.1%}（diag96：{int(ds.mixed.sum())} / 3,072 = {ds.mixed.sum() / 3072:.1%}） |')
        if 'dev' in pr:
            L.append(f'| 开发集涨：均值 > 2 × 聚类标准误（40 个题组） | {"是" if dev_up else "否"} | {pr["dev"]["mean"]:+.4f} vs {2 * pr["dev"]["se_fam"]:.4f} |')
        if 'train' in pr:
            L.append(f'| 训练题涨：均值 > 2 × 标准误（128 道） | {"是" if tr_up else "否"} | {pr["train"]["mean"]:+.4f} vs {2 * pr["train"]["se"]:.4f} |')
        L += ['', f'**落在这一行：{ROWS[row][0]} → {ROWS[row][1]}。**', '']

    # ==================== 7. 用时、局限 ====================
    L += ['### 10.7 用时和费用', '']
    sec = int(pd.to_numeric(stages['seconds'], errors='coerce').fillna(0).sum()) if len(stages) else 0
    L += [f'各段相加 {sec:,} 秒 = {sec / 3600:.2f} 小时，按 {PRICE} 元 / 小时约 {sec / 3600 * PRICE:.2f} 元（只算总脚本里的各段，不含开跑前的上传、冒烟测试和关机前的等待）。', '',
          '| 段 | 开始 | 结束 | 秒 | 退出码 |', '|---|---|---|---:|---:|']
    L += [f'| {r.stage} | {r.start} | {r.end} | {r.seconds} | {r.exit} |' for r in stages.itertuples()] + ['']
    L += [f'- 日志：`{x}`' for x in runlog.splitlines()
          if x.startswith(('START', 'WATCHDOG_STARTED', 'VERIFIER_SHA256', 'INPUT_CHECK', 'TRAIN_LIST', 'EVAL_LIST', 'DELETED', 'KEPT', 'NOT_DELETED', 'STATUS', 'DONE', 'BUDGET'))]
    if (EV / 'deleted_weights.txt').exists():
        L.append('- 权重处理记录（`deleted_weights.txt`）：' + ' '.join(x.strip() for x in (EV / 'deleted_weights.txt').read_text().splitlines()
                                                                     if x.strip() and not x.startswith(('-', 'd', 't'))))
    L += ['', '### 10.8 局限', '',
          '- 只有一个训练种子（Trainer seed 20261222、vLLM 引擎 seed 0），分不开「训练本身的随机性」和「题单的效果」。',
          '- 和 diag96 比，换题单的同时题目也变了，不只是难度构成变了（重合几道见 10.3）；verifier 也换成了 7b 新规则。',
          '- 中间档 80% 是工程取值，没有调过，也没有实验证明它最好。',
          '- 分档只看 4 次采样，k 有随机性；中间档的题后续不一定还有对有错（见 10.4 的延续表）。',
          '- 疑似错题只按模型的回答筛，没有人工或强模型复核；去掉它们会让题单里「模型稳定做错」的题变少。',
          '- 训练题评测测的是训练过的题；开发集只有 80 道（40 个题组），其中题组 616547 有一道题面给的条件是错的（见 PROJECT_STATE）。',
          '- 96 步是唯一观察点，没有中间步的评测。',
          '- verifier 已知漏洞：`about \\tfrac{6}{2}` 这种限定词后面是 `\\tfrac` 的接不住，会判对（存下的 36,660 条回答里出现 0 次）。', '']
    tdf.to_csv(OUT_TIER, index=False, mode='x')
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MD, 'x', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print(f'ROW {ROWS[row][0] if row else "没有训练"}')
    print(f'写好 {OUT_MD}（{len(L)} 行）')


if __name__ == '__main__':
    main()
