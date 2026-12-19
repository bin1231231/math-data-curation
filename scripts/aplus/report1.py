"""
用途：把第 1 步拼成 results/aplus/step1_report.md：c1–c9 漏斗放最前面（e_qualify.py 写的各节），然后是切分结果和
      「规模够不够」、对不上 / 缺失 / 还未知，末尾附 split_report_v1.md 全文。
      在 e_qualify.py、split_check.py --selftest、split_check.py 都跑完以后跑（split_check 没跑完也能拼，缺的部分写明）。
用法：python scripts/aplus/report1.py [--seconds e_qualify=…,split_selftest=…,split_check=…] [--split_exit 0]
"""
import argparse
import json
import os
import re
from datetime import datetime

import pandas as pd
import pyarrow.parquet as pq

from common import DATA, RES, SECTIONS, md_table

NEED = {'V': 256, '测试': 200, '开发': 40}
BUCKETS = ['orca_math', 'synthetic_math', '其他']
MANUAL = [
    ('说明', 'split_check.py 是项目线程里的 Claude 按你的要求写的；这一步只按你给的顺序调用（先 --selftest 再正式跑），没改它。'),
    ('说明', 'split_check.py 跑过两版。v1（16:06–16:32）：建遮数字索引时也给 884,139 道题全建了 shingle 集合，用时 1,522 秒，'
            '运行中 RSS 约 22 GB。v1.2（项目线程 12-19 晚改：遮数字索引不建 shingle；--train_list 复查有命中时退出码 1、空清单报错）'
            '18:55–19:20 重跑：用时 1,484 秒，/usr/bin/time 量的内存峰值 3.7 GB。两版的 split_v1.parquet、test_pairs_v1.csv、'
            'dev_pairs_v1.csv 的 sha256 完全相同，split_report_v1.md 只有「用时」一行不同。本报告的用时和附录都是 v1.2 的；'
            'v1 的四个输出和本报告的旧版备份在 data/aplus/backup_split_v1_old/（SHA256SUMS 记了各自的 sha256）。'),
    ('还未知', '「主要 source」（题组里题数最多的 source，并列取字母序靠前的）是我定的操作定义，规模表和来源拆分都按它归，不是定稿。'),
]


def describe(p):
    if p.endswith('.parquet'):
        f = pq.ParquetFile(p)
        return f'{f.metadata.num_rows:,} 行', ', '.join(f.schema_arrow.names)
    with open(p, encoding='utf-8') as f:
        return f'{sum(1 for _ in f):,} 行（文本）', '—'


def scale_section():
    vf = pd.read_parquet(f'{DATA}/variant_families_v1.parquet')
    need = sum(NEED.values())
    L = ['## 七、切分结果和「规模够不够」', '',
         f'实验大约要 V {NEED["V"]} 个题组 + 测试 {NEED["测试"]} + 开发 {NEED["开发"]} = {need} 个变式题组。'
         '来源按题组的主要 source 归（题组里题数最多的 source，并列取字母序靠前的；`data/aplus/variant_families_v1.parquet`）。', '']
    path = f'{DATA}/split_v1.parquet'
    if not os.path.exists(path):
        tab = vf.groupby('bucket').size().reindex(BUCKETS, fill_value=0)
        L += [md_table(['来源', '变式题组数'], [(b, int(tab[b])) for b in BUCKETS] + [('合计', int(tab.sum()))]), '',
              '- split_check.py 没有生成 data/aplus/split_v1.parquet，切分后的分布没有数。', '']
        return L
    sp = pd.read_parquet(path)
    d = vf.merge(sp, on='family_id', how='left')
    assert d['split'].notna().all(), '有变式题组不在 split_v1 里'
    seen = d['flagged'].notna()
    flagged = d['flagged'].astype('boolean').fillna(False).astype(bool)
    d['状态'] = 'train（没看）'
    d.loc[seen & flagged, '状态'] = 'train（有嫌疑）'
    d.loc[d['split'] == 'test', '状态'] = 'test'
    d.loc[d['split'] == 'dev', '状态'] = 'dev'
    d['gsm'] = d['reason'].fillna('').str.contains('gsm8k')
    cols = ['test', 'dev', 'train（有嫌疑）', 'train（没看）']
    xt = pd.crosstab(d['bucket'], d['状态']).reindex(index=BUCKETS, columns=cols, fill_value=0)
    rows = []
    for b in BUCKETS:
        sub = d[d['bucket'] == b]
        rows.append((b, len(sub), *[int(xt.at[b, c]) for c in cols], int(((sub['状态'] == 'train（有嫌疑）') & sub['gsm']).sum()),
                     int(len(sub) - xt.at[b, 'test'] - xt.at[b, 'dev'])))
    tot = [sum(r[k] for r in rows) for k in range(1, len(rows[0]))]
    L += [md_table(['来源（主要 source）', '变式题组', 'test', 'dev', 'train（看过、有嫌疑）', 'train（没看到）',
                    '有嫌疑里和 GSM8K 有关', 'train 合计（V 只能从这里出）'], rows + [('合计', *tot)]), '',
          f'- 合计 {len(d):,} 个变式题组，需要 {need}；去掉测试、开发后，train 一侧还有 {tot[-1]:,} 个，V 需要 {NEED["V"]}。'
          '「train（没看到）」= 测试、开发填满之前没轮到检查的题组，它们没查过和别的题组的重叠。',
          '- test / dev 按 split_check.py 的顺序取：打乱后依次检查，没嫌疑的先填测试再填开发；所以 test、dev 的来源构成就是'
          '「没嫌疑的题组」在打乱顺序下的自然构成，没有按来源分层。']
    mk = d[d['reason'].fillna('').str.contains('mask:')]
    only_gsm = sum(set(re.findall(r'mask:\d+~([^/;]+)/', r)) == {'gsm8k'} for r in mk['reason'])
    L += [f'- 有嫌疑的 {int((d["状态"] == "train（有嫌疑）").sum())} 个题组里，遮数字命中的 {len(mk)} 个，其中命中对象（理由最多列 5 条）全是 GSM8K 的 '
          f'{only_gsm} 个。comp_union 已经把遮数相同的题连进同一个题组（两份遮数实现在 c8 的对上 100% 一致），'
          '所以题组外的遮数字命中只可能来自 GSM8K；其余有嫌疑的都是和别的变式题组 J ≥ 0.5。', '']
    for name in ['test', 'dev']:
        p = f'{RES}/{name}_pairs_v1.csv'
        if os.path.exists(p):
            tp = pd.read_csv(p)
            vc = tp['j_source'].value_counts()
            kc = tp['j_answer_kind'].value_counts()
            L.append(f'- {p}：{len(tp)} 对；j 的 source：' + '，'.join(f'{k} {int(v)}' for k, v in vc.items())
                     + '；j 的答案类型：' + '，'.join(f'{k} {int(v)}' for k, v in kc.items()) + '。')
    L.append('')
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', default='')
    ap.add_argument('--split_exit', default='')
    args = ap.parse_args()

    with open(f'{SECTIONS}/step1_e.md', encoding='utf-8') as f:
        body = f.read().rstrip()
    ck = json.load(open(f'{DATA}/checks_e.json', encoding='utf-8'))
    bad = [f'- e：{it["name"]}：实际 {it["got"]}，期望 {it["want"]}（{it["src"]}）' for it in ck['items'] if not it['ok']]
    notes = [('说明', f'checks_e.json：{sum(it["ok"] for it in ck["items"])} / {len(ck["items"])} 项检查通过')]
    notes += [(n['kind'], n['text']) for n in ck['notes'] if not (n['kind'] == '说明' and '用时' in n['text'])]
    split_md = f'{RES}/split_report_v1.md'
    split_text = open(split_md, encoding='utf-8').read().rstrip() if os.path.exists(split_md) else ''
    if args.split_exit not in ('', '0'):
        bad.append(f'- split_check.py 以退出码 {args.split_exit} 结束（最终检查不是全 0，见附录）；按你的要求停在这里，没改阈值或代码重跑。')
    if split_text:
        for line in split_text.splitlines():
            if line.startswith('- 检查') and not line.rstrip().endswith('：0'):
                bad.append(f'- split_check 最终检查：{line[2:]}')
    notes += MANUAL

    head = ['# A+ 第 1 步：合格条件 v1、题组 v1、切分（v1）', '',
            f'生成时间 {datetime.now():%Y-%m-%d %H:%M}。脚本在 `scripts/aplus/`，在仓库根目录按顺序跑：'
            '`python scripts/aplus/e_qualify.py` → `python scripts/aplus/split_check.py --selftest` → `python scripts/aplus/split_check.py` → '
            '`python scripts/aplus/report1.py`。没调 API、没训练；第 0 步及以前的文件都没覆盖。用新版 split_check 重跑时'
            '覆盖了第 1 步自己的切分输出和本报告，覆盖前都先备份到 data/aplus/backup_split_v1_old/。'
            'i、j、pid 都是 load_docs() 的行号（= docs_row）。每个数后面写了出处和分母。', '']
    if args.seconds:
        secs = dict(x.split('=') for x in args.seconds.split(','))
        head += ['用时（秒）：' + '，'.join(f'{k} {float(v):g}' for k, v in secs.items())
                 + f'；合计 {sum(float(v) for v in secs.values()):.0f} 秒。', '']

    files = [f'{DATA}/{x}' for x in ['qualified_pairs_v1.parquet', 'families_v1.parquet', 'split_input_v1.parquet',
                                      'variant_families_v1.parquet', 'funnel_v1.parquet', 'split_v1.parquet']] \
        + [f'{RES}/{x}' for x in ['test_pairs_v1.csv', 'dev_pairs_v1.csv', 'split_report_v1.md']]
    file_rows = [(p, f'{os.path.getsize(p) / 1e6:.2f} MB', *describe(p)) for p in files if os.path.exists(p)]

    tail = ['## 对不上 / 缺失 / 还未知', '',
            '### 对不上', '', *(bad or ['- 没有：e_qualify.py 的检查项全部通过；split_check.py 的最终检查全是 0。']), '',
            '### 缺失', '', *([f'- {t}' for k, t in notes if k == '缺失'] or ['- 没有。']), '',
            '### 还未知（需要你定，或查不到）', '', *[f'- {t}' for k, t in notes if k == '还未知'], '',
            '### 其他说明', '', *[f'- {t}' for k, t in notes if k == '说明'], '',
            '## 这一步新写的文件（都没提交）', '', md_table(['路径', '大小', '行数', '列'], file_rows), '']
    appendix = ['## 附：split_report_v1.md 全文', '',
                *(['（split_check.py 没有生成 split_report_v1.md）'] if not split_text else
                  [line if not line.startswith('#') else '#' + line for line in split_text.splitlines()]), '']

    text = '\n\n'.join(['\n'.join(head), body, '\n'.join(scale_section()), '\n'.join(tail), '\n'.join(appendix)]) + '\n'
    with open(f'{RES}/step1_report.md', 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'写好 {RES}/step1_report.md，{len(text):,} 字；对不上 {len(bad)} 项')


if __name__ == '__main__':
    main()
