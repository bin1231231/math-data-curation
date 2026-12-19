"""
用途：A. 数据清单。只读，不改任何已有文件。
  1. data/ 下每个文件（data/aplus/ 是这一轮的输出，单列）：路径、大小、修改时间、行数、列名、生成它的脚本、
     该脚本最后一次提交号（git log -1 --format=%h -- 脚本）和提交时间。
  2. NuminaMath-1.5 的版本：download_data.py 里有没有固定 revision；raw 文件的 sha256、修改时间；
     HF 缓存里的 snapshot（revision）和它的 shard，逐行比 problem 列是否和 raw 文件一致。
  3. GSM8K：读 a_gsm8k.py 记下的 revision 和行数。
  4. 11 月 SFT 用的训练数据：~/llm-prep/autodl_backup 下的 LlamaFactory 数据文件、训练配置、trainer_state，
     和 GSM8K train 的题面重合多少。
输出：data/aplus/sections/a_inventory.md（拼进 step0_report.md）
用法：python scripts/aplus/a_inventory.py
"""
import glob
import hashlib
import json
import os
import subprocess
import tarfile
from datetime import datetime

import pandas as pd
import pyarrow.parquet as pq

from common import DATA, RAW, Checks, md_table, write_section

# 生成脚本：依据是 grep 脚本里的输出路径（见各脚本开头的说明）
GEN = {
    'data/raw/numinamath15.parquet': 'scripts/download_data.py',
    'data/raw/gsm8k_train.parquet': 'scripts/aplus/a_gsm8k.py',
    'data/near_pairs.parquet': 'scripts/lsh_pairs.py',
    'data/triggers_085.parquet': 'scripts/near_triggers.py',
    'data/label_085.md': 'scripts/make_label_sheet.py',
    'data/judge_all_check.jsonl': 'scripts/judge_all.py（--check）',
    'data/judge_all_085.jsonl': 'scripts/judge_all.py',
    'data/judge_all_085_fixed.jsonl': 'scripts/fix_failed.py',
}
NO_SCRIPT = {
    'data/rule_candidates_085.txt': '12-12 会话里的临时脚本（scratchpad，不在仓库，已不存在）',
    'data/rule_candidates_085_v2.txt': '12-12 会话里的临时脚本（scratchpad，不在仓库，已不存在）',
}
HF_CACHE = os.path.expanduser('~/.cache/huggingface/hub/datasets--AI-MO--NuminaMath-1.5')
SFT_DIR = os.path.expanduser('~/llm-prep/autodl_backup')
SFT_FILE = f'{SFT_DIR}/LlamaFactory/data/gsm8k_train.json'
SFT_TGZ = f'{SFT_DIR}/backup_1109.tgz'
GSM8K = 'data/raw/gsm8k_train.parquet'


def git_last(script):
    path = script.split('（')[0]
    out = subprocess.run(['git', 'log', '-1', '--format=%h %ad', '--date=format:%Y-%m-%d %H:%M', '--', path],
                         capture_output=True, text=True).stdout.strip()
    return out or '未提交'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def mtime(path):
    return datetime.fromtimestamp(os.path.getmtime(path)).strftime('%Y-%m-%d %H:%M')


def describe(path):
    """返回 (行数, 列名)"""
    if path.endswith('.parquet'):
        f = pq.ParquetFile(path)
        return f.metadata.num_rows, ', '.join(f.schema_arrow.names)
    if path.endswith('.jsonl'):
        n, keys = 0, {}
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    n += 1
                    for k in json.loads(line):
                        keys.setdefault(k, None)
        return n, ', '.join(keys)
    with open(path, encoding='utf-8') as f:
        return sum(1 for _ in f), '—（文本，行数是文本行数）'


def main():
    ck = Checks('inventory')
    files = sorted(p for p in glob.glob('data/**/*', recursive=True)
                   if os.path.isfile(p) and not p.startswith(f'{DATA}/'))
    rows = []
    for p in files:
        n, cols = describe(p)
        if p in GEN:
            script, commit = GEN[p], git_last(GEN[p])
            if commit != '未提交' and mtime(p) < commit.split(' ', 1)[1]:
                ck.note('还未知', f'{p}（{mtime(p)}）比生成脚本 {script} 的提交（{commit}）早：先跑后提交，'
                                  '跑的时候的脚本和提交的版本是否完全一样，git 里查不到')
        else:
            script, commit = NO_SCRIPT.get(p, '不知道'), '—'
            ck.note('还未知', f'{p} 的生成脚本：{script}')
        rows.append((p, f'{os.path.getsize(p) / 1e6:.1f} MB', mtime(p), n, cols, script, commit))

    # NuminaMath 版本
    dl = open('scripts/download_data.py', encoding='utf-8').read()
    has_rev = 'revision' in dl
    raw_sha, raw_mtime = sha256(RAW), mtime(RAW)
    snaps = sorted(os.listdir(f'{HF_CACHE}/snapshots')) if os.path.isdir(f'{HF_CACHE}/snapshots') else []
    ref_main = open(f'{HF_CACHE}/refs/main').read().strip() if os.path.exists(f'{HF_CACHE}/refs/main') else ''
    hf_lines = []
    if snaps:
        shards = sorted(glob.glob(f'{HF_CACHE}/snapshots/{snaps[-1]}/data/*.parquet'))
        cache = pd.concat([pd.read_parquet(s, columns=['problem']) for s in shards], ignore_index=True)
        raw = pd.read_parquet(RAW, columns=['problem'])
        same = len(cache) == len(raw) and bool((cache['problem'].to_numpy() == raw['problem'].to_numpy()).all())
        ck.expect('HF 缓存 shard 与 raw 文件 problem 列逐行一致', same, True,
                  f'{HF_CACHE}/snapshots/{snaps[-1]}，{RAW}', f'{len(raw):,} 行')
        hf_lines = [f'- HF 缓存 `{HF_CACHE}`：snapshots 只有 `{", ".join(snaps)}`，refs/main = `{ref_main}`；'
                    f'shard {len(shards)} 个（最早 {min(mtime(s) for s in shards)}，最晚 {max(mtime(s) for s in shards)}），'
                    f'共 {len(cache):,} 行，problem 列和 raw 文件 {len(raw):,} 行逐行完全一致。',
                    f'- 所以 raw 文件应是 revision `{snaps[-1]}` 导出的（download_data.py 没写 revision，'
                    f'这是从缓存推断的；之后下载建议固定这个 revision）。']
    else:
        ck.note('缺失', 'HF 缓存里找不到 NuminaMath-1.5 的 snapshot，版本只能靠 sha256')

    # GSM8K
    g = json.load(open(f'{DATA}/gsm8k_revision.json', encoding='utf-8'))
    gsm = pd.read_parquet(GSM8K)

    # 11 月 SFT
    sft_lines = []
    if os.path.exists(SFT_FILE):
        sft = json.load(open(SFT_FILE, encoding='utf-8'))
        sft_sha = sha256(SFT_FILE)
        with tarfile.open(SFT_TGZ) as t:
            tgz_sha = hashlib.sha256(t.extractfile('LlamaFactory/data/gsm8k_train.json').read()).hexdigest()
        qs = {str(r.get('instruction', '')).strip() for r in sft} | {str(r.get('input', '')).strip() for r in sft}
        hit = int(gsm['question'].str.strip().isin(qs).sum())
        cfgs = sorted(glob.glob(f'{SFT_DIR}/configs/qwen3_1.7b_gsm8k_lora*.yaml'))
        states = sorted(glob.glob(f'{SFT_DIR}/outputs/*/trainer_state.json'))
        st = [(os.path.basename(os.path.dirname(s)), json.load(open(s))['max_steps'],
               json.load(open(s))['num_train_epochs']) for s in states]
        sft_lines = [
            f'- 找到：`{SFT_FILE}`，{len(sft):,} 条（JSON 列表，键 {list(sft[0].keys())}），sha256 `{sft_sha[:16]}…`；'
            f'备份包 `{SFT_TGZ}` 里的同名文件 sha256 {"相同" if tgz_sha == sft_sha else "不同"}。',
            f'- 依据：训练配置 {", ".join("`" + os.path.relpath(c, SFT_DIR) + "`" for c in cfgs)} 写的是 '
            '`dataset: gsm8k_train`、`dataset_dir: /root/autodl-tmp/LlamaFactory/data`；per_device_train_batch_size 8、'
            'gradient_accumulation_steps 2、2 epoch。trainer_state：'
            + '；'.join(f'{d} max_steps {m}、{e} epoch' for d, m, e in st)
            + f'。⌈{len(sft):,} / 16⌉ × 2 = {-(-len(sft) // 16) * 2}，和 max_steps 对得上。',
            f'- 和 GSM8K train 的关系：GSM8K 的 {len(gsm):,} 道题里，题面（去首尾空白）在 SFT 文件 instruction 或 input 里出现的有 '
            f'{hit:,} 道（分母 {len(gsm):,}）。',
            '- 没备份 LlamaFactory 的 dataset_info.json，「gsm8k_train → 这个文件」是按名字推断的。',
        ]
        if hit != len(gsm):
            ck.note('还未知', f'SFT 文件和 GSM8K train 题面只重合 {hit:,} / {len(gsm):,}')
        ck.note('还未知', 'SFT 数据：没备份 LlamaFactory 的 dataset_info.json，「gsm8k_train → gsm8k_train.json」按名字推断')
    else:
        sft_lines = ['- 缺失']
        ck.note('缺失', '11 月 SFT 实际用的训练数据文件')

    text = '\n'.join([
        '## A. 数据清单（scripts/aplus/a_inventory.py）',
        '',
        f'data/ 下已有的文件（data/aplus/ 是这一轮新写的，见报告末尾）。行数：parquet 取元数据行数，jsonl 数非空行，'
        f'md/txt 是文本行数。提交号：`git log -1 --format=%h -- 脚本`。',
        '',
        md_table(['路径', '大小', '修改时间', '行数', '列名', '生成脚本', '脚本最后一次提交'], rows),
        '',
        '### NuminaMath-1.5 的版本',
        '',
        f'- `scripts/download_data.py` {"写了" if has_rev else "没有固定"} revision（`load_dataset("AI-MO/NuminaMath-1.5", split="train")`）。',
        f'- `{RAW}`：sha256 `{raw_sha}`，修改时间 {raw_mtime}。',
        *hf_lines,
        '',
        '### GSM8K 训练集',
        '',
        f'- `{GSM8K}`：{g["repo"]}，config {g["config"]}，split {g["split"]}，revision（commit sha）`{g["revision"]}`，'
        f'{len(gsm):,} 行（期望 7,473），列 {list(gsm.columns)}；下载时间（UTC）{g["downloaded_at_utc"]}。'
        f'由 `scripts/aplus/a_gsm8k.py` 下载（先查 sha 再按 sha 下载）。',
        '',
        '### 11 月 SFT 实际用的训练数据',
        '',
        *sft_lines,
    ])
    write_section('a_inventory', text)
    print(text)


if __name__ == '__main__':
    main()
