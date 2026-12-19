"""
用途：下载 GSM8K 训练集（HF openai/gsm8k，config main，split train）到 data/raw/gsm8k_train.parquet。
做法：先用 HfApi 查到当前 commit sha，再用这个 sha 当 revision 下载，记下的版本就是实际下载的版本。
      目标文件已经存在就不下载、不覆盖，只读出来核对行数。
输出：data/raw/gsm8k_train.parquet（列 question、answer）；data/aplus/gsm8k_revision.json（repo、config、split、revision、行数、下载时间）
用法：python scripts/aplus/a_gsm8k.py
"""
import json
import os
from datetime import datetime, timezone

import pandas as pd

from common import DATA, Checks

OUT = 'data/raw/gsm8k_train.parquet'
REV = f'{DATA}/gsm8k_revision.json'
REPO, CONFIG, SPLIT = 'openai/gsm8k', 'main', 'train'


def main():
    ck = Checks('gsm8k')
    if os.path.exists(OUT):
        print(f'{OUT} 已存在，不下载、不覆盖')
        info = json.load(open(REV, encoding='utf-8')) if os.path.exists(REV) else {}
    else:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        sha = HfApi().dataset_info(REPO).sha
        print(f'{REPO} 当前 revision：{sha}')
        ds = load_dataset(REPO, CONFIG, split=SPLIT, revision=sha)
        ds.to_parquet(OUT)
        info = {'repo': REPO, 'config': CONFIG, 'split': SPLIT, 'revision': sha, 'rows': len(ds),
                'downloaded_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
        with open(REV, 'w', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
    df = pd.read_parquet(OUT)
    print(f'列：{list(df.columns)}；行数：{len(df):,}')
    ck.expect('GSM8K train 行数', len(df), 7473, OUT, '')
    ck.note('说明', f'GSM8K：{REPO} / {CONFIG} / {SPLIT}，revision {info.get("revision", "（文件已存在，revision 未知）")}，'
                  f'{len(df):,} 行，列 {list(df.columns)}，文件 {OUT}')


if __name__ == '__main__':
    main()
