# math-data-curation：NuminaMath-1.5 数学题去重与数据质量审计

对 NuminaMath-1.5（约 90 万道数学题）做精确去重和 MinHash + LSH 近似去重，从近似去重实际删掉的题里抽样人工标注、量删错率，并检查答案冲突、没有可核对答案等去重之外的数据质量问题，为之后的 RL 训练准备数据。

## 数据

[AI-MO/NuminaMath-1.5](https://huggingface.co/datasets/AI-MO/NuminaMath-1.5)（Apache-2.0）：896,215 道题，11 个 source（cn_k12、olympiads、orca_math、synthetic_math 等），每条带 problem、solution、answer、source。数据不进仓库，用 `scripts/download_data.py` 下载。

## 流程

```
896,215 道题
 → 规范化：NFKC、统一句号和引号、小写、去掉所有空白；删掉规范化后为空的 1 道
 → 精确去重（规范化文本相同即重复，留第一份）          删 12,075（1.35%），剩 884,139
 → 每道题切字符 5-gram → 128 位 MinHash 签名（datasketch）
 → LSH：签名切成 18 段 × 7 位，先 query 再 insert      候选 145 万对（两两比要 3.9 × 10¹¹ 对）
 → 用真实 Jaccard 核对，存 J ≥ 0.7 的对                 45.5 万对
 → 按阈值 t 删：和前面某道「留下的」题 J ≥ t 才删      t = 0.85 删 66,151（7.48%）
 → 从这 66,151 道里抽 100 道人工标注                    删错率 62%（95% 区间 52.2%–70.9%）
```

## 主要结果

### 1. 精确去重：删 1.35%

- 896,214 道里删 12,075 道（1.35%），11,625 个重复组。
- 空白的处理影响很大：去掉所有空白比合并成一个空格多找出 8,684 条（合并只删 3,391）。抽查的 3 组都是空格位置不同的同一道题，如 `x+y=10` / `x + y = 10`。
- 按 source 统计要分两种口径（[exact_dedup_by_source.csv](results/exact_dedup_by_source.csv)）：「有重复」不受顺序影响，「留第一份时被删」取决于文件顺序。amc_aime 有重复的占 19.26%，被删的只有 0.48%，因为它排在前面，重复的另一份多在后面的 aops_forum 里。

### 2. 近似去重：阈值决定删多少

| 阈值 t | 近似去重删掉 | 占精确去重后 |
|---|---|---|
| 0.95 | 9,600 | 1.09% |
| 0.90 | 35,582 | 4.02% |
| 0.85 | 66,151 | 7.48% |
| 0.80 | 96,284 | 10.89% |
| 0.75 | 125,801 | 14.23% |
| 0.70 | 153,497 | 17.36% |

阈值从 0.95 降到 0.7，删除数差 16 倍（[near_dedup_by_threshold.csv](results/near_dedup_by_threshold.csv)；按 source 的表见 [near_dedup_by_source.csv](results/near_dedup_by_source.csv)）。

- **LSH 的 b、r 显式指定**：datasketch 的 `MinHashLSH(threshold=0.9)` 会自动选 5 段 × 25 位，J = 0.9 的一对只有约 31% 能成为候选。18 × 7 时，J = 0.8 的成为候选的概率是 98.6%，J = 0.7 是 78.7%。
- **删哪道**：近似重复不能传递（A 像 B、B 像 C，A 和 C 不一定像）。这里只在和前面「留下的」题 J ≥ t 时才删，不把连在一起的整组只留一道，保证每道被删的题在保留集里都有一道足够像的。

### 3. 删得对不对：t = 0.85 的删错率 62%

先从 6 个 J 区间各抽 2 对看例子（[near_examples.csv](results/near_examples.csv)）：同一道题 4 对，不同的题 8 对；J = 0.910 和 0.946 的两对都只改了数字（如 1355 → 1390）。Jaccard 只数改了几个字符，不看改的是什么。这 12 对每个区间抽得一样多，只能当例子，不能估删错率，所以下面按实际删除抽样。

**怎么量**

- 删错率 = 实际被删的题里，和保留集里任何一道都不是同一道题的比例。所以从 t = 0.85 实际删掉的 66,151 道里抽，不从 J ≥ 0.85 的对里抽：一对够像，不代表其中一道真被删了。
- 先记下每道被删的题是被哪些留下的题触发的（`scripts/near_triggers.py`）：只有 1 道触发的 61,322 道，2 道的 4,442 道，3 道及以上的 387 道。
- 对被删题的编号先去重、再排序，然后用 `random.Random(0)` 抽 100 道（`scripts/error_rate.py` 的 `sample_deleted`）。同样的输入每次抽到同样的 100 道；不先去重的话，有 2 道触发的题被抽中的机会是 2 倍。
- 每道被删的题和它所有的触发题并排看，按 J 从高到低：看到一道是同一道题就记 same（删对），全都不是才记 diff（删错），拿不准记 unsure。判断的是题、不是答案：改动不进计算（题号、标点、错字、人名、等价的比 3:2 和 6:4）算 same；进了计算（换数字、换条件）算 diff。

**结果**（[labels_085.csv](results/labels_085.csv)，`scripts/error_rate_report.py`）

| | 道数 |
|---|---|
| diff（删错） | 62 |
| same（删对） | 38 |
| unsure | 0 |

- **删错率 62.0%，Wilson 95% 区间 52.2%–70.9%**。换算到 66,151 道，约 3.5 万到 4.7 万道被删的题其实是不同的题。
- 62 道删错里，48 道只是换了数字（同模板题），9 道换了文字条件，5 道两样都换了。
- 38 道删对的里有 3 道两份 answer 不一样，和精确去重里的答案冲突是同一类问题。
- 先标的 30 道是 70%（52.1%–83.3%），标满 100 道后点估计落在原区间里，区间宽度从 31 个百分点缩到 19 个。
- 用 Wilson 区间而不是 p ± 2 个标准误：样本小、比例靠近 0 或 1 时，后者会给出不可能的值（3/30 时下界是 −1%）。
- 结论：t = 0.85 删掉的题里一半以上是不同的题，主要是同模板换数字，0.85 不能直接拿来删。

### 4. 去重之外的数据质量问题

- **答案冲突**：11,625 个精确重复组里，有 2,145 组的几份可核对 answer 字符串不一样。抽 10 组看，8 组是真冲突，2 组只是格式不同。最大的一组 9 份、9 个答案，没有一个等于正确值 59/36。做 RL 时标准答案错了，推对的拿 0 分、推错的拿 1 分。
- **没有可核对最终答案的题约占 16.7%**：answer 是 `proof`、`notfound`、`not found`、`\text{Proved}`、空值等。用可核对奖励做 RL 时要排除。
- **无解的合成题**：synthetic_math 里一道进制题（d > 8，$\overline{XY}_d + \overline{XX}_d = 234_d$），左边最大 2d² − 2，右边是 2d² + 3d + 4，永远无解；数据里两份答案 −1 和 −2 都是错的。
- **元数据不能全信**：solution 为空的行，`solution_is_valid` 照样是 Yes。
- **标注删错率时看到的坏数据**：OCR 把下标 i、j 认成 1 的坏版本（一道 IMO 题）；题干里残留「Translate the above text into English...」的翻译指令；metamath 的反向改写题（把原题答案写进题干、改求未知数 X）。

## 局限

- 删错率只量了 t = 0.85 一档，0.9、0.95 没标，阈值还没定；只看了被删的一边，没被删的题里还剩多少重复（漏删）没量。
- 18 × 7 下，J 在 0.7–0.75 的对理论上约 13% 成不了候选（按区间中点算；J = 0.7 时约 21%），这一档的对数偏少。
- 留第一份的规则取决于文件顺序，按 source 的「被删」比例不能拿来比哪个 source 更脏。
- 空白和 NFKC 两个规范化决定各只抽查了 3 组。
- 答案冲突是直接比 answer 原始字符串数出来的，没有先规范化答案，`\sin{x}` 和 `\sin x`、空格多少不同也算冲突，所以 2,145 组是上限。
- 「没有可核对答案」只人工判断了出现 5 次以上的写法。
- 标注只有一个人，没有第二个人复标，没量标注一致性。
- 两步去重都留第一份，没有优先留有可核对答案的一份（精确去重里按这条规则挑，会改 62 组），所以可能留下 `proof` 那份、删掉有答案的那份。
- 删掉这些题对训练是好是坏，要靠训练实验回答，删错率回答不了。

## 下一步

1. 在这 100 道上量「数字不一样就不算重复」这条规则：能挡住多少道 diff，又会把多少道 same 误拆开（要先去掉题号、化简等价的数）。
2. 0.9、0.95 同样抽样标注，再定阈值。
3. 去污染：和 GSM8K、MATH 测试集比 n-gram 重叠。
4. 第二阶段：用 vLLM 对每道题多次采样算通过率，按难度分层，比较不同筛选策略下 GRPO 的训练效果。

## 复现

```bash
pip install pandas pyarrow datasets datasketch numpy
python scripts/download_data.py              # → data/raw/numinamath15.parquet（约 500 MB）
python scripts/exact_dedup.py                # 精确去重的数字和最大的 3 组
python scripts/source_stats.py               # → results/exact_dedup_by_source.csv
python scripts/lsh_pairs.py --b 18 --r 7     # → data/near_pairs.parquet（MacBook M4 Max 上约 4 分钟）
python scripts/near_results.py --t 0.85      # → results/near_dedup_by_threshold.csv、near_dedup_by_source.csv
python scripts/near_examples.py --per_bin 2  # 每个 J 区间抽 2 对打印出来（会覆盖 near_examples.csv，label 列要重新标）
python scripts/near_triggers.py              # → data/triggers_085.parquet（每道被删的题由哪些留下的题触发）
python scripts/make_label_sheet.py           # → data/label_085.md 和 results/labels_085.csv（csv 已存在时不覆盖）
python scripts/error_rate_report.py          # 读 labels_085.csv → 删错率和 Wilson 95% 区间
```

所有脚本在仓库根目录运行。
