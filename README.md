# math-data-curation：NuminaMath-1.5 数学题去重与数据质量审计

对 NuminaMath-1.5（约 90 万道数学题）做精确去重和 MinHash + LSH 近似去重，从近似去重实际删掉的题里抽样人工标注、量删错率，再用 LLM 判定（SAME / VARIANT / DIFFERENT）对照人工标注检验能否代替人工，并检查答案冲突、没有可核对答案等去重之外的数据质量问题，为之后的 RL 训练准备数据。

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
 → LLM 逐对判 SAME / VARIANT / DIFFERENT（DeepSeek）    留出 70 道上删对/删错和人工 70/70 一致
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
- 每道被删的题和它所有的触发题并排看，按 J 从高到低：看到一道是同一道题就记 same（删对），全都不是才记 diff（删错），拿不准记 unsure。判断的是题、不是答案。

**标注规则**（完整版：[docs/labeling_rules.md](docs/labeling_rules.md)）

- same：出题人原本想出的是同一道题。改动不进计算（题号、标点、错字、人名、变量换字母、LaTeX 写法、值相等的不同写法如 3:2 和 6:4）；OCR 认坏、混进无关文字这类数据损坏按原题判，也算 same。
- diff 的 reason：number = 只换了数；condition = 结构或所求变了；number_condition = 两样都有。
- 「只换了数」的判别法：把题面上写出来的数（包括英文数词 Eight、Ten 和 √3 这类常数）遮成 □，数字自带的负号一起遮（如坐标 (4,-5) 里的 -5、x=-2 里的 -2）；运算符（两项之间的 + - × ÷）、没写出来的系数和其他文字都不动。遮完一样就是 number（2x 和 3x、x^2 和 x^3、(4,5) 和 (4,-5)）；遮完不一样是 condition，比如多了或少了一项、运算符变了（3-i 和 3+i 遮完是 □-i 和 □+i）、没写出来的系数变成了数（r-1 和 3r-2 遮完是 r-□ 和 □r-□）、所求变了。只看题面字面，不做代数化简。
- 标注一律以盲标为准，不按模型结果改。12-12 为了和 LLM 判定对齐，曾按「变号、省略的系数都算换数」改过 3 道（14、24、68），其中两道是看了模型结果后改的；12-13 全部撤回。

**结果**（[labels_085.csv](results/labels_085.csv)，`scripts/error_rate_report.py`）

| | 道数 |
|---|---|
| diff（删错） | 62 |
| same（删对） | 38 |
| unsure | 0 |

- **删错率 62.0%，Wilson 95% 区间 52.2%–70.9%**。换算到 66,151 道，约 3.5 万到 4.7 万道被删的题其实是不同的题。
- 62 道删错里，48 道只是换了数字（同模板题），9 道结构变了，5 道两样都有。
- 38 道删对的里有 3 道两份 answer 不一样，和精确去重里的答案冲突是同一类问题。
- 先标的 30 道是 70%（52.1%–83.3%），标满 100 道后点估计落在原区间里，区间宽度从 31 个百分点缩到 19 个。
- 用 Wilson 区间而不是 p ± 2 个标准误：样本小、比例靠近 0 或 1 时，后者会给出不可能的值（3/30 时下界是 −1%）。
- 结论：t = 0.85 删掉的题里一半以上是不同的题，主要是同模板换数字，0.85 不能直接拿来删。

### 4. LLM 判定：30 道调 prompt，70 道留出检验

删错率 62% 说明 Jaccard 分不开「同一道题」和「同模板换了数」，而人工一道一道标量不了 7 万对。做法参考去污染里「先召回、再让 LLM 判」的流程：[LLM Decontaminator](https://arxiv.org/abs/2311.04850)；[DeepMath-103K](https://arxiv.org/abs/2504.11456) 先用 embedding 找最像的 5 道，再让 Llama-3.3-70B 判是不是同一道或改写。这里召回用的就是 MinHash 的触发对。

**怎么判**（[prompts/judge_v3.txt](prompts/judge_v3.txt)，`scripts/judge_pairs.py`）

- 三类：SAME（同一道题）、VARIANT（只换了数）、DIFFERENT（结构或所求变了）。定义和人工规则对齐，但 prompt 里没有遮数法：模型拿到的是三问、第 2 问的文字说明和 3 个例子。
- prompt 让模型按顺序回答三问：所求变了吗、条件或算式结构变了吗、参与计算的数值都相等吗。先写一句 reason，再填三个布尔值；最终类别由布尔值按规则推出，不直接用模型自己写的 label。
- deepseek-flash，关思考，temperature 0，JSON 输出；只给题目，不给答案和解答。
- 每对判两次，A、B 对调；两次都判 SAME 才算 SAME。一道被删的题只要有一对是 SAME，就算删对，和人工「看到 same 就停」一致。
- prompt 里的 3 个例子取自 order 2、8、9，不计入评估。

**调参和留出**

- prompt 只在 order 1–30 上迭代，v1 到 v3。每条规则都要能对应到 1–30 里的某道题，或者标注时就定下的通用规则（题号、标点、错字）；只在 31–100 里出现过的情况（OCR 认坏、翻译残留）不写进 prompt。
- v1 到 v2：reason 挪到 JSON 最前面。关掉思考时模型按字段顺序生成；v1 在 order 21 上先给了布尔值、判错，改成先写 reason 后判对。只有这一例，算支持「先写理由再下结论更准」，不算证明。v2 到 v3：补「已知数和未知量互换位置算所求变了」（order 23）、「系数、指数、上下限变化算换数」（order 25）。
- v3 冻结、提交后，在 31–100 上只跑一次。

**结果**（留出 order 31–100：70 道、78 对；`scripts/judge_agreement.py`）

| | 结果 |
|---|---|
| 删对 / 删错和人工一致 | 70/70 = 100%，Wilson 95% 94.8%–100% |
| 人工 diff、模型 SAME（照样删错） | 0 |
| 人工 same、模型非 SAME（漏删） | 0 |
| 三类一致（68 道，去掉多道触发且人工 same 的 2 道） | 62/68 |
| A、B 对调后判得一样 | 75/78 对 |

三类的交叉表（行是人工，列是 J 最高那一对的模型判定；两种顺序判得不一样记 INCONSISTENT，算错）：

| 人工 \ 模型 | SAME | VARIANT | DIFFERENT | INCONSISTENT |
|---|---|---|---|---|
| SAME | 27 | 0 | 0 | 0 |
| VARIANT | 0 | 32 | 0 | 1 |
| DIFFERENT | 0 | 3 | 3 | 2 |

- 删不删这件事，模型和人工在留出集上完全一致。
- 弱点在 VARIANT 和 DIFFERENT 的边界：人工标「结构变了」的 8 道，模型只对 3 道，3 道判成 VARIANT、2 道两种顺序不一致（order 34、37、46、68、75）；另有一道人工 VARIANT 的 order 57 两种顺序判得不一样。已经看到的一类：运算符 + 和 - 互换（1–30 的第 14 道、留出集的第 68 道）、没写出来的系数变成了数（第 24 道），模型都当成只换了数；在 1–30 上改了三版措辞也没改过来。去重只关心删不删，VARIANT 和 DIFFERENT 都不删，所以不影响去重；要单独用 VARIANT 时会受影响，比如按 [Big-Math](https://arxiv.org/abs/2502.17387) 的口径，「the same problem with numbers changed」也算语义重复要删。
- 这个数偏乐观：标注者标过全部 100 道，规则是在标注过程中定下的，所以对规则来说，留出集并不完全「没见过」。标注本身没有按模型结果改过（12-12 改过 3 道，12-13 撤回）。不受影响的数要换种子另抽一批来测（见下一步）。

### 5. 去重之外的数据质量问题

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
- LLM 判定的一致率是在同一个标注者、标注者见过这 100 道的条件下量的，偏乐观；留出集只有 70 道，DIFFERENT 只有 8 道。
- 「只换了数」按题面字面定义，数学上可以争：x^2 改成 x^3 算只换了数，但解法可能变了；3-i 改成 3+i 算结构变了（减号是运算符），(4,5) 改成 (4,-5) 却算只换了数（负号属于 -5 这个数）。
- 两步去重都留第一份，没有优先留有可核对答案的一份（精确去重里按这条规则挑，会改 62 组），所以可能留下 `proof` 那份、删掉有答案的那份。
- 删掉这些题对训练是好是坏，要靠训练实验回答，删错率回答不了。

## 下一步

1. 换种子另抽一批被删的题，先人工标、再跑 LLM 判定，量不受影响的一致率；然后用 LLM 判全部 71,405 对触发对，得到全量的删错率估计和一份按 LLM 判定去重的结果。
2. 0.9、0.95 同样抽样标注，再定阈值。
3. 去污染：和 GSM8K、MATH 测试集比 n-gram 重叠。
4. 第二阶段：先做答案等价判断（Verifier），再用 vLLM 对每道题多次采样算通过率，按难度分层，比较不同筛选策略下 GRPO 的训练效果。

## 复现

```bash
pip install pandas pyarrow datasets datasketch numpy openai
python scripts/download_data.py              # → data/raw/numinamath15.parquet（约 500 MB）
python scripts/exact_dedup.py                # 精确去重的数字和最大的 3 组
python scripts/source_stats.py               # → results/exact_dedup_by_source.csv
python scripts/lsh_pairs.py --b 18 --r 7     # → data/near_pairs.parquet（MacBook M4 Max 上约 4 分钟）
python scripts/near_results.py --t 0.85      # → results/near_dedup_by_threshold.csv、near_dedup_by_source.csv
python scripts/near_examples.py --per_bin 2  # 每个 J 区间抽 2 对打印出来（会覆盖 near_examples.csv，label 列要重新标）
python scripts/near_triggers.py              # → data/triggers_085.parquet（每道被删的题由哪些留下的题触发）
python scripts/make_label_sheet.py           # → data/label_085.md 和 results/labels_085.csv（csv 已存在时不覆盖）
python scripts/error_rate_report.py          # 读 labels_085.csv → 删错率和 Wilson 95% 区间

# LLM 判定：需要环境变量 DEEPSEEK_API_KEY（不要写进任何文件）
python scripts/judge_pairs.py --prompt prompts/judge_v3.txt --out results/judge_085_v3.csv          # order 1–30，调 prompt 用
python scripts/judge_pairs.py --final --prompt prompts/judge_v3.txt --out results/judge_085_v3.csv  # 31–100 留出集，只跑一次
python scripts/test_judge_agreement.py                                                             # 一致率脚本的测试
python scripts/judge_agreement.py --judge results/judge_085_v3.csv                                 # 留出集一致率；加 --min_order 1 --max_order 30 查 1–30
```

所有脚本在仓库根目录运行。
