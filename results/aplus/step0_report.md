# A+ 第 0 步：追溯和口径核对 + 数字变式「数数」

生成时间 2026-12-19 21:06。脚本在 `scripts/aplus/`（align.py, a_gsm8k.py, a_inventory.py, b_checks.py, c_funnel.py, d_components.py, report.py），按顺序在仓库根目录跑：`python scripts/aplus/align.py` → `a_gsm8k.py` → `a_inventory.py` → `b_checks.py` → `c_funnel.py` → `d_components.py` → `report.py`。只读：没覆盖 data/、results/ 下已有的任何文件，没调 DeepSeek、没训练。21:06 为把本机路径换成 ~ 重新拼过一次报告（只改文件表的生成方式，没有重算数据），13:28 原版备份在 data/aplus/step0_report_backup.md。
编号：triggers、judge_all 里的 i、j 都是 load_docs() 的行号（精确去重后）；要拿 raw 的其他列一律经过 `data/aplus/docs_meta.parquet`（docs_row → raw_row）。每个数后面写了出处和分母。

各脚本用时（从头重跑一遍，秒）：align 11.0，a_gsm8k 0.6，a_inventory 2.6，b_checks 9.1，c_funnel 12.3，d_components 4.1；合计 40 秒。


### 编号对齐（scripts/aplus/align.py）

- 对齐方法：按 load_docs 同样的步骤（normalize → 删 norm 为空的行 → group_exact → 每组取第一个、排序），
  得到 load_docs 第 k 行对应 raw 第 raw_row[k] 行；对齐表存在 `data/aplus/docs_meta.parquet`。
- 全量比对：884,139 道精确去重后的题，problem、source、answer 三列和 raw 对应行逐行完全一致（分母 884,139）；
  另外重新读一遍 raw 的 problem 列、按 raw_row 取出来再比，也是 884,139 / 884,139 一致。
- 抽 5 道（种子 20261219，`numpy.random.default_rng(SEED).choice(N, 5, replace=False)`）：

| docs_row（i/j） | raw_row | source | load_docs 题面前 60 字 | raw 题面前 60 字 | 完全相同 |
|---|---|---|---|---|---|
| 186,948 | 187,169 | olympiads | ## Problem 4  $A B C$ is a triangle with incenter I. Show th… | ## Problem 4  $A B C$ is a triangle with incenter I. Show th… | 是 |
| 604,486 | 608,432 | orca_math | Jaden had some toy cars. Then he bought 28 cars from the toy… | Jaden had some toy cars. Then he bought 28 cars from the toy… | 是 |
| 628,350 | 633,262 | orca_math | At a summit conference, 20 diplomats spoke French, some did … | At a summit conference, 20 diplomats spoke French, some did … | 是 |
| 682,857 | 691,196 | orca_math | Connie has 39 marbles. Juan has 25 more marbles than Connie,… | Connie has 39 marbles. Juan has 25 more marbles than Connie,… | 是 |
| 720,342 | 729,557 | cn_contest | One, (40 points) Given positive integers $a>b>c>d$ satisfy $… | One, (40 points) Given positive integers $a>b>c>d$ satisfy $… | 是 |

- 精确重复组（不止 1 条）11,625 组，其中答案冲突组 2,145 组（出自 scripts/inspect_pairs.py 的
  answers_conflict / has_checkable，直接 import 复用；分母 11,625 个精确重复组）。
- 精确去重后留下的题里，所在组是答案冲突组的：2,145 道（每个冲突组留 1 道，= 冲突组数；分母 884,139）。

## A. 数据清单（scripts/aplus/a_inventory.py）

data/ 下已有的文件（data/aplus/ 是这一轮新写的，见报告末尾）。行数：parquet 取元数据行数，jsonl 数非空行，md/txt 是文本行数。提交号：`git log -1 --format=%h -- 脚本`。

| 路径 | 大小 | 修改时间 | 行数 | 列名 | 生成脚本 | 脚本最后一次提交 |
|---|---|---|---|---|---|---|
| data/judge_all_085.jsonl | 62.4 MB | 2026-12-13 11:50 | 100,550 | j, i, J, swapped, q1_changed, q2_changed, q3_equal, reason, label, rule_label, consistent, status, prompt_tokens, completion_tokens, cache_hit_tokens, raw | scripts/judge_all.py | ed69a03 2026-12-13 01:12 |
| data/judge_all_085_fixed.jsonl | 63.8 MB | 2026-12-13 11:57 | 100,545 | j, i, J, swapped, q1_changed, q2_changed, q3_equal, reason, label, rule_label, consistent, status, prompt_tokens, completion_tokens, cache_hit_tokens, raw, note | scripts/fix_failed.py | 9f75e5b 2026-12-13 14:16 |
| data/judge_all_check.jsonl | 0.1 MB | 2026-12-13 01:12 | 149 | j, i, J, swapped, q1_changed, q2_changed, q3_equal, reason, label, rule_label, consistent, status, prompt_tokens, completion_tokens, cache_hit_tokens, raw | scripts/judge_all.py（--check） | ed69a03 2026-12-13 01:12 |
| data/label_085.md | 0.1 MB | 2026-12-10 10:47 | 2,847 | —（文本，行数是文本行数） | scripts/make_label_sheet.py | dbaf6b4 2026-12-08 00:09 |
| data/near_pairs.parquet | 4.0 MB | 2026-12-04 19:45 | 454,982 | i, j, J | scripts/lsh_pairs.py | 32bac1e 2026-12-04 21:06 |
| data/raw/gsm8k_train.parquet | 2.3 MB | 2026-12-19 13:18 | 7,473 | question, answer | scripts/aplus/a_gsm8k.py | 未提交 |
| data/raw/numinamath15.parquet | 520.3 MB | 2026-11-28 18:40 | 896,215 | problem, solution, answer, problem_type, question_type, problem_is_valid, solution_is_valid, source, synthetic | scripts/download_data.py | eecfa0f 2026-11-28 22:36 |
| data/rule_candidates_085.txt | 0.0 MB | 2026-12-12 17:38 | 108 | —（文本，行数是文本行数） | 12-12 会话里的临时脚本（scratchpad，不在仓库，已不存在） | — |
| data/rule_candidates_085_v2.txt | 0.0 MB | 2026-12-12 20:14 | 147 | —（文本，行数是文本行数） | 12-12 会话里的临时脚本（scratchpad，不在仓库，已不存在） | — |
| data/triggers_085.parquet | 0.9 MB | 2026-12-07 23:13 | 71,405 | j, i, J | scripts/near_triggers.py | 003e0b2 2026-12-07 23:42 |

### NuminaMath-1.5 的版本

- `scripts/download_data.py` 没有固定 revision（`load_dataset("AI-MO/NuminaMath-1.5", split="train")`）。
- `data/raw/numinamath15.parquet`：sha256 `dfaaae5ee3c50475d4c38348c8f0c273254cff71595461a2ff429419adef545d`，修改时间 2026-11-28 18:40。
- HF 缓存 `~/.cache/huggingface/hub/datasets--AI-MO--NuminaMath-1.5`：snapshots 只有 `1b05109f9e5c1ad06c0663519502416c30b300f8`，refs/main = `1b05109f9e5c1ad06c0663519502416c30b300f8`；shard 3 个（最早 2026-11-28 18:35，最晚 2026-11-28 18:40），共 896,215 行，problem 列和 raw 文件 896,215 行逐行完全一致。
- 所以 raw 文件应是 revision `1b05109f9e5c1ad06c0663519502416c30b300f8` 导出的（download_data.py 没写 revision，这是从缓存推断的；之后下载建议固定这个 revision）。

### GSM8K 训练集

- `data/raw/gsm8k_train.parquet`：openai/gsm8k，config main，split train，revision（commit sha）`740312add88f781978c0658806c59bc2815b9866`，7,473 行（期望 7,473），列 ['question', 'answer']；下载时间（UTC）2026-12-19T05:18:02+00:00。由 `scripts/aplus/a_gsm8k.py` 下载（先查 sha 再按 sha 下载）。

### 11 月 SFT 实际用的训练数据

- 找到：`~/llm-prep/autodl_backup/LlamaFactory/data/gsm8k_train.json`，7,473 条（JSON 列表，键 ['instruction', 'input', 'output']），sha256 `3a7d5d9b2a3aa856…`；备份包 `~/llm-prep/autodl_backup/backup_1109.tgz` 里的同名文件 sha256 相同。
- 依据：训练配置 `configs/qwen3_1.7b_gsm8k_lora.yaml`, `configs/qwen3_1.7b_gsm8k_lora_default.yaml` 写的是 `dataset: gsm8k_train`、`dataset_dir: /root/autodl-tmp/LlamaFactory/data`；per_device_train_batch_size 8、gradient_accumulation_steps 2、2 epoch。trainer_state：qwen3-1.7b-gsm8k-lora-default max_steps 936、2 epoch；qwen3-1.7b-gsm8k-lora max_steps 936、2 epoch。⌈7,473 / 16⌉ × 2 = 936，和 max_steps 对得上。
- 和 GSM8K train 的关系：GSM8K 的 7,473 道题里，题面（去首尾空白）在 SFT 文件 instruction 或 input 里出现的有 7,473 道（分母 7,473）。
- 没备份 LlamaFactory 的 dataset_info.json，「gsm8k_train → 这个文件」是按名字推断的。

## B. 口径核对（scripts/aplus/b_checks.py）

### triggers_085.parquet（`data/triggers_085.parquet`）

- 行数 71,405（期望 71,405）；(j, i) 重复 0 行；j 去重 66,151 道（期望 66,151）。
- 每道被删题的触发数（分母 66,151 道被删题）：1 个 61,322，2 个 4,442，3 个及以上 387（期望 61,322 / 4,442 / 387）；3 个及以上那批共 1,199 行（期望 1,199，分母 71,405 行）。
- 触发最多的一道：j = 627900，5 个触发；触发数完整分布：1 个 61,322 道，2 个 4,442 道，3 个 352 道，4 个 32 道，5 个 3 道。
- 触发题 i 本身也是被删题的：0 行（分母 71,405 行），即每个 i 都是保留下来的题。

### judge_all_085_fixed.jsonl（`data/judge_all_085_fixed.jsonl`）

- 100,545 行，(j, i, swapped) 无重复。第一遍（swapped=False）71,405 行，(j, i) 集合和 triggers 的 71,405 对完全相等：多 0 对 []，少 0 对 []。
- 第二遍（swapped=True）29,140 行 = 第一遍 status=ok 且 rule_label=SAME 的 29,140 对；第二遍里第一遍不是 SAME 的 0 对。
- 第一遍 status 分布：ok 71,404，failed 1；第一遍 rule_label 分布（ok 行）：VARIANT 34,203，SAME 29,140，DIFFERENT 8,061。

### 用 full_error_rate.py 的 pair_state、item_state 重算

- 分母 66,151 道被删题：删对 28,346，删错 37,804，判定失败 1（期望 28,346 / 37,804 / 1）。出自 `data/judge_all_085_fixed.jsonl`；pair_state / item_state 直接 import 自 `scripts/full_error_rate.py`（工作区版本，含 12-13 未提交的格式修改和 assert，逻辑未变）。
- 对的层面（分母 71,405 对）：NOT_SAME 42,550，SAME 28,854，FAILED 1。

### trace10

- 种子 20261219，从 37,804 道删错题里抽 10 道，j = 11282, 272054, 557057, 594268, 649999, 657167, 759640, 774659, 802600, 819185；详细内容在 `results/aplus/trace10.md`。

## C. 数字变式漏斗（scripts/aplus/c_funnel.py）

出发点：37,804 道删错题（`data/aplus/item_state.parquet`，即 judge_all_085_fixed.jsonl + full_error_rate 的 item_state = diff）。每一步都在上一步基础上再加一个条件；单位是 (j, i) 对（j = 被删题，i = 触发它的保留题）。逐对明细在 `data/aplus/variant_pairs.parquet`。

| 步 | 条件 | VARIANT 对数 | 被删题 j 数 | 保留题 i 数（= 以保留题为中心的题组数） |
|---|---|---|---|---|
| c1 | 删错题里第一遍 rule_label = VARIANT 的对 | 32,818 | 30,451 | 17,377 |
| c2 | + 两边 answer 都解析出恰好一个值 | 31,428 | 29,182 | 16,489 |
| c3 | + 两个方向 verify 都判不相等 | 27,188 | 25,310 | 14,212 |
| c4 | + 两边都不在答案冲突组 | 26,389 | 24,569 | 13,906 |
| c5 | + 两边 question_type 不是 proof/MCQ，answer 不像多个小问 | 26,097 | 24,296 | 13,676 |

### c1 拆分

按每道删错题所有触发对的第一遍 rule_label 组合分（分母 37,804 道删错题）：

| 第一遍 rule_label 组合 | 题数 |
|---|---|
| VARIANT | 29,855 |
| DIFFERENT | 7,098 |
| DIFFERENT+VARIANT | 587 |
| SAME | 252 |
| SAME+VARIANT | 8 |
| DIFFERENT+SAME | 3 |
| DIFFERENT+SAME+VARIANT | 1 |

- 有 VARIANT 的（= c1 的 j）：30,451 道 = 全是 VARIANT 29,855 + VARIANT 和 DIFFERENT 都有 587 + 含第一遍 SAME（第二遍没过）的 9。
- 没有 VARIANT 的：7,353 道（不进漏斗）。

### c2 明细（分母：c1 的 32,818 对）

行 = j 的解析状态，列 = i 的解析状态：

| j \ i | empty | missing | multi | one | placeholder |
|---|---|---|---|---|---|
| empty | 49 | 0 | 1 | 33 | 1 |
| missing | 0 | 22 | 0 | 13 | 3 |
| multi | 11 | 0 | 745 | 105 | 0 |
| one | 61 | 52 | 114 | 31,428 | 19 |
| placeholder | 1 | 0 | 0 | 19 | 141 |

- 解析为空（empty + placeholder + missing）的对：j 侧 283，i 侧 360；解析出多个值的对：j 侧 861，i 侧 860（两侧可能重叠，所以不能相加）。
- 多个值的容器类型（两侧合计，按次数）：Tuple 665，FiniteSet 587，MutableDenseMatrix 469。
- 一个值的对象类型（两侧合计，前 12）：Integer 40,841，Mul 6,542，Float 6,149，Rational 4,375，Symbol 914，Add 815，Equality 723，One 720，Interval 567，Zero 530，Pow 350，Half 298。

- 注意：形如 `(a, b)` 的答案，math-verify 在 a < b 时解析成开区间（算「一个值」），a ≥ b 时解析成二元组 Tuple（算「多个值」）；同是坐标，归类可能不同。c2 里任一侧是「圆括号二元、被解析成 Interval」的对：181，c5 里：135；作对照，j 侧被解析成二元 Tuple、算多个值的对：170。

### c3 明细（分母：c2 的 31,428 对）

- 两个方向都相等 4,228；只有 verify(gold=j, pred=i) 相等 1；只有 verify(gold=i, pred=j) 相等 4；两个方向都不相等（= c3）27,188；verify 出错（超时等，不进 c3）7。
- 注意：verify 默认按 6 位小数比较（float_rounding=6）。两个方向都判相等的 4,228 对里，两边都能算出实数值、但数值并不完全相等的有 18 对（这些被 c3 去掉了；其中有真等价的写法差异，也有很小的数被四舍五入成一样的）。前 5 个：`\frac{1}{2\cdot3^{39}}` vs `\frac{1}{2\cdot3^{59}}`；`\frac{1}{2\cdot3^{49}}` vs `\frac{1}{2\cdot3^{59}}`；`\frac{1}{4\cdot3^{65}}` vs `\frac{1}{2\cdot3^{59}}`；`8` vs `8\%`；`75\%` vs `75\\%`。

### c4 明细（分母：c3 的 27,188 对）

- j 在答案冲突组 354 对，i 在答案冲突组 524 对，两边都在 79 对。

### c5 明细（分母：c4 的 26,389 对）

question_type 全部取值（注意 `NaN` 是字面字符串 'NaN'，不是缺失值）：

| question_type | 全部精确去重后的题（884,139） | c4 的 j 侧（26,389 对） | c4 的 i 侧（26,389 对） |
|---|---|---|---|
| 'math-word-problem' | 621,934 | 26,117 | 26,115 |
| 'MCQ' | 144,622 | 254 | 254 |
| 'proof' | 110,471 | 12 | 12 |
| 'NaN' | 5,085 | 6 | 8 |
| 'other' | 2,027 | 0 | 0 |

- 因 question_type 去掉（任一侧是 proof 或 MCQ）：266 对。
- 因答案像多个小问去掉（任一侧命中任一规则）：34 对；两个原因都有：8 对。

多小问规则（`c_funnel.multipart`；先把 `\text{…}`、`\mathrm{…}` 等包装去掉，保留里面的字；「顶层」= 不在任何括号 ( ) [ ] { } 里，`\left` `\right` 忽略，半开区间也按括号算）：

判断前还去掉 LaTeX 空白命令 `\,` `\!` `\;` `\:` 和 `~`，以及末尾的 `,` `.` `;`（否则 `40\,\text{cm}` 的逗号、`95,\!659` 的千分位、末尾多余的逗号会被误判）。

- R1：顶层有分号 `;`（如 `190;19`、`S=…;AC=…`）
- R2：顶层有逗号（先去掉千分位逗号：数字后接逗号再接恰好三位数字，如 `1,200`、`3,060,000`；`1968,2010` 不算千分位）。坐标、区间里的逗号在括号里，不算
- R3：顶层有 `\quad` / `\qquad`，或整词 and / or（如 `30 \text{ and } 150`）
- R4：出现 ≥2 个不同的小问编号 (1)(2)(3)(4)、(I)…(IV)、(i)…(iv)、(a)…(d) 或 ①…⑩；只出现一个（如选项 `(A)`）不算

| 规则 | j 侧命中对数 | i 侧命中对数 | 任一侧命中对数 |
|---|---|---|---|
| R1 | 4 | 4 | 4 |
| R2 | 14 | 21 | 24 |
| R3 | 6 | 11 | 14 |
| R4 | 1 | 1 | 2 |

### 按 被删题 j 的 source 拆（每格 = 该步里不同的 j 的个数）

| j 的 source | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|
| orca_math | 16,788 | 16,712 | 14,303 | 13,901 | 13,899 |
| synthetic_math | 11,311 | 10,624 | 9,542 | 9,212 | 9,163 |
| olympiads | 1,295 | 931 | 802 | 802 | 780 |
| cn_k12 | 701 | 645 | 468 | 459 | 270 |
| metamath | 237 | 228 | 181 | 181 | 177 |
| aops_forum | 38 | 5 | 4 | 4 | 4 |
| cn_contest | 37 | 25 | 10 | 10 | 3 |
| olympiads_ref | 17 | 6 | 0 | 0 | 0 |
| inequalities | 16 | 4 | 0 | 0 | 0 |
| number_theory | 10 | 2 | 0 | 0 | 0 |
| amc_aime | 1 | 0 | 0 | 0 | 0 |
| 合计 | 30,451 | 29,182 | 25,310 | 24,569 | 24,296 |

### 按 保留题 i 的 source 拆（每格 = 该步里不同的 i 的个数）

| i 的 source | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|
| orca_math | 7,956 | 7,932 | 6,654 | 6,543 | 6,542 |
| synthetic_math | 7,498 | 7,034 | 6,358 | 6,173 | 6,133 |
| olympiads | 900 | 625 | 507 | 507 | 488 |
| cn_k12 | 625 | 571 | 411 | 403 | 240 |
| metamath | 202 | 196 | 161 | 161 | 157 |
| aops_forum | 91 | 51 | 50 | 50 | 50 |
| amc_aime | 80 | 73 | 69 | 67 | 64 |
| inequalities | 9 | 1 | 0 | 0 | 0 |
| cn_contest | 8 | 4 | 2 | 2 | 2 |
| number_theory | 7 | 2 | 0 | 0 | 0 |
| olympiads_ref | 1 | 0 | 0 | 0 | 0 |
| 合计 | 17,377 | 16,489 | 14,212 | 13,906 | 13,676 |

### 答案类型分布（c3 之后各步，按对计，j 侧和 i 侧分开）

归类（`c_funnel.kind_of`，对 math-verify 解析出的 sympy 值 doit 之后判断）：整数 = Integer；分数 = 非整数的 Rational（百分数按数值归，如 110% → 11/10）；有限小数 = Float（math-verify 把 `29.63`、`12.0` 解析成 Float）；含根号或 π = 含 π 或非整数次幂（√、∛）；其他 = 含变量的式子、等式、区间、对数 / 三角值等。

| 步 | 侧 | 对数 | 整数 | 分数 | 有限小数 | 含根号或π | 其他 |
|---|---|---|---|---|---|---|---|
| c3 | j | 27,188 | 18,086 | 3,104 | 3,661 | 1,063 | 1,274 |
| c3 | i | 27,188 | 18,166 | 3,163 | 3,539 | 1,039 | 1,281 |
| c4 | j | 26,389 | 17,704 | 2,967 | 3,511 | 1,013 | 1,194 |
| c4 | i | 26,389 | 17,777 | 3,019 | 3,405 | 994 | 1,194 |
| c5 | j | 26,097 | 17,666 | 2,956 | 3,509 | 1,007 | 959 |
| c5 | i | 26,097 | 17,736 | 3,009 | 3,404 | 989 | 959 |

- c3 里 answer 含 % 的：两侧合计 3,796 次。

## D. 题组连边的统计（scripts/aplus/d_components.py）

在精确去重后的全部 884,139 道题（load_docs）上。分量编号和遮数组编号存在 `data/aplus/components.parquet`。

遮数规则（`d_components.mask`，按 docs/labeling_rules.md 的字面规则）：在 `normalize(problem, space="collapse")` 上，把写出来的数遮成同一个符号（U+E000）。「数」= 根号里是数字的常数（`\sqrt{3}`、`\sqrt[3]{5}`、`\sqrt3`、`√3`，整体算一个）、阿拉伯数字（带小数点算一个）、英文数词整词（zero…twenty、thirty…ninety、hundred、thousand、million、billion）。紧挨在数前面的负号：前面（跳过空格）是运算对象（字母、数字、已遮的数、`)` `]` `}` `%` `!` `'`）时算运算符、不动，否则算数自带的负号一起遮。运算符、没写出来的系数、其他文字不动；遮完去掉空白再比。规则文档里的例子（2x/3x、(4,5)/(4,-5)、3-i/3+i、r-1/3r-2、x/2/2x、Eight/Ten、√3 等 12 组）自检全部符合。

- 边：near_pairs 454,982 条（J ≥ 0.7，`data/near_pairs.parquet`）；遮数后完全相同的组里有 ≥2 道题的 27,280 组、96,062 道题（组内相邻两道连边，共 68,782 条）。
- 遮数边和 near_pairs 重合的：47,812 条（分母 68,782 条遮数边）。

### 只用 near_pairs（J ≥ 0.7）

- 分量个数 706,890（含只有 1 道题的；分母 884,139 道精确去重后的题）。

| 分量大小 | 分量个数 | 题数 |
|---|---|---|
| 1 | 635,270 | 635,270 |
| 2 | 45,714 | 91,428 |
| 3–5 | 17,331 | 61,707 |
| 6–20 | 8,014 | 76,043 |
| 21–100 | 552 | 18,179 |
| >100 | 9 | 1,512 |

最大的 5 个分量：

| 分量编号 | 大小 | source 构成（前 6） |
|---|---|---|
| 250,396 | 360 | cn_k12 360 |
| 1,926 | 220 | olympiads 184，cn_contest 29，inequalities 4，number_theory 3 |
| 249,965 | 212 | cn_k12 212 |
| 498,112 | 166 | orca_math 166 |
| 497,239 | 120 | orca_math 120 |

从最大的分量（编号 250396，360 道）里随机抽 5 道（`default_rng(20261219).choice`），各前 200 字：

| docs_row | source | 题面前 200 字 |
|---|---|---|
| 339,820 | cn_k12 | The point corresponding to the complex number $i+i^2$ in the complex plane is located in ( ) A: The first quadrant B: The second quadrant C: The third quadrant D: The fourth quadrant |
| 466,399 | cn_k12 | In the complex plane, given the complex number $z= \frac{\|1-i\|+2i}{1-i}$, the point corresponding to $z$ in the complex plane is in $\underline{\hspace{1cm}}$. A: the first quadrant B: the second quad… |
| 472,746 | cn_k12 | If the complex number $z=3-i$, then the point corresponding to $z$ in the complex plane is located in (　).  A: The first quadrant   B: The second quadrant   C: The third quadrant   D: The fourth quadr… |
| 483,692 | cn_k12 | Let $i$ be the imaginary unit. The point corresponding to the complex number $(2+i)(1-i)$ in the complex plane is located in ( ) A: The first quadrant B: The second quadrant C: The third quadrant D: T… |
| 494,171 | cn_k12 | The point corresponding to the complex number $$\frac {i}{3+i}$$ on the complex plane is located in (　　) A: The first quadrant B: The second quadrant C: The third quadrant D: The fourth quadrant |

### 只用遮数后完全相同

- 分量个数 815,357（含只有 1 道题的；分母 884,139 道精确去重后的题）。

| 分量大小 | 分量个数 | 题数 |
|---|---|---|
| 1 | 788,077 | 788,077 |
| 2 | 14,479 | 28,958 |
| 3–5 | 9,215 | 34,075 |
| 6–20 | 3,467 | 29,469 |
| 21–100 | 118 | 3,451 |
| >100 | 1 | 109 |

最大的 5 个分量：

| 分量编号 | 大小 | source 构成（前 6） |
|---|---|---|
| 172,600 | 109 | synthetic_math 106，cn_k12 2，olympiads 1 |
| 702,224 | 67 | synthetic_math 67 |
| 461,091 | 61 | synthetic_math 58，orca_math 2，cn_k12 1 |
| 701,994 | 60 | synthetic_math 60 |
| 383,265 | 57 | synthetic_math 55，cn_k12 2 |

从最大的分量（编号 172600，109 道）里随机抽 5 道（`default_rng(20261219).choice`），各前 200 字：

| docs_row | source | 题面前 200 字 |
|---|---|---|
| 758,915 | synthetic_math | What is the remainder when $3^{123}$ is divided by 7? |
| 827,018 | synthetic_math | What is the remainder when $23^{2005}$ is divided by 36? |
| 835,282 | synthetic_math | What is the remainder when $17^{33}$ is divided by 7? |
| 839,115 | synthetic_math | What is the remainder when $3^{1503}$ is divided by 7? |
| 857,953 | synthetic_math | What is the remainder when $3^{2040}$ is divided by 11? |

### 两种边合起来

- 分量个数 693,960（含只有 1 道题的；分母 884,139 道精确去重后的题）。

| 分量大小 | 分量个数 | 题数 |
|---|---|---|
| 1 | 621,019 | 621,019 |
| 2 | 45,616 | 91,232 |
| 3–5 | 17,829 | 63,662 |
| 6–20 | 8,841 | 85,190 |
| 21–100 | 644 | 21,208 |
| >100 | 11 | 1,828 |

最大的 5 个分量：

| 分量编号 | 大小 | source 构成（前 6） |
|---|---|---|
| 249,640 | 360 | cn_k12 360 |
| 1,924 | 220 | olympiads 184，cn_contest 29，inequalities 4，number_theory 3 |
| 249,209 | 212 | cn_k12 212 |
| 136,374 | 176 | synthetic_math 170，olympiads 2，cn_k12 2，aops_forum 1，metamath 1 |
| 496,345 | 166 | orca_math 166 |

从最大的分量（编号 249640，360 道）里随机抽 5 道（`default_rng(20261219).choice`），各前 200 字：

| docs_row | source | 题面前 200 字 |
|---|---|---|
| 339,820 | cn_k12 | The point corresponding to the complex number $i+i^2$ in the complex plane is located in ( ) A: The first quadrant B: The second quadrant C: The third quadrant D: The fourth quadrant |
| 466,399 | cn_k12 | In the complex plane, given the complex number $z= \frac{\|1-i\|+2i}{1-i}$, the point corresponding to $z$ in the complex plane is in $\underline{\hspace{1cm}}$. A: the first quadrant B: the second quad… |
| 472,746 | cn_k12 | If the complex number $z=3-i$, then the point corresponding to $z$ in the complex plane is located in (　).  A: The first quadrant   B: The second quadrant   C: The third quadrant   D: The fourth quadr… |
| 483,692 | cn_k12 | Let $i$ be the imaginary unit. The point corresponding to the complex number $(2+i)(1-i)$ in the complex plane is located in ( ) A: The first quadrant B: The second quadrant C: The third quadrant D: T… |
| 494,171 | cn_k12 | The point corresponding to the complex number $$\frac {i}{3+i}$$ on the complex plane is located in (　　) A: The first quadrant B: The second quadrant C: The third quadrant D: The fourth quadrant |

## 对不上 / 缺失 / 还未知

### 对不上

- 没有：所有检查项都和期望值一致（期望值是之前报过的数；见各节）。

### 缺失

- 没有。

### 还未知（需要你定，或查不到）

- c2 的「多个值」把 ≥2 个元素的 Tuple / FiniteSet / Matrix 都算进去（c1 两侧合计 Tuple 665、FiniteSet 587、Matrix 469 次）；坐标、向量算不算「一个答案」要你定
- math-verify 把 a<b 的 (a, b) 解析成开区间（一个值）、a≥b 的解析成 Tuple（多个值）：c2 里任一侧是「圆括号二元、被解析成 Interval」的 181 对，c5 里 135 对
- verify 默认按 6 位小数比较：两个方向都判相等的 4,228 对里，有 18 对两边数值其实不同（如 1/(2·3^49) vs 1/(2·3^59)、8 vs 8%），被 c3 去掉了
- verify 出错（超时等）7 对，没进 c3
- 遮数规则的边界（需要你定）：π、e 这类字母常数不遮；序数词（first、second…）不遮；\frac{1}{2} 遮成 \frac{□}{□}，和 0.5 遮成的 □ 不同；代词 one（如 no one）会被当成数词遮掉
- 只用 near_pairs 时最大分量 360 道，抽出的 5 道都是 cn_k12「复数对应的点在第几象限」选择题、题面里的复数式子各不相同：J ≥ 0.7 的边会把同一种问法、不同的题连成一个分量
- data/near_pairs.parquet（2026-12-04 19:45）比生成脚本 scripts/lsh_pairs.py 的提交（32bac1e 2026-12-04 21:06）早：先跑后提交，跑的时候的脚本和提交的版本是否完全一样，git 里查不到
- data/raw/numinamath15.parquet（2026-11-28 18:40）比生成脚本 scripts/download_data.py 的提交（eecfa0f 2026-11-28 22:36）早：先跑后提交，跑的时候的脚本和提交的版本是否完全一样，git 里查不到
- data/rule_candidates_085.txt 的生成脚本：12-12 会话里的临时脚本（scratchpad，不在仓库，已不存在）
- data/rule_candidates_085_v2.txt 的生成脚本：12-12 会话里的临时脚本（scratchpad，不在仓库，已不存在）
- data/triggers_085.parquet（2026-12-07 23:13）比生成脚本 scripts/near_triggers.py 的提交（003e0b2 2026-12-07 23:42）早：先跑后提交，跑的时候的脚本和提交的版本是否完全一样，git 里查不到
- SFT 数据：没备份 LlamaFactory 的 dataset_info.json，「gsm8k_train → gsm8k_train.json」按名字推断
- C 的 c1–c5、多个值、多小问规则、答案类型归类，以及 D 的遮数规则，都是我按你给的描述写的操作定义，不是定稿；数出来的数只用于你定方案。

### 其他说明

- checks_align.json：7 / 7 项检查通过
- checks_b.json：17 / 17 项检查通过
- checks_c.json：12 / 12 项检查通过
- checks_d.json：17 / 17 项检查通过
- checks_gsm8k.json：1 / 1 项检查通过
- checks_inventory.json：1 / 1 项检查通过
- question_type 里的 NaN 是字面字符串 'NaN'（全部 5,085 道），c5 只去掉 proof、MCQ，NaN 和 other 留着
- GSM8K：openai/gsm8k / main / train，revision 740312add88f781978c0658806c59bc2815b9866，7,473 行，列 ['question', 'answer']，文件 data/raw/gsm8k_train.parquet
- data/judge_all_085_fixed.jsonl 比 fix_failed.py 的提交早：12-13 那次会话里，fix_failed.py 跑完生成这个文件以后没有再改过就提交了（9f75e5b），可以视为同一版本。
- B 里 import 的 scripts/full_error_rate.py 是工作区版本：含 12-13 未提交的格式修改和一个 assert，计算逻辑没变。
- 环境：这一轮往 mathdedup 装了 math-verify 0.9.0（antlr4-python3-runtime 4.13.2，sympy 1.14.0，latex2sympy2_extended 1.11.0）；其余没动。

## 这一轮新写的文件（都没提交）

| 路径 | 大小 | 行数 | 列 |
|---|---|---|---|
| data/aplus/checks_align.json | 0.00 MB | — | JSON |
| data/aplus/checks_b.json | 0.00 MB | — | JSON |
| data/aplus/checks_c.json | 0.00 MB | — | JSON |
| data/aplus/checks_d.json | 0.00 MB | — | JSON |
| data/aplus/checks_gsm8k.json | 0.00 MB | — | JSON |
| data/aplus/checks_inventory.json | 0.00 MB | — | JSON |
| data/aplus/components.parquet | 20.40 MB | 884,139 行 | docs_row, mask_group, comp_near, comp_mask, comp_union |
| data/aplus/docs_meta.parquet | 136.83 MB | 884,139 行 | docs_row, raw_row, exact_group_size, in_conflict, source, question_type, problem_type, answer, problem |
| data/aplus/gsm8k_revision.json | 0.00 MB | — | JSON |
| data/aplus/item_state.parquet | 0.42 MB | 66,151 行 | j, state, n_triggers |
| data/aplus/pair_state.parquet | 0.97 MB | 71,405 行 | j, i, state, J, p1_rule_label, p2_rule_label |
| data/aplus/variant_pairs.parquet | 1.14 MB | 32,818 行 | j, i, state, J, p1_rule_label, p2_rule_label, j_source, j_qtype, j_answer, j_in_conflict, i_source, i_qtype, i_answer, i_in_conflict, j_status, j_container, j_n, j_kind, j_value, j_num, i_status, i_container, i_n, i_kind, i_value, i_num, eq_ji, eq_ij, verify_error, c1, c2, c3, c4, j_multipart, i_multipart, c5 |
| data/raw/gsm8k_train.parquet | 2.25 MB | 7,473 行 | question, answer |
| results/aplus/step0_report.md | 0.03 MB | 391 行（文本） | — |
| results/aplus/trace10.md | 0.01 MB | 225 行（文本） | — |

