# A+ 第 1 步：合格条件 v1、题组 v1、切分（v1）

生成时间 2026-12-19 20:12。脚本在 `scripts/aplus/`，在仓库根目录按顺序跑：`python scripts/aplus/e_qualify.py` → `python scripts/aplus/split_check.py --selftest` → `python scripts/aplus/split_check.py` → `python scripts/aplus/report1.py`。没调 API、没训练；第 0 步及以前的文件都没覆盖。用新版 split_check 重跑时覆盖了第 1 步自己的切分输出和本报告，覆盖前都先备份到 data/aplus/backup_split_v1_old/。i、j、pid 都是 load_docs() 的行号（= docs_row）。每个数后面写了出处和分母。

用时（秒）：e_qualify 121，split_selftest 0.24，split_check 1484；合计 1605 秒。


## 一、c1–c9 漏斗（scripts/aplus/e_qualify.py）

出发点：37,804 道删错题（`data/aplus/item_state.parquet` 的 state = diff）。c1–c5 是第 0 步的口径（`data/aplus/variant_pairs.parquet`，本脚本重算后逐对一致），c6–c9 是规则 v1。每一步在上一步基础上再加一个条件；单位是 (j, i) 对（j = 被删题，i = 触发它的保留题）。「题数」= 该步里 j 和 i 合起来不同的题；「题组数」= 该步的对所在的不同 family（family = `components.parquet` 的 comp_union；已核对 c1 的 32,818 对 j、i 都在同一个 family，所以按 j 数和按 i 数一样）。逐对明细在 `data/aplus/funnel_v1.parquet`。

| 步 | 条件 | 对数 | j 数 | i 数 | 题数（j∪i） | 题组数 | 这一步去掉的对 |
|---|---|---|---|---|---|---|---|
| c1 | 删错题里第一遍 rule_label = VARIANT 的对 | 32,818 | 30,451 | 17,377 | 47,828 | 10,024 | — |
| c2 | + 两边 answer 都解析出恰好一个值 | 31,428 | 29,182 | 16,489 | 45,671 | 9,481 | 1,390 |
| c3 | + 两个方向 verify 都判不相等 | 27,188 | 25,310 | 14,212 | 39,522 | 8,405 | 4,240 |
| c4 | + 两边都不在答案冲突组 | 26,389 | 24,569 | 13,906 | 38,475 | 8,265 | 799 |
| c5 | + 不是 proof / MCQ，answer 不像多个小问 | 26,097 | 24,296 | 13,676 | 37,972 | 8,107 | 292 |
| c6 | + 两边答案类型都是 整数 / 分数 / 有限小数 | 23,738 | 22,114 | 12,112 | 34,226 | 7,118 | 2,359 |
| c7a | + 两边 answer 原文都不含 % | 21,909 | 20,417 | 11,243 | 31,660 | 6,672 | 1,829 |
| c7b | + 两边题面最后一句都不含 percent / percentage / % | 21,464 | 19,999 | 11,051 | 31,050 | 6,561 | 445 |
| c8 | + 两边 source 都不是 metamath | 21,279 | 19,817 | 10,903 | 30,720 | 6,436 | 185 |
| c9 | + 遮数后完全相同（d_components.mask） | 17,386 | 16,507 | 9,264 | 25,771 | 5,584 | 3,893 |

分母：每一行的对数是上一行的子集；「这一步去掉的对」= 上一行对数 − 本行对数。

### 按 j 的 source 拆

#### 按 j 的 source 拆：j 数（每格 = 该步里不同的 j）

| j 的 source | c1 | c2 | c3 | c4 | c5 | c6 | c7a | c7b | c8 | c9 |
|---|---|---|---|---|---|---|---|---|---|---|
| orca_math | 16,788 | 16,712 | 14,303 | 13,901 | 13,899 | 13,855 | 12,215 | 11,849 | 11,849 | 10,347 |
| synthetic_math | 11,311 | 10,624 | 9,542 | 9,212 | 9,163 | 7,358 | 7,302 | 7,261 | 7,247 | 5,666 |
| olympiads | 1,295 | 931 | 802 | 802 | 780 | 605 | 605 | 594 | 594 | 423 |
| cn_k12 | 701 | 645 | 468 | 459 | 270 | 123 | 123 | 123 | 123 | 71 |
| metamath | 237 | 228 | 181 | 181 | 177 | 168 | 168 | 168 | 0 | 0 |
| aops_forum | 38 | 5 | 4 | 4 | 4 | 2 | 1 | 1 | 1 | 0 |
| cn_contest | 37 | 25 | 10 | 10 | 3 | 3 | 3 | 3 | 3 | 0 |
| olympiads_ref | 17 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| inequalities | 16 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| number_theory | 10 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| amc_aime | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 合计 | 30,451 | 29,182 | 25,310 | 24,569 | 24,296 | 22,114 | 20,417 | 19,999 | 19,817 | 16,507 |

#### 按 j 的 source 拆：对数

| j 的 source | c1 | c2 | c3 | c4 | c5 | c6 | c7a | c7b | c8 | c9 |
|---|---|---|---|---|---|---|---|---|---|---|
| orca_math | 18,082 | 18,004 | 15,376 | 14,943 | 14,941 | 14,895 | 13,127 | 12,739 | 12,739 | 10,902 |
| synthetic_math | 12,305 | 11,505 | 10,288 | 9,932 | 9,880 | 7,913 | 7,853 | 7,807 | 7,793 | 5,968 |
| olympiads | 1,323 | 955 | 824 | 824 | 802 | 623 | 623 | 612 | 612 | 437 |
| cn_k12 | 745 | 688 | 502 | 492 | 287 | 131 | 131 | 131 | 131 | 79 |
| metamath | 244 | 234 | 184 | 184 | 180 | 171 | 171 | 171 | 0 | 0 |
| aops_forum | 38 | 5 | 4 | 4 | 4 | 2 | 1 | 1 | 1 | 0 |
| cn_contest | 37 | 25 | 10 | 10 | 3 | 3 | 3 | 3 | 3 | 0 |
| olympiads_ref | 17 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| inequalities | 16 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| number_theory | 10 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| amc_aime | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 合计 | 32,818 | 31,428 | 27,188 | 26,389 | 26,097 | 23,738 | 21,909 | 21,464 | 21,279 | 17,386 |

#### 按 j 的 source 拆：题组数（一个题组里的 j 来自几个 source 时，每个 source 各算一次，所以合计可能大于上表的题组数）

| j 的 source | c1 | c2 | c3 | c4 | c5 | c6 | c7a | c7b | c8 | c9 |
|---|---|---|---|---|---|---|---|---|---|---|
| synthetic_math | 4,483 | 4,278 | 3,970 | 3,881 | 3,857 | 3,079 | 3,055 | 3,046 | 3,042 | 2,533 |
| orca_math | 4,091 | 4,077 | 3,571 | 3,525 | 3,524 | 3,511 | 3,090 | 2,995 | 2,995 | 2,789 |
| olympiads | 700 | 488 | 407 | 407 | 395 | 303 | 303 | 296 | 296 | 207 |
| cn_k12 | 481 | 442 | 313 | 308 | 197 | 101 | 101 | 101 | 101 | 56 |
| metamath | 180 | 176 | 145 | 145 | 141 | 133 | 133 | 133 | 0 | 0 |
| aops_forum | 37 | 5 | 4 | 4 | 4 | 2 | 1 | 1 | 1 | 0 |
| cn_contest | 36 | 24 | 9 | 9 | 3 | 3 | 3 | 3 | 3 | 0 |
| olympiads_ref | 17 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| inequalities | 16 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| number_theory | 9 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| amc_aime | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 合计 | 10,051 | 9,502 | 8,419 | 8,279 | 8,121 | 7,132 | 6,686 | 6,575 | 6,438 | 5,585 |

## 二、c6–c9 每一步的细节

### c6 答案类型（分母：c5 的 26,097 对）

答案类型是第 0 步 `c_funnel.kind_of` 的分类（对 math-verify 解析出的值 doit 后判断：整数 = Integer；分数 = 非整数的 Rational，百分数按数值归，如 110% → 11/10；有限小数 = Float；含根号或π；其他 = 含变量、等式、区间、对数 / 三角值等）。坐标、向量在 c2 已经按「多个值」去掉；被解析成开区间的 (a, b) 归在「其他」，在这一步去掉。行 = j 的类型，列 = i 的类型：

| j \ i | 整数 | 分数 | 有限小数 | 含根号或π | 其他 |
|---|---|---|---|---|---|
| 整数 | 16,296 | 309 | 810 | 129 | 122 |
| 分数 | 299 | 2,362 | 231 | 22 | 42 |
| 有限小数 | 850 | 268 | 2,313 | 53 | 25 |
| 含根号或π | 143 | 26 | 40 | 753 | 45 |
| 其他 | 148 | 44 | 10 | 32 | 725 |

- c6 留下 23,738 对（两边都在 整数 / 分数 / 有限小数 里），去掉 2,359 对。

### c7a answer 含 %（分母：c6 的 23,738 对）

- 去掉 1,829 对：j 侧含 % 1,799，i 侧含 % 1,788，两侧都含 1,758。

### c7b 最后一句问百分数（分母：c7a 的 21,909 对）

「最后一句」的切法（`e_qualify.sentences`）：在原始题面上，按句末标点 `.` `?` `!` `。` `？` `！`（后面可以跟引号、右括号、`$`）再接空白的地方切句，取最后一句；缩写 Mr. Mrs. Ms. Dr. Prof. St. Mt. Jr. Sr. vs. Rs. approx. e.g. i.e. 后面的点不切（orca_math 里 `Rs. 500` 很常见）。匹配不分大小写的 `percent`（含 percentage、percents）或 `%`。

- 去掉 445 对：j 侧最后一句命中 433，i 侧命中 440，两侧都命中 428。其中命中的那句其实是题末的表格或 asy 代码（含 `\begin{`、`[asy]` 或 `\hline`，且没有 ?）的：28 对（这类题问句在表格前面，表格是最后一「句」）。
- 随机 5 个被去掉的对（`DataFrame.sample(random_state=20261219)`），两边的最后一句：

| j | i | j 的最后一句 | i 的最后一句 |
|---|---|---|---|
| 594,554 | 573,675 | What is the number that represents 90% of the population? | What is the number that represents 90% of the population? |
| 606,017 | 586,328 | if a is paid 150 percent of the sum paid to b , how much is b paid per week ? | if a is paid 150 percent of the sum paid to b , how much is b paid per week ? |
| 667,283 | 626,992 | How long will it take to drain the pool? | if the pool is 60 feet wide by 150 feet long by 10 feet deep and is currently at 80 % capacity , how long will it take to drain the pool ? |
| 791,808 | 763,899 | \begin{tabular}{ \|c \| c\|} \hline \textbf{Type of Car} & \textbf{$\%$ of Total Cars Sold} \\ \hline Audi & $12\%$ \\ \hline Toyota & $18\%$ \\ \hline A… | \begin{tabular}{ \|c \| c\|} \hline \textbf{Type of Car} & \textbf{$\%$ of Total Cars Sold} \\ \hline Audi & $10\%$ \\ \hline Toyota & $20\%$ \\ \hline A… |
| 868,691 | 810,908 | [asy] size(150); real ticklen=3; real tickspace=2;  real ticklength=0.1cm; real axisarrowsize=0.14cm; pen axispen=black+1.3bp; real vectorarrowsize=0.… | [asy] size(150); real ticklen=3; real tickspace=2;  real ticklength=0.1cm; real axisarrowsize=0.14cm; pen axispen=black+1.3bp; real vectorarrowsize=0.… |

- 对照（不改口径，只报数；分母 c7b 的 21,464 对）：
  - 题面别处（不在最后一句）出现 percent / % 而被保留的：2,088 对（这是你说要保留的那类）。
  - 如果再查「最后一个含 ? 的句子」（问句后面还跟着别的句子时，最后一句不是问句），会多去掉：15 对。
  - 最后一句写成 `per cent`（中间有空格、没被匹配到）的：0 对。

  「最后一个含 ? 的句子」会多去掉的对（随机 5 个）：

| j | i | j 的最后一句 | j 的最后一个问句 |
|---|---|---|---|
| 3,926 | 3,918 | Assume that all the energy released upon impact goes into melting the snow. | Determine what percentage of the snowball will melt if it is launched towards the wall at a speed of $\frac{v}{2}$? |
| 639,592 | 550,915 | ) | if the number of votes against the proposal was 40 percent of the total vote , what was the total number of votes cast ? |
| 679,878 | 588,091 | ) | if the price of 2 chairs and 1 table is 60 % of the price of 1 chair and 2 tables , and the price of 1 table and 1 chair… |
| 688,225 | 584,282 | what is the bill amount each person shared . | total dinning bill of 3 people was $ 139.00 and 10 % tip divided the bill evenly ? |
| 808,107 | 806,615 | Express your answer as a dollar value rounded to the nearest cent. | How much money should I invest at an annually compounded interest rate of 6% so that I have $600,000 in eight years? |

### c8 metamath（分母：c7b 的 21,464 对）

- 去掉 185 对、182 道 j：j 是 metamath 171 对，i 是 metamath 185 对，两边都是 171 对。
- 你说的「约 177 道」是 c5 时 j 为 metamath 的不同 j 数（177，第 0 步 source 表）；c6–c7b 先去掉了一部分，所以到 c8 实际少 182 道 j。

### c9 遮数后完全相同（分母：c8 的 21,279 对）

- 留下 17,386 对，去掉 3,893 对（18.3%）。遮数规则就是建题组用的 `d_components.mask`（第 0 步报告 D 节有完整描述）。
- 随机 5 个被去掉的对，遮数后第一个不同的地方前后各 35 字（遮掉的数显示成 □，空白已去掉）：

| j | i | j 遮数后 | i 遮数后 |
|---|---|---|---|
| 610,604 | 583,342 | othatthesumiscompletelydivisibleby□ | othatthesumiscompletelydivisibleby□? |
| 657,693 | 553,659 | of□ticketsweresoldforatotalcostof$□.howmanymoreticketsweresoldthatnigh | of□ticketsweresoldforatotalcostof$□,□.howmanymoreticketsweresoldthatni |
| 658,645 | 561,422 | hespeedoftheboatinstillwateris□km/hr.howfardoestheboatgoagainstthestre | hespeedoftheboatinstillwateris□km/h.howfardoestheboatgoagainstthestrea |
| 767,229 | 752,839 | handonastandardclockwhenitindicates□:□? | handonastandardclockwhenitindicates$□$:$□$? |
| 832,864 | 800,746 | in$\triangle{abc}$withsidelengths$ab= | intriangle$\triangle{abc}$withsidelen |

- 对照（不改口径，只报数；分母是被 c9 去掉的 3,893 对）：字面规则下，写法差异也会让遮完不同。两边先去掉千分位逗号（`1,200` → `1200`，否则算两个数）再遮数就相同的 52 对；先去掉 `$` 再遮数就相同的 212 对；两样都去 264 对。其余的差异还包括单位写法（km/hr 和 km/h）、多一个词、末尾标点等，没有逐类统计。
- 另一份独立实现 `split_check.mask_numbers` 在 c8 的 21,279 对上：和 `d_components.mask` 判得一致 21,279 对（100.0%），不一致 0 对（d 判相同、split 判不同 0；d 判不同、split 判相同 0）。

## 三、两道 bad case（trace10 第 2、5 道）

### trace10 第 2 道：j = 272054（metamath）/ i = 269724（metamath）

**j 的 answer**：`-3`；**i 的 answer**：`4`

**j 的完整题面**

```
Harry is counting the hours that he sleeps. On Monday night, he sleeps for 8 hours. On Tuesday night, he sleeps for x hours. On Wednesday night, he sleeps for 8 hours. On Thursday night, he sleeps for 10 hours. On Friday night he sleeps for 7 hours. The average number of hours that Harry sleeps in one night is 8. What is the value of unknown variable x? What is the value of unknown variable x?
```

**i 的完整题面**

```
Harry is counting the hours that he sleeps. On Monday night, he sleeps for x hours. On Tuesday night, he sleeps for 7 hours. On Wednesday night, he sleeps for 8 hours. On Thursday night, he sleeps for 10 hours. On Friday night he sleeps for 7 hours. The average number of hours that Harry sleeps in one night is 8. What is the value of unknown variable x? What is the value of unknown variable x?
```

**J 是精确值还是 MinHash 估计**：精确值。`scripts/lsh_pairs.py` 里 LSH 只用来召回候选（签名估计 ≥ 0.5 的才往下算），存进 near_pairs 的 J 是 `jaccard(sh(texts[i]), sh_j)`，即真实 Jaccard；triggers 的 J 从 near_pairs 来。
按同样的切法重算（`normalize` 默认参数：NFKC + 小写 + 去掉所有空白；按字符切 5-gram；`near_dedup.jaccard`）：j 的片段集合 189 个、i 的 189 个，交集 189，并集 189，J = 1.000000（triggers 里 1.000000，near_pairs 里 1.000000；作对照，同一套 128 位 MinHash 签名的估计值是 1.0000）。

- j 有、i 没有的片段（0 个）：无
- i 有、j 没有的片段（0 个）：无
- 两边 normalize 后的文本长度 320 / 320，第一个不同的位置 61：j `…eeps.onmondaynight,hesleepsfor8hours.ontuesdaynight,hesleeps…`，i `…eeps.onmondaynight,hesleepsforxhours.ontuesdaynight,hesleeps…`。片段集合只记「出现过哪些 5 个字的片段」，不记位置和次数：两题只是把 8 和 x 换了位置，换过去的片段在另一题的别处都出现过，所以集合完全一样，J = 1。

**在哪一步被去掉**：c8。各条件单独看是否满足，以及累加后是否还在：

| 步 | 条件 | 这条单独满足 | 累加后还在 |
|---|---|---|---|
| c1 | 删错题里第一遍 rule_label = VARIANT 的对 | 是 | 是 |
| c2 | + 两边 answer 都解析出恰好一个值 | 是 | 是 |
| c3 | + 两个方向 verify 都判不相等 | 是 | 是 |
| c4 | + 两边都不在答案冲突组 | 是 | 是 |
| c5 | + 不是 proof / MCQ，answer 不像多个小问 | 是 | 是 |
| c6 | + 两边答案类型都是 整数 / 分数 / 有限小数 | 是 | 是 |
| c7a | + 两边 answer 原文都不含 % | 是 | 是 |
| c7b | + 两边题面最后一句都不含 percent / percentage / % | 是 | 是 |
| c8 | + 两边 source 都不是 metamath | 否 | 否 |
| c9 | + 遮数后完全相同（d_components.mask） | 否 | 否 |

- j_kind 整数，i_kind 整数；j 最后一句 `What is the value of unknown variable x?`；i 最后一句 `What is the value of unknown variable x?`；遮数后相同：否

### trace10 第 5 道：j = 649999（orca_math）/ i = 580291（orca_math）

**j 的 answer**：`100`；**i 的 answer**：`80\%`

**j 的完整题面**

```
On a certain transatlantic crossing, some percent of a ship's passengers held round-trip tickets and also took their cars aboard the ship. If 80 percent of the passengers with round-trip tickets did not take their cars aboard the ship, what percent of the ship's passengers held round-trip tickets?
```

**i 的完整题面**

```
On a certain transatlantic crossing, 40 percent of a ship's passengers held round-trip tickets and also took their cars aboard the ship. If 50 percent of the passengers with round-trip tickets did not take their cars aboard the ship, what percent of the ship's passengers held round-trip tickets?
```

**在哪一步被去掉**：c7a。各条件单独看是否满足，以及累加后是否还在：

| 步 | 条件 | 这条单独满足 | 累加后还在 |
|---|---|---|---|
| c1 | 删错题里第一遍 rule_label = VARIANT 的对 | 是 | 是 |
| c2 | + 两边 answer 都解析出恰好一个值 | 是 | 是 |
| c3 | + 两个方向 verify 都判不相等 | 是 | 是 |
| c4 | + 两边都不在答案冲突组 | 是 | 是 |
| c5 | + 不是 proof / MCQ，answer 不像多个小问 | 是 | 是 |
| c6 | + 两边答案类型都是 整数 / 分数 / 有限小数 | 是 | 是 |
| c7a | + 两边 answer 原文都不含 % | 否 | 否 |
| c7b | + 两边题面最后一句都不含 percent / percentage / % | 否 | 否 |
| c8 | + 两边 source 都不是 metamath | 是 | 否 |
| c9 | + 遮数后完全相同（d_components.mask） | 否 | 否 |

- j_kind 整数，i_kind 分数；j 最后一句 `If 80 percent of the passengers with round-trip tickets did not take their cars aboard the ship, what percent of the shi…`；i 最后一句 `If 50 percent of the passengers with round-trip tickets did not take their cars aboard the ship, what percent of the shi…`；遮数后相同：否

## 四、三种判法对照（探索性，只用已有的 100 道标注，不新标）

`results/labels_085.csv` 的 100 道，每道取 J 最高的那一对（并列取 i 小的）。人工 number 类 = label diff 且 reason number（1–30 有 15 道，31–100 有 33 道）；condition、number_condition、same 都算负类。

- 「judge 判 VARIANT」用全量跑的第一遍 rule_label（`data/judge_all_085_fixed.jsonl`，经 `data/aplus/pair_state.parquet`），就是漏斗 c1 用的那份。作对照：和调 prompt 时的 `judge_085_v3.csv` 第一遍 rule_label 比，100 对里不同的有 2 对。
- 「遮数相同且数字不同」= `d_components.mask` 遮完相同，且两边 `normalize` 文本不同（精确去重后的两道题文本一定不同，所以遮完相同时不同的只能是数）。

| 题号段 | 判法 | 保留数 | 其中人工 number | precision（分母 = 保留数） | recall（分母 = 人工 number 数） |
|---|---|---|---|---|---|
| 1–30（调过 prompt） | 只用 judge 判 VARIANT | 18 | 15 | 15/18 = 83.3% | 15/15 = 100.0% |
| 1–30（调过 prompt） | 只用遮数相同且数字不同 | 12 | 10 | 10/12 = 83.3% | 10/15 = 66.7% |
| 1–30（调过 prompt） | 两者都满足 | 10 | 10 | 10/10 = 100.0% | 10/15 = 66.7% |
| 31–100 | 只用 judge 判 VARIANT | 37 | 33 | 33/37 = 89.2% | 33/33 = 100.0% |
| 31–100 | 只用遮数相同且数字不同 | 33 | 29 | 29/33 = 87.9% | 29/33 = 87.9% |
| 31–100 | 两者都满足 | 30 | 29 | 29/30 = 96.7% | 29/33 = 87.9% |
| 全部 100 | 只用 judge 判 VARIANT | 55 | 48 | 48/55 = 87.3% | 48/48 = 100.0% |
| 全部 100 | 只用遮数相同且数字不同 | 45 | 39 | 39/45 = 86.7% | 39/48 = 81.2% |
| 全部 100 | 两者都满足 | 40 | 39 | 39/40 = 97.5% | 39/48 = 81.2% |

各判法和人工 number 类不一致的题号（全部 100 道）：

| 判法 | 多留的（人工不是 number） | 题号 | 漏掉的（人工是 number） | 题号 |
|---|---|---|---|---|
| 只用 judge 判 VARIANT | 7 | 14, 23, 24, 34, 46, 67, 68 | 0 | — |
| 只用遮数相同且数字不同 | 6 | 3, 21, 32, 35, 48, 67 | 9 | 1, 5, 17, 28, 29, 45, 56, 57, 76 |
| 两者都满足 | 1 | 67 | 9 | 1, 5, 17, 28, 29, 45, 56, 57, 76 |

注意：人工标注就是按遮数的字面规则标的（docs/labeling_rules.md），所以「只用遮数」那一行和标注之间有循环，不能当成遮数规则的独立准确率；1–30 是调 prompt 时看过的，judge 在这一段的数偏乐观。

## 五、题组 v1 和变式题组

family_id = `data/aplus/components.parquet` 的 comp_union：near_pairs 的边（J ≥ 0.7）+ 遮数后完全相同的边，求连通分量（第 0 步 D 节）。它只用于防泄漏切分：同一个 family 里的题不自动算数字变式，V 组回补和测试集用的只是 c9 合格对。

- 断言：c9 的 17,386 个合格对，i 和 j 都在同一个 family —— 成立。
- 变式题组（含至少一个 c9 合格对的 family）：5,584 个，共 55,374 道题（分母：comp_union 的 693,960 个 family、884,139 道题）。
- 大小（family 里全部的题，不只是合格对里的题）：P50 7，P95 24，P99 51，最大 176（`numpy.percentile` 默认线性插值）。每个变式题组的合格对数：P50 2，最大 135。

| 大小 | 变式题组数 | 题数 |
|---|---|---|
| 1 | 0 | 0 |
| 2 | 559 | 1,118 |
| 3–5 | 1,466 | 5,866 |
| 6–20 | 3,153 | 33,965 |
| 21–100 | 400 | 13,611 |
| >100 | 6 | 814 |

按主要 source 拆（主要 source = 题组里题数最多的 source，并列取字母序靠前的；分母 = 变式题组数）：

| 主要 source | 变式题组数 | 题数 | c9 合格对数 |
|---|---|---|---|
| orca_math | 2,787 | 28,751 | 10,899 |
| synthetic_math | 2,530 | 25,348 | 5,967 |
| olympiads | 206 | 931 | 434 |
| cn_k12 | 56 | 322 | 79 |
| aops_forum | 2 | 10 | 4 |
| metamath | 2 | 9 | 2 |
| amc_aime | 1 | 3 | 1 |
| 合计 | 5,584 | 55,374 | 17,386 |

最大的 10 个变式题组，各随机抽 3 道（`default_rng(20261219)` 依次抽，前 150 字）：

| family_id | 大小 | 合格对数 | source 构成（前 3） | pid | source | 题面前 150 字 |
|---|---|---|---|---|---|---|
| 136,374 | 176 | 23 | synthetic_math 170，olympiads 2，cn_k12 2 | 759,913 | synthetic_math | What is the remainder when $3^{2007}$ is divided by 8? |
| 136,374 | 176 | 23 | synthetic_math 170，olympiads 2，cn_k12 2 | 830,087 | synthetic_math | What is the remainder when $13^{1033}$ is divided by $50$? |
| 136,374 | 176 | 23 | synthetic_math 170，olympiads 2，cn_k12 2 | 843,862 | synthetic_math | What is the remainder when $9^{123}$ is divided by 7? |
| 496,345 | 166 | 135 | orca_math 166 | 548,083 | orca_math | A train running at the speed of 54 km/hr crosses a pole in 9 seconds. What is the length of the train in meters? |
| 496,345 | 166 | 135 | orca_math 166 | 558,459 | orca_math | a train running at the speed of 48 km / hr crosses a pole in 9 seconds . what is the length of the train ? |
| 496,345 | 166 | 135 | orca_math 166 | 609,031 | orca_math | a train running at the speed of 52 km / hr crosses a pole in 9 seconds . find the length of the train ? |
| 495,242 | 133 | 4 | orca_math 133 | 577,221 | orca_math | Kamal obtained 96 marks in English, some marks in Mathematics, 82 in Physics, 67 in Chemistry, and 85 in Biology. His average marks are 79. What are h… |
| 495,242 | 133 | 4 | orca_math 133 | 630,207 | orca_math | David obtained 72 marks in English, 60 in Mathematics, 35 in Physics, 62 in Chemistry and some marks in Biology. His average marks are 62.6. What mark… |
| 495,242 | 133 | 4 | orca_math 133 | 686,276 | orca_math | Kamal obtained 66 marks in English, 65 in Mathematics, 77 in Physics, some marks in Chemistry, and 75 in Biology (out of 100). His average marks are 6… |
| 495,475 | 120 | 47 | orca_math 120 | 598,056 | orca_math | the average weight of 8 person ' s increases by 2.5 kg when a new person comes in place of one of them weighing 45 kg . what is the weight of the new … |
| 495,475 | 120 | 47 | orca_math 120 | 648,659 | orca_math | The average weight of 6 persons increases by 2.5 kg when a new person comes in place of one of them weighing 65 kg. What might be the weight of the ne… |
| 495,475 | 120 | 47 | orca_math 120 | 678,959 | orca_math | the average weight of 8 person ' s increases by 3.5 kg when a new person comes in place of one of them weighing 65 kg . what might be the weight of th… |
| 496,112 | 117 | 36 | orca_math 117 | 621,576 | orca_math | In what time will a train 800 m long cross an electric pole, if its speed is 180 km/hr? |
| 496,112 | 117 | 36 | orca_math 117 | 650,095 | orca_math | In what time will a train 300 meters long cross an electric pole, if its speed is 90 km/hr? |
| 496,112 | 117 | 36 | orca_math 117 | 671,641 | orca_math | in what time will a train 100 meters long cross an electric pole , if its speed is 126 km / hr |
| 496,736 | 102 | 30 | orca_math 102 | 609,600 | orca_math | A 120.00001 meters long train running at the speed of 120 kmph crosses another train running in opposite direction at the speed of 80 kmph in 9 second… |
| 496,736 | 102 | 30 | orca_math 102 | 650,002 | orca_math | A 290 meters long train running at the speed of 120 kmph crosses another train running in opposite direction at the speed of 80 kmph in 9 seconds. Wha… |
| 496,736 | 102 | 30 | orca_math 102 | 666,936 | orca_math | a 300 meter long train running at the speed of 120 kmph crosses another train running in the opposite direction at the speed of 80 kmph in 9 seconds .… |
| 496,411 | 97 | 46 | orca_math 97 | 551,580 | orca_math | Find the larger number from the following information: the difference of two numbers is 1365. On dividing the larger number by the smaller, we get 6 a… |
| 496,411 | 97 | 46 | orca_math 97 | 608,273 | orca_math | The difference of two numbers is 1365. On dividing the larger number by the smaller, we get a certain quotient and 15 as remainder. The larger number … |
| 496,411 | 97 | 46 | orca_math 97 | 619,830 | orca_math | The difference of two numbers is 1365. On dividing the larger number by the smaller, we get a certain quotient and 20 as remainder. The larger number … |
| 499,809 | 95 | 33 | orca_math 95 | 591,636 | orca_math | Excluding stoppages, the speed of a bus is 50 kmph, and including stoppages, it is some kmph. The bus stops for 9.6 minutes per hour. What is the spee… |
| 499,809 | 95 | 33 | orca_math 95 | 591,812 | orca_math | Excluding stoppages, the average speed of a bus is 60 km/hr and including stoppages, the average speed of the bus is some km/hr. The bus stops for 45 … |
| 499,809 | 95 | 33 | orca_math 95 | 623,634 | orca_math | Excluding stoppages, the speed of a bus is some kmph and including stoppages, it is 45 kmph. The bus stops for 6 minutes per hour. What is the speed o… |
| 612,482 | 95 | 6 | synthetic_math 95 | 740,746 | synthetic_math | Below is a portion of the graph of a function, $y = v(x)$:  [asy] import graph; size(5.5cm); real lsf=0.5; pen dps=linewidth(0.7)+fontsize(10); defaul… |
| 612,482 | 95 | 6 | synthetic_math 95 | 764,140 | synthetic_math | Below is a portion of the graph of a function, $y=v(x)$:  [asy] import graph; size(5.5cm); real lsf=0.5; pen dps=linewidth(0.7)+fontsize(10); defaultp… |
| 612,482 | 95 | 6 | synthetic_math 95 | 843,009 | synthetic_math | Below is a portion of the graph of a function, $y=F(x)$:  [asy] import graph; size(8cm); real lsf=0.5; pen dps=linewidth(0.7)+fontsize(10); defaultpen… |
| 495,813 | 90 | 41 | orca_math 90 | 611,706 | orca_math | Two trains of equal length are running on parallel lines in the same direction at some speed and 36 km/hr. The faster train catches and completely pas… |
| 495,813 | 90 | 41 | orca_math 90 | 621,880 | orca_math | Two trains of equal length are running on parallel lines in the same directions at 46 km/hr and at a certain speed. The faster train passes the slower… |
| 495,813 | 90 | 41 | orca_math 90 | 636,366 | orca_math | Two trains of equal length are running on parallel lines in the same direction at 46 km/hr and some speed. The faster train passes the slower train in… |

- 召回的局限：near_pairs 是用 LSH（b = 18、r = 7）召回、再算精确 J 的；12-04 算过，J = 0.7 的一对被召回的概率约 78.7%（`lsh_pairs.p_candidate(0.7, 18, 7)`），所以题组之间可能还有没连上的 J ≥ 0.7 的边。切分脚本对开发、测试会再和变式题组、GSM8K 做不经过 LSH 的精确 Jaccard 检查。

## 六、输出的表（data/aplus/，不提交）

| 文件 | 行数 | 列 |
|---|---|---|
| qualified_pairs_v1.parquet | 17,386 | j, i, family_id, j_source, i_source, j_answer, i_answer, j_answer_kind, i_answer_kind, J |
| families_v1.parquet | 884,139 | pid, family_id, source, question_type, answer, answer_kind, is_variant_family, text |
| split_input_v1.parquet | 55,374 | pid, family_id, text |
| variant_families_v1.parquet | 5,584 | family_id, size, main_source, main_source_share, n_qualified_pairs, bucket |
| funnel_v1.parquet | 32,818 | （c1 的每一对；各条件单独值 cond_*、累加值 c1–c9、removed_at） |

- qualified_pairs_v1：c9 合格对，按 (j, i) 排序。j、i = load_docs 行号；family_id = comp_union；j_answer_kind、i_answer_kind = `c_funnel.kind_of` 的类型（这里只会是 整数 / 分数 / 有限小数）；J = triggers 里的精确 Jaccard。
- families_v1：pid = docs_row（load_docs 行号）；text = problem 原文；is_variant_family = 这个 family 含至少一个 c9 合格对；answer_kind：解析出一个值时是 kind_of 的五类，解析出多个值（≥2 个元素的 Tuple / FiniteSet / Matrix）时是「多个值」，缺失、占位（proof、notfound、空串）、解析为空时是 none；判类型超过 20 秒的、出错的也记 none（见下面两条）。全部 884,139 道的分布：整数 333,228，其他 214,603，none 162,976，分数 61,966，含根号或π 40,278，有限小数 39,601，多个值 31,487（193,545 个不同答案，math-verify 用时 115 秒）。
- split_input_v1：变式题组里的全部题（不只是合格对里的题），给 split_check.py 用。
- 判类型超时、记 none 的答案（25 个不同答案、27 道题）：` 5 \cdot (17^{5^{2016}} - 1) `；`(10001111101)_{2}`；`(10010110110)_{2}`；`(10110001101)_{2}`；`(101111011)_{2}`；`(111110111)_{2}`；`-1 + 3^{355687428096000}`；`2017\cdot10^{2017}-\sum_{k=1}^{2016}(2017-k)\cdot10^{k-1}`；`2020+\sum_{k=1}^{2020}\frac{k^{2}-1}{k^{\frac{2k^{2}}{k^{2}-…`；`2^66!`；`2^{2^{1984}-3}`；`2^{2^{1984}}-3`；`2^{2^{2007}}+1`；`2^{2^{2013}}+1`；`2^{2^{42}} - 2 + 3^{3^{42}}`；`2^{2^{43}}`；`2^{2^{44}} + 1`；`2^{2^{50}}`；`2^{2^{53}} + (-2)^{3^{53}} + 111`；`2^{3^{60}} + 1`；`3^{2^{2017}}-2^{2^{2017}}`；`3^{2^{2018}}-1`；`3^{2^{2019}} - 1`；`3^{3^{3^{8^{8^{8}}}}}`；`3^{3^{47}} - 3`
- 判类型出错、记 none 的答案（1 个不同答案、1 道题）：`\binom{2037171}{2019}`（ValueError: Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_m）

## 七、切分结果和「规模够不够」

实验大约要 V 256 个题组 + 测试 200 + 开发 40 = 496 个变式题组。来源按题组的主要 source 归（题组里题数最多的 source，并列取字母序靠前的；`data/aplus/variant_families_v1.parquet`）。

| 来源（主要 source） | 变式题组 | test | dev | train（看过、有嫌疑） | train（没看到） | 有嫌疑里和 GSM8K 有关 | train 合计（V 只能从这里出） |
|---|---|---|---|---|---|---|---|
| orca_math | 2,787 | 72 | 15 | 102 | 2,598 | 3 | 2,700 |
| synthetic_math | 2,530 | 114 | 22 | 40 | 2,354 | 0 | 2,394 |
| 其他 | 267 | 14 | 3 | 2 | 248 | 0 | 250 |
| 合计 | 5,584 | 200 | 40 | 144 | 5,200 | 3 | 5,344 |

- 合计 5,584 个变式题组，需要 496；去掉测试、开发后，train 一侧还有 5,344 个，V 需要 256。「train（没看到）」= 测试、开发填满之前没轮到检查的题组，它们没查过和别的题组的重叠。
- test / dev 按 split_check.py 的顺序取：打乱后依次检查，没嫌疑的先填测试再填开发；所以 test、dev 的来源构成就是「没嫌疑的题组」在打乱顺序下的自然构成，没有按来源分层。
- 有嫌疑的 144 个题组里，遮数字命中的 3 个，其中命中对象（理由最多列 5 条）全是 GSM8K 的 3 个。comp_union 已经把遮数相同的题连进同一个题组（两份遮数实现在 c8 的对上 100% 一致），所以题组外的遮数字命中只可能来自 GSM8K；其余有嫌疑的都是和别的变式题组 J ≥ 0.5。

- results/aplus/test_pairs_v1.csv：200 对；j 的 source：synthetic_math 114，orca_math 72，olympiads 13，cn_k12 1；j 的答案类型：整数 154，有限小数 24，分数 22。
- results/aplus/dev_pairs_v1.csv：40 对；j 的 source：synthetic_math 22，orca_math 15，olympiads 2，cn_k12 1；j 的答案类型：整数 28，有限小数 6，分数 6。


## 对不上 / 缺失 / 还未知

### 对不上

- 没有：e_qualify.py 的检查项全部通过；split_check.py 的最终检查全是 0。

### 缺失

- 没有。

### 还未知（需要你定，或查不到）

- c9 的字面遮数会把写法差异也算成「改了条件」：被 c9 去掉的 3,893 对里，去掉千分位逗号和 $ 后遮完相同的 264 对；要不要在遮数前统一这些写法要你定
- c7b 去掉的 445 对里有 28 对命中的「最后一句」是题末的表格或 asy 代码，不是问句
- families_v1 的 answer_kind 里「多个值」这个取值是我加的（你只说了解析不了的标 none）；坐标、集合、矩阵目前都归「多个值」
- c7b「最后一句」是按句末标点切的操作定义；再查「最后一个含 ? 的句子」会多去掉 15 对，写成 per cent 的 0 对没被匹配到（只报数，没改口径）
- 「主要 source」（题组里题数最多的 source，并列取字母序靠前的）是我定的操作定义，规模表和来源拆分都按它归，不是定稿。

### 其他说明

- checks_e.json：45 / 45 项检查通过
- 全部答案判类型时有 25 个不同答案（27 道题）超过 20 秒、1 个不同答案（1 道题）出错，都记为 none
- 两份遮数实现在 c8 的 21,279 对上判得一致的比例 100.0%（不一致 0 对）；c9 用的是 d_components.mask
- bad case trace10 第 2 道 (j=272054, i=269724) 在 c8 被去掉
- bad case trace10 第 5 道 (j=649999, i=580291) 在 c7a 被去掉
- split_check.py 是项目线程里的 Claude 按你的要求写的；这一步只按你给的顺序调用（先 --selftest 再正式跑），没改它。
- split_check.py 跑过两版。v1（16:06–16:32）：建遮数字索引时也给 884,139 道题全建了 shingle 集合，用时 1,522 秒，运行中 RSS 约 22 GB。v1.2（项目线程 12-19 晚改：遮数字索引不建 shingle；--train_list 复查有命中时退出码 1、空清单报错）18:55–19:20 重跑：用时 1,484 秒，/usr/bin/time 量的内存峰值 3.7 GB。两版的 split_v1.parquet、test_pairs_v1.csv、dev_pairs_v1.csv 的 sha256 完全相同，split_report_v1.md 只有「用时」一行不同。本报告的用时和附录都是 v1.2 的；v1 的四个输出和本报告的旧版备份在 data/aplus/backup_split_v1_old/（SHA256SUMS 记了各自的 sha256）。

## 这一步新写的文件（都没提交）

| 路径 | 大小 | 行数 | 列 |
|---|---|---|---|
| data/aplus/qualified_pairs_v1.parquet | 0.38 MB | 17,386 行 | j, i, family_id, j_source, i_source, j_answer, i_answer, j_answer_kind, i_answer_kind, J |
| data/aplus/families_v1.parquet | 136.77 MB | 884,139 行 | pid, family_id, source, question_type, answer, answer_kind, is_variant_family, text |
| data/aplus/split_input_v1.parquet | 5.70 MB | 55,374 行 | pid, family_id, text |
| data/aplus/variant_families_v1.parquet | 0.05 MB | 5,584 行 | family_id, size, main_source, main_source_share, n_qualified_pairs, bucket |
| data/aplus/funnel_v1.parquet | 2.57 MB | 32,818 行 | j, i, J, family_id, j_source, i_source, j_answer, i_answer, j_kind, i_kind, j_last, i_last, mask_eq, cond_c1, cond_c2, cond_c3, cond_c4, cond_c5, cond_c6, cond_c7a, cond_c7b, cond_c8, cond_c9, c1, c2, c3, c4, c5, c6, c7a, c7b, c8, c9, removed_at |
| data/aplus/split_v1.parquet | 0.05 MB | 5,584 行 | family_id, split, flagged, reason |
| results/aplus/test_pairs_v1.csv | 0.02 MB | 201 行（文本） | — |
| results/aplus/dev_pairs_v1.csv | 0.00 MB | 41 行（文本） | — |
| results/aplus/split_report_v1.md | 0.01 MB | 62 行（文本） | — |


## 附：split_report_v1.md 全文

## A+ 第 1 步：切分、锁定测试集、重叠检查（v1）

脚本 scripts/aplus/split_check.py；种子 20261219；Jaccard 阈值 T = 0.5（shingle：normalize 后按字符 5-gram）；测试 200 个题组、开发 40 个；用时 1484 秒。

### 切分
- 变式题组 5584 个、55374 道题（data/aplus/split_input_v1.parquet）。
- 按打乱后的顺序看了 384 个题组，有嫌疑 144 个（放训练，分母 384），其中遮数字命中的 3 个、Jaccard 命中的 144 个、和 GSM8K 有关的 3 个（一个题组可能几种都有）。
- test：200 个题组、1863 道题
- dev：40 个题组、461 道题
- train：5344 个题组、53050 道题

### 锁定
- results/aplus/test_pairs_v1.csv：200 对，sha256 `0e08f3cf7e326a68518a7d41ff469677c30042824d6c91a5a8079ed9240aa384`
- results/aplus/dev_pairs_v1.csv：40 对，sha256 `8784cfae44941cbd44e944b62fa3060a6897b6767bc567d66659214b2d99ef5b`

### 最终检查（应该都是 0）
- 检查 1 同一 family 跨份：0
- 检查 2 dev vs train：0
- 检查 2 test vs train：0
- 检查 2 test vs dev：0
- 检查 3 dev vs gsm8k：0
- 检查 3 test vs gsm8k：0

### 有嫌疑的题组（前 30 个，理由最多列 5 条）

| family_id | 理由 |
|---|---|
| 511666 | jaccard:567268~506808/560342:0.554; jaccard:567268~506808/565214:0.554; jaccard:567268~506808/588642:0.554; jaccard:567268~506808/588995:0.554; jaccard:567268~506808/640428:0.554 |
| 509912 | jaccard:564741~496173/547320:0.513; jaccard:564741~500825/552602:0.543; jaccard:564741~504092/556706:0.507; jaccard:564741~500825/565643:0.656; jaccard:564741~512617/568683:0.625 |
| 499174 | jaccard:550630~513152/569475:0.650; jaccard:550630~513152/578898:0.556; jaccard:550630~513152/597826:0.582; jaccard:550630~513152/604300:0.582; jaccard:550630~513152/631282:0.556 |
| 503755 | jaccard:556246~524148/629988:0.531; jaccard:556246~524148/644177:0.531; jaccard:556246~524148/663311:0.500; jaccard:557585~524148/587217:0.521; jaccard:557585~524148/629988:0.531 |
| 634232 | jaccard:820261~178066/842989:0.548 |
| 511161 | jaccard:566523~498836/550251:0.547; jaccard:566523~498836/551332:0.508; jaccard:566523~498836/564164:0.508; jaccard:566523~498836/566203:0.508; jaccard:566523~498836/588877:0.547 |
| 520328 | jaccard:580859~516647/574904:0.624; jaccard:580859~516647/632733:0.624; jaccard:580859~516647/633633:0.650; jaccard:580859~516647/640113:0.624; jaccard:580859~516647/660763:0.538 |
| 500259 | jaccard:582030~514739/571898:0.517; jaccard:582030~514739/573605:0.561; jaccard:582030~514739/587660:0.581; jaccard:582030~514739/600432:0.574; jaccard:582030~514739/617611:0.572 |
| 624615 | jaccard:754507~621715/858795:0.509; jaccard:763803~621715/800932:0.518; jaccard:830784~621715/800932:0.509 |
| 511226 | jaccard:566623~497104/548300:0.646; jaccard:566623~497104/559375:0.639; jaccard:566623~497104/571784:0.571; jaccard:566623~497104/572622:0.581; jaccard:566623~497104/573059:0.539 |
| 501447 | jaccard:601169~496429/560808:0.509; jaccard:648808~496429/561464:0.523; jaccard:648808~496429/615541:0.523; jaccard:648808~496429/628066:0.523; jaccard:648808~496429/634142:0.523 |
| 495477 | jaccard:546605~510837/566048:0.548; jaccard:546605~501655/570829:0.500; jaccard:546605~501655/590247:0.510; jaccard:546605~501655/619491:0.500; jaccard:546605~501655/637913:0.500 |
| 495837 | jaccard:546974~500543/552251:0.590; jaccard:546974~500543/608696:0.622; jaccard:546974~500543/657768:0.590; jaccard:546974~500543/658979:0.595; jaccard:546974~500543/659103:0.595 |
| 499001 | jaccard:550433~532883/621852:0.512; jaccard:593450~532883/602918:0.503; jaccard:593450~532883/626014:0.536; jaccard:593450~532883/679929:0.546; jaccard:624085~532883/621852:0.512 |
| 619984 | jaccard:747669~617052/786977:0.509; jaccard:760702~617052/835845:0.500; jaccard:763799~617052/786977:0.509; jaccard:788616~617052/835845:0.500; jaccard:816478~617052/835845:0.500 |
| 503237 | jaccard:555580~496921/548111:0.546; jaccard:555580~496921/572477:0.603; jaccard:555580~526293/590941:0.604; jaccard:555580~496921/627831:0.554; jaccard:555580~496921/671115:0.550 |
| 616010 | jaccard:863143~617149/802163:0.545 |
| 507835 | jaccard:561770~506173/667251:0.502; jaccard:572389~506173/602806:0.505; jaccard:572389~506173/606169:0.582; jaccard:572389~506173/667251:0.601; jaccard:572389~506173/677670:0.558 |
| 502517 | jaccard:554676~498109/631437:0.508; jaccard:554676~498109/648912:0.527; jaccard:554676~498109/651098:0.508; jaccard:610885~498109/631437:0.508; jaccard:610885~498109/648912:0.515 |
| 618264 | jaccard:745364~626813/757876:0.508; jaccard:766401~626813/797414:0.552; jaccard:766401~626813/868382:0.526; jaccard:766401~626813/877186:0.572; jaccard:779259~626813/797414:0.621 |
| 618150 | jaccard:745219~621622/750059:0.503; jaccard:745219~621622/758125:0.503; jaccard:745219~629965/763052:0.542; jaccard:745219~621622/765400:0.528; jaccard:745219~629965/787057:0.500 |
| 496014 | jaccard:547155~496590/547765:0.558; jaccard:547155~496590/565019:0.571; jaccard:547155~496590/573307:0.587; jaccard:547155~496590/574659:0.542; jaccard:547155~496590/575388:0.571 |
| 507299 | jaccard:561017~545551/627771:0.643; jaccard:561017~545551/643827:0.632; jaccard:561017~545551/675000:0.559; jaccard:593426~545551/627771:0.605; jaccard:593426~545551/643827:0.613 |
| 495988 | jaccard:547127~517403/576080:0.625; jaccard:547127~517403/595898:0.625; jaccard:547127~517403/605383:0.625; jaccard:547127~517403/618365:0.625; jaccard:547127~517403/654207:0.625 |
| 619035 | jaccard:746345~625792/765353:0.586; jaccard:746345~625792/775225:0.586; jaccard:746345~625792/776145:0.500; jaccard:746345~625792/786270:0.586; jaccard:746345~625792/873930:0.580 |
| 524767 | jaccard:588305~540084/616774:0.631; jaccard:588305~540084/651880:0.624; jaccard:592781~540084/616774:0.624; jaccard:592781~540084/651880:0.628 |
| 513899 | jaccard:570638~504244/556898:0.633; jaccard:570638~504244/598877:0.633; jaccard:570638~504244/639995:0.552; jaccard:570638~504244/672785:0.552; jaccard:604076~504244/556898:0.639 |
| 527804 | jaccard:593660~501025/552846:0.634; jaccard:593660~501025/676155:0.634; jaccard:601189~501025/552846:0.656; jaccard:601189~501025/676155:0.656; jaccard:648329~501025/552846:0.656 |
| 496414 | jaccard:547579~499266/550733:0.500; jaccard:547579~499266/562824:0.500; jaccard:547579~499266/565425:0.514; jaccard:547579~499266/566136:0.514; jaccard:547579~499266/569171:0.603 |
| 615183 | jaccard:741470~624010/753616:0.517; jaccard:741470~624010/764545:0.544; jaccard:741470~624010/775608:0.522; jaccard:741470~624010/778754:0.549; jaccard:741470~624010/784843:0.539 |

### 局限
- 测试、开发只从「题组外没有遮数字相同、也没有 J ≥ T 的题」的题组里选，会偏向模板不那么多的题组。
- Jaccard 只和变式题组里的题、GSM8K 比；和其余 88 万道只比了遮数字。12-21 用 --train_list 和真正的训练清单再查一次。
- 遮数字是字面规则：π、e 不遮，序数词不遮，\frac{1}{2} 和 0.5 遮完不同。

