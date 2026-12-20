# A+ 第 2 步补充统计（诊断用）

由 `scripts/aplus/step2_addendum.py` 生成（Claude Code 写，12-20；仓库 HEAD 1af268d，脚本和本文件当时未提交）。只读已有的判分结果和回答原文：没有调 API，没有重新采样，没有改 verifier、报告第三节的数和选型规则。选型仍按 docs/PROJECT_STATE.md「已定决定」第 3 条。

| 输入 | sha256 |
|---|---|
| `data/aplus/audit_pilot60_graded.jsonl` | `cf11c0a23bb55dc88e7a27e9d46fc90ad19938fd6ce4650d9de69cb29e854f1f` |
| `data/aplus/audit_pilot60.csv` | `5037e660f01f0e93aea06c9970a9fdf2195cd79a245df38143b4641be39e1c18` |
| `data/aplus/presample/graded.jsonl` | `e14bf64e092491be908be5ad67ab3bc4f2675a5f83d1ce1dfaeaa0f80f6477c7` |
| `data/aplus/presample_200.csv` | `14655daf1b1e7a928f3a2072d374a036f182581653b8199f9d30bf5cc6b82f65` |
| `scripts/aplus/verifier.py` | `1c1526c7cee6f7da6bcdcfbfc1ec275efcca13cb354657474deb20d7df77c299` |

明细（不提交）：`data/aplus/step2_evidence/addendum_rounding.csv`（全部判错回答）、`data/aplus/step2_evidence/addendum_continuation.csv`（预采样 1,600 个回答，不含原文）。

## 一、被判错的回答里，标准答案是四舍五入值的有多少

口径：
- 范围：审查试跑 180 个回答（3 个强模型 × 60 题）和预采样 1,600 个回答（A、B 各 800）里 status = wrong 的。解析不出（unparsable）、截断、没有 boxed 的不在范围内。
- 标准答案：先用 verifier 的 `clean`（去 `\$`、`$`，「数 + 英文单词」只留数），去掉 `\text{…}`，再去掉千分位（`{,}`、`\,`、`,`，只认三位一组；逗号后面跟空白的当多个答案）和空格，整段是「数字.数字」（至少一位小数）的才算纯小数；带百分号的、科学计数法之类不是纯小数的不算，下面单列个数。
- 回答：取最后一个完整 boxed（就是判分用的那个）。有 `\approx` 或 `≈` 时按它切开，各段分别算，任一段命中就算；没有就整段算。每段是纯数字就直接读；否则用 verifier 的 `clean` + math-verify 解析（`\text{…}` 单位由 math-verify 去掉），`x = …` 取右边，算成 30 位有效数字的实数。集合、复数算不出值，不算命中。顶层逗号分开的多个答案也不算命中，其中一个命中的单列在命中表下面。
- 命中：这个值按标准答案的小数位数四舍五入（ROUND_HALF_UP）后等于标准答案。例：标准答案 27.43，回答 192/7 = 27.4285…，保留两位是 27.43，命中。
- 「值恰好相等」另标：值和标准答案完全相等却被判错，说明是解析或比较的问题，不是精度问题。

### 判错回答的标准答案类别

| 数据 | 判错回答 | 纯小数 | 带小数的百分数 | 带小数但不是纯小数 | 没有小数 |
|---|---|---|---|---|---|
| 审查试跑 | 61 | 16 | 0 | 3 | 42 |
| 预采样 | 521 | 84 | 0 | 6 | 431 |

没算进分母的带小数标准答案（百分数、非纯小数）：869481 `1.0309 \times 10^2`（判错回答：审查试跑 3 条，预采样 6 条）。

### 按模型

| 数据 | 模型 | 判错回答 | 其中标准答案是纯小数 | 四舍五入后等于标准答案 | 占纯小数的比例 |
|---|---|---|---|---|---|
| 审查试跑 | hy4 | 20 | 5 | 0 | 0.0% |
| 审查试跑 | kimi-k3.1-pro | 19 | 6 | 1 | 16.7% |
| 审查试跑 | deepseek-flash | 22 | 5 | 1 | 20.0% |
| 审查试跑 | 合计 | 61 | 16 | 2 | 12.5% |
| 预采样 | A | 311 | 44 | 1 | 2.3% |
| 预采样 | B | 210 | 40 | 4 | 10.0% |
| 预采样 | 合计 | 521 | 84 | 5 | 6.0% |

### 按来源

| 数据 | 来源 | 判错回答 | 其中标准答案是纯小数 | 四舍五入后等于标准答案 |
|---|---|---|---|---|
| 审查试跑 | orca_math | 35 | 10 | 2 |
| 审查试跑 | synthetic_math | 26 | 6 | 0 |
| 预采样 | amc_aime | 3 | 0 | 0 |
| 预采样 | olympiads | 45 | 0 | 0 |
| 预采样 | orca_math | 250 | 59 | 5 |
| 预采样 | synthetic_math | 223 | 25 | 0 |

### 命中的每一条（7 条）

| 数据 | 模型 | 第几次 | pid | 来源 | 标准答案 | 最后一个 boxed | 命中的段 | 那段的值（前 12 位） | 值恰好相等 |
|---|---|---|---|---|---|---|---|---|---|
| 审查试跑 | deepseek-flash |  | 623492 | orca_math | `27.43` | `\frac{192}{7}\text{ minutes}\approx 27.4285714286\text{ minutes}` | ≈ 第 1 段 | 27.428571428 |  |
| 审查试跑 | kimi-k3.1-pro |  | 623492 | orca_math | `27.43` | `\frac{192}{7}\text{ minutes}\approx 27.43\text{ minutes}` | ≈ 第 1 段 | 27.428571428 |  |
| 预采样 | A | 1 | 583019 | orca_math | `8.13` | `\frac{309}{38}` | 整段 | 8.1315789473 |  |
| 预采样 | B | 0 | 623492 | orca_math | `27.43` | `27.42857142857142` | 整段 | 27.428571428 |  |
| 预采样 | B | 1 | 623492 | orca_math | `27.43` | `27.42857142857143` | 整段 | 27.428571428 |  |
| 预采样 | B | 2 | 623492 | orca_math | `27.43` | `27.42857142857143` | 整段 | 27.428571428 |  |
| 预采样 | B | 3 | 623492 | orca_math | `27.43` | `27.42857142857142` | 整段 | 27.428571428 |  |

多个答案、其中一个四舍五入后等于标准答案（不进上面的命中数）：1 条：审查试跑 hy4 623492，标准答案 `27.43`，最后一个 boxed `\frac{192}{7}\text{ minutes},\ 32\text{ minutes}`（整段，逗号分开的第 1 个，值 27.428571428）。

### 最后一个 boxed 里带 ≈ 的回答（不限判定结果，4 条）

这里看的是最后一个完整 boxed 的原文（`\approx` 或 `≈`），不看回答别处。

| 数据 | 模型 | 回答数 | correct | wrong | unparsable | truncated | error |
|---|---|---|---|---|---|---|---|
| 审查试跑 | hy4 | 1 | 1 | 0 | 0 | 0 | 0 |
| 审查试跑 | kimi-k3.1-pro | 1 | 0 | 1 | 0 | 0 | 0 |
| 审查试跑 | deepseek-flash | 2 | 0 | 2 | 0 | 0 | 0 |
| 预采样 | A | 0 | 0 | 0 | 0 | 0 | 0 |
| 预采样 | B | 0 | 0 | 0 | 0 | 0 | 0 |

| 数据 | 模型 | 第几次 | pid | 标准答案 | 最后一个 boxed | 判定 | ≈ 各段的值（前 10 位，— 是算不出） | 统计一命中 |
|---|---|---|---|---|---|---|---|---|
| 审查试跑 | deepseek-flash |  | 592986 | `\$70` | `\$69.99999999999993636\ldots\ \text{more}\approx \$70.00\text{ more}` | wrong | 69.9999999 ; 70.00 |  |
| 审查试跑 | deepseek-flash |  | 623492 | `27.43` | `\frac{192}{7}\text{ minutes}\approx 27.4285714286\text{ minutes}` | wrong | 27.4285714 ; 27.4285714 | ≈ 第 1 段 |
| 审查试跑 | hy4 |  | 592986 | `\$70` | `\$69.9999999999999363636\ldots\;(\approx \$70)` | correct | 69.9999999 ; 70.0000000 |  |
| 审查试跑 | kimi-k3.1-pro |  | 623492 | `27.43` | `\frac{192}{7}\text{ minutes}\approx 27.43\text{ minutes}` | wrong | 27.4285714 ; 27.43 | ≈ 第 1 段 |

## 二、答完还续写

口径：
- 「第一个 boxed」：回答里第一个完整的 `\boxed{…}`，扫描方法和 verifier 的 `extract_boxed` 相同（1,600 个回答逐条核对过，内容一致）。「之后的文字」= 它右花括号之后的全部文字，去掉首尾空白。
- (a) 之后的文字超过 200 个字符的回答。被截断的回答也算（只要截断前有完整 boxed）。
- (b) 续写出新题目，判法见下。
- (c) 被截断（finish_reason = length）的回答里，截断前已有完整 boxed 的有几条、其中第一个 boxed 判对的有几条。
- (d) 改按第一个 boxed 判分：把 `\boxed{第一个 boxed 的内容}` 交给 verifier 的 `grade_many`（finish_reason 按 stop 给）。截断分两种口径：「截断记 0」和原规则一样，被截断就是 truncated、0 分；「截断不管」是截断前有完整 boxed 就照判。没有完整 boxed 的：被截断记 truncated，否则 no_boxed。

**这只是诊断：不改 verifier，不改报告第三节的数，选型仍按「已定决定」第 3 条（最后一个 boxed、截断记 0）。**

### (b) 「续写出新题目」的判法

1. 段落：第一个 boxed 之后的文字去掉代码块，按空行切；段首的 . , ; : ) ] } \ $ 和空格去掉。
2. 候选：至少 40 字符；不以解题叙述开头（编号步骤「1. 」、Step、Let's、To、Now、So、Therefore、We、This、Since、Final 等）；前 80 字符里没有 verify、confirm、double check、check the/our/this；并且像题：有问号、___、A-D 选项，或以 Evaluate、Simplify、Compute、Calculate、Find、Solve、Determine、Given、If、Suppose、List、Problem、Question 开头。
3. 包含率：候选段落的字符 5-gram（小写、去空白）有多少比例出现在「原题 + 回答里这段之前的全部文字」里。< 0.3 才算新题（改写、重做原题的段落会大量重复原题和前面解题的字句）

一个回答只要有一段满足就算续写出新题。

阈值 0.3 是看过下面这些回答之后定的：判成新题的回答里，触发段落的包含率最高 0.27（A 645601 第 3 次）；没判成新题的回答里，候选段落的包含率最低 0.32（B 754209 第 3 次，人工看是在重做原题）。中间空隙很窄，换一批数据要重看。

### (a)(b) 条数

| | A | B |
|---|---|---|
| 回答数 | 800 | 800 |
| 有完整 boxed | 667 | 751 |
| (a) 第一个 boxed 之后超过 200 字符 | 67 | 22 |
| 　其中正常结束（stop） | 43 | 19 |
| 　其中被截断（length） | 24 | 3 |
| (b) 规则判为续写出新题 | 28 | 0 |
| (b) Claude 逐条看过后的条数 | 29 | 0 |

人工核对（Claude 逐条看了 A 的 67 条、B 的 22 条第一个 boxed 之后的文字，不是用户标注）：
- 规则判成新题的 A 28 条都是新题（和原题无关的另一道题的题干，多数接着就开始解）；B 规则判 0 条，人工看也是 0 条，B 的长续写都是重做、验算、改答案。
- 规则漏判 1 条：A 622923 第 2 次，续写一段和原题无关的交通灯文字，是新题的题干，但没有问句，也没有 Find、Given 这类出题用语，规则漏判。
- 边界 1 条，不计入：A 579781 第 0 次，回答开头先替用户补了第二道题（20 条短裤），再把两道一起做；第一个 boxed 之后做的是这道自编题。新题题面出现在第一个 boxed 之前，规则和人工都不算「第一个 boxed 之后续写出新题」，单列。把这种也算上，A 是 30 条。

A 规则判为新题的 28 条里，被截断（length）23 条；原判定：truncated 23、wrong 3、unparsable 1、correct 1。

### (b) 抽 3 条（A 规则判为新题的 28 条里，种子 20261220）：第一个 boxed 之后的前 300 个字符

A，pid 568064，第 2 次，判定 truncated，第一个 boxed `\frac{3y}{20}`，标准答案 `3`；原题开头：`When positive integer x is divided by positive integer y, the remainder is some number. If x / y = 9…`

````text
 \).

Given that $\theta\in[0,\pi]$, the probability that $\theta\in(0,\frac{\pi}{2}]$ is ($\ \ \ \ $).
A: $\frac{1}{3}$
B: $\frac{1}{2}$
C: $\frac{2}{3}$
D: $1$ To determine the probability that \(\theta \in \left(0, \frac{\pi}{2}\right]\) given that \(\theta \in [0, \pi]\), we need to calculate th
````

A，pid 777372，第 3 次，判定 truncated，第一个 boxed `3`，标准答案 `3`；原题开头：`Points $A$ and $B$ are located at (3, 4) and (15, 20) respectively. Point $N$ is the midpoint of seg…`

````text

\]

The measure of the vertex angle of an isosceles triangle is 152 degrees. What is the measure of the triangle's base angles? Given an isosceles triangle with a vertex angle measuring \(152^\circ\), we are to find the measures of the base angles.

First, recall that in an isosceles triangle, the 
````

A，pid 800294，第 3 次，判定 truncated，第一个 boxed `27`，标准答案 `27`；原题开头：`Let $a$ and $b$ be positive real numbers such that $6a + 8b = 72.$ Find the maximum value of $ab.$`

````text
\).

What is the value of \(\frac{38^2 - 22^2}{16}\)? To find the value of \(\frac{38^2 - 22^2}{16}\), we can use the difference of squares identity which states \(a^2 - b^2 = (a - b)(a + b)\).

First, identify \(a\) and \(b\):
\[a = 38\]
\[b = 22\]

Now apply the difference of squares identity:
\[3
````

### (c) 被截断的回答

| | A | B |
|---|---|---|
| 被截断的回答 | 33 | 53 |
| 截断前已有完整 boxed | 25 | 4 |
| 　其中第一个 boxed 判对 | 10 | 0 |
| 　其中第一个 boxed 判错 | 13 | 4 |
| 　其中第一个 boxed 解析不出 | 2 | 0 |
| 　其中 verifier error | 0 | 0 |

### (d) 改按第一个 boxed 判分

| 口径 | 模型 | 可解析率 | 截断率 | 正确率（全部回答） | 正确率（只算可解析的） | 4 次全对的题 | 4 次全错的题 | 有对有错 | 含 error 的题 |
|---|---|---|---|---|---|---|---|---|---|
| 最后一个 boxed，截断记 0（原口径，报告第三节） | A | 638 / 800 = 79.8% | 33 / 800 = 4.1% | 327 / 800 = 40.9% | 327 / 638 = 51.3% | 24 | 55 | 121 | 0 |
| 最后一个 boxed，截断记 0（原口径，报告第三节） | B | 747 / 800 = 93.4% | 53 / 800 = 6.6% | 537 / 800 = 67.1% | 537 / 747 = 71.9% | 103 | 42 | 55 | 0 |
| 第一个 boxed，截断记 0 | A | 632 / 800 = 79.0% | 33 / 800 = 4.1% | 322 / 800 = 40.2% | 322 / 632 = 50.9% | 22 | 56 | 122 | 0 |
| 第一个 boxed，截断记 0 | B | 747 / 800 = 93.4% | 53 / 800 = 6.6% | 538 / 800 = 67.2% | 538 / 747 = 72.0% | 103 | 40 | 57 | 0 |
| 第一个 boxed，截断不管 | A | 655 / 800 = 81.9% | 8 / 800 = 1.0% | 332 / 800 = 41.5% | 332 / 655 = 50.7% | 24 | 56 | 120 | 0 |
| 第一个 boxed，截断不管 | B | 751 / 800 = 93.9% | 49 / 800 = 6.1% | 538 / 800 = 67.2% | 538 / 751 = 71.6% | 103 | 40 | 57 | 0 |

分母：可解析率、截断率、正确率（全部回答）是 800 个回答；4 次全对、全错、有对有错按 200 道题数（含 error 的题不进三档）。

自检：只有一个完整 boxed、没被截断的回答（1231 条）第一个 boxed 就是最后一个，按第一个 boxed 重判和 graded.jsonl 的判定不一致 0 条。第一个 boxed 判分重试后仍失败 0 条。

### 报告第三节 A5、A9 两题的 4 次回答

A5 是 pid 645601 第 0 次（wrong，最后一个 boxed 24），A9 是 pid 571056 第 1 次（截断）。下面列这两题 A 的全部 4 次：

| pid | 第几次 | 原判定 | 最后一个 boxed | 完整 boxed 个数 | 第一个 boxed | 按第一个 boxed | 之后字符数 | 规则判新题 |
|---|---|---|---|---|---|---|---|---|
| 645601 | 0 | wrong | `24` | 3 | `616` | wrong | 2952 | 是 |
| 645601 | 1 | wrong | `Rs. 1410.88` | 2 | `705.44 \text{ sq m}` | wrong | 61 |  |
| 645601 | 2 | wrong | `2455.2` | 1 | `2455.2` | wrong | 6 |  |
| 645601 | 3 | unparsable | `` | 4 | `` | unparsable | 1699 | 是 |
| 571056 | 0 | correct | `45` | 1 | `45` | correct | 8 |  |
| 571056 | 1 | truncated | `4 \text{ hours and } 4 \text{ minutes}` | 4 | `45` | correct | 5269 | 是 |
| 571056 | 2 | correct | `45` | 1 | `45` | correct | 476 |  |
| 571056 | 3 | no_boxed | — | 0 | — | — | 0 |  |

标准答案：645601 是 `759.36`，571056 是 `45`。

