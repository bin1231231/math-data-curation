# trace10：从 37,804 道删错题里随机抽 10 道

抽法：删错题（`data/judge_all_085_fixed.jsonl` + full_error_rate 的 item_state = diff）的 j 按升序排，`numpy.random.default_rng(20261219).choice(diff_j, 10, replace=False)`，再按 j 排序。
i、j 是 load_docs() 行号；raw_row 是 data/raw/numinamath15.parquet 行号（对齐见 data/aplus/docs_meta.parquet）。第一遍 = A 是 j、B 是 i。题面各取前 300 字。

## 1. j = 11282（raw_row 11292，source olympiads，1 个触发）

**j 的 answer**：`7200`

**j 的题面（前 300 字）**

```
7.2. Two schoolchildren - Gavrila and Glafira - on November 1, 2019, at exactly noon set their clocks accurately (both schoolchildren have standard clocks, the hands of which make a full revolution every 12 hours). It is known that Glafira's clock gains 12 seconds per day, while Gavrila's clock lose
```

### 触发题 i = 11281（raw_row 11291，source olympiads），J = 0.9486

- 第一遍 rule_label **VARIANT**（模型 label VARIANT）
- 第一遍 reason：所求与结构均未变，仅 Glafira 的钟每天快的时间由 12 秒改为 36 秒，参与计算的数值不同
- i 的 answer：`2400`

**i 的题面（前 300 字）**

```
7.1. Two schoolchildren - Gavrila and Glafira - on November 1, 2019, at exactly noon set their clocks accurately (both schoolchildren have standard clocks, the hands of which make a full revolution every 12 hours). It is known that Glafira's clock gains 36 seconds per day, while Gavrila's clock lose
```

## 2. j = 272054（raw_row 273761，source metamath，1 个触发）

**j 的 answer**：`-3`

**j 的题面（前 300 字）**

```
Harry is counting the hours that he sleeps. On Monday night, he sleeps for 8 hours. On Tuesday night, he sleeps for x hours. On Wednesday night, he sleeps for 8 hours. On Thursday night, he sleeps for 10 hours. On Friday night he sleeps for 7 hours. The average number of hours that Harry sleeps in o
```

### 触发题 i = 269724（raw_row 271429，source metamath），J = 1.0000

- 第一遍 rule_label **VARIANT**（模型 label VARIANT）
- 第一遍 reason：所求没变，条件结构也没变，只是把周一和周二睡眠小时数中的 8 和 x 互换，参与计算的数值不同
- i 的 answer：`4`

**i 的题面（前 300 字）**

```
Harry is counting the hours that he sleeps. On Monday night, he sleeps for x hours. On Tuesday night, he sleeps for 7 hours. On Wednesday night, he sleeps for 8 hours. On Thursday night, he sleeps for 10 hours. On Friday night he sleeps for 7 hours. The average number of hours that Harry sleeps in o
```

## 3. j = 557057（raw_row 560031，source orca_math，1 个触发）

**j 的 answer**：`40.8`

**j 的题面（前 300 字）**

```
A train 360 m long runs with a speed of 45 km/hr. What time will it take to pass a platform of 150 m long?
```

### 触发题 i = 548666（raw_row 551598，source orca_math），J = 0.8537

- 第一遍 rule_label **VARIANT**（模型 label VARIANT）
- 第一遍 reason：所求没变，条件结构也没变，只把站台长度从 150 m 换成 290 m，参与计算的数值不相等
- i 的 answer：`52`

**i 的题面（前 300 字）**

```
a train 360 m long runs with a speed of 45 km / hr . what time will it take to pass a platform of 290 m long ?
```

## 4. j = 594268（raw_row 597875，source orca_math，1 个触发）

**j 的 answer**：`3`

**j 的题面（前 300 字）**

```
For lunch, 2 students selected chocolate milk, 15 selected strawberry milk, and some students selected regular milk. There were 20 milks taken in total. How many students selected regular milk?
```

### 触发题 i = 581498（raw_row 584828，source orca_math），J = 0.8605

- 第一遍 rule_label **DIFFERENT**（模型 label DIFFERENT）
- 第一遍 reason：已知数和未知量互换位置：A 求 regular milk 人数，B 求 chocolate milk 人数，所求变了
- i 的 answer：`2`

**i 的题面（前 300 字）**

```
For lunch, some students selected chocolate milk, 15 selected strawberry milk, and 3 selected regular milk. There were 20 milks taken in total. How many students selected chocolate milk?
```

## 5. j = 649999（raw_row 656036，source orca_math，1 个触发）

**j 的 answer**：`100`

**j 的题面（前 300 字）**

```
On a certain transatlantic crossing, some percent of a ship's passengers held round-trip tickets and also took their cars aboard the ship. If 80 percent of the passengers with round-trip tickets did not take their cars aboard the ship, what percent of the ship's passengers held round-trip tickets?
```

### 触发题 i = 580291（raw_row 583598，source orca_math），J = 0.8655

- 第一遍 rule_label **VARIANT**（模型 label VARIANT）
- 第一遍 reason：所求没变，条件结构也没变，只是把两个百分数 40% 和 50% 换成了未知的 some percent 和 80%，参与计算的数值不相等
- i 的 answer：`80\%`

**i 的题面（前 300 字）**

```
On a certain transatlantic crossing, 40 percent of a ship's passengers held round-trip tickets and also took their cars aboard the ship. If 50 percent of the passengers with round-trip tickets did not take their cars aboard the ship, what percent of the ship's passengers held round-trip tickets?
```

## 6. j = 657167（raw_row 663664，source orca_math，1 个触发）

**j 的 answer**：`70\%`

**j 的题面（前 300 字）**

```
In an election between two candidates, one candidate gets a certain percentage of votes polled and wins by a 360 vote majority. The total number of votes polled is 900. What percentage of votes did the winning candidate get?
```

### 触发题 i = 620805（raw_row 625391，source orca_math），J = 0.8608

- 第一遍 rule_label **VARIANT**（模型 label VARIANT）
- 第一遍 reason：所求没变，条件结构也没变，只是多数票从 360 改成 240、总票数从 900 改成 600，数值不相等
- i 的 answer：`70\%`

**i 的题面（前 300 字）**

```
In an election between two candidates, one candidate gets a certain percentage of votes polled and wins by a 240 vote majority. The total number of votes polled is 600. What percentage of votes did the winning candidate get?
```

## 7. j = 759640（raw_row 769347，source synthetic_math，1 个触发）

**j 的 answer**：`74`

**j 的题面（前 300 字）**

```
If \((ax+b)(bx+a)=35x^2+\Box\cdot x+35\), where \(a\), \(b\), and \(\Box\) are distinct integers, what is the minimum possible value of \(\Box\), the coefficient of \(x\)?
```

### 触发题 i = 741599（raw_row 751199，source synthetic_math），J = 0.8543

- 第一遍 rule_label **VARIANT**（模型 label VARIANT）
- 第一遍 reason：所求没变，条件结构也没变，只是常数 35 改成 17、35 改成 34，参与计算的数值不相等
- i 的 answer：`293`

**i 的题面（前 300 字）**

```
If \((ax+b)(bx+a) = 17x^2 + \Box \cdot x + 34\), where \(a\), \(b\), and \(\Box\) are distinct integers, what is the minimum possible value of \(\Box\), the coefficient of \(x\)?
```

## 8. j = 774659（raw_row 784506，source synthetic_math，1 个触发）

**j 的 answer**：`150`

**j 的题面（前 300 字）**

```
What is the fifteenth positive integer that is both even and a multiple of 5?
```

### 触发题 i = 767251（raw_row 777027，source synthetic_math），J = 0.9333

- 第一遍 rule_label **VARIANT**（模型 label VARIANT）
- 第一遍 reason：所求没变，结构也没变，只把条件中的 5 换成 4，参与计算的数值不相等
- i 的 answer：`60`

**i 的题面（前 300 字）**

```
What is the fifteenth positive integer that is both even and a multiple of 4?
```

## 9. j = 802600（raw_row 812882，source synthetic_math，1 个触发）

**j 的 answer**：`5`

**j 的题面（前 300 字）**

```
How many whole numbers are between $\sqrt[3]{20}$ and $\sqrt[3]{500}$?
```

### 触发题 i = 777013（raw_row 786890，source synthetic_math），J = 0.8545

- 第一遍 rule_label **VARIANT**（模型 label VARIANT）
- 第一遍 reason：所求没变，结构没变，只把 20 换成 50，参与计算的数值不相等
- i 的 answer：`4`

**i 的题面（前 300 字）**

```
How many whole numbers are between $\sqrt[3]{50}$ and $\sqrt[3]{500}$?
```

## 10. j = 819185（raw_row 829774，source synthetic_math，1 个触发）

**j 的 answer**：`4`

**j 的题面（前 300 字）**

```
What is the value of the expression \(\frac{x^2 - 3x - 10}{x - 5}\) for \( x = 2 \)?
```

### 触发题 i = 779252（raw_row 789168，source synthetic_math），J = 0.8769

- 第一遍 rule_label **VARIANT**（模型 label VARIANT）
- 第一遍 reason：所求与算式结构都没变，只把 x 的取值从 2 换成 4，属于同一位置换数
- i 的 answer：`6`

**i 的题面（前 300 字）**

```
What is the value of the expression \(\frac {x^2 - 3x - 10}{x - 5}\) for \( x = 4 \)?
```

