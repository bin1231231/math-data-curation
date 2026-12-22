# Math data curation｜项目状态

更新于 2026-12-22（12-21、12-22 的部分由 Claude Code 写；12-21 的工作区基线 `ff5e942`，12-22 的是 `10c4e26`）。以下路径相对仓库根目录。核对时的本地代码基线为 `180e24f9c3e119ae4a6541cfb9520911ab23de79`（12-19 已推送到 origin/main），切分脚本来自 `eeadf1d`，A+ 第 1 步报告及锁定清单来自 `f505fcb`。「当前问题与结论范围」到「验证范围与待办」描述该快照；12-20 的新决定和进展见「已定决定（12-20，用户确认）」和「12-20 进展」两节，12-21 的见「已定决定（12-21，用户确认）」和「12-21 进展」，12-22 的见决定 18、19 和「12-22 进展」。

## 当前问题与结论范围

近似去重可能删除有价值的数字变式题。研究目标是检验在控制训练预算后，回补策略能否改善数学推理及对未见题组的泛化。当前证据支持描述规则筛选结果与数据切分，尚不能证明回补收益或其作用机制。

**当前阶段为 A+ 第 3 步前半（12-21：verifier 严格口径、起点模型锁定 B、GRPO 试跑测速；12-21 晚：verifier 补 7a、7b，error 路径实测，开发集上的学习率试跑），第 1 步的切分已锁定，第 2 步已完成。** 合格候选池和 v1 切分已有产物。测试、开发题对清单已确定，应保留原版。最终训练清单的污染复查、对照训练和效果分析尚无本记录可核验的结果。

## 统计口径

规则 c9 留下 17,386 个不同有向题对，涉及 25,771 道不同题、5,584 个题组。每对的 j 是被删除题，i 是触发删除的保留题。候选资格来自规则。这里没有对每道题的训练价值作人工认定。

切分覆盖这 5,584 个题组的全部 55,374 道题，包括未出现在合格题对中的同组题。测试和开发各从每个入选题组固定一对。

| 集合 | 题组数 | 组内全部题数 | 锁定题对数 |
|---|---:|---:|---:|
| 训练侧候选 | 5,344 | 53,050 | 不适用 |
| 开发 | 40 | 461 | 40 |
| 测试 | 200 | 1,863 | 200 |

按题组隔离以降低相关题跨集合的风险。种子 20261219，字符 5-gram，泄漏检查 Jaccard 阈值 0.5。打乱后检查 384 个题组，其中 144 个因疑似重叠转入训练侧。其余 5,200 个训练侧题组没有逐组经过相同的入选筛查。开发与测试更偏向外部相似题较少的题组，外推时需说明该限制。

本节数量于 12-19 由 Claude Code 从 `data/aplus/qualified_pairs_v1.parquet`、`data/aplus/split_input_v1.parquet`、`data/aplus/split_v1.parquet` 和两份锁定清单只读复算，全部一致。

## 已定决定（12-19，用户确认）

1. 训练侧排除 36 个和 GSM8K 相似的变式题组（遮数字相同 31 个、J ≥ 0.5 共 36 个，并集 36；测试、开发里 0 个）。U、V 候选都排除，训练侧剩 5,308 个题组。理由：公开模型很可能见过 GSM8K 训练集，两组用同样的基础过滤。
2. 答案正确性审查（12-19 定，12-20 用户改）：12-19 的做法（DeepSeek 各解 2 次、人工抽看 40 道、标出的题在测试和开发评测时剔除）作废。12-20 改为先做 60 道试跑：从 data/aplus/presample_200.csv 抽 60 个题组、每组 1 道（种子 20261221），hy4、kimi-k3.1-pro、deepseek-flash 各盲解 1 次，三个模型和标准答案不全一致的由用户人工核对；全量审查规则等人工核对完再定。测试、开发里的题不按模型对错自动删，删要有「标准答案错」或「题有问题」的证据，由用户确认。v1 锁定清单本身不改，剔除名单和剔除后的评测清单另存并记 sha256；剔除规则在看到任何训练结果之前定好。不用 deepseek-v4-pro 当裁决：官方公告 9-14 起它的请求转给 V4.1-Flash，从 API 返回确认不了实际服务的模型。
3. 起点模型选型：A = Qwen3-1.7B-Base（默认），B = Qwen3-1.7B 关闭思考模式（备选），第三备选 Qwen2.5-Math-1.5B-Instruct。同一批 200 道（训练候选池或开发池，不碰测试集），每题采 4 次，采样参数和正式训练一致。合格线：可解析率 ≥ 90%、截断率 ≤ 10%、混合奖励组（4 次里有对有错）占比 ≥ 15%。只有一个合格选它；两个都合格时，混合组占比差 ≥ 15 个百分点选高的，否则选 Base 并确认训练成本；两个都不合格先查模板和长度，再考虑第三候选。不按原题和变式的分差选。训练前锁定。15% 和 15 个点是预先定的工程判断，不是公认标准。
4. 独立审查只在两个节点：U、V 训练前（12-21）和报告定稿前（12-25）。

## 已定决定（12-20，用户确认）

5. 训练用 80GB 卡全参（AutoDL A800 或 H800），不用 LoRA；预采样在同一张卡上跑，测速直接用来估训练。
6. verifier（scripts/aplus/verifier.py）训练奖励、答案审查、评测共用一份：取最后一个完整的 \boxed{}，前面的 boxed 和它不等时另记 conflict；截断、没有 boxed 记 0；用 math-verify 比较，超时或报错单列 error，不算 0 也不算 1。百分号按数值算：8% 和 0.08 算对，8 和 8% 互相算错；前提是题都过了 c7（标准答案不带 %），所以 12-21 U 里来自变式题组以外的新题也要过 c6、c7。真实回答上发现的写法漏判怎么处理还没定（见 results/aplus/step2_report.md 第一部分和 results/aplus/step2_addendum.md）。
7. 5 段小逻辑（答案校验、按题组切分和重叠检查、GRPO 组内优势、按通过率分层、配对 bootstrap）都由 Claude Code 写；用户读规则和用例表过讲懂关，不独立重写。会进报告和简历的数改为交叉核对（verifier 判定、强模型、用户人工核对），报告写明代码由 Claude Code 写。scripts/aplus/split_check.py、verifier.py、presample_report.py 文件头还写着用户会独立重写、复现或自己写分层，以本条为准；下次改这几个文件时一并更新（这次不改，避免已记录的校验值失效）。

## 已定决定（12-21，用户确认）

8. 起点模型锁定 B：Qwen/Qwen3-1.7B，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，enable_thinking=False；模板、停止符、指令句和预采样（step2_report 第三部分）完全一样。依据：决定 3 下只有 B 合格，12-21 严格口径重报仍合格（可解析率 93.0%、截断率 6.6%、混合组 27.5%）。
9. verifier 严格口径（依据：GPT 12-21 独立审查）。① 货币和单位文字：去掉不含数字的 `\text{...}` 片段和货币符号（Rs.、per book、hours 这类），只剩一个值就按这个值比。② 标准答案是单个值、回答清理后用 =、\approx、≈、~、括号、逗号或 or 给出多个值 → 新状态 multi_value，记 0，另记 side_match（有没有一边等于标准答案）；例外：单个字母变量 = 值（x = 20）按值判；标准答案本身是元组、区间、集合或多个值时照旧比。③ 用法：训练奖励和评测里 multi_value 记 0；答案审查里 multi_value 且 side_match = True 算和标准答案一致，并在审查表里标出。④ ≈ 不单独放宽，走 ②；可接受答案表 `data/aplus/alt_answers_v1.csv`（pid、可接受的精确答案、依据、确认人），先放 623492（192/7）、583019（309/38），确认人一栏等用户确认后填，没确认的行不生效。决定 6 里「写法漏判怎么处理还没定」由本条定下。
10. 答案审查标准加一条：题目要求的量，标准答案有没有全部给出（GPT 发现题组 509576 题目要面积和费用，标准答案只给了面积）。
11. verifier 严格口径补两处（12-21 晚）。7a：等号左边没有数字，也没有运算符（+、-、×、÷、/、^），只有字母、下标、撇号或 \angle 这类命令时，按右边的值判（`AB = 5`、`x_1 = 3`、`\angle ABC = 30^\circ`）；左边有数字或运算符的（`2x = 10`、`x + y = 5`）仍算 multi_value。7b：改变数值含义的限定词（approximately、about、around、nearly、roughly、almost、at least、at most、more than、less than、over、under、up to，不分大小写，写在 \text{} 里的也算）不在规则 ① 里去掉；带这些词的回答算新 status = hedged，训练和评测记 0，审查口径和 multi_value 一样看 side_match。
12. TRL 的序列级重要性采样修正（sequence_mask）保留默认，不改；正式训练每步记录被修改的比例和 logp 差，U、V 分开报；放进独立审查的问题清单。
13. 截断记 0、照常进 loss：正式训练保持不变；放进独立审查的问题清单。
14. vLLM 种子被 TRL 写死成 0：接受；报告写明 U、V 生成用的是同一个种子，结论是单种子的。
15. error 路径在实例上造 1 条 error 跑 1 步验证；试跑权重（6.9 GB）删掉，日志留着；`data/aplus/alt_answers_v1.csv`、`data/aplus/pilot_128.csv` 和它的清单用 `git add -f` 提交（alt_answers 两行的确认人还空着，照样不生效）。
16. 学习率试跑（只用开发集，不碰测试集）：训练侧候选去掉测试和开发的题组、36 个像 GSM8K 的题组、题组 509576、题 623492 和 583019，每个题组取一道，排序后用种子 20261223 抽 1,024 道（`data/aplus/lrpilot_1024.csv`，不是 U、V 清单，权重评测完就删）；学习率 1e-6、3e-6、1e-5 各训练 32 步（32 道 × 4，1 遍），其余同试跑，都从 B 的初始权重开始；开发集 80 道每题 4 个回答评测初始模型和三个最终权重。选学习率的规则在看结果之前定：先排除出现 NaN、梯度范数超过前 4 步中位数的 10 倍、平均长度比第 1 步变化超过 50%、开发集可解析率比初始模型掉 5 个点以上的配置；剩下的选开发集正确率提升最大的；提升都在 2 个标准误以内就报告「32 步看不出变化」并停下等用户定，不自己加步数或换学习率。GPU 总时间超过 2 小时就停。
17. 「答案不完整」初筛：只看训练侧候选，用规则找「题面要求不止一个量」的题，只出清单、不删题、不改清单、不调 API、不用 GPU；测试、开发要不要查，12-22 独立审查时定。
18. 96 步诊断试跑（12-21 约 23:57 用户定 1e-6 常数学习率、96 步；其余照 GPT 12-21 的建议；开跑前原样写进本条和 `scripts/aplus/diag96_report.py` 文件开头并本地提交，跑完不改）。verifier 这次不改，用 sha256 `592ffbd2…`；7b 的漏洞（T20、T21 期望「cannot … only if」算对）12-22 白天用户定规则后再补。
    - 设置：起点 B 的初始权重（Qwen/Qwen3-1.7B，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，enable_thinking=False）。训练题单 `data/aplus/lrpilot_1024.csv`（sha256 `3116cff8…`，先核 sha256），3 遍（num_train_epochs=3）= 96 步，每步 32 道 × 4，每步重新生成。学习率 1e-6，lr_scheduler_type="constant"，warmup 0；启动时核 run_meta.json 里的调度确实是常数，并在第 1、48、96 步的日志里确认学习率都是 1e-6，不是就停。其余全部和学习率试跑一样：dapo、scale_rewards=group、β = 0、vLLM 重要性采样修正保持默认并每步记录、截断记 0 进 loss、bf16 + float32 主权重、梯度检查点、max_completion_length 2048、temperature 1.0 / top_p 1.0 / top_k 0、停止符 [151645, 151643]、Trainer seed 20261222、模板核对和第 1 步 prompt 核对。只存第 96 步一份权重，不存中间 checkpoint，不评中间步（96 步是唯一观察点）。
    - 评测（初始模型和第 96 步各评一次）：开发集 `data/aplus/dev_eval_80.csv`（80 道，sha256 `50bdf39a…`），每题 4 个回答，3 个评测种子 20261220、20261221、20261222，两个模型用同样的 3 个种子；采样参数同学习率试跑的评测；初始模型种子 20261220 那次如果和学习率试跑的 180 / 320 不一样，照实记下（说明 vLLM 不是逐位可复现），不影响判定。训练题：从 lrpilot_1024.csv 按 pid 排序后用 random.Random(20261225).sample 固定抽 128 道（`data/aplus/diag96_train128.csv`，sha256 `59ff419fce088f45a853e1d4fc17571c25225ad519a72d621e7e3a23fab6725a`，`scripts/aplus/diag96_lists.py`），每题 4 个回答，同样 3 个种子。每个模型报正确率、可解析率（correct + wrong）、截断率、平均长度、error 数，分母写清楚。配对：每道题把 3 个种子 × 4 个回答合成「12 次里答对几次」，算 第 96 步 − 初始 的均值；开发集报按 80 道算的标准误和按 40 个题组聚类的标准误；训练题 128 道各自一个题组，按 128 道算。
    - 判定规则（跑之前定，跑完不改）。稳定（全部满足）：① loss、grad norm 没有 NaN / inf；② grad norm 最大值 ≤ 前 4 步中位数的 10 倍；③ 每步平均长度相对第 1 步的变化 ≤ 50%；④ 开发集可解析率（3 个种子合起来 960 个回答）比初始掉不到 5 个点；⑤ 开发集截断率比初始高不到 5 个点。开发集涨：配对差的均值 > 2 × 聚类标准误（40 个题组）。训练题涨：配对差的均值 > 2 × 标准误（128 道）。结果对应的下一步（用户定）：稳定、开发集涨 → 可以按这个配置推进 U、V；稳定、训练题涨、开发集不涨 → 查泛化和重复训练的影响；稳定、两边都不涨 → 转向按通过率分层，提高训练信号密度；不稳定 → 停，查奖励和长度的关系；其他组合 → 如实报告。汇报里只写对应的那一行，Claude Code 不自己往下做。
    - 运行方式：实例上一个 nohup 总脚本 `scripts/aplus/remote/run_diag96.sh`（初始评测 → 训练 96 步 → 第 96 步评测 → 删第 96 步权重 → DONE），开头起 3.5 小时看门狗关机；GPU 墙钟超过 2.5 小时停训练、日志留着；DONE 后最多等 30 分钟 Mac 写 PULLED，然后关机。证据拷回 `data/aplus/step3_evidence/diag96/`（不提交）。实现时的细口径（可解析、截断、有 error 的题不进配对、标准误的算法、没跑满时落哪一行）写在 diag96_report.py 文件开头「实现时的口径」一段，由 Claude Code 在开跑前定。

## 已定决定（12-22，用户确认）

19. verifier 7b 新规则（用户 12-22 约 17:28 定，替换决定 11 里 7b 的部分；7a 不变）。原因：原来的词表不含拒答词，553778 的「Cannot be determined … It would be 50 ps only if …」去掉英文后只剩 50，判对。只看回答的最后一个 boxed，标准答案那边不变。
    - (a) 限定词看位置：原来的 13 个词加 approx / approx.，后面紧跟着数才算 hedged。中间可以隔空白、间距命令、花括号、`\text{`、货币符号、左括号、负号；数包括数字、小数点开头、`\frac`、`\dfrac`、`\sqrt`。后面不是数的，按规则 ① 当说明文字去掉。
    - (b) 拒答词和条件词出现就算 hedged，不看位置：cannot、can't、can not、not (be / uniquely / enough) determined / unique / possible / information、undetermined、indeterminate、no (unique / real / valid) solution(s) / answer、no such、insufficient、impossible、does not exist、only if、unless。不分大小写，写在 `\text{}` 里的也算。单独的 if 不算（用户没定这个词）。
    - 分数和用法不变：hedged 在训练、评测里记 0，审查口径看 side_match。用例 T20、T21 的预期改成 0 hedged，其余 87 条不动，新加 V01–V13。已知代价：限定词写在数后面的接不住（`15 \text{ at most}` 判对）。
    - 96 步诊断试跑预注册的判定仍以旧 verifier `592ffbd2…` 为准，不改。

## 证据与版本

| 证据 | 位置 | 可核实内容 |
|---|---|---|
| `results/aplus/step0_report.md` | Git | 对齐、数据来源、早期筛选和题组构建 |
| `results/aplus/step1_report.md` | Git | c1–c9 漏斗、操作定义与未决问题 |
| `results/aplus/split_report_v1.md` | Git | 切分参数、两份锁定清单的校验值、重叠检查与局限 |
| `scripts/aplus/split_check.py` | Git | v1.3 实现（12-20 在 v1.2 上加保护）及训练清单复查入口 |
| `results/aplus/step2_report.md` | Git | 第 2 步：verifier 规则和用例、60 道审查试跑、两个起点模型预采样、GPU 和费用估算 |
| `results/aplus/step2_addendum.md` | Git | 四舍五入的标准答案造成的漏判、Base 答完续写新题的诊断 |
| `results/aplus/step3_pilot_report.md` | Git（12-21 提交，12-22 已推送到 origin/main，`10c4e26` 为止） | 第 3 步前半：verifier 严格口径和重判（含 7a、7b 补丁后的重判）、GRPO 试跑的配置清单、每步指标、验收 a–d、error 路径测试、外推 |
| `scripts/aplus/verifier.py` 当前版（7b 新规则，决定 19） | Git（12-22 本地提交 `72916bb`，未推送） | sha256 `3b5c5c49e5fe8004c8df354d2960728aa48b24656eb5e218624b60d281881c23`；tests/test_verifier.py 102 条一致，日志在 `data/aplus/step3_evidence/test_verifier_7b.log`（本地） |
| `scripts/aplus/verifier.py` 上一版（严格口径，补 7a、7b；学习率试跑和 96 步诊断试跑用的） | Git（`3c60d9d`，已推送；12-22 起被上一行替换），本地备份 `data/aplus/step3_evidence/verifier_strict_v2.py` | sha256 `592ffbd2eae0872750acbdba13db93b23f0a635a43e9bbba2e779bf607f0c107`；tests/test_verifier.py 89 条一致。严格口径第一版 `7732d0b4…` 没进 Git（pilot_run1 用的是它），备份在 `data/aplus/step3_evidence/verifier_strict_v1.py`（仅本地） |
| `data/aplus/alt_answers_v1.csv`、`data/aplus/pilot_128.csv`、`data/aplus/pilot_128_manifest.json` | Git（`git add -f`，12-21 提交，12-22 已推送） | 可接受答案表（verifier 会读；两行确认人为空、不生效）、试跑题单及其 sha256 |
| `data/aplus/step3_evidence/` | 仅本地，未纳入 Git | 重判逐条变化（两版）、测试日志（两版）、试跑记录（completions、timing、trainer_log、run_meta、weight_diff）、error 路径测试记录 |
| `scripts/aplus/lrpilot_report.py`、`scripts/aplus/incomplete_screen.py`，以及 step3_pilot_report.md 第六、七部分 | Git（12-22 提交并推送，`10c4e26`） | 学习率试跑汇总、「答案不完整」初筛 |
| `scripts/aplus/diag96_lists.py`、`scripts/aplus/diag96_report.py`、`scripts/aplus/remote/run_diag96.sh`，`scripts/aplus/remote/grpo_run.py`、`lr_eval.py` 的 12-22 改动 | Git（12-22 本地提交 `15ee299`，未推送；预注册） | 96 步诊断试跑（决定 18）：训练题评测题单、汇总和判定（文件开头是原样的设置和判定规则）、实例上的总脚本；grpo_run.py 加常数学习率和逐步核对，lr_eval.py 加评测种子和第二份题单 |
| `data/aplus/diag96_train128.csv`、`data/aplus/diag96_train128_manifest.json` | 仅本地，未纳入 Git | 96 步诊断试跑的训练题评测题单（128 道，sha256 `59ff419f…`） |
| `results/aplus/step3_pilot_report.md` 第八部分、`scripts/aplus/diag96_report.py` 的一处措辞修改 | Git（12-22 本地提交，未推送） | 96 步诊断试跑：设置、启动核对（含常数学习率的证据）、每步日志、开发集和训练题结果、按题配对、按规则判定、用时和费用、局限 |
| `data/aplus/step3_evidence/diag96/`、`data/aplus/step3_evidence/diag96_smoke/` | 仅本地，未纳入 Git | 96 步诊断试跑的日志、每步记录、6 次评测的全部回答、权重删除记录、拷回包的 sha256（`PULL_SHA256.txt`），以及开跑前的冒烟测试记录；不含权重 |
| `results/aplus/step3_pilot_report.md` 第九部分、`scripts/aplus/regrade_7b.py`、`scripts/aplus/diag96_passes.py` | Git（12-22 本地提交，未推送） | 7b 新规则的重判（每批变了几条、分数变了的逐条、标准答案里新词的个数）；96 步训练回答的只读复算（探索性，事后加的） |
| `data/aplus/step3_evidence/regrade_7b/`、`data/aplus/step3_evidence/diag96/diag96_passes.csv` | 仅本地，未纳入 Git | 重判的逐条判定（36,660 条）、判定变了和分数变了的明细；1,024 道训练题每遍答对几次、截断几次 |
| `data/aplus/step3_evidence/newinst_check/` | 仅本地，未纳入 Git | 新实例一致性核对：训练 1 步、初始模型评测两次（种子 20261220）的全部回答和日志，以及 GPU、驱动版本 |
| `results/aplus/incomplete_sample30_review.csv` | 本地，未提交（用户还没填） | 「答案不完整」初筛的 30 道抽样核对表 |
| `data/aplus/lrpilot_1024.csv`、`data/aplus/dev_eval_80.csv`、`data/aplus/lrpilot_manifest.json` | 仅本地，未纳入 Git | 学习率试跑的训练题单（sha256 `3116cff8…`）和开发集评测题单（sha256 `50bdf39a…`，由锁定的 dev_pairs_v1 拼出题面，清单本身没改） |
| `data/aplus/split_check_v12_run.log` | 仅本地，未纳入 Git | v1.2 正式切分的运行日志 |
| `data/aplus/backup_split_v1_old/` | 仅本地，未纳入 Git | v1 首次运行的切分表、两份清单和切分报告，以及各文件的 SHA256 |

锁定值来源：v1 首次运行（12-19 16:06–16:32）生成两份清单，其切分报告记下的校验值即下表两份 CSV 的值，提交 `f505fcb` 的说明也记了这两个值的前缀。v1.2 相对 v1 的改动，据脚本文件头记录为三项：遮数字索引不建 shingle，减少内存；训练清单为空时报错；复查有命中时退出码为 1。v1.2 于 18:55–19:20 重跑，切分表和两份清单与 v1 逐字节相同，切分报告只差用时一行。这次重跑写回了原路径，写回前已将 v1 产物备份到 `data/aplus/backup_split_v1_old/`。Git 中的 `results/aplus/split_report_v1.md` 是 v1.2 重跑的报告。

下表为本次本地读取的 SHA256，六个值都和原状态稿一致。两份 CSV 的值同时和 v1 原报告、Git 中的 v1.2 切分报告记下的值一致。`data/aplus/split_v1.parquet` 另与 v1 备份逐字节相同（`cmp` 无差异，校验值与 `data/aplus/backup_split_v1_old/SHA256SUMS` 的记录一致）。其余三个 Parquet（`data/aplus/split_input_v1.parquet`、`data/aplus/qualified_pairs_v1.parquet`、`data/raw/gsm8k_train.parquet`）的校验值只作为本次核验的快照标识，没有更早的独立记录，未经独立核验，也不能单凭它们证明生成时的输入正确。

| 路径 | 位置 | SHA256 |
|---|---|---|
| `results/aplus/test_pairs_v1.csv` | Git | `0e08f3cf7e326a68518a7d41ff469677c30042824d6c91a5a8079ed9240aa384` |
| `results/aplus/dev_pairs_v1.csv` | Git | `8784cfae44941cbd44e944b62fa3060a6897b6767bc567d66659214b2d99ef5b` |
| `data/aplus/split_v1.parquet` | 仅本地 | `73e5dd17b5145bd1e3d4a987fb290ac529f123d06e14c4942bd8f24b1376357f` |
| `data/aplus/split_input_v1.parquet` | 仅本地 | `5533a1ddba1157d001e8f53877af604a874d14cb793c9b7558d325920241e2de` |
| `data/aplus/qualified_pairs_v1.parquet` | 仅本地 | `cb3a694f8b3f58a0d03e4f066f4b83e806f89316ba52f854960e1520c088ef47` |
| `data/raw/gsm8k_train.parquet` | 仅本地 | `b3b60ce263eb3b593e96ce7f57eb0b03424f4f3de7a2816ea380116064f6048b` |

## 验证范围与待办

- 12-19 Claude Code 只读复算：切分题组无缺失、额外项、重复分配或无效标签。两份锁定清单的题组集合与切分一致，各题对可在候选表中找到，候选题对两端的题组归属一致。
- 报告与日志将现有六项检查的命中数均记为 0（v1 原报告、v1.2 报告和运行日志相同）。此次未重新跑完整相似度检查。原 Jaccard 比较覆盖变式题组和 GSM8K，对其余 NuminaMath 题只检查遮数匹配。训练侧候选池不等同于最终训练清单。
- v1.2 的 recheck 漏报已由其他协作者在四个虚构题组上复现，本次未重跑。代码阅读确认其机制：`final_checks` 按传入的分配表划分测试、开发和训练，分配表缺行的题组不进入任何一份，交换标签会改变被检查的集合。完整分配时能检出混入的测试题。此为反例，当前真实清单未发现上述错位（见第一条复算）。12-20 任务 B 的回归案例 3、4 用旧路径复现了这类漏报，v1.3 会直接拒绝。
- 代码阅读确认正常切分会先写 `data/aplus/split_v1.parquet` 和两份清单，再做最终检查；切分报告也在判断检查结果之前写出。12-20 起 v1.3 加了保护（见「12-20 进展」），默认流程不再覆盖锁定文件。
- 实际训练清单确定后逐份复查，记录输入校验值、运行版本、范围和结果。复查前不能宣称正式训练输入已经通过。
- 第 1 步报告列出的待核对项包括 c9 书写格式处理、c7b 末句判定等问题。若拟改变规则，先确认是否确有必要及对已锁定对象的影响。当前记录沿用 v1。

## 12-20 进展

- 切分保护（任务 B）：scripts/aplus/split_check.py v1.3（提交 17d086b），只加防护，核心函数和常量未改（和 1af268d 按 AST 逐函数比对）。复查前先验：分配表完整、无重复、标签合法，测试和开发题组集合等于锁定集合，锁定题对和题组一致，关键输入的 sha256 不变；正式切分只写进还不存在的新目录，最终检查不过就不发布。19 项合成回归（7 类）全部符合预期；运行前后 data/aplus、results/aplus、docs、scripts、tests 下 139 个文件 sha256 不变。真实训练清单的复查还没做，12-21 建好 U、V 后做。
- 第 2 步（results/aplus/step2_report.md，补充统计在 results/aplus/step2_addendum.md）：verifier 40 条用例和预期一致，3 条百分号用例的预期由用户定，其余由 Claude Code 拟、待用户过目。60 道试跑 180 次调用全部成功，按 verifier 当前口径（含写法漏判）三个模型和标准答案一致 40 / 41 / 38（分母 60），25 道进人工核对表，等用户填。预采样（各 200 题 × 4 个回答）：A = Qwen3-1.7B-Base 可解析率 79.8%、混合奖励组 60.5%；B = Qwen3-1.7B 关思考 93.4%、27.5%。按决定 3 只有 B 合格，选型未锁定，等用户确认。补充统计：判错但四舍五入后等于标准答案的回答，审查试跑 2 / 180、预采样 5 / 1,600，集中在 623492、583019 两题；A 答完续写出新题，规则判 28 条、逐条看 29 条（分母 800）；改按第一个 boxed 判，A 可解析率 79.0%–81.9%，选型结论不变。
- 环境：AutoDL A800 80GB PCIe，驱动最高支持 CUDA 13.1（低于原定的 13.2），Python 3.12、torch 2.13.0+cu130、vLLM 0.31.0 能跑；模型文件从 ModelScope 下载，按 huggingface.co 官方 revision 的文件清单逐个核对一致。

## 12-21 进展

- verifier 严格口径（决定 9）：代码已实现（`scripts/aplus/verifier.py` sha256 `7732d0b4…`，上一版是提交 ef26e99），测试已运行，tests/test_verifier.py 68 条全部一致（原 40 条 score、status 不变，只有用例 38 多了 note；新加 25 条严格口径用例和 3 条可接受答案表用例）。重判已运行，没有调 API、没有重新采样：审查试跑 30 / 180、预采样 4 / 1,600 个回答的判定变了，逐条见 `data/aplus/step3_evidence/strict_changes.csv`。multi_value：预采样 A 1、B 3（停止线是 16）、hy4 6、kimi 5、deepseek 9。按新口径 B 仍合格，结论不变；三个模型和标准答案一致（审查口径）45 / 48 / 46（分母 60）；旧核对表 25 道里 10 道按判定不用看了，其中 4 道仍有模型标了题目有问题，建议照样人工看。待用户定：带保留说法的 3 条回答被规则 ① 去掉了文字；非单字母变量名 = 值（如 `AB = 5`）判 multi_value。
- GRPO 试跑：环境另建 venv `/root/autodl-tmp/grpo312`（TRL 1.20.0，继承 py312 的 vLLM 0.31.0 / torch 2.13.0，py312 未改动），约 1 分钟装好。题单 `data/aplus/pilot_128.csv`（sha256 `d6c03292…`，种子 20261222）。任务已运行：8 / 8 步，每步 32 题 × 4，第 2–8 步平均每步 30.4 秒（生成 13.2 秒、前向 + 反向 15.7 秒），显存峰值 62.1 GiB（reserved）。验收 a–d 按报告里的证据都通过；数字没有经过独立复算。外推：1,024 道一次约 18 分钟、1.65 元；评测 480 道 × 4 约 3 分钟。试跑权重（float32，6.9 GB）在实例 `/root/autodl-tmp/step3/pilot_run1/final/`，删不删由用户定，不用于正式实验。
- 发现：TRL 默认开着 vLLM 重要性采样修正（sequence_mask，上限 3），试跑每步 1.6%–5.5% 的回答被整条置 0；vLLM 引擎 seed 被 TRL 写死为 0；error 退出 loss 的第 ② 层没被触发过（0 个 error）。这些和截断回答进 loss、默认学习率等一起列进报告第四部分，等 U、V 训练前的独立审查。
- 今天没有建正式的 U、V 清单，测试、开发清单没读。
- 12-21 晚（决定 11–17）：verifier 补 7a、7b，代码已实现（sha256 `592ffbd2…`），测试已运行（89 条全部一致；原 68 条实际结果逐行不变，新加 T01–T21）。重判已运行（`scripts/aplus/regrade_strict2.py`，不调 API）：和第一版相比又变了 3 条（kimi 598750 multi_value → hedged；deepseek 549663 multi_value → hedged；预采样 B 599354 wrong → hedged），7a 在这 1,780 条里没有命中。B 仍合格：可解析率 743 / 800 = 92.9%（multi_value、hedged 也算 93.4%），截断率 6.6%，有对有错 27.5%。三个模型审查一致数不变（45 / 48 / 46）。旧核对表 25 道里还要看 19 道，不用看 6 道（清单在 step3_pilot_report 第二部分（补））。对不上：7b 的词表不含 cannot、no solution、only if，汇报里那 3 条只有 549663 因为「under the literal wording」里的 under 命中，553778 仍判对，554395 仍是 multi_value。
- error 路径：任务已运行、结果已验证（`scripts/aplus/remote/grpo_run.py`，由 grpo_pilot.py 派生，grpo_pilot.py 没动）。1 步，人为让 verifier 对 1 条回答判 error：它的优势 0.0，mask 604 → 0 token，loss 分母 95,738 → 95,134；同一步 128 个回答和 pilot_run1 第 1 步逐字相同，同组另 3 条的优势从 +0.4999 变成 0，说明 error 没被当成 0 分。证据 `data/aplus/step3_evidence/error_test1/`。
- 试跑权重 `/root/autodl-tmp/step3/pilot_run1/final/`（6,893,772,410 字节）已删，删前核对路径和大小；日志、记录留着；数据盘剩 26 GB。实例上另建仓库镜像 `step3/repo2`（补了 7a、7b 的 verifier 等），pilot_run1 用的 `step3/repo` 没动。
- 学习率试跑（决定 16）：题单已建（`scripts/aplus/lrpilot_lists.py`：训练侧候选 24,792 道 / 5,344 个题组 → 去掉后 24,703 道 / 5,307 个题组 → 每组一道 → 抽 1,024 道）。任务已运行（`scripts/aplus/remote/run_lrpilot.sh`，GPU 墙钟 3,623 秒 ≈ 1.01 小时，三次训练都跑满 32 步、没有 NaN，权重评测完已删）。开发集 320 个回答（80 道 × 4）：初始模型正确率 56.2%、可解析率 86.9%、截断率 12.5%；按题配对的差（次 / 题，均值 ± 按 80 道算的标准误）：1e-6 −0.075 ± 0.068，3e-6 +0.013 ± 0.077，1e-5 −0.312 ± 0.088。按事先定的规则：1e-5 不稳定（平均长度比第 1 步最多变 77%，可解析率掉 15.9 个点）；1e-6、3e-6 稳定但提升都在 2 个标准误以内 → **「32 步看不出变化」，按规则停下等用户定**，没有加步数、没有换学习率。汇总脚本 `scripts/aplus/lrpilot_report.py`，数在 step3_pilot_report 第六部分；没有经过独立复算。没碰测试集。
- 「答案不完整」初筛（决定 17）：已运行（`scripts/aplus/incomplete_screen.py`；只出清单，不调 API、不用 GPU）。训练侧候选 24,792 道里命中 991 道（4.0%）、222 个题组；命中的题标准答案全部只有一个值（991 道）；题组 509576 的 12 道全部命中（R1 and_cost + R4 find_and）。规则 R2 respectively 占 698 道，R3、R5 命中 0 道；有明显的机械误判（如 p(1)、p(2) 触发分问编号规则）。30 道抽样（种子 20261224）在 `results/aplus/incomplete_sample30_review.csv`（本地，未提交），等用户人工看；Claude Code 没有判断哪道是真的不完整。

## 12-22 进展

- 12-21 剩下的文件（lrpilot_report.py、incomplete_screen.py、step3_pilot_report.md 第六、七部分、本文件）已提交 `10c4e26`，连同之前 4 个提交推送到 origin/main（`ff5e942..10c4e26`）；推送前扫描了本地路径、key、IP、ssh、邮箱，0 处。`results/aplus/incomplete_sample30_review.csv` 没提交。
- 96 步诊断试跑（决定 18）：代码已实现，开跑前本地提交 `15ee299`（预注册，没推送）。`diag96_report.py` 先在临时目录用学习率试跑的真实记录拼的假数据（训练日志重复 3 遍、训练题答案随机）试过一遍，只验证代码能走通。实例上另建仓库镜像 `step3/repo3`（11 个文件和本地 sha256 逐个一致）。冒烟测试已运行（00:12–00:17，记录在 `data/aplus/step3_evidence/diag96_smoke/`，不进证据）：A 常数学习率 1 步，调度核对通过、日志学习率 1e-6，第 1 步 loss、grad norm 和学习率试跑第 1 步一致；B 反例（linear 调度 + `--require_const_lr`）在第 0 步就被停；C 评测带训练题单，开发集种子 20261220 答对 180 / 320。
- 96 步诊断试跑已运行（`scripts/aplus/remote/run_diag96.sh`，12-22 00:17:35 开始、01:16:09 写 DONE，各段 GPU 墙钟相加 3,513 秒 ≈ 0.98 小时，按 5.59 元 / 小时约 5.45 元；冒烟测试另约 4 分钟）。训练跑满 96 步、没有 NaN，调度器逐步算的 96 个学习率和日志里每步的学习率都是 1e-6；6 次评测全部完成，之后第 96 步权重（6,893,772,410 字节）删掉，删前核了路径和大小。Mac 01:16:54 拷回证据（包 sha256 `5437e3c2…`，`data/aplus/step3_evidence/diag96/`，不提交），01:16:55 写 PULLED，01:17:55 起 ssh 连不上，确认实例已关机（看门狗没用上）。按事先定的规则落在 **「稳定，两边都不涨」**（下一步由用户定）：①–⑤ 全部满足（grad norm 最大是前 4 步中位数的 1.72 倍；平均长度相对第 1 步最大变 38.8%，在第 24 步；开发集可解析率 87.2% → 86.8%，截断率 11.9% → 12.3%，分母 960）；按题配对（12 次里答对几次，第 96 步 − 初始）开发集 −0.013 （聚类标准误 0.152，40 个题组），训练题 +0.078（标准误 0.102，128 道），都没超过 2 个标准误。初始模型种子 20261220 的开发集 320 个回答和学习率试跑逐字相同（180 / 320）。汇总脚本 `scripts/aplus/diag96_report.py`，数在 step3_pilot_report 第八部分；Claude Code 另写一段代码重算了配对均值、两种标准误、①–③，和报告一致——这是同一作者的第二遍，不算独立复算。没碰测试集。
- 换实例（12-22 下午，用户租的新实例）：仍是 A800 80GB PCIe，连接域名和旧实例相同；系统盘、数据盘都是旧实例的副本（`step3/` 停在 01:16，vLLM 编译缓存也在）。核对已运行（只读 + 不进正式证据的小跑，记录在 `data/aplus/step3_evidence/newinst_check/`，仅本地）：拷过来的两个证据包 sha256 和 Mac 记录一致；`step3/repo3` 11 个文件、模型 8 个文件的 sha256 和记录一致；py312、grpo312 的 pip freeze 和旧实例记下的清单完全相同；唯一不同是驱动 580.105.08（最高 CUDA 13.0），旧实例是 590.48.01（13.1）。小跑：训练 1 步（同冒烟测试 A）第 1 步 128 个回答和 diag96、冒烟 A 逐字相同，loss、奖励、长度、熵相同，grad norm 第 5 位有效数字起有差（旧实例两次之间也有）；初始模型评测（种子 20261220，同 diag96 eval_init_s20261220）跑了两次：开发集两次都和旧实例 320 / 320 逐字相同（180 / 320）；训练题第一次只有 195 / 512 逐字相同、答对 338（旧实例 346），第二次 512 / 512 逐字相同、答对 346。旧实例上同样设置跑过两次（冒烟 C、diag96），训练题 512 / 512 逐字相同。新实例第一次为什么不同没查出来：两次的日志、编译缓存加载、KV cache 容量（582,752 token，比旧实例少 16）都一样。结论范围：同样的设置在新实例上能复现旧实例的结果，但「每次运行逐字相同」在新实例上至少有一次不成立；只能当作「通常复现」，不能当作保证。旧实例已关机，没释放（用户决定）；新实例开着。
- verifier 7b 新规则（决定 19）：代码已实现、测试已运行（102 条全部一致；原 89 条里只有 T20、T21 变）、重判已运行（`scripts/aplus/regrade_7b.py`，不调 API、不用 GPU、不重新采样，旧结果文件没动）。指令列的 7 批共 32,628 条回答：旧版重跑和当时记录全部一致；新版 status 变了 77 条、分数变了 7 条——审查试跑 1 条（553778，1 → 0），学习率试跑开发集 2 条、诊断试跑开发集 4 条（都是 606284、549271 里「至少一张是偶数」这种 at least 后面不是数的，0 → 1）；三批训练回答和预采样分数变了 0 条。诊断试跑开发集正确率 初始 545 → 547、第 96 步 544 → 546（分母 960），配对差仍是 −0.0125，训练题不变；预注册的判定不改。训练侧候选、开发、测试的标准答案里新加的词出现 0 次。
- 96 步训练回答的只读复算（探索性，看过第八部分结果之后才加的，没有预注册，不改变判定）：已运行（`scripts/aplus/diag96_passes.py`）。三遍各把同样的 1,024 道过了一遍，每遍每道恰好一次；三遍平均奖励 0.6597 / 0.6672 / 0.6787，有对有错的题 230 / 231 / 214；同题配对（第 3 遍 − 第 1 遍，各 4 次）+0.0762 ± 0.0208 次，折合 +1.90 ± 0.52 个百分点（第 1 遍采样时权重也在变，不等于初始模型）。转移表、按来源、参数相对变化见 step3_pilot_report 第九部分。配对和转移表 Claude Code 另写一段代码重算过，一致；同一作者，不算独立复算。
- 等用户定：① 96 步诊断试跑之后怎么走（按规则对应「转向按通过率分层，提高训练信号密度」，Claude Code 没往下做）；② step2 审查表剩下 19 行人工看；③ `results/aplus/incomplete_sample30_review.csv` 30 道人工看；④ `15ee299`、`09e4199` 和 12-22 晚的本地提交都没推送，等另一个 Claude 核过第八、九部分和本文件再推（用户 12-22 定）。

后续更新请保留适用版本、决策依据和未覆盖范围。重新生成的输入需评估哪些验收失效。不要将计划、脚本存在或旧版本通过直接记作本次执行结果。
