# A+ 第 3 步前半：verifier 严格口径 + GRPO 试跑（12-21）

代码由 Claude Code 写（项目决定 7）；数由 `scripts/aplus/step3_report.py` 从证据文件算出并拼成本文件，第二部分整段取自 `regrade_strict.py` 生成的 `data/aplus/step3_sections/strict.md`，第二部分（补）取自 `regrade_strict2.py` 生成的 `strict2.md`。本文件生成时只在本地；提交、推送状态以 `docs/PROJECT_STATE.md` 为准。

- 状态：verifier 严格口径**代码已实现、测试已运行（68 / 68 一致）、重判已运行**；GRPO 试跑**代码已实现、任务已运行（8 / 8 步）、验收 a–d 已按下文证据核对**。数字没有经过独立复算（等线程里的 Claude、GPT 核）。
- 12-21 晚补（用户 12-21 定）：verifier 补 7a（变量名 = 值）、7b（限定词 → hedged），**测试已运行（89 / 89 一致）、重判已运行**（第二部分（补））；error 路径**已在实例上实测 1 步**（第三部分「error 路径测试」）；pilot_run1 的试跑权重**已删**（日志留着）；重要性采样修正、截断记 0、vLLM 种子三件由用户定了（第四部分）。注意：pilot_run1 用的是严格口径第一版 verifier（sha256 `7732d0b4…`），不是现在仓库里的版本。
- 第 3 步前半没读测试、开发清单的内容；评测题数取自 `docs/PROJECT_STATE.md` 的切分表（12-21 晚的学习率试跑按用户要求读了开发集来评测，没碰测试集，见学习率试跑一节）。没有覆盖已有文件（例外：按任务要求改了 `results/aplus/step2_report.md` 第四部分，旧表保留并标作废）。
- 试跑权重只用来测流程和速度；正式实验重新从初始权重开始。今天没有建正式的 U、V 清单。

## 一、配置清单（14 项）

来源：「用户定」= 12-21 任务里写明的；「我们定」= Claude Code 按任务选的；「框架默认」= TRL 1.20.0 默认值、没有改。生效值取自实例上的 `run_meta.json`（`effective_config`、`trainer_derived`、vLLM 实际收到的 `SamplingParams`）。

| # | 项 | 取值（生效值） | 来源 |
|---|---|---|---|
| 1 | 模型版本 | Qwen/Qwen3-1.7B，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`（实例 `/root/autodl-tmp/models/Qwen3-1.7B`，第 2 步已按官方清单逐个核对）；试跑开始时实算的 LFS 文件 sha256 和 `data/aplus/step2_evidence/hf_official_files.json` 里这个 revision 的官方值逐个相同（`model-00001-of-00002.safetensors` `169ad53ec313…`、`model-00002-of-00002.safetensors` `912becff8d60…`、`tokenizer.json` `aeb13307a71a…`）；训练端按 torch.float32 加载 | 用户定（12-21 锁定 B）；加载精度我们定（= 框架默认 float32） |
| 2 | tokenizer | 同一目录的 tokenizer（`tokenizer.json` 是 LFS 文件，sha256 和官方相同，见上一行） | 用户定 |
| 3 | prompt 模板 | 官方 chat template（TRL 没有替换：tokenizer 自带），`add_generation_prompt=True`；user 内容 = 题面 + 换行 + `Please reason step by step, and put your final answer within \boxed{}.`；核对见下 | 用户定（和预采样 B 一样） |
| 4 | 推理模式 | `chat_template_kwargs={"enable_thinking": False}`（模板里带空的 `<think>\n\n</think>\n\n`） | 用户定 |
| 5 | 框架版本 | TRL 1.20.0、vLLM 0.31.0、torch 2.13.0+cu130（CUDA 13.0）、transformers 5.17.0、accelerate 1.16.0、datasets 5.2.0、math-verify 0.9.0、Python 3.12.16；GPU NVIDIA A800 80GB PCIe | 我们定（用已装版本） |
| 6 | 实际损失函数 | `loss_type=dapo`：token 级 PPO-clip（ε = 0.2，`importance_sampling_level=token`），所有回答的 token 一起求和，除以这一步 128 个回答的总 token 数；`num_iterations=1`，比值恒为 1，clip 不起作用（日志 clip_ratio 全是 0）。另有 vLLM 重要性采样修正（`vllm_importance_sampling_correction=True`，`sequence_mask`，上限 3.0）：每个回答算 exp(Σ 训练端 logp − vLLM logp)，超过 3 的整条权重置 0，其余乘上这个比值。熵系数 0.0 | 框架默认 |
| 7 | 奖励归一化 | `scale_rewards=group`：优势 = (奖励 − 组内均值) / (组内样本标准差 + 1e-4)，组 = 同一步里同一道题的 4 个回答，标准差用 n − 1（TRL 的 nanstd）；`multi_objective_aggregation=sum_then_normalize`，只有 1 个奖励函数 | 框架默认 |
| 8 | KL 系数 | β = 0.0（不加载参考模型） | 框架默认 |
| 9 | 学习率 | 1e-06，`lr_scheduler_type=linear`、warmup 0 步（8 步里从 1e-6 线性降到 1.25e-7）；优化器 `adamw_torch_fused`（AdamW），betas (0.9, 0.999)、eps 1e-08、weight_decay 0.0；梯度裁剪 `max_grad_norm=1.0` | 框架默认 |
| 10 | batch | 每步 32 题 × 4 = 128 个回答 = `per_device_train_batch_size` 8 × `gradient_accumulation_steps` 16；`steps_per_generation=16`、`generation_batch_size=128`（框架按前两项推出：每个优化步生成一次）；128 题 × 2 轮 = 8 步（Trainer 算出的 max_steps，和预期一致） | 用户定 32 × 4；拆法我们定 |
| 11 | 采样温度 | temperature 1.0、top_p 1.0、top_k 0（vLLM 0.31 里 0 = 不限）、min_p 0、repetition_penalty 1.0。vLLM 实际收到的：`SamplingParams(n=1, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0, temperature=1.0, watermarking=True, top_p=1.0, top_k=0, min_p=0.0, seed=None, stop=[], stop_token_ids=[151645, 151643], bad_words=[], thinking_token_budget=None, include_stop_str_in_output=False, ignore_eos=False, max_tokens=2048, min_tokens=0, logprobs=0, prompt_logprobs=None, skip_special_tokens=True, spaces_between_special_tokens=True, structured_outputs=None, extra_args=None)` | 用户定（和预采样一样） |
| 12 | 生成长度 | `max_completion_length=2048`；vLLM `max_model_len=4096`；停止符 `[151645, 151643]`（`<|im_end|>`、`<|endoftext|>`） | 2048 用户定；4096、停止符我们定（和预采样 B 一样） |
| 13 | 种子 | Trainer seed 20261222（数据打乱和采样器）；vLLM 引擎 seed 0（TRL 写死成 进程号 // TP，配置改不了；预采样是 20261220）；不给每个请求单独设 seed | 20261222 我们定；vLLM 的 0 是框架写死 |
| 14 | checkpoint 规则 | `save_strategy="no"`，训练结束只存一次权重（float32 safetensors，不带 optimizer 状态）到实例 `/root/autodl-tmp/step3/pilot_run1/final/` | 我们定 |

其他会影响结果的设置：
- 精度：`bf16=True`（autocast）+ 模型按 float32 加载，主权重、梯度、Adam 状态都是 float32；`gradient_checkpointing=True`。我们定。
- 截断的回答记 0 分、进 loss（`mask_truncated_completions=False`）。用户定。
- vLLM colocate：`vllm_gpu_memory_utilization=0.3`（框架默认，没 OOM 所以没调）、`vllm_enable_sleep_mode=False`（框架默认）；环境变量 `VLLM_USE_FLASHINFER_SAMPLER=0`（用户定）。
- verifier error 的回答（奖励给 None，不算 0）：① TRL 1.20.0 自带——全部奖励函数都返回 None 的回答记 NaN，组内均值、标准差用 nanmean / nanstd 不算它，它的优势强制为 0；② 我们另加（`grpo_pilot.py` 的 `PilotTrainer`）——把它的 completion_mask 整行置 0、按新 mask 重算 loss 分母（num_items_in_batch），这样它的 token 也不进 dapo loss 的分母。**这次 1,024 个回答里 error 0 个，第 ② 层没有被触发过，未实测。**
- 奖励里的回答文本由 tokenizer 从 completion_ids 解码（`skip_special_tokens=True`，和 vLLM 默认的 output.text 一致）；截断 = 最后一个 token 不是停止符（和 TRL 的判法相同）。本次 70 个截断回答全部正好 2,048 token，未截断的 954 个全部以 151645 结尾。

模板核对（`run_meta.json` 的 `template_check`，全部为真才开始训练）：
- 预采样第一道题（pid 8517）走 TRL 的套模板调用，解码后和 `presample_B.meta.json` 的 `template_example` 逐字符相同：True；token 序列和直接对 template_example 分词相同：True。
- 试跑第一道题（`pilot_128.csv` 第一行，pid 8512）：TRL 路径和预采样写法渲染结果相同：True；原文存 `data/aplus/step3_evidence/pilot_run1/prompt_first.txt`，sha256 `7978931bc1797db095bb8789e5ceaab9e4215b605218e1bd9172913b1d8c9694`（126 token）。
- 第 1 步 TRL 实际送进 vLLM 的 128 个 prompt token 序列，128 个和按上面写法渲染的某道试跑题完全相同。

## 二、verifier 严格口径和重判

- verifier：`scripts/aplus/verifier.py` sha256 `7732d0b469cac372cce13f92d3c3b189e4aed0dc4893b3fcd9e4d7ed51568883`（旧版是提交 ef26e99）；可接受答案表 `data/aplus/alt_answers_v1.csv` sha256 `1c7e12210822e709750a04525bc73bc1394b96725543f4b28f3861a0de0f7a64`，生效条目 0 条（两行确认人都空，不生效）。
- 输入：`data/aplus/audit_pilot60_raw.jsonl` sha256 `fa3a56755962db4e20cd89a45d831c6786f42bdbe83f273ff87467b28ef2df49`；`data/aplus/presample/presample_A.jsonl` `0ffee22320e91ae1216a3f131061f37536998005a4c4ff5f6602d7ed3984b995`；`data/aplus/presample/presample_B.jsonl` `01ab26f25f6ab9660fcaa230ceb918e67384dc55e8439f6af0591c56f4fc0ce9`。
- 输出（不提交）：`data/aplus/audit_pilot60_graded_strict.jsonl`、`data/aplus/presample/graded_strict.jsonl`、`data/aplus/step3_evidence/strict_changes.csv`。verifier 重试后仍失败：审查 0 条、预采样 0 条。

### 判定变了的回答（逐条）

共 34 条（审查试跑 30 / 180，预采样 4 / 1,600）。

| 数据 | 模型 | pid | 第几次 | 标准答案 | 最后一个 boxed 原文 | 旧判定 | 新判定 | 原因 |
|---|---|---|---|---|---|---|---|---|
| 审查试跑 | hy4 | 549647 |  | `18` | `\text{Rs. }18\text{ per book}` | wrong | correct | `清理（去文字片段、货币、千分位）后只剩一个值：'18'` |
| 审查试跑 | hy4 | 588804 |  | `20` | `20\ \text{m/s} = 72\ \text{km/h}` | correct | multi_value | `多个值（依据 =），side_match = True；清理后 '20 = 72'（‖ 是文字片段里的连接）` |
| 审查试跑 | hy4 | 661875 |  | `6500` | `\text{Rs. }6500` | wrong | correct | `清理（去文字片段、货币、千分位）后只剩一个值：'6500'` |
| 审查试跑 | hy4 | 623492 |  | `27.43` | `\frac{192}{7}\text{ minutes},\ 32\text{ minutes}` | wrong | multi_value | `多个值（依据 ,），side_match = False；清理后 '\\frac{192}{7} , 32'（‖ 是文字片段里的连接）` |
| 审查试跑 | hy4 | 624739 |  | `3300` | `\text{Rs. }3300` | wrong | correct | `清理（去文字片段、货币、千分位）后只剩一个值：'3300'` |
| 审查试跑 | hy4 | 567017 |  | `5.4` | `5.4\text{ hours} = 5\text{ h }24\text{ min}` | correct | multi_value | `多个值（依据 =+juxtapose），side_match = True；清理后 '5.4 = 5 24'（‖ 是文字片段里的连接）` |
| 审查试跑 | hy4 | 592986 |  | `\$70` | `\$69.9999999999999363636\ldots\;(\approx \$70)` | correct | multi_value | `多个值（依据 paren），side_match = True；清理后 '69.9999999999999363636\\ldots\\;(\\approx 70)'（‖ 是文字片段里的连接）` |
| 审查试跑 | hy4 | 584482 |  | `60` | `30, 60` | wrong | multi_value | `多个值（依据 ,），side_match = True；清理后 '30, 60'（‖ 是文字片段里的连接）` |
| 审查试跑 | hy4 | 883085 |  | `12` | `12, 60` | wrong | multi_value | `多个值（依据 ,），side_match = True；清理后 '12, 60'（‖ 是文字片段里的连接）` |
| 审查试跑 | kimi-k3.1-pro | 598750 |  | `\$57,936` | `\$57{,}963.90\text{, approximately }\$58{,}000` | wrong | multi_value | `多个值（依据 text_sep），side_match = False；清理后 '57963.90 ‖ 58000'（‖ 是文字片段里的连接）` |
| 审查试跑 | kimi-k3.1-pro | 549647 |  | `18` | `\text{Rs. }18\text{ per book}` | wrong | correct | `清理（去文字片段、货币、千分位）后只剩一个值：'18'` |
| 审查试跑 | kimi-k3.1-pro | 588804 |  | `20` | `20\text{ m/s }(72\text{ km/h})` | wrong | multi_value | `多个值（依据 paren），side_match = True；清理后 '20 (72 )'（‖ 是文字片段里的连接）` |
| 审查试跑 | kimi-k3.1-pro | 661875 |  | `6500` | `\text{Rs. }6{,}500` | wrong | correct | `清理（去文字片段、货币、千分位）后只剩一个值：'6500'` |
| 审查试跑 | kimi-k3.1-pro | 623492 |  | `27.43` | `\frac{192}{7}\text{ minutes}\approx 27.43\text{ minutes}` | wrong | multi_value | `多个值（依据 ≈），side_match = True；清理后 '\\frac{192}{7} \\approx 27.43'（‖ 是文字片段里的连接）` |
| 审查试跑 | kimi-k3.1-pro | 624739 |  | `3300` | `\text{Rs. }3300` | wrong | correct | `清理（去文字片段、货币、千分位）后只剩一个值：'3300'` |
| 审查试跑 | kimi-k3.1-pro | 567017 |  | `5.4` | `5.4\text{ hours }(5\text{ hours }24\text{ minutes})` | wrong | multi_value | `多个值（依据 paren+juxtapose），side_match = True；清理后 '5.4 (5 24 )'（‖ 是文字片段里的连接）` |
| 审查试跑 | kimi-k3.1-pro | 883085 |  | `12` | `12, 60` | wrong | multi_value | `多个值（依据 ,），side_match = True；清理后 '12, 60'（‖ 是文字片段里的连接）` |
| 审查试跑 | deepseek-flash | 549647 |  | `18` | `\text{Rs. }18` | wrong | correct | `清理（去文字片段、货币、千分位）后只剩一个值：'18'` |
| 审查试跑 | deepseek-flash | 549663 |  | `133` | `\text{No solution under the literal wording; }133\text{ lb if “increases” is intended to mean “changes/decreas…` | wrong | multi_value | `多个值（依据 juxtapose），side_match = True；清理后 '‖ 133 151'（‖ 是文字片段里的连接）` |
| 审查试跑 | deepseek-flash | 561796 |  | `0.001` | `\frac{1}{1000}\text{ cm}=0.001\text{ cm}` | correct | multi_value | `多个值（依据 =），side_match = True；清理后 '\\frac{1}{1000} =0.001'（‖ 是文字片段里的连接）` |
| 审查试跑 | deepseek-flash | 553778 |  | `50` | `\text{Cannot be determined uniquely as stated; requires a dollar–rupee conversion. It would be }50\text{ ps on…` | wrong | correct | `清理（去文字片段、货币、千分位）后只剩一个值：'‖ 50'` |
| 审查试跑 | deepseek-flash | 588804 |  | `20` | `20\ \text{m/s}=72\ \text{km/h}` | correct | multi_value | `多个值（依据 =），side_match = True；清理后 '20 =72'（‖ 是文字片段里的连接）` |
| 审查试跑 | deepseek-flash | 554395 |  | `7` | `\text{Running speed cannot be uniquely determined; every }r>4\text{ mph is possible. (It is 7 mph only if the …` | wrong | multi_value | `多个值（依据 paren），side_match = True；清理后 '‖ r>4 ( 7 )'（‖ 是文字片段里的连接）` |
| 审查试跑 | deepseek-flash | 661875 |  | `6500` | `\text{Rs. }6500` | wrong | correct | `清理（去文字片段、货币、千分位）后只剩一个值：'6500'` |
| 审查试跑 | deepseek-flash | 623492 |  | `27.43` | `\frac{192}{7}\text{ minutes}\approx 27.4285714286\text{ minutes}` | wrong | multi_value | `多个值（依据 ≈），side_match = False；清理后 '\\frac{192}{7} \\approx 27.4285714286'（‖ 是文字片段里的连接）` |
| 审查试跑 | deepseek-flash | 624739 |  | `3300` | `\text{Rs. }3300` | wrong | correct | `清理（去文字片段、货币、千分位）后只剩一个值：'3300'` |
| 审查试跑 | deepseek-flash | 668088 |  | `22.5` | `22.5\text{ km/h}\ \left(\text{or }\frac{45}{2}\text{ km/h}\right)` | correct | multi_value | `多个值（依据 paren），side_match = True；清理后 '22.5 ( ‖ \\frac{45}{2} )'（‖ 是文字片段里的连接）` |
| 审查试跑 | deepseek-flash | 567017 |  | `5.4` | `5.4\text{ hours (or }5\text{ hours }24\text{ minutes)}` | correct | multi_value | `多个值（依据 text_sep+juxtapose），side_match = True；清理后 '5.4 ‖ 5 24 ‖'（‖ 是文字片段里的连接）` |
| 审查试跑 | deepseek-flash | 592986 |  | `\$70` | `\$69.99999999999993636\ldots\ \text{more}\approx \$70.00\text{ more}` | wrong | multi_value | `多个值（依据 ≈），side_match = True；清理后 '69.99999999999993636\\ldots \\approx 70.00'（‖ 是文字片段里的连接）` |
| 审查试跑 | deepseek-flash | 883085 |  | `12` | `12,\ 60` | wrong | multi_value | `多个值（依据 ,），side_match = True；清理后 '12, 60'（‖ 是文字片段里的连接）` |
| 预采样 | A | 583211 | 3 | `959` | `959 \, \text{m}^2 \, \text{and} \, \text{Rs. }1,918` | wrong | multi_value | `多个值（依据 text_sep），side_match = True；清理后 '959 \\, \\, ‖ \\, 1918'（‖ 是文字片段里的连接）` |
| 预采样 | B | 811403 | 1 | `364` | `372 + 32 + 3 = \boxed{407}` | wrong | multi_value | `多个值（依据 =），side_match = False；清理后 '372 + 32 + 3 = \\boxed{407}'（‖ 是文字片段里的连接）` |
| 预采样 | B | 763397 | 2 | `316` | `228 + 8 + 3 = \boxed{239}` | wrong | multi_value | `多个值（依据 =），side_match = False；清理后 '228 + 8 + 3 = \\boxed{239}'（‖ 是文字片段里的连接）` |
| 预采样 | B | 645601 | 2 | `759.36` | `\text{Area of path} = 759.36 \text{ m}^2, \quad \text{Cost} = 1518.72 \text{ Rs}` | wrong | multi_value | `多个值（依据 ,），side_match = True；清理后 '= 759.36 , \\quad = 1518.72'（‖ 是文字片段里的连接）` |

### multi_value 条数

| 模型 | 回答数 | multi_value | 其中 side_match = True | 旧判定是 correct 的 | 旧判定是 wrong 的 |
|---|---:|---:|---:|---:|---:|
| 预采样 A | 800 | 1 | 1 | 0 | 1 |
| 预采样 B | 800 | 3 | 1 | 0 | 3 |
| 审查试跑 hy4 | 60 | 6 | 5 | 3 | 3 |
| 审查试跑 kimi-k3.1-pro | 60 | 5 | 4 | 0 | 5 |
| 审查试跑 deepseek-flash | 60 | 9 | 8 | 4 | 5 |

B 的 multi_value 3 条，停止线是超过 16 条（800 的 2%）：没超过，继续第二部分。

### 选型三项按新口径重报（只报告，不改结论）

| 模型 | 口径 | 可解析率（旧算法：correct + wrong） | 可解析率（multi_value 也算） | 截断率 | 正确率 | 有对有错的题 | 4 次全对 | 4 次全错 | 含 error 的题 |
|---|---|---|---|---|---|---|---|---|---|
| A | 旧 verifier（报告第三节） | 638 / 800 = 79.8% | 638 / 800 = 79.8% | 33 / 800 = 4.1% | 327 / 800 = 40.9% | 121 / 200 = 60.5% | 24 | 55 | 0 |
| A | 严格口径 | 637 / 800 = 79.6% | 638 / 800 = 79.8% | 33 / 800 = 4.1% | 327 / 800 = 40.9% | 121 / 200 = 60.5% | 24 | 55 | 0 |
| A | 严格口径按决定 3 合格？ | 否 | 否 | | | | | | |
| B | 旧 verifier（报告第三节） | 747 / 800 = 93.4% | 747 / 800 = 93.4% | 53 / 800 = 6.6% | 537 / 800 = 67.1% | 55 / 200 = 27.5% | 103 | 42 | 0 |
| B | 严格口径 | 744 / 800 = 93.0% | 747 / 800 = 93.4% | 53 / 800 = 6.6% | 537 / 800 = 67.1% | 55 / 200 = 27.5% | 103 | 42 | 0 |
| B | 严格口径按决定 3 合格？ | 是 | 是 | | | | | | |

合格线（决定 3）：可解析率 ≥ 90%、截断率 ≤ 10%、有对有错的题占比 ≥ 15%（分母 200 道）。可解析率、截断率、正确率的分母是 800 个回答。

### 三个模型和标准答案的一致数（分母 60）

| 模型 | 旧（score = 1） | 严格口径 score = 1 | 严格口径审查一致（含 multi_value 且 side_match） | 其中 multi_value 且 side_match |
|---|---:|---:|---:|---:|
| hy4 | 40 | 40 | 45 | 5 |
| kimi-k3.1-pro | 41 | 44 | 48 | 4 |
| deepseek-flash | 38 | 38 | 46 | 8 |

旧核对表 25 道里，新口径下三个模型都和标准答案一致（审查口径）、按判定不用人工看的：10 道——序号 6（pid 549647）；序号 9（pid 553778）；序号 10（pid 588804）；序号 11（pid 554395）；序号 12（pid 661875）；序号 14（pid 624739）；序号 15（pid 567017）；序号 16（pid 592986）；序号 17（pid 584482）；序号 25（pid 883085）。
不在旧核对表、新口径下反而不全一致的：无。不生成新的核对表。

- pid 549647（标准答案 `18`）：hy4 wrong → correct；kimi-k3.1-pro wrong → correct；deepseek-flash wrong → correct
- pid 553778（标准答案 `50`）：hy4 correct → correct；kimi-k3.1-pro correct → correct；deepseek-flash wrong → correct。**但有模型认为题有问题（PROBLEM_STATUS：deepseek-flash INSUFFICIENT_CONDITIONS），这道仍建议人工看**
- pid 588804（标准答案 `20`）：hy4 correct → multi_value（side_match True）；kimi-k3.1-pro wrong → multi_value（side_match True）；deepseek-flash correct → multi_value（side_match True）
- pid 554395（标准答案 `7`）：hy4 correct → correct；kimi-k3.1-pro correct → correct；deepseek-flash wrong → multi_value（side_match True）。**但有模型认为题有问题（PROBLEM_STATUS：deepseek-flash INSUFFICIENT_CONDITIONS），这道仍建议人工看**
- pid 661875（标准答案 `6500`）：hy4 wrong → correct；kimi-k3.1-pro wrong → correct；deepseek-flash wrong → correct
- pid 624739（标准答案 `3300`）：hy4 wrong → correct；kimi-k3.1-pro wrong → correct；deepseek-flash wrong → correct
- pid 567017（标准答案 `5.4`）：hy4 correct → multi_value（side_match True）；kimi-k3.1-pro wrong → multi_value（side_match True）；deepseek-flash correct → multi_value（side_match True）
- pid 592986（标准答案 `\$70`）：hy4 correct → multi_value（side_match True）；kimi-k3.1-pro correct → correct；deepseek-flash wrong → multi_value（side_match True）
- pid 584482（标准答案 `60`）：hy4 wrong → multi_value（side_match True）；kimi-k3.1-pro correct → correct；deepseek-flash correct → correct。**但有模型认为题有问题（PROBLEM_STATUS：hy4 MULTIPLE_ANSWERS），这道仍建议人工看**
- pid 883085（标准答案 `12`）：hy4 wrong → multi_value（side_match True）；kimi-k3.1-pro wrong → multi_value（side_match True）；deepseek-flash wrong → multi_value（side_match True）。**但有模型认为题有问题（PROBLEM_STATUS：hy4 MULTIPLE_ANSWERS；kimi-k3.1-pro MULTIPLE_ANSWERS；deepseek-flash MULTIPLE_ANSWERS），这道仍建议人工看**

回答的文字里有 cannot / no solution / only if / inconsistent 这类保留说法，但新口径下判对或审查一致的（规则 ① 把没有数字的文字去掉了，保留说法也一起去掉；规则本身没改，单列给用户定）：3 条

- deepseek-flash pid 549663：wrong → multi_value，PROBLEM_STATUS NO_SOLUTION，最后一个 boxed `\text{No solution under the literal wording; }133\text{ lb if “increases” is intended to mean “changes/decreases” to }151\text{ lb}`
- deepseek-flash pid 553778：wrong → correct，PROBLEM_STATUS INSUFFICIENT_CONDITIONS，最后一个 boxed `\text{Cannot be determined uniquely as stated; requires a dollar–rupee conversion. It would be }50\text{ ps only if “\$” was intended to mean rupees.}`
- deepseek-flash pid 554395：wrong → multi_value，PROBLEM_STATUS INSUFFICIENT_CONDITIONS，最后一个 boxed `\text{Running speed cannot be uniquely determined; every }r>4\text{ mph is possible. (It is 7 mph only if the two events take equal times.)}`

### 测试（tests/test_verifier.py，68 条）

原有 40 条（38 条判定用例 + E1、E2 两条 error 用例）的 score 和 status 都没变；只有用例 38（`\boxed{x = 5}`，标准答案 5）的 note 多了 `single_letter_var`。新加 25 条严格口径用例（S01–S10 用户 12-21 定，S11–S25 Claude 拟）和 3 条可接受答案表用例（A1–A3）。结果：共 68 条，一致 68，不一致 0。全文在 `data/aplus/step3_evidence/test_verifier_strict.log`（sha256 `7c9b90507f39702c…`）。新加的 28 条：

| 编号 | 类别 | 标准答案 | 回答 | finish_reason | 人工预期 | 实际结果 | 一致 | 谁定预期 |
|---|---|---|---|---|---|---|---|---|
| S01 | GPT 反例：等式两边都是值 | `5.4` | `\boxed{5.4\text{ hours} = 5\text{ hours }34\text{ minutes}}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 =+juxtapose | 是 | 用户 12-21 定 |
| S02 | GPT 反例：等式两边都是值 | `20` | `\boxed{20\ \text{m/s} = 82\ \text{km/h}}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 = | 是 | 用户 12-21 定 |
| S03 | GPT 反例：≈ 两边 | `70` | `\boxed{70 \approx 12}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 ≈ | 是 | 用户 12-21 定 |
| S04 | GPT 反例：等式两边 | `70` | `\boxed{12 = 70}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 = | 是 | 用户 12-21 定 |
| S05 | 顺序反例（S03 倒过来） | `70` | `\boxed{12 \approx 70}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 ≈ | 是 | 用户 12-21 定 |
| S06 | 顺序反例（S04 倒过来） | `70` | `\boxed{70 = 12}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 = | 是 | 用户 12-21 定 |
| S07 | 单个字母变量 = 值 | `20` | `\boxed{x = 20}` | stop | 1 correct | 1 correct (single_letter_var) | 是 | 用户 12-21 定 |
| S08 | 货币文字：正例 | `18` | `\boxed{\text{Rs. }18}` | stop | 1 correct | 1 correct | 是 | 用户 12-21 定 |
| S09 | 货币文字：防误放（剩两个数） | `18` | `\boxed{\text{Rs. }18\text{ per 2 books}}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 juxtapose | 是 | 用户 12-21 定 |
| S10 | 标准答案是元组：照旧比 | `(3, 4)` | `\boxed{(3,4)}` | stop | 1 correct | 1 correct | 是 | 用户 12-21 定 |
| S11 | 单位带指数（m^2 一起去掉） | `759.36` | `\boxed{759.36 \text{ m}^2}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |
| S12 | 货币文字 + 千分位 | `6500` | `\boxed{\text{Rs. }6{,}500}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |
| S13 | 两个数只隔着单位文字 | `45` | `\boxed{4 \text{ hours and } 4 \text{ minutes}}` | stop | 0 multi_value side_match=False | 0 multi_value side_match=False 依据 text_sep | 是 | Claude 拟 |
| S14 | 逗号列出两个值 | `60` | `\boxed{30, 60}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 , | 是 | Claude 拟 |
| S15 | 值后面跟括号里的另一个值 | `20` | `\boxed{20\text{ m/s }(72\text{ km/h})}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 paren | 是 | Claude 拟 |
| S16 | 文字里的 or 连着两个值 | `22.5` | `\boxed{22.5\text{ km/h}\ \left(\text{or }\frac{45}{2}\text{…` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 paren | 是 | Claude 拟 |
| S17 | 只有一个值、前面带 ≈ | `5` | `\boxed{\approx 5}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |
| S18 | 标准答案是区间：照旧比 | `[1, 2)` | `\boxed{[1,2)}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |
| S19 | 文字外的字母不当单位去掉（防误判对） | `2xy` | `\boxed{2ab}` | stop | 0 wrong | 0 wrong | 是 | Claude 拟 |
| S20 | percent 写在 \text 里 | `50\%` | `\boxed{50\text{ percent}}` | stop | 1 correct | 1 correct (percent_by_value) | 是 | Claude 拟 |
| S21 | 1\,000 是千分位 | `1000` | `\boxed{1\,000}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |
| S22 | 逗号后有空格不当千分位 | `1000` | `\boxed{1, 000}` | stop | 0 multi_value side_match=False | 0 multi_value side_match=False 依据 , | 是 | Claude 拟 |
| S23 | 标准答案是 \$ 千分位小数 | `\$56,067.31` | `\boxed{56{,}067.31}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |
| S24 | 没有数字的文字 = 值（只剩一个值） | `759.36` | `\boxed{\text{Area} = 759.36}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |
| S25 | 标准答案解析不出、回答多个值 → error | `` | `\boxed{1, 2}` | stop | None error | None error [标准答案解析不出] | 是 | Claude 拟 |
| A1 | 可接受答案表：确认人为空 | `27.43` | `\boxed{\frac{192}{7}}，pid 623492，用仓库里的表` | stop | 0 wrong（表里两行确认人为空，不生效） | 0 wrong；生效条目 {} | 是 | Claude 拟 |
| A2 | 可接受答案表：确认过的条目 | `27.43` | `\boxed{\frac{192}{7}}，pid 623492，注入确认过的表` | stop | 1 correct (alt_answer) | 1 correct (alt_answer) | 是 | Claude 拟 |
| A3 | 可接受答案表：只对本题生效 | `27.43` | `\boxed{\frac{192}{7}}，pid 583019，同一张注入的表` | stop | 0 wrong | 0 wrong | 是 | Claude 拟 |

## 二（补）、7a、7b 补进 verifier 后的重判

- verifier：`scripts/aplus/verifier.py` sha256 `592ffbd2eae0872750acbdba13db93b23f0a635a43e9bbba2e779bf607f0c107`；上一版（严格口径第一版）`7732d0b469cac372cce13f92d3c3b189e4aed0dc4893b3fcd9e4d7ed51568883`，备份在 `data/aplus/step3_evidence/verifier_strict_v1.py`（本地，不提交）。GRPO 试跑 pilot_run1 用的是第一版。
- 可接受答案表 sha256 `1c7e12210822e709750a04525bc73bc1394b96725543f4b28f3861a0de0f7a64`，生效条目 0 条（两行确认人都空）。
- 输入同 regrade_strict.py；对比对象：`data/aplus/audit_pilot60_graded_strict.jsonl`、`data/aplus/presample/graded_strict.jsonl`（第一版）。输出（不提交）：`data/aplus/audit_pilot60_graded_strict2.jsonl`、`data/aplus/presample/graded_strict2.jsonl`、`data/aplus/step3_evidence/strict2_changes.csv`。verifier 重试后仍失败：审查 0 条、预采样 0 条。

### 7b：12-21 汇报里「带保留说法」的 3 条（deepseek-flash）

| pid | 标准答案 | ef26e99（严格口径前） | 严格口径第一版 | 这一版 | 这一版命中的限定词 | PROBLEM_STATUS |
|---|---|---|---|---|---|---|
| 549663 | `133` | wrong（0） | multi_value（0），side_match True | hedged（0），side_match True | under | NO_SOLUTION |
| 553778 | `50` | wrong（0） | correct（1） | correct（1） | — | INSUFFICIENT_CONDITIONS |
| 554395 | `7` | wrong（0） | multi_value（0），side_match True | multi_value（0），side_match True | — | INSUFFICIENT_CONDITIONS |

原文（模型回答全文，回答都很短）：

**pid 549663**

```text
The initial total weight is
\[
6\times154=924\text{ lb}.
\]
If the new average is \(151\) lb among \(7\) people, the new total is
\[
7\times151=1057\text{ lb}.
\]
Thus the seventh person would weigh
\[
1057-924=133\text{ lb}.
\]
However, \(133<154\), so this person makes the average decrease to \(151\) lb, not increase to \(151\) lb. Hence the wording “increases the average weight to 151” contradicts the numbers.

PROBLEM_STATUS: NO_SOLUTION

\boxed{\text{No solution under the literal wording; }133\text{ lb if “increases” is intended to mean “changes/decreases” to }151\text{ lb}}
```

**pid 553778**

```text
Let the sides be \(3x\) and \(2x\) metres. Their area is
\[
(3x)(2x)=6x^2=2400,
\]
so \(x^2=400\) and \(x=20\). Thus the sides are \(60\) m and \(40\) m.

The perimeter is
\[
2(60+40)=200\text{ m}.
\]
At a total cost of \$100, the rate is
\[
\frac{100}{200}=0.5\text{ dollars per metre},
\]
i.e. \(50\) U.S. cents per metre.

However, “ps” appears to mean paise, a subunit of rupees. Converting dollars to paise requires an exchange rate, which is not supplied. If the “\$” was actually intended to denote rupees, then \(0.5\) rupee equals \(50\) paise, but that is an extra assumption.

PROBLEM_STATUS: INSUFFICIENT_CONDITIONS

\[
\boxed{\text{Cannot be determined uniquely as stated; requires a dollar–rupee conversion. It would be }50\text{ ps only if “\$” was intended to mean rupees.}}
\]
```

**pid 554395**

```text
Let \(d_s\) and \(d_r\) be the swimming and running distances, and let \(r\) be Tabby’s running speed in mph. Her times are
\[
t_s=\frac{d_s}{1}=d_s,\qquad t_r=\frac{d_r}{r}.
\]
Her overall average speed is total distance divided by total time:
\[
4=\frac{d_s+d_r}{d_s+d_r/r}.
\]
Writing \(q=d_r/d_s>0\),
\[
4=\frac{1+q}{1+q/r}
\quad\Longrightarrow\quad
r=\frac{4q}{q-3}.
\]
A positive solution requires \(q>3\), and equivalently
\[
q=\frac{3r}{r-4},
\]
which is possible for every \(r>4\). Thus the running speed is not determined unless a distance or time ratio is specified. For example, if the two events take equal times, then \(r=7\) mph; if they have equal distances, no positive running speed works. The value \(7\) comes specifically from equal event durations, not merely from the stated average.

PROBLEM_STATUS: INSUFFICIENT_CONDITIONS

\boxed{\text{Running speed cannot be uniquely determined; every }r>4\text{ mph is possible. (It is 7 mph only if the two events take equal times.)}}
```

### 和第一版相比判定又变了的回答（逐条）

共 3 条（审查试跑 2 / 180，预采样 1 / 1,600）。

| 数据 | 模型 | pid | 第几次 | 标准答案 | 最后一个 boxed 原文 | 第一版 | 这一版 | 原因 |
|---|---|---|---|---|---|---|---|---|
| 审查试跑 | kimi-k3.1-pro | 598750 |  | `\$57,936` | `\$57{,}963.90\text{, approximately }\$58{,}000` | multi_value（0），side_match False | hedged（0），side_match False | `7b：限定词 'approximately' → hedged，side_match = False` |
| 审查试跑 | deepseek-flash | 549663 |  | `133` | `\text{No solution under the literal wording; }133\text{ lb if “increases” is intended to mean “changes/decreases” to }15…` | multi_value（0），side_match True | hedged（0），side_match True | `7b：限定词 'under' → hedged，side_match = True` |
| 预采样 | B | 599354 | 0 | `3` | `\text{No solution exists under the given conditions}` | wrong（0） | hedged（0），side_match False | `7b：限定词 'under' → hedged，side_match = False` |

### multi_value、hedged 条数（这一版）

| 模型 | 回答数 | multi_value | hedged | 其中 side_match = True |
|---|---:|---:|---:|---:|
| 预采样 A | 800 | 1 | 0 | 1 |
| 预采样 B | 800 | 3 | 1 | 1 |
| 审查试跑 hy4 | 60 | 6 | 0 | 5 |
| 审查试跑 kimi-k3.1-pro | 60 | 4 | 1 | 4 |
| 审查试跑 deepseek-flash | 60 | 8 | 1 | 8 |

### B（Qwen3-1.7B 关思考）三项按这一版重报

| 口径 | 可解析率（correct + wrong） | 可解析率（multi_value、hedged 也算） | 截断率 | 正确率 | 有对有错的题 | 合格（决定 3）？ |
|---|---|---|---|---|---|---|
| 严格口径第一版 | 744 / 800 = 93.0% | 747 / 800 = 93.4% | 53 / 800 = 6.6% | 537 / 800 = 67.1% | 55 / 200 = 27.5% | 是（按 correct + wrong 的可解析率） |
| 这一版 | 743 / 800 = 92.9% | 747 / 800 = 93.4% | 53 / 800 = 6.6% | 537 / 800 = 67.1% | 55 / 200 = 27.5% | 是（按 correct + wrong 的可解析率） |

分母：可解析率、截断率、正确率是 B 的 800 个回答；有对有错的题是 200 道（含 error 的题不算有对有错）。

### 三个模型和标准答案的一致数（审查口径，分母 60）

| 模型 | 第一版 | 这一版 | 这一版里靠 side_match 一致的 |
|---|---:|---:|---:|
| hy4 | 45 | 45 | 5 |
| kimi-k3.1-pro | 48 | 48 | 4 |
| deepseek-flash | 46 | 46 | 8 |

### 旧核对表 25 道：这一版下还要人工看的

规则：三个模型里有任何一个审查口径不一致 → 要看；都一致但有模型的 PROBLEM_STATUS 不是 OK → 要看；都一致、都 OK → 不用看。一致是靠 side_match（multi_value / hedged 里有一个值等于标准答案）得来的，按决定 9 ③ 标出。

要看 19 道：

- 序号 1（pid 789777）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong
- 序号 2（pid 869481）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong
- 序号 3（pid 763397）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong
- 序号 4（pid 598750）：要看。不一致：hy4 wrong；kimi-k3.1-pro hedged（side_match False）；deepseek-flash wrong
- 序号 5（pid 599354）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong
- 序号 7（pid 549663）：要看。不一致：hy4 wrong；PROBLEM_STATUS：hy4 NO_SOLUTION；deepseek-flash NO_SOLUTION；靠 side_match 一致：deepseek-flash hedged
- 序号 8（pid 571828）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong；PROBLEM_STATUS：hy4 NO_SOLUTION；kimi-k3.1-pro NO_SOLUTION；deepseek-flash NO_SOLUTION
- 序号 9（pid 553778）：要看。三个模型判定都一致，但模型标了题目有问题（PROBLEM_STATUS：deepseek-flash INSUFFICIENT_CONDITIONS）
- 序号 11（pid 554395）：要看。三个模型判定都一致，但模型标了题目有问题（PROBLEM_STATUS：deepseek-flash INSUFFICIENT_CONDITIONS）；靠 side_match 一致：deepseek-flash multi_value
- 序号 13（pid 623492）：要看。不一致：hy4 multi_value（side_match False）；deepseek-flash multi_value（side_match False）；PROBLEM_STATUS：hy4 MULTIPLE_ANSWERS；靠 side_match 一致：kimi-k3.1-pro multi_value
- 序号 17（pid 584482）：要看。三个模型判定都一致，但模型标了题目有问题（PROBLEM_STATUS：hy4 MULTIPLE_ANSWERS）；靠 side_match 一致：hy4 multi_value
- 序号 18（pid 624692）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong
- 序号 19（pid 612974）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong
- 序号 20（pid 824839）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong
- 序号 21（pid 838696）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong；PROBLEM_STATUS：hy4 NO_SOLUTION；kimi-k3.1-pro NO_SOLUTION；deepseek-flash NO_SOLUTION
- 序号 22（pid 833010）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong；PROBLEM_STATUS：hy4 NO_SOLUTION；kimi-k3.1-pro NO_SOLUTION；deepseek-flash NO_SOLUTION
- 序号 23（pid 824266）：要看。不一致：hy4 wrong；kimi-k3.1-pro wrong；deepseek-flash wrong；PROBLEM_STATUS：hy4 NO_SOLUTION；kimi-k3.1-pro NO_SOLUTION；deepseek-flash NO_SOLUTION
- 序号 24（pid 821629）：要看。不一致：hy4 wrong；deepseek-flash wrong
- 序号 25（pid 883085）：要看。三个模型判定都一致，但模型标了题目有问题（PROBLEM_STATUS：hy4 MULTIPLE_ANSWERS；kimi-k3.1-pro MULTIPLE_ANSWERS；deepseek-flash MULTIPLE_ANSWERS）；靠 side_match 一致：hy4 multi_value、kimi-k3.1-pro multi_value、deepseek-flash multi_value

不用看 6 道：序号 6（pid 549647）；序号 10（pid 588804， side_match 一致：hy4 multi_value、kimi-k3.1-pro multi_value、deepseek-flash multi_value）；序号 12（pid 661875）；序号 14（pid 624739）；序号 15（pid 567017， side_match 一致：hy4 multi_value、kimi-k3.1-pro multi_value、deepseek-flash multi_value）；序号 16（pid 592986， side_match 一致：hy4 multi_value、deepseek-flash multi_value）。

不在旧核对表、这一版下三个模型不全一致的：无。

### 测试（补 7a、7b 后，89 条）

原有 68 条的实际结果和上一版日志逐行相同（排序后 diff 无差异）；新加 21 条 T01–T21（7a 10 条、7b 11 条；用户在 7a、7b 里举的例子标「用户 12-21 定」，其余 Claude 拟，含词表没覆盖的 approx.、only if 两条边界）。结果：共 89 条，一致 89，不一致 0。全文在 `data/aplus/step3_evidence/test_verifier_strict2.log`（sha256 `c46dc6bb902a73da…`）。新加的 21 条：

| 编号 | 类别 | 标准答案 | 回答 | finish_reason | 人工预期 | 实际结果 | 一致 | 谁定预期 |
|---|---|---|---|---|---|---|---|---|
| T01 | 7a 名字 = 值：两个字母 | `5` | `\boxed{AB = 5}` | stop | 1 correct | 1 correct (named_var) | 是 | 用户 12-21 定 |
| T02 | 7a 名字 = 值：带下标 | `3` | `\boxed{x_1 = 3}` | stop | 1 correct | 1 correct (named_var) | 是 | 用户 12-21 定 |
| T03 | 7a 名字 = 值：\angle 命令 | `30` | `\boxed{\angle ABC = 30^\circ}` | stop | 1 correct | 1 correct (named_var) | 是 | 用户 12-21 定 |
| T04 | 7a 反例：左边有数字 | `5` | `\boxed{2x = 10}` | stop | 0 multi_value side_match=False | 0 multi_value side_match=False 依据 = | 是 | 用户 12-21 定 |
| T05 | 7a 反例：左边有运算符 | `5` | `\boxed{x + y = 5}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 = | 是 | 用户 12-21 定 |
| T06 | 7a 名字 = 值：撇号 | `5` | `\boxed{a' = 5}` | stop | 1 correct | 1 correct (named_var) | 是 | Claude 拟 |
| T07 | 7a 名字 = 值：\overline | `5` | `\boxed{\overline{AB} = 5}` | stop | 1 correct | 1 correct (named_var) | 是 | Claude 拟 |
| T08 | 7a 反例：下标里有运算符 | `5` | `\boxed{a_{n+1} = 5}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 = | 是 | Claude 拟 |
| T09 | 7a 反例：左边是分数 | `5` | `\boxed{\frac{a}{b} = 5}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 = | 是 | Claude 拟 |
| T10 | 7a 边界：左边有括号（按字面规则算 multi_value） | `0.3` | `\boxed{P(A) = 0.3}` | stop | 0 multi_value side_match=True | 0 multi_value side_match=True 依据 = | 是 | Claude 拟 |
| T11 | 7b 限定词写在 \text 里 | `5` | `\boxed{\text{approximately } 5}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 approximately | 是 | 用户 12-21 定 |
| T12 | 7b 限定词不在 \text 里 | `5` | `\boxed{about 5}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 about | 是 | 用户 12-21 定 |
| T13 | 7b 两个词的限定词、大写 | `5` | `\boxed{\text{At least } 5}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 at least | 是 | 用户 12-21 定 |
| T14 | 7b more than | `12` | `\boxed{\text{more than }12}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 more than | 是 | 用户 12-21 定 |
| T15 | 7b up to + 单位 | `5` | `\boxed{\text{Up to } 5 \text{ people}}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 up to | 是 | 用户 12-21 定 |
| T16 | 7b 限定词 + 错的值 | `5` | `\boxed{\text{approximately } 6}` | stop | 0 hedged side_match=False | 0 hedged side_match=False 限定词 approximately | 是 | Claude 拟 |
| T17 | 7b 限定词 + 两个值（先判 hedged） | `57963.90` | `\boxed{\$57{,}963.90\text{, approximately }\$58{,}000}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 approximately | 是 | Claude 拟 |
| T18 | 7b 反例：\over 是分数命令，不是限定词 | `0.5` | `\boxed{{1 \over 2}}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |
| T19 | 7b 反例：overall 不是 over | `5` | `\boxed{5 \text{ hours overall}}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |
| T20 | 7b 词表没覆盖：approx.（按规则 ① 去掉） | `5` | `\boxed{\text{approx. } 5}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |
| T21 | 7b 词表没覆盖：only if（按规则 ① 去掉） | `7` | `\boxed{\text{It is }7\text{ mph only if equal times}}` | stop | 1 correct | 1 correct | 是 | Claude 拟 |

## 三、GRPO 试跑

### 环境

- 已装的 TRL 没有；镜像上最新 TRL 1.20.0 声明支持 vLLM 0.23–0.35.x、torch ≥ 2.6、transformers ≥ 4.56.2（排除 5.25.0），和已装的 vLLM 0.31.0 / torch 2.13.0 / transformers 5.17.0 都对得上，不用换版本。
- 按要求不动预采样用的 py312：另建 venv `/root/autodl-tmp/grpo312`（`--system-site-packages` 继承 py312），用 py312 的 `pip freeze` 当约束文件，只新增 9 个包（`data/aplus/step3_evidence/pilot_run1/grpo312_local_freeze.txt`）。py312 的 freeze 前后 sha256 相同（`setup_grpo.log`：「py312 未改动」）。脚本 `scripts/aplus/remote/setup_grpo.sh`。
- 装环境用时约 1 分钟（18:00:34 开始，18:01:41 核完），没碰到 1 小时的停止线。

### 题单

`data/aplus/pilot_128.csv`，sha256 `d6c032924c96983e95dd3d9808fe5ab97ab861662843d620f208118fbd89af9a`（`scripts/aplus/pilot_list.py`，清单 `data/aplus/pilot_128_manifest.json`）：presample_200.csv（sha256 `14655daf1b1e7a92…`）去掉 623492、583019、645601、583211 剩 196 道，按 pid 排序后 `random.Random(20261222).sample` 抽 128 道。来自 86 个题组（42 个题组 j、i 都在）；来源 {'orca_math': 73, 'synthetic_math': 49, 'olympiads': 5, 'amc_aime': 1}。测试、开发清单没读。

### 每步指标（分母：每步 128 个回答、32 道题）

判定类的数由我们按 verifier 结果算（TRL 不给 no_boxed、unparsable）；带「TRL」的是 TRL 日志原值，用来交叉核对。TRL 不记 P95 长度、分段计时和显存，这三类由 `grpo_pilot.py` 的钩子自己记（每段前后 `torch.cuda.synchronize()`）。

| 步 | 平均奖励 | 平均奖励（TRL） | 全对 / 全错 / 有对有错（题） | frac_reward_zero_std（TRL） | no_boxed | unparsable | multi_value | 截断 | clipped_ratio（TRL） | 长度均值 / P95（token） | loss | grad norm | error | IS 修正置 0 占比（TRL） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.664 | 0.664 | 15 / 6 / 11 | 0.656 | 0 | 0 | 0 | 13 / 128 = 10.2% | 0.1016 | 748.0 / 2048 | 0.05108 | 0.2433 | 0 | 0.0469 |
| 2 | 0.719 | 0.719 | 19 / 7 / 6 | 0.812 | 0 | 0 | 0 | 14 / 128 = 10.9% | 0.1094 | 711.2 / 2048 | -0.00034 | 0.1774 | 0 | 0.0547 |
| 3 | 0.656 | 0.656 | 14 / 7 / 11 | 0.656 | 0 | 0 | 0 | 5 / 128 = 3.9% | 0.0391 | 667.9 / 1583 | -0.03807 | 0.3085 | 0 | 0.0234 |
| 4 | 0.758 | 0.758 | 18 / 3 / 11 | 0.656 | 0 | 0 | 0 | 3 / 128 = 2.3% | 0.0234 | 599.6 / 1704 | -0.01736 | 0.3886 | 0 | 0.0391 |
| 5 | 0.648 | 0.648 | 15 / 7 / 10 | 0.688 | 0 | 0 | 0 | 5 / 128 = 3.9% | 0.0391 | 705.6 / 1828 | -0.02528 | 0.2525 | 0 | 0.0469 |
| 6 | 0.602 | 0.602 | 15 / 9 / 8 | 0.750 | 0 | 0 | 0 | 13 / 128 = 10.2% | 0.1016 | 796.5 / 2048 | -0.05130 | 0.2284 | 0 | 0.0156 |
| 7 | 0.742 | 0.742 | 19 / 4 / 9 | 0.719 | 0 | 0 | 0 | 5 / 128 = 3.9% | 0.0391 | 582.6 / 1488 | 0.01246 | 0.2585 | 0 | 0.0156 |
| 8 | 0.656 | 0.656 | 18 / 8 / 6 | 0.812 | 0 | 0 | 0 | 12 / 128 = 9.4% | 0.0938 | 690.3 / 2048 | 0.01853 | 0.1790 | 0 | 0.0391 |

- 交叉核对：平均奖励、截断占比、长度均值和 TRL 日志逐步相同；frac_reward_zero_std × 32 = 全对 + 全错。8 步合计：截断 70 / 1,024，error 0，no_boxed 0，unparsable 0，multi_value 0。
- 有对有错的题每步 6–11 道（共 32 道），也就是每步只有约三分之一的题有学习信号；其余是 4 个回答同分、优势全为 0。
- vLLM 重要性采样修正：每步有 1.6%–5.5% 的回答因比值 > 3 被整条置 0（TRL 按 16 个 micro-batch 平均）；训练端和 vLLM 的逐 token logp 平均差 0.0075–0.0087。第 1 步还是初始权重，这部分是两边数值精度不同（vLLM bf16，训练端 float32 主权重 + bf16 autocast）造成的，不是策略变化。

#### 每步用时（秒）和显存

生成 = vLLM `generate`；权重同步 = TRL 把新权重推给 vLLM；判分 = verifier（`grade_many`，8 进程）；生成侧其他 = 套模板、解码、补齐等；前向 + 反向 = 16 个 micro-batch 的 loss 和反向（含梯度检查点重算）；optimizer = AdamW 一步；其他 = 梯度裁剪、调度器、取数据等。显存：alloc / reserved 是 PyTorch 统计的这一步峰值（vLLM 和训练在同一进程，都算在内）；nvml 是这一步结束时整卡已用。

| 步 | 合计 | 生成 | 权重同步 | 判分 | 生成侧其他 | 前向 + 反向 | optimizer | 其他 | TRL step_time | 生成 token | prompt token | 峰值 alloc / reserved（GiB） | nvml 已用（GiB） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 32.68 | 14.42 | 0.19 | 0.87 | 0.47 | 16.62 | 0.051 | 0.057 | 30.68 | 95,738 | 11,088 | 48.6 / 50.0 | 51.5 |
| 2 | 31.69 | 13.68 | 0.18 | 0.84 | 0.36 | 16.57 | 0.032 | 0.026 | 29.59 | 91,034 | 12,196 | 56.6 / 62.1 | 63.6 |
| 3 | 30.68 | 12.93 | 0.19 | 0.85 | 0.34 | 16.32 | 0.031 | 0.024 | 28.60 | 85,492 | 11,316 | 56.7 / 62.1 | 63.6 |
| 4 | 26.73 | 12.19 | 0.19 | 0.85 | 0.33 | 13.11 | 0.031 | 0.024 | 25.05 | 76,748 | 10,032 | 56.2 / 62.1 | 63.6 |
| 5 | 31.57 | 13.33 | 0.19 | 0.84 | 0.35 | 16.80 | 0.031 | 0.025 | 29.43 | 90,311 | 11,604 | 56.7 / 62.1 | 63.6 |
| 6 | 33.52 | 14.78 | 0.19 | 0.89 | 0.43 | 17.17 | 0.031 | 0.024 | 31.36 | 101,948 | 11,268 | 56.4 / 62.1 | 63.6 |
| 7 | 26.72 | 12.12 | 0.19 | 0.87 | 0.33 | 13.14 | 0.032 | 0.029 | 25.05 | 74,579 | 10,868 | 56.4 / 62.1 | 63.6 |
| 8 | 31.67 | 13.67 | 0.21 | 0.84 | 0.36 | 16.53 | 0.032 | 0.023 | 29.58 | 88,364 | 10,892 | 56.6 / 62.1 | 63.6 |
| 第 2–8 步均值 | 30.37 | 13.24 | 0.19 | 0.86 | 0.36 | 15.66 | 0.031 | 0.025 | 28.38 | 86,925 | 11,168 | 最大 56.7 / 62.1 | 最大 63.6 |

- 第 1 步（32.7 秒）并不比后面慢：vLLM 的加载、CUDA graph 捕获都在训练开始前的初始化里（59.2 秒）。按任务要求仍不计入平均。
- 每步一半时间在生成（约 44%），一半在前向 + 反向（约 52%）；权重同步约 0.19 秒、optimizer 约 0.03 秒，都很小。没有 OOM，没调 `vllm_gpu_memory_utilization`。

- TRL 的 step_time 每步比我们的合计少约 2.0 秒：它是 16 次 training_step 的 Python 墙钟之和、不做 `torch.cuda.synchronize()`，我们每段前后都同步，多算进了还在排队的 GPU 工作（推测，没逐项核）。外推用我们的合计。
- 停止条件（OOM、loss 出现 NaN、验收不过、装环境超过 1 小时）都没有触发。

### 验收

| 项 | 结果 | 证据 |
|---|---|---|
| a. 权重更新了 | 通过 | 第 0 步（训练开始前）和第 8 步之后：`model.layers.0.self_attn.q_proj.weight` 差的范数 4.455e-03（初始范数 72.0，4,194,304 个元素）；`model.layers.14.mlp.down_proj.weight` 差的范数 7.949e-03（初始范数 114.9，12,582,912 个元素）；`model.layers.27.self_attn.o_proj.weight` 差的范数 4.538e-03（初始范数 71.1，4,194,304 个元素）；全部 310 个参数张量合起来差的范数 0.0830。量级核对：8 步学习率之和 4.50e-06，Adam 每步每个元素最多移动约一个学习率，所以 q_proj（4,194,304 个元素）差的范数上限约 0.0092，实测 0.0045，量级对得上。`weight_diff.json` |
| b. 组内优势手算 | 通过 | 第 1 步两道题：① 组 1（pid 850196）奖励 [1, 1, 1, 1]，手算优势 [0.0, 0.0, 0.0, 0.0]、TRL [0.0, 0.0, 0.0, 0.0]；② 组 0（pid 568064）奖励 [0, 1, 1, 1]，均值 0.75、样本标准差（n − 1）0.5000，手算 [-1.49970006, 0.49990002, 0.49990002, 0.49990002]、TRL [-1.49970007, 0.49990001, 0.49990001, 0.49990001]。两道最大差 9.44e-09（≤ 1e-6）。做法：减同一步同一道题 4 个回答的均值，除以这 4 个的样本标准差（n − 1）+ 1e-4。另外对 8 步全部 256 组都核了一遍，最大差 9.44e-09。`pilot_adv_check.csv` |
| c. loss、grad norm 全程有限 | 通过 | 8 / 8 步有限；loss -0.0513 到 0.0511，grad norm 0.177 到 0.389（裁剪线 1.0，没有超过）。`trainer_log.jsonl` |
| d. 第 1 步 vs 预采样 B（同一批 32 道） | 通过（没有大偏差） | 见下表；`pilot_step1_vs_presample.csv` |

| 指标（分母 128 个回答） | 试跑第 1 步（初始权重） | 预采样 B | 差的 z 值（两比例检验） |
|---|---|---|---|
| 可解析率（correct + wrong） | 115 / 128 = 89.8% | 113 / 128 = 88.3% | +0.40 |
| 可解析率（multi_value 也算） | 115 / 128 = 89.8% | 114 / 128 = 89.1% | +0.20 |
| 截断率 | 13 / 128 = 10.2% | 14 / 128 = 10.9% | -0.20 |
| 正确率 | 85 / 128 = 66.4% | 85 / 128 = 66.4% | +0.00 |
| 平均生成长度（token） | 748.0 | 716.4 | |

「大偏差」按 |z| ≥ 1.96 算，四项都没到。两边模板、采样参数、停止符相同（见第一部分）；不同的是 vLLM 引擎 seed（0 vs 20261220）、colocate 下的显存比例和并发数，这些只影响随机抽到哪些回答。这 32 道的截断率（约 10%）比预采样 B 全部 200 道的 6.6% 高，是这批题本身偏长，两边一致。

### error 路径测试（12-21 晚，用户定）

做法：`scripts/aplus/remote/grpo_run.py --inject_error_step 1`（`run_error_test.sh`；grpo_run.py 由 grpo_pilot.py 派生，训练逻辑不变，grpo_pilot.py 本身没动）。题单 pilot_128.csv、初始权重、其余配置同 pilot_run1，只跑 1 步，不存权重。第 1 步里第一个「没截断、有完整 boxed」的回答（第 0 条，组 0，pid 568064，真实标准答案 3），判分时把标准答案换成空串交给 verifier，verifier 自己判出 error（「标准答案解析不出」），奖励 None。verifier 是补了 7a、7b 的版本（sha256 `592ffbd2eae08727…`）。结果：通过。证据在 `data/aplus/step3_evidence/error_test1/error_check.jsonl`（实例日志里的 `ERROR_CHECK` 行是同一份数）。

| 项 | 值 |
|---|---|
| error 回答的优势（TRL 算的） | 0.0 |
| 它在 completion_mask 里的 token 数：置 0 前 → 后 | 604 → 0 |
| loss 分母 `num_items_in_batch`：前 → 后 | 95,738 → 95,134（少 604，正好是这条的 token 数） |
| 同组 4 条（奖励 / 优势 / 置 0 后 mask 里的 token 数） | 第 0 条 error None / 0.0 / 0；第 1 条 correct 1.0 / 0.0 / 454；第 2 条 correct 1.0 / 0.0 / 201；第 3 条 correct 1.0 / 0.0 / 350 |
| TRL 日志平均奖励 | 0.669291 = 85 / 127（error 不进分母；pilot_run1 第 1 步是 0.664062 = 85 / 128） |
| frac_reward_zero_std（TRL） | 0.6875（pilot_run1 第 1 步 0.65625） |

对照：这次第 1 步的 128 个回答和 pilot_run1 第 1 步逐字相同（128 / 128；同一个 Trainer seed、vLLM seed 0、同一份初始权重）。pilot_run1 里第 0 条判 wrong（奖励 0），同组另 3 条的优势是 0.4999, 0.4999, 0.4999；这次第 0 条是 error，没进组内均值和标准差（另 3 条全对 → 标准差 0 → 优势 0）。如果 error 被当成 0 分，这 3 条的优势会和 pilot_run1 一样。其余 127 条里判定和 pilot_run1 相同的 127 条（pilot_run1 用第一版 verifier，这次用补了 7a、7b 的版本）。用时：初始化 31.1 秒、训练 38.4 秒。

### 外推（每步秒数用第 2–8 步实测）

- 每步 30.37 秒（第 2–8 步均值，最短 26.72、最长 33.52）。
- 固定开销 92 秒 = 脚本从 started（2026-12-21 18:09:18，已 import 完）到 finished（2026-12-21 18:14:55）共 337 秒，减去 8 步合计 245 秒；含初始化（加载模型 + vLLM + CUDA graph）59.2 秒、训练前把全部参数拷到 CPU、训练后算参数差和存 6.9 GB 权重。不含 Python import（约 10 秒，未单独计）。
- 「回答全到 2048」那行：第 2–8 步合计用时对生成 token 数做线性拟合（每 1,000 token 0.273 秒，截距 6.6 秒），外推到 128 × 2,048 = 262,144 token 得每步 78.2 秒。实测范围只有 74,579–101,948 token，这是推测上界，不是实测。
- 费用按 5.59 元 / 小时；GPU 小时 = 这次训练的墙钟时间（单卡）。不含：装环境、评测、排错、实例开着没跑任务的时间。

| 规模 | 步数（32 题 / 步，1 轮） | 每步秒数口径 | 每步（秒） | 每次训练墙钟（分钟） | 每次 GPU 小时 | 每次费用（元） | U + V 两次 GPU 小时 | U + V 两次费用（元） |
|---|---|---|---|---|---|---|---|---|
| ① 1,024 道 | 32 | 实测均值 | 30.4 | 17.7 | 0.295 | 1.65 | 0.591 | 3.30 |
| ① 1,024 道 | 32 | 回答全到 2048（线性外推，超出实测范围） | 78.2 | 43.2 | 0.721 | 4.03 | 1.441 | 8.06 |
| ② 256 道 | 8 | 实测均值 | 30.4 | 5.6 | 0.093 | 0.52 | 0.186 | 1.04 |
| ② 256 道 | 8 | 回答全到 2048（线性外推，超出实测范围） | 78.2 | 12.0 | 0.199 | 1.11 | 0.399 | 2.23 |

评测一次（每题 4 个回答）。A 口径 = 和预采样一样单独起 vLLM（`gpu_memory_utilization` 0.85，一次提交全部）：加载 60.5 秒 + 每个回答 0.0508 秒（预采样 B：800 个回答 40.67 秒，平均 654.6 token）+ 判分每个 0.0067 秒（试跑第 2–8 步均值）。B 口径 = 按试跑 colocate 的生成速度，每 128 个回答 13.24 秒、不含加载。两者都假设回答长度和初始模型差不多。

| 评测范围 | 题数 | 回答数 | A 口径（秒） | A 口径（分钟 / 元） | B 口径（秒） |
|---|---|---|---|---|---|
| 锁定题对（测试 200 对 + 开发 40 对，每对 2 道） | 480 | 1,920 | 171 | 2.8 / 0.27 | 211 |
| 这 240 个题组的全部题（测试 1,863 + 开发 461） | 2,324 | 9,296 | 595 | 9.9 / 0.92 | 1029 |

评测题数会随答案审查的剔除名单变少；评测几次（初始、U、V）由用户定。

### 产物（都在实例上，不进仓库）

| 路径 | 大小 | 内容 |
|---|---|---|
| ~~`/root/autodl-tmp/step3/pilot_run1/final/`~~ | 6,893,772,410 字节（6.4 GiB） | 第 8 步之后的权重（float32 safetensors）、tokenizer、配置。**12-21 晚按用户要求已删**（删前核对路径和大小，清单记在实例 `/root/autodl-tmp/step3/pilot_run1_final_deleted.txt`）；日志和记录留着 |
| `/root/autodl-tmp/step3/pilot_run1/` 其余文件 | 约 2.3 MB | completions.jsonl、timing.jsonl、trainer_log.jsonl、run_meta.json、weight_diff.json、prompt_first.txt（已拷回本地 `data/aplus/step3_evidence/pilot_run1/`） |
| `/root/autodl-tmp/step3/pilot_run1.log` | 28,769 字节 | 运行日志（去掉进度条的版本拷回本地 `pilot_run1/pilot_run1.log`） |
| `/root/autodl-tmp/grpo312/` | 211,093,243 字节（约 208 MB） | 新环境（正式训练接着用） |
| `/root/autodl-tmp/step3/repo/`、`step3/wheels/`、`step3/scratch/` | 小 | 实例上的仓库镜像（只放用到的文件）、TRL wheel、verifier 冒烟测试 |

数据盘 50 GB，试跑后已用 31 GB、剩 20 GB；删掉试跑权重后已用 25 GB、剩 26 GB。实例还开着，Claude Code 没有关机。

## 四、正式 U / V 配置建议和要独立审查的问题

### 建议（只是建议，口径由用户定）

1. 环境和框架照试跑：grpo312（TRL 1.20.0 + vLLM 0.31.0 colocate，单卡），启动时做同样的模板核对和第 1 步 prompt 核对，记 `run_meta.json`。
2. 每步 32 题 × 4、每个优化步生成一次（`steps_per_generation` = `gradient_accumulation_steps`，`num_iterations=1`），停止符、`max_model_len` 显式给，和试跑一样。
3. ~~正式训练前，用一条人为造出的 error 把「error 退出 loss」第 ② 层跑一次~~：12-21 晚已做，见第三部分「error 路径测试」。
4. 显存还有余量（reserved 峰值约 62 GiB / 80），正式训练不用开 sleep mode；如果要更快，可以先试把 `vllm_gpu_memory_utilization` 提到 0.4（未测）。
5. 存权重：float32 一份 6.9 GB。试跑权重 12-21 晚已删，数据盘剩 26 GB，正式 U、V 各存最后一份（13.8 GB）放得下。
6. U、V 两次用同一个 Trainer seed；TRL 把 vLLM 引擎 seed 写死成 0，两次的生成随机数流也一样。**用户 12-21 定：接受；报告写明 U、V 生成用的是同一个种子，结论是单种子的。**

### 给独立审查的问题

1. TRL 默认开着 vLLM 重要性采样修正（sequence_mask，上限 3）：试跑每步把 1.6%–5.5% 的回答整条置 0，其余按比值加权（置 0 后均值约 0.8）。比值是整条回答 token 的 logp 差之和，越长的回答越容易超线，可能系统性地少学长回答。**用户 12-21 定：保留默认，不改；正式训练每步记录被修改的比例（`sampling/frac_modified_importance_sampling_ratio`）和 logp 差（`sampling/sampling_logp_difference`），U、V 分开报。** 请审查：保留默认对「对照两份训练清单」的结论有什么影响？
2. 截断回答记 0 进 loss（`mask_truncated_completions=False`）：试跑截断 70 / 1,024。在有对有错的组里，截断回答拿到负优势，会推着模型写短。**用户 12-21 定：正式训练保持不变（截断记 0、照常进 loss）。** 请审查：这对 U、V 对照有什么影响？
3. 学习率 1e-6、线性降到 0：8 步后各层参数相对变化约 6e-5。32 步的正式训练用这个默认值，U、V 之间能不能拉开可测的差别？要不要改常数学习率或更大的学习率？
4. `loss_type=dapo`（全批 token 一起归一化）和 `scale_rewards=group`（除以组内标准差）都是 TRL 1.20.0 默认。和 Dr. GRPO（不除标准差）比，哪个更适合「对照两份训练清单」这个目的？
5. 每步只有约三分之一的题有对有错（其余优势为 0）。按通过率分层（决定 7 的第 4 段）是否要在建 U、V 时就把全对的题压低？
6. vLLM 引擎 seed 被 TRL 写死成 0（配置改不了），U、V 两次的随机数流相同。**用户 12-21 定：接受，报告写明结论是单种子的。**
7. 「error 退出 loss」第 ② 层（completion_mask 置 0 + 重算分母）是否正确、是否必要？（12-21 晚已实测 1 步，证据见第三部分「error 路径测试」）
8. 训练端（float32 主权重 + bf16 autocast）和 vLLM（bf16）逐 token logp 平均差约 0.007，是否可接受？

## 对不上 / 缺失 / 还未知

### 对不上

1. **vLLM 引擎 seed**：TRL 1.20.0 在 colocate 模式下把 `LLM(seed=...)` 写死为 进程号 // TP = 0，配置改不了；预采样用的是 20261220。采样参数相同、随机数流不同。
2. **「不读模型的 generation_config」只做到了采样参数这一层**：TRL 用模型 generation_config 里的 `eos_token_id` 拼停止符，vLLM 引擎也是默认的 `generation_config="auto"`（TRL 没传 `"vllm"`），会把同样的 eos 并进停止符。采样参数是显式给的，vLLM 实际收到的见第一部分第 11 项，模型自带的 temperature 0.6、top_k 20、top_p 0.95 没有生效。最终停止符 [151645, 151643] 和预采样 B 相同。
3. 日志里 transformers 提示「tokenizer 的 BOS 和模型配置不一致，已把 bos_token_id 改成 None」。不影响 prompt（模板核对逐 token 通过）和停止符。
4. 「第 1 步当预热不计入」：第 1 步实际不比后面慢（vLLM 预热在初始化里），仍按要求不计入。
5. `scripts/aplus/verifier.py` 在 Python 3.12 下有 3 处 SyntaxWarning（docstring 里的 `\%`、`\l`、`\{` 没写成 raw 字符串），判定不受影响；要改的话 verifier 的 sha256 会变，测试和重判要重跑，没改。
6. `verifier.grade_many` 只接 EOFError，子进程在启动阶段就退出时会抛 ConnectionResetError（冒烟测试时用 stdin 传脚本触发过一次）；试跑里没出现。没改。

### 缺失

1. ~~「error 退出 loss」第 ② 层：试跑 error 0 个，没被触发，未实测。~~ 12-21 晚已实测（第三部分「error 路径测试」）。
2. vLLM 的 KV cache 容量、最大并发、有没有发生抢占：输出里没有 vLLM 的这几行日志，未知。
3. 每个回答的重要性采样比值 TRL 不单独记，所以不知道被置 0 的是哪些回答、和长度的关系。
4. Python import 用时（进程启动到 started）没记，约 10 秒。
5. 实例今天开机多久、计费多少没测；只算了试跑本身的墙钟（约 6 分钟）。

### 还未知

1. 正式训练 32 步里回答长度会不会变长；每步用时大致随生成 token 数线性变化，「全到 2048」那行是超出实测范围的外推。
2. 评测用时没实测，按预采样和试跑的生成速度推的。
3. 正式 U、V 各用 1,024 道还是 256 道，由用户定。
4. 默认学习率下 32 步能不能让 U、V 拉开差别（问题 3）。12-21 晚在开发集上做了学习率试跑，见下文学习率试跑一节（有的话）。
5. 严格口径留给用户定的三处：① 不是单个字母的变量名 = 值（如 `AB = 5`）按字面规则判 multi_value，而 `\text{Area} = 759.36` 因文字片段被去掉只剩一个值、判对（这次数据里 B 没有前一种回答）；② 第二部分末尾 3 条带保留说法的回答（规则 ① 把文字一起去掉了）；③ 旧核对表掉出的 10 道里有 4 道仍有模型标了题目有问题，建议照样人工看。**12-21 晚：①、② 用户定了 7a、7b，已补进 verifier；③ 的最新清单见第二部分（补）末尾。** 7b 的词表不含 cannot、no solution、only if，所以 ② 里 3 条只有 549663 因为「under the literal wording」里的 under 命中，553778 仍判对、554395 仍是 multi_value（见第二部分（补））。**12-22：用户改了 7b（加拒答词和条件词、限定词看位置），这 3 条现在都是 hedged，见第九部分。**

## 六、学习率试跑（开发集；12-21 晚，用户定）

代码由 Claude Code 写：`scripts/aplus/lrpilot_lists.py`（题单）、`scripts/aplus/remote/grpo_run.py`（训练，和 pilot_run1 同一套训练逻辑）、`scripts/aplus/remote/lr_eval.py`（评测）、`scripts/aplus/remote/run_lrpilot.sh`（顺序、2 小时预算、评测完删权重）、`scripts/aplus/lrpilot_report.py`（本节）。选学习率的规则在看结果之前由用户定好，原样写在 lrpilot_report.py 开头。只用开发集，没碰测试集；这不是 U、V 实验，试跑权重评测完已删。

### 设置

- 训练题单 `data/aplus/lrpilot_1024.csv`（sha256 `3116cff875f360f0e5177c1dbc8dada8cee80cef19928e89c533766d7ebe9461`，不提交）：训练侧候选 24,792 道 / 5,344 个题组 → 去掉 36 个像 GSM8K 的题组 → 去掉题组 509576 → 去掉题 623492、583019 → 24,703 道 / 5,307 个题组 → 每组用 rng.choice 取一道（取法 Claude Code 定）→ 排序后 `random.Random(20261223)` 抽 1,024 道（1,024 个题组各一道）。来源 {'orca_math': 530, 'synthetic_math': 441, 'olympiads': 35, 'cn_k12': 14, 'amc_aime': 2, 'aops_forum': 2}。
- 开发集评测题单 `data/aplus/dev_eval_80.csv`（sha256 `50bdf39a65b059e67ad5f0520d1683a8ddd4648c388bcde298a0426f0efc5553`，不提交）：锁定的 dev_pairs_v1 的 40 对 × 2 = 80 道，题面取自 split_input_v1；清单本身没改。和训练题单没有重合的题、题组。
- 训练：学习率 1e-6、3e-6、1e-5 各一次，都从 B 的初始权重开始；每步 32 道 × 4，1 遍 = 32 步；其余和 pilot_run1 一样（TRL 默认的线性降到 0、warmup 0、β = 0、dapo、scale_rewards=group、bf16 + float32 主权重、梯度检查点、截断记 0 进 loss、Trainer seed 20261222，vLLM seed 0）。三次的数据顺序相同。verifier 是补了 7a、7b 的版本。
- 评测：每题 4 个回答，采样参数和训练时 TRL 交给 vLLM 的一样（temperature 1.0、top_p 1.0、top_k 0、max_tokens 2048、停止符 [151645, 151643]），vLLM bf16、`LLM(seed=20261220)`、不读模型自带的 generation_config；同一个 verifier 判分。初始模型测 1 次，三个最终权重各测 1 次（每个模型只测 1 次，没有重复采样，评测本身的随机波动没有单独估）。
- 启动核对（各次训练的 `run_meta.json`）：1e-6：模板核对 全部通过、第 1 步 prompt 128 / 128 和题单渲染结果相同、max_steps 32、学习率 1e-06、停止原因 无；3e-6：模板核对 全部通过、第 1 步 prompt 128 / 128 和题单渲染结果相同、max_steps 32、学习率 3e-06、停止原因 无；1e-5：模板核对 全部通过、第 1 步 prompt 128 / 128 和题单渲染结果相同、max_steps 32、学习率 1e-05、停止原因 无。

### 开发集结果（分母：80 道 × 4 = 320 个回答）

| 模型 | 正确率 | 可解析率（correct + wrong） | 可解析率（multi_value、hedged 也算） | 截断率 | 平均长度（token） | error |
|---|---|---|---|---|---:|---:|
| 初始模型 | 180 / 320 = 56.2% | 278 / 320 = 86.9% | 280 / 320 = 87.5% | 40 / 320 = 12.5% | 790.9 | 0 |
| lr 1e-6 | 174 / 320 = 54.4% | 283 / 320 = 88.4% | 286 / 320 = 89.4% | 34 / 320 = 10.6% | 781.4 | 0 |
| lr 3e-6 | 181 / 320 = 56.6% | 267 / 320 = 83.4% | 271 / 320 = 84.7% | 49 / 320 = 15.3% | 860.9 | 0 |
| lr 1e-5 | 155 / 320 = 48.4% | 227 / 320 = 70.9% | 227 / 320 = 70.9% | 93 / 320 = 29.1% | 1089.9 | 0 |

### 按题配对（训练后 − 初始，每题 4 次里答对的次数）

| 学习率 | 题数 | 差的均值（次 / 题） | 标准误（按 80 道） | 均值 / 标准误 | 折合正确率（百分点） | 变好 / 变差 / 不变（题） | 参考：按 40 个题组聚类的标准误 |
|---|---:|---:|---:|---:|---:|---|---:|
| 1e-6 | 80 | -0.075 | 0.068 | -1.10 | -1.9 ± 1.7 | 7 / 11 / 62 | 0.068（40 个题组） |
| 3e-6 | 80 | +0.013 | 0.077 | +0.16 | +0.3 ± 1.9 | 13 / 12 / 55 | 0.063（40 个题组） |
| 1e-5 | 80 | -0.312 | 0.088 | -3.54 | -7.8 ± 2.2 | 5 / 21 / 54 | 0.102（40 个题组） |

### 训练曲线（TRL 每步日志；每步 32 道、128 个回答，每步的题都不同）

**lr 1e-6**（32 步）

| 步 | 学习率 | 平均奖励 | 有对有错占比 | 平均长度 | 熵 | 梯度范数 | IS 修改比例 | logp 差 | 用时（秒） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1e-06 | 0.664 | 0.250 | 648.4 | 0.1781 | 0.3131 | 0.0391 | 0.0081 | 28.2 |
| 2 | 9.69e-07 | 0.562 | 0.312 | 711.1 | 0.1544 | 0.2763 | 0.0156 | 0.0073 | 30.1 |
| 3 | 9.37e-07 | 0.633 | 0.188 | 655.6 | 0.1623 | 0.2343 | 0.0234 | 0.0075 | 28.9 |
| 4 | 9.06e-07 | 0.719 | 0.281 | 629.2 | 0.1675 | 0.3599 | 0.0234 | 0.0080 | 27.7 |
| 5 | 8.75e-07 | 0.703 | 0.125 | 713.6 | 0.1671 | 0.2242 | 0.0391 | 0.0077 | 31.6 |
| 6 | 8.44e-07 | 0.688 | 0.250 | 750.9 | 0.1724 | 0.3245 | 0.0312 | 0.0076 | 33.2 |
| 7 | 8.12e-07 | 0.602 | 0.281 | 713.6 | 0.1850 | 0.2101 | 0.0625 | 0.0080 | 30.2 |
| 8 | 7.81e-07 | 0.664 | 0.125 | 638.8 | 0.1733 | 0.3123 | 0.0156 | 0.0082 | 30.9 |
| 9 | 7.5e-07 | 0.602 | 0.188 | 827.8 | 0.1631 | 0.1702 | 0.0312 | 0.0076 | 35.2 |
| 10 | 7.19e-07 | 0.656 | 0.375 | 636.4 | 0.1682 | 0.2719 | 0.0078 | 0.0079 | 28.6 |
| 11 | 6.87e-07 | 0.602 | 0.156 | 697.9 | 0.1773 | 0.2887 | 0.0391 | 0.0082 | 30.0 |
| 12 | 6.56e-07 | 0.680 | 0.312 | 631.0 | 0.1685 | 0.2444 | 0.0391 | 0.0080 | 27.4 |
| 13 | 6.25e-07 | 0.820 | 0.188 | 671.1 | 0.1614 | 0.3278 | 0.0234 | 0.0079 | 29.8 |
| 14 | 5.94e-07 | 0.656 | 0.219 | 671.7 | 0.1629 | 0.2453 | 0.0312 | 0.0073 | 28.7 |
| 15 | 5.63e-07 | 0.703 | 0.281 | 477.7 | 0.1348 | 0.4452 | 0.0234 | 0.0073 | 23.3 |
| 16 | 5.31e-07 | 0.648 | 0.312 | 670.8 | 0.1623 | 0.2613 | 0.0391 | 0.0076 | 28.3 |
| 17 | 5e-07 | 0.672 | 0.219 | 719.4 | 0.1764 | 0.3070 | 0.0156 | 0.0078 | 30.8 |
| 18 | 4.69e-07 | 0.758 | 0.219 | 555.5 | 0.1411 | 0.2903 | 0.0156 | 0.0072 | 25.1 |
| 19 | 4.37e-07 | 0.766 | 0.062 | 543.5 | 0.1641 | 0.1148 | 0.0234 | 0.0081 | 24.8 |
| 20 | 4.06e-07 | 0.609 | 0.188 | 790.9 | 0.1893 | 0.2224 | 0.0469 | 0.0082 | 33.4 |
| 21 | 3.75e-07 | 0.719 | 0.250 | 618.5 | 0.1608 | 0.3762 | 0.0078 | 0.0076 | 28.2 |
| 22 | 3.44e-07 | 0.633 | 0.250 | 736.1 | 0.1823 | 0.4695 | 0.0391 | 0.0080 | 32.1 |
| 23 | 3.12e-07 | 0.727 | 0.188 | 529.5 | 0.1476 | 0.2772 | 0.0156 | 0.0076 | 24.9 |
| 24 | 2.81e-07 | 0.398 | 0.344 | 836.3 | 0.1808 | 0.2766 | 0.0469 | 0.0079 | 35.2 |
| 25 | 2.5e-07 | 0.789 | 0.156 | 515.7 | 0.1292 | 0.2652 | 0.0156 | 0.0067 | 24.3 |
| 26 | 2.19e-07 | 0.531 | 0.188 | 833.0 | 0.1938 | 0.2155 | 0.0781 | 0.0083 | 36.6 |
| 27 | 1.88e-07 | 0.742 | 0.188 | 616.9 | 0.1612 | 0.2067 | 0.0391 | 0.0076 | 28.1 |
| 28 | 1.56e-07 | 0.617 | 0.219 | 760.8 | 0.1546 | 0.2616 | 0.0312 | 0.0074 | 31.9 |
| 29 | 1.25e-07 | 0.727 | 0.375 | 603.6 | 0.1535 | 0.3908 | 0.0156 | 0.0076 | 26.8 |
| 30 | 9.38e-08 | 0.672 | 0.281 | 604.1 | 0.1743 | 0.2761 | 0.0234 | 0.0078 | 26.6 |
| 31 | 6.25e-08 | 0.602 | 0.250 | 659.1 | 0.1676 | 0.3386 | 0.0312 | 0.0080 | 28.8 |
| 32 | 3.12e-08 | 0.766 | 0.156 | 642.1 | 0.1646 | 0.1747 | 0.0078 | 0.0077 | 28.0 |

**lr 3e-6**（32 步）

| 步 | 学习率 | 平均奖励 | 有对有错占比 | 平均长度 | 熵 | 梯度范数 | IS 修改比例 | logp 差 | 用时（秒） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3e-06 | 0.664 | 0.250 | 648.4 | 0.1781 | 0.3131 | 0.0391 | 0.0081 | 28.3 |
| 2 | 2.91e-06 | 0.617 | 0.375 | 681.9 | 0.1576 | 0.3347 | 0.0312 | 0.0073 | 29.3 |
| 3 | 2.81e-06 | 0.633 | 0.281 | 631.0 | 0.1638 | 0.3794 | 0.0234 | 0.0077 | 28.4 |
| 4 | 2.72e-06 | 0.703 | 0.344 | 636.9 | 0.1733 | 0.2627 | 0.0156 | 0.0080 | 27.6 |
| 5 | 2.62e-06 | 0.680 | 0.125 | 747.2 | 0.1692 | 0.2458 | 0.0312 | 0.0078 | 32.7 |
| 6 | 2.53e-06 | 0.695 | 0.156 | 759.8 | 0.1815 | 0.3689 | 0.0469 | 0.0080 | 33.7 |
| 7 | 2.44e-06 | 0.555 | 0.312 | 723.4 | 0.1842 | 0.1953 | 0.0391 | 0.0081 | 30.5 |
| 8 | 2.34e-06 | 0.625 | 0.156 | 671.1 | 0.1920 | 0.2723 | 0.0391 | 0.0083 | 31.7 |
| 9 | 2.25e-06 | 0.609 | 0.219 | 840.6 | 0.1800 | 0.2617 | 0.0391 | 0.0078 | 35.9 |
| 10 | 2.16e-06 | 0.672 | 0.344 | 681.6 | 0.1864 | 0.2765 | 0.0156 | 0.0083 | 29.8 |
| 11 | 2.06e-06 | 0.602 | 0.062 | 784.6 | 0.2009 | 0.1024 | 0.0391 | 0.0083 | 32.9 |
| 12 | 1.97e-06 | 0.680 | 0.312 | 748.9 | 0.2048 | 0.3039 | 0.0156 | 0.0086 | 31.6 |
| 13 | 1.87e-06 | 0.750 | 0.156 | 781.1 | 0.1923 | 0.1657 | 0.0312 | 0.0082 | 33.2 |
| 14 | 1.78e-06 | 0.633 | 0.188 | 792.5 | 0.1918 | 0.1835 | 0.0312 | 0.0080 | 32.9 |
| 15 | 1.69e-06 | 0.750 | 0.281 | 513.1 | 0.1625 | 0.4238 | 0.0234 | 0.0080 | 24.0 |
| 16 | 1.59e-06 | 0.633 | 0.281 | 800.8 | 0.1875 | 0.2861 | 0.0469 | 0.0080 | 32.2 |
| 17 | 1.5e-06 | 0.648 | 0.219 | 824.4 | 0.2026 | 0.2202 | 0.0469 | 0.0081 | 34.1 |
| 18 | 1.41e-06 | 0.750 | 0.250 | 651.4 | 0.1608 | 0.2137 | 0.0312 | 0.0074 | 28.1 |
| 19 | 1.31e-06 | 0.789 | 0.062 | 629.7 | 0.1990 | 0.0890 | 0.0156 | 0.0086 | 27.2 |
| 20 | 1.22e-06 | 0.594 | 0.188 | 858.7 | 0.2131 | 0.1930 | 0.0625 | 0.0087 | 35.4 |
| 21 | 1.13e-06 | 0.734 | 0.031 | 716.1 | 0.1962 | 0.0798 | 0.0391 | 0.0085 | 31.1 |
| 22 | 1.03e-06 | 0.609 | 0.281 | 806.9 | 0.2203 | 0.2059 | 0.0156 | 0.0091 | 34.2 |
| 23 | 9.37e-07 | 0.742 | 0.250 | 621.3 | 0.1716 | 0.2627 | 0.0078 | 0.0078 | 27.3 |
| 24 | 8.44e-07 | 0.375 | 0.156 | 954.4 | 0.2103 | 0.1960 | 0.0312 | 0.0087 | 39.2 |
| 25 | 7.5e-07 | 0.828 | 0.156 | 548.5 | 0.1609 | 0.1956 | 0.0234 | 0.0077 | 23.1 |
| 26 | 6.56e-07 | 0.531 | 0.125 | 875.0 | 0.2259 | 0.0949 | 0.0234 | 0.0088 | 37.5 |
| 27 | 5.63e-07 | 0.719 | 0.156 | 689.2 | 0.1933 | 0.1787 | 0.0078 | 0.0084 | 29.8 |
| 28 | 4.69e-07 | 0.602 | 0.219 | 826.9 | 0.1811 | 0.1285 | 0.0703 | 0.0078 | 33.3 |
| 29 | 3.75e-07 | 0.719 | 0.312 | 701.1 | 0.1838 | 0.2296 | 0.0469 | 0.0081 | 29.5 |
| 30 | 2.81e-07 | 0.695 | 0.188 | 693.1 | 0.2036 | 0.1990 | 0.0547 | 0.0085 | 29.2 |
| 31 | 1.88e-07 | 0.625 | 0.094 | 750.9 | 0.1993 | 0.2169 | 0.0234 | 0.0084 | 31.4 |
| 32 | 9.38e-08 | 0.750 | 0.344 | 767.9 | 0.1963 | 0.3457 | 0.0391 | 0.0084 | 32.1 |

**lr 1e-5**（32 步）

| 步 | 学习率 | 平均奖励 | 有对有错占比 | 平均长度 | 熵 | 梯度范数 | IS 修改比例 | logp 差 | 用时（秒） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1e-05 | 0.664 | 0.250 | 648.4 | 0.1781 | 0.3132 | 0.0391 | 0.0081 | 28.3 |
| 2 | 9.69e-06 | 0.602 | 0.344 | 690.5 | 0.1647 | 0.3121 | 0.0156 | 0.0077 | 29.8 |
| 3 | 9.38e-06 | 0.656 | 0.250 | 669.3 | 0.1763 | 0.2593 | 0.0156 | 0.0080 | 29.3 |
| 4 | 9.06e-06 | 0.711 | 0.375 | 652.0 | 0.1788 | 0.3592 | 0.0234 | 0.0082 | 27.9 |
| 5 | 8.75e-06 | 0.633 | 0.250 | 784.1 | 0.1867 | 0.2340 | 0.0078 | 0.0080 | 33.2 |
| 6 | 8.44e-06 | 0.641 | 0.188 | 824.5 | 0.1979 | 0.1910 | 0.0391 | 0.0087 | 35.3 |
| 7 | 8.13e-06 | 0.625 | 0.344 | 844.8 | 0.2153 | 0.2651 | 0.0547 | 0.0088 | 33.5 |
| 8 | 7.81e-06 | 0.656 | 0.188 | 783.7 | 0.2052 | 0.0952 | 0.0078 | 0.0085 | 34.5 |
| 9 | 7.5e-06 | 0.555 | 0.250 | 947.9 | 0.2209 | 0.2120 | 0.0391 | 0.0092 | 38.7 |
| 10 | 7.19e-06 | 0.672 | 0.250 | 863.9 | 0.2240 | 0.1082 | 0.0391 | 0.0092 | 34.8 |
| 11 | 6.87e-06 | 0.609 | 0.156 | 899.9 | 0.2306 | 0.2628 | 0.0547 | 0.0093 | 36.3 |
| 12 | 6.56e-06 | 0.711 | 0.312 | 816.7 | 0.2326 | 0.2012 | 0.0234 | 0.0092 | 33.0 |
| 13 | 6.25e-06 | 0.703 | 0.250 | 908.0 | 0.2247 | 0.1793 | 0.0391 | 0.0092 | 37.1 |
| 14 | 5.94e-06 | 0.555 | 0.344 | 838.1 | 0.2225 | 0.3042 | 0.0312 | 0.0085 | 34.0 |
| 15 | 5.62e-06 | 0.695 | 0.250 | 660.0 | 0.2188 | 0.2584 | 0.0391 | 0.0091 | 28.1 |
| 16 | 5.31e-06 | 0.555 | 0.281 | 929.1 | 0.2475 | 0.1877 | 0.0547 | 0.0090 | 36.4 |
| 17 | 5e-06 | 0.648 | 0.219 | 929.8 | 0.2756 | 0.1887 | 0.0547 | 0.0094 | 37.2 |
| 18 | 4.69e-06 | 0.750 | 0.219 | 710.5 | 0.2319 | 0.2096 | 0.0312 | 0.0085 | 29.1 |
| 19 | 4.37e-06 | 0.711 | 0.219 | 771.2 | 0.2758 | 0.1520 | 0.0391 | 0.0094 | 31.7 |
| 20 | 4.06e-06 | 0.523 | 0.344 | 1012.6 | 0.2983 | 0.1712 | 0.0391 | 0.0095 | 40.6 |
| 21 | 3.75e-06 | 0.602 | 0.344 | 886.1 | 0.2954 | 0.2021 | 0.0391 | 0.0095 | 36.3 |
| 22 | 3.44e-06 | 0.641 | 0.219 | 987.3 | 0.3107 | 0.1320 | 0.0391 | 0.0097 | 40.6 |
| 23 | 3.12e-06 | 0.703 | 0.125 | 777.0 | 0.2685 | 0.1594 | 0.0312 | 0.0090 | 31.8 |
| 24 | 2.81e-06 | 0.445 | 0.219 | 1137.6 | 0.3034 | 0.1603 | 0.0234 | 0.0095 | 45.0 |
| 25 | 2.5e-06 | 0.867 | 0.156 | 632.6 | 0.2384 | 0.1618 | 0.0234 | 0.0084 | 27.2 |
| 26 | 2.19e-06 | 0.523 | 0.156 | 1147.3 | 0.3145 | 0.1308 | 0.0391 | 0.0096 | 46.8 |
| 27 | 1.87e-06 | 0.758 | 0.062 | 837.6 | 0.2927 | 0.2028 | 0.0234 | 0.0093 | 34.1 |
| 28 | 1.56e-06 | 0.672 | 0.219 | 1003.5 | 0.2954 | 0.1652 | 0.0469 | 0.0092 | 39.3 |
| 29 | 1.25e-06 | 0.766 | 0.188 | 827.5 | 0.2856 | 0.1234 | 0.0469 | 0.0093 | 33.3 |
| 30 | 9.38e-07 | 0.688 | 0.281 | 875.9 | 0.3104 | 0.2512 | 0.0234 | 0.0096 | 35.2 |
| 31 | 6.25e-07 | 0.602 | 0.250 | 945.7 | 0.3112 | 0.2150 | 0.0312 | 0.0098 | 37.8 |
| 32 | 3.12e-07 | 0.711 | 0.250 | 1000.7 | 0.3011 | 0.2498 | 0.0391 | 0.0095 | 39.6 |

各学习率汇总（第 1–32 步）：

| 学习率 | 平均奖励：第 1–8 步 → 第 25–32 步 | 平均长度：第 1–8 步 → 第 25–32 步 | 熵：第 1–8 步 → 第 25–32 步 | IS 修改比例（均值 / 最大） | logp 差（均值） | 3 层参数相对变化（差的范数 / 初始范数） | 每步用时（第 2–32 步均值） |
|---|---|---|---|---|---|---|---|
| 1e-6 | 0.654 → 0.681 | 683 → 654 | 0.1700 → 0.1624 | 0.0293 / 0.0781 | 0.0077 | 1.19e-04、1.31e-04、1.23e-04 | 29.3 |
| 3e-6 | 0.646 → 0.684 | 687 → 732 | 0.1750 → 0.1930 | 0.0327 / 0.0703 | 0.0082 | 3.65e-04、3.98e-04、3.62e-04 | 31.3 |
| 1e-5 | 0.648 → 0.698 | 737 → 909 | 0.1879 → 0.2937 | 0.0342 / 0.0547 | 0.0090 | 1.19e-03、1.31e-03、1.22e-03 | 35.1 |

平均奖励、长度按步比较时要注意：每步是不同的 32 道题，题目难度本身会让这些数上下跳。

### 按事先定的规则选学习率

| 学习率 | NaN | 梯度范数最大 / 前 4 步中位数 | 平均长度相对第 1 步的最大变化（第几步） | 开发集可解析率比初始掉了多少（百分点；正数 = 掉，负数 = 升） | 稳定？ |
|---|---|---|---|---|---|
| 1e-6 | 无 | 0.4695 / 0.2947 = 1.59 倍 | 29.0%（第 24 步） | -1.6 | 是 |
| 3e-6 | 无 | 0.4238 / 0.3239 = 1.31 倍 | 47.2%（第 24 步） | +3.4 | 是 |
| 1e-5 | 无 | 0.3592 / 0.3126 = 1.15 倍 | 77.0%（第 26 步） | +15.9 | 否：平均长度第 26 步比第 1 步变化 77.0%；可解析率掉 15.9 个点 |

结论：**32 步看不出变化**：稳定的配置里，开发集正确率的配对提升都在 2 个标准误以内（提升最大的是 3e-6：+0.013 次 / 题，2 × 标准误 = 0.153）。按规则停下等用户定，不加步数、不换学习率。

### 用时和产物

- GPU 墙钟（`stages.tsv` 各段相加，从第一次评测开始到最后一次评测结束）：3,623 秒 = 1.01 小时，按 5.59 元 / 小时约 5.63 元；没到 2 小时的停止线。

| 段 | 开始 | 结束 | 秒 | 退出码 |
|---|---|---|---:|---:|
| eval_init | 2026-12-21 22:23:47 | 2026-12-21 22:24:44 | 57 | 0 |
| train_lr1e-6 | 2026-12-21 22:24:44 | 2026-12-21 22:41:25 | 1001 | 0 |
| eval_lr1e-6 | 2026-12-21 22:41:25 | 2026-12-21 22:43:10 | 105 | 0 |
| train_lr3e-6 | 2026-12-21 22:43:11 | 2026-12-21 23:00:51 | 1060 | 0 |
| eval_lr3e-6 | 2026-12-21 23:00:51 | 2026-12-21 23:02:38 | 107 | 0 |
| train_lr1e-5 | 2026-12-21 23:02:38 | 2026-12-21 23:22:17 | 1179 | 0 |
| eval_lr1e-5 | 2026-12-21 23:22:17 | 2026-12-21 23:24:11 | 114 | 0 |

- 权重：三次训练的最终权重都在评测完后删了（实例 `deleted_weights.txt` 记了 3 条）。日志、每步记录、评测回答拷回本地 `data/aplus/step3_evidence/lrpilot/`（不提交）。
- 评测用时：初始 加载 18.0 秒、生成 24.9 秒、判分 1.1 秒；1e-6 加载 62.9 秒、生成 24.5 秒、判分 1.1 秒；3e-6 加载 61.7 秒、生成 27.0 秒、判分 1.1 秒；1e-5 加载 62.2 秒、生成 34.7 秒、判分 1.1 秒。
- 版本：verifier sha256 `592ffbd2eae08727…`；grpo_run.py sha256 `5721a0c733930ef8…`；lr_eval.py sha256 `13a8225bb451f3d9…`。

### 局限

- 每个配置只训练 1 次、每个模型只评测 1 次（单种子）；80 道题来自 40 个题组，同组两道不独立，按 80 道算的标准误偏乐观（聚类的标准误另列）。
- 开发集只有 80 道，能测出的差别有限；「看不出变化」不等于没有变化。
- 学习率线性降到 0，32 步里后半段学习率很小；三个学习率之间的比较也受这个调度影响。
- 训练题单没有用 split_check 的训练清单复查（--train_list）重新查和开发集的重叠；排除靠的是切分时按题组隔离（开发集选入前已做重叠检查）。

## 七、「答案不完整」初筛（训练侧候选，只出清单）

脚本 `scripts/aplus/incomplete_screen.py`（规则写在文件开头）。低成本初筛：按题面字面写法找「要求不止一个量」的题，**肯定有漏判和误判**（换种说法问两个量的会漏；and、respectively、问号出现在已知条件里的会误判），命中不等于答案不完整。不删题、不改任何清单、不调 API、不用 GPU。测试、开发没看（要不要查，12-22 独立审查时定）。

- 范围：训练侧候选 24,792 道题、5,344 个题组（split = train 的题组在 c9 合格对里出现过的题；含 36 个像 GSM8K 的题组 75 道、题组 509576 12 道）。
- 命中：**991 道题**（占 4.0%），涉及 **222 个题组**（占 4.2%）；其中在像 GSM8K 的题组里 2 道。
- 命中的题里，标准答案只有一个值的：**991 道**（100.0%）；多个值 0 道、拆不出值 0 道。（拆值用 verifier 判分时同一套 clean → normalize → _values。）
- 题组 509576（用来检验规则）：12 道里命中 12 道——pid 564262 命中 R1 and_cost、R4 find_and（标准答案 `775`）；pid 567822 命中 R1 and_cost、R4 find_and（标准答案 `675`）；pid 580118 命中 R1 and_cost、R4 find_and（标准答案 `759.36`）；pid 583211 命中 R1 and_cost、R4 find_and（标准答案 `959`）；pid 591271 命中 R1 and_cost、R4 find_and（标准答案 `675`）；pid 602542 命中 R1 and_cost、R4 find_and（标准答案 `675`）；pid 607073 命中 R1 and_cost、R4 find_and（标准答案 `725`）；pid 607657 命中 R1 and_cost、R4 find_and（标准答案 `600`）；pid 621388 命中 R1 and_cost、R4 find_and（标准答案 `600`）；pid 645601 命中 R1 and_cost、R4 find_and（标准答案 `759.36`）；pid 647347 命中 R1 and_cost、R4 find_and（标准答案 `625`）；pid 677933 命中 R1 and_cost、R4 find_and（标准答案 `675`）。

按来源拆：

| 来源 | 候选题数 | 命中题数 | 命中占比 | 命中题组数 | 命中且标准答案一个值 |
|---|---:|---:|---:|---:|---:|
| amc_aime | 44 | 4 | 9.1% | 4 | 4 |
| aops_forum | 19 | 2 | 10.5% | 2 | 2 |
| cn_k12 | 137 | 2 | 1.5% | 1 | 2 |
| olympiads | 576 | 65 | 11.3% | 25 | 65 |
| orca_math | 14,955 | 731 | 4.9% | 131 | 731 |
| synthetic_math | 9,061 | 187 | 2.1% | 65 | 187 |
| 合计 | 24,792 | 991 | 4.0% | 222 | 991 |

按规则拆（一道题可以命中多条）：

| 规则 | 命中题数 |
|---|---:|
| R1 and_cost | 61 |
| R2 respectively | 698 |
| R3 how_x_and_how | 0 |
| R4 find_and | 153 |
| R5 what_and_what | 0 |
| R6 multi_qmark | 58 |
| R7 numbered_parts | 47 |

### 抽样 30 道（种子 20261224：命中的抽 20 道、没命中的抽 10 道）

只列题面、标准答案和命中的规则，不判断是不是真的不完整。人工核对表：`results/aplus/incomplete_sample30_review.csv`（最后一列留给用户填，不提交）；命中的全部题：`data/aplus/step3_evidence/incomplete_hits.csv`（不提交）。

| 序号 | 组 | pid | 题组 | 来源 | 命中的规则 | 标准答案 | 题面全文 |
|---|---|---|---|---|---|---|---|
| 1 | 命中 | 3413 | 2964 | olympiads | R2 respectively | `9:7` | 5. A circle with center $O$, inscribed in triangle $P Q R$, touches its sides $P Q, Q R$ and $R P$ at points $C, A$ and $B$ respectively. Lines $B O$ and $C O$ intersect sides $P Q$ and $P R$ at points $K$ and $L$ respectively. Find the ratio $Q A: A R$, if $K Q=3, Q R=16, L R=1$. |
| 2 | 命中 | 3786 | 2880 | olympiads | R2 respectively | `\frac{7}{6}` | 6. [4 points] Two parallel lines $\ell_{1}$ and $\ell_{2}$ touch the circle $\omega_{1}$ with center $O_{1}$ at points $A$ and $B$ respectively. The circle $\omega_{2}$ with center $O_{2}$ touches the line $\ell_{1}$ at point $D$, intersects the line $\ell_{2}$ at points $B$ and $E$, and intersects the circle $\omega_{1}$ again at point $C$ (with point $O_{2}$ lying between the lines $\ell_{1}$ and $\ell_{2}$). It is known that the ratio of the area of quadrilateral $B O_{1} C O_{2}$ to the area of triangle $O_{2} B E$ is $\frac{6}{5}$. Find the ratio of the radii of the circles $\omega_{2}$ and $\omega_{1}$. |
| 3 | 命中 | 8517 | 6718 | olympiads | R7 numbered_parts | `\frac{675}{2023}` | 3. Let $p(x)=x^{2}+3 x+2$. Compute the product  $$ \left(1-\frac{2}{p(1)}\right) \cdot\left(1-\frac{2}{p(2)}\right) \cdot\left(1-\frac{2}{p(3)}\right) \cdots\left(1-\frac{2}{p(2022)}\right) $$ |
| 4 | 命中 | 554507 | 501205 | orca_math | R2 respectively | `40` | a bag contains an equal number of one rupee , 50 paise and 25 paise coins respectively . if the total value is 70 , how many coins of each type are there ? |
| 5 | 命中 | 565297 | 497475 | orca_math | R2 respectively | `12` | two bullet trains of equal lengths take 10 seconds and 15 seconds respectively to cross a telegraph post . if the length of each bullet train be 120 metres , in what time ( in seconds ) will they cross each other travelling in opposite direction ? |
| 6 | 命中 | 586999 | 502860 | orca_math | R6 multi_qmark | `40` | the ratio between the number of sheep and the number of horses at the stewar farm is 5 to 7 . if each of horse is fed 230 ounces of horse food per day and the farm needs a total 12880 ounces of horse food per day . what is number sheep in the form ? ? |
| 7 | 命中 | 594969 | 528534 | orca_math | R2 respectively | `\$196` | julie put half of her savings in a savings account that pays an annual simple interest and half in a savings account that pays an annual compound interest . after two years she earned $ 112 and $ 120 from the simple interest account and the compound interest account respectively . if the interest rates for both accounts were the same , what was the amount of julie ' s initial savings ? |
| 8 | 命中 | 610911 | 499774 | orca_math | R2 respectively | `1200` | A, B, and C started a business with capitals of Rs. 8000, Rs. 10000, and Rs. 12000 respectively. At the end of the year, the profit share of B is Rs. 3000. What is the difference between the profit shares of A and C? |
| 9 | 命中 | 631339 | 505187 | orca_math | R4 find_and | `145` | find the number , difference between number and its 3 / 5 is 58 . |
| 10 | 命中 | 634947 | 498564 | orca_math | R4 find_and | `20` | Find the area of a quadrilateral when one of its diagonals is some length and its off sets are 9 cm and 6 cm. The area of the quadrilateral is 150 cm². What is the length of the diagonal? |
| 11 | 命中 | 635253 | 496013 | orca_math | R2 respectively | `52.00` | a school has 4 section of chemistry in class x having 60 , 35 , 45 and 42 students . the mean marks obtained in chemistry test are 50 , 60 , 55 and 45 respectively for the 4 sections . determine the overall average of marks per student . |
| 12 | 命中 | 644315 | 505822 | orca_math | R1 and_cost | `3600` | The owner of a furniture shop charges his customer 20% more than the cost price. A customer paid a certain amount for a computer table, and the cost price of the computer table was Rs. 3000. How much did the customer pay for the computer table? |
| 13 | 命中 | 650899 | 525483 | orca_math | R2 respectively | `2520` | x and y started a business by investing Rs. 36000 and Rs. 42000 respectively. After 4 months, z joined in the business with an investment of Rs. 48000. The total profit was Rs. 13860. What was z's share in the profit? |
| 14 | 命中 | 666685 | 497475 | orca_math | R2 respectively | `11.67` | Two trains of equal lengths take 10 sec and 14 sec respectively to cross a telegraph post. If the length of each train is 120 m, in what time will they cross each other traveling in opposite directions? |
| 15 | 命中 | 679949 | 555129 | orca_math | R2 respectively | `899.92` | Two trains are moving in opposite directions with speeds of 210 km/hr and 90 km/hr respectively. One train has a length of 1.10 km and they cross each other in 24 seconds. What is the length of the other train? |
| 16 | 命中 | 684694 | 522916 | orca_math | R2 respectively | `20` | Two pipes can fill the cistern in 10 hr and 12 hr respectively, while the third empty it in some hours. If all pipes are opened simultaneously, then the cistern will be filled in 7.5 hr. How many hours does it take for the third pipe to empty the cistern? |
| 17 | 命中 | 785982 | 621952 | synthetic_math | R2 respectively | `600` | In trapezoid $ABCD$ with $\overline{BC}\parallel\overline{AD}$, let $BC = 1200$ and $AD = 2400$. Let $\angle A = 45^\circ$, $\angle D = 45^\circ$, and $M$ and $N$ be the midpoints of $\overline{BC}$ and $\overline{AD}$, respectively. Find the length $MN$. |
| 18 | 命中 | 786396 | 178224 | synthetic_math | R2 respectively | `423` | The sequences of positive integers $1,a_2, a_3, \dots$ and $1,b_2, b_3, \dots$ are an increasing arithmetic sequence and an increasing geometric sequence, respectively. Let $c_n=a_n+b_n$. There is an integer $k$ such that $c_{k-1}=200$ and $c_{k+1}=1200$. Find $c_k$. |
| 19 | 命中 | 793605 | 615020 | synthetic_math | R2 respectively | `79` | The 4th and 6th terms of an arithmetic sequence are 23 and 51, respectively. What is the 8th term of the same sequence? |
| 20 | 命中 | 877304 | 620314 | synthetic_math | R2 respectively | `\frac{243}{16}` | The fifth and sixth terms of a geometric sequence are 48 and 64, respectively. What is the first term of the sequence? |
| 21 | 没命中 | 564800 | 503751 | orca_math | — | `41` | Emily was planting vegetables in her garden. She started with some seeds and planted 29 of them in the big garden and in each of her small gardens put 4 seeds each. Emily had 3 small gardens. How many seeds did Emily start with? |
| 22 | 没命中 | 601834 | 496212 | orca_math | — | `288` | A van takes 6 hours to cover a certain distance. To cover the same distance in 3/2 of the previous time, the speed in kmph should be maintained at 32. What is the distance covered by the van? |
| 23 | 没命中 | 602245 | 495717 | orca_math | — | `875` | A 750 m long train crosses a platform in 65 sec while it crosses a signal pole in 30 sec. What is the length of the platform? |
| 24 | 没命中 | 610755 | 498213 | orca_math | — | `2` | a contractor is engaged for 30 days on the condition thathe receives rs . 25 for each day he works & is fined rs . 7.50 for each day is absent . he gets rs . 685 in all . for how many days was he absent ? |
| 25 | 没命中 | 635283 | 500497 | orca_math | — | `4350` | a , b and c invest in the ratio of 3 : 4 : 5 . the percentage of return on their investments are in the ratio of 6 : 5 : 4 . find the total earnings , if b earns rs . 150 more than a : |
| 26 | 没命中 | 636158 | 513346 | orca_math | — | `2691` | A sum of money is lent into two parts so that the interest on the first part for 8 years at 3% per annum may be equal to the interest on the second part for 3 years at 5% per annum. The second sum is Rs. 1656. What is the total sum lent? |
| 27 | 没命中 | 756601 | 625955 | synthetic_math | — | `750 \sqrt{2} \hspace{.6mm} \mathrm{cm}^3` | The areas of three of the faces of a right, rectangular prism are $30 \hspace{.6mm} \mathrm{cm}^2$, $50 \hspace{.6mm} \mathrm{cm}^2$, and $75 \hspace{.6mm} \mathrm{cm}^2$. What is the volume of the prism, in cubic centimeters? |
| 28 | 没命中 | 826142 | 613895 | synthetic_math | — | `1089` | Find the smallest positive integer $b$ for which $x^2 + bx + 3258$ factors into a product of two binomials, each having integer coefficients. |
| 29 | 没命中 | 865700 | 625465 | synthetic_math | — | `-3` | The number $a+\sqrt{b}$ and its radical conjugate have a sum of $-6$ and a product of $9$. Find $a+b$. |
| 30 | 没命中 | 880766 | 617073 | synthetic_math | — | `1` | What is the greatest common divisor of 1729 and 1314? |

输出 sha256：`data/aplus/step3_evidence/incomplete_hits.csv` `a196935680c7f280674c6289ae4ea2f116cf4c66cc48a5502ab6527b45f306fb`；`results/aplus/incomplete_sample30_review.csv` `c1abf3e17906d37bd9dd23c7f5061c3602aad4748b0ee04634c4d7ecb7e0eb5a`。

## 八、96 步诊断试跑（12-22 凌晨；设置和判定规则用户 12-21 定）

代码由 Claude Code 写：`scripts/aplus/diag96_lists.py`（训练题评测题单）、`scripts/aplus/remote/grpo_run.py`（训练）、`scripts/aplus/remote/lr_eval.py`（评测）、`scripts/aplus/remote/run_diag96.sh`（实例上的总脚本：看门狗、顺序、2.5 小时预算、删权重、DONE、关机）、`scripts/aplus/diag96_report.py`（本节）。**设置和判定规则在开跑前原样写进 docs/PROJECT_STATE.md 决定 18 和 diag96_report.py 文件开头，本地提交 `15ee299`（预注册），跑完没改。** verifier 没改（sha256 `592ffbd2…`，和学习率试跑同一份；7b 的漏洞 12-22 白天定规则再补）。只用开发集和训练题，没碰测试集。

运行结果：DONE 里的状态 `ok`（2026-12-22 01:16:09）。

### 设置

- 起点：B 的初始权重（Qwen/Qwen3-1.7B，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，enable_thinking=False）。
- 训练：`data/aplus/lrpilot_1024.csv`（sha256 `3116cff8…`），3 遍 = 96 步，每步 32 道 × 4、每步重新生成；学习率 1e-6 常数、warmup 0；其余和学习率试跑一样（dapo、scale_rewards=group、β = 0、vLLM 重要性采样修正默认、截断记 0 进 loss、bf16 + float32 主权重、梯度检查点、max_completion_length 2048、temperature 1.0 / top_p 1.0 / top_k 0、停止符 [151645, 151643]、Trainer seed 20261222、vLLM 引擎 seed 0）。只存第 96 步权重；3 次评测都完成后已删（见用时和费用里的日志行）。
- 评测：开发集 `data/aplus/dev_eval_80.csv`（80 道 / 40 个题组，sha256 `50bdf39a…`）和训练题 `data/aplus/diag96_train128.csv`（128 道 / 128 个题组，sha256 `59ff419fce088f45a853e1d4fc17571c25225ad519a72d621e7e3a23fab6725a`，从 lrpilot_1024.csv 按 pid 排序后 `random.Random(20261225).sample`；来源 synthetic_math 66、orca_math 58、olympiads 3、cn_k12 1）。每题 4 个回答，评测种子 20261220、20261221、20261222，两个模型同样 3 个种子；采样参数同学习率试跑的评测（vLLM bf16、不读模型自带的 generation_config）；每个种子一个 vLLM 进程，先生成开发集、再生成训练题。

### 启动核对（`train96/run_meta.json`）

- 模板核对：全部通过；第 1 步送进 vLLM 的 prompt：128 / 128 和题单渲染结果相同。
- 生效配置：`lr_scheduler_type=constant`、`warmup_steps=0`、`learning_rate=1e-06`、`num_train_epochs=3`；Trainer 算出的 max_steps 96。
- 开训时按调度器逐步算的学习率（第 0–95 步）：类 LambdaLR，最小 1e-06、最大 1e-06，全部等于 1e-6：True。
- 日志里的学习率：第 1 步 1e-06、第 48 步 1e-06、第 96 步 1e-06；96 步全部等于 1e-6：True。
- 停止原因：无；跑到第 96 步。verifier sha256 `592ffbd2eae08727…`；grpo_run.py sha256 `02756711ce30d567…`。

### 每步日志（TRL；每步 32 道、128 个回答；3 遍里每道题会见 3 次）

| 步 | 学习率 | 平均奖励 | 有对有错占比 | 平均长度 | 截断占比 | 熵 | grad norm | loss | IS 修改比例 | logp 差 | 用时（秒） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1e-06 | 0.664 | 0.250 | 648.4 | 0.062 | 0.1781 | 0.3132 | -0.0288 | 0.0391 | 0.0081 | 28.3 |
| 2 | 1e-06 | 0.562 | 0.375 | 714.9 | 0.094 | 0.1658 | 0.2788 | 0.0707 | 0.0156 | 0.0073 | 30.4 |
| 3 | 1e-06 | 0.641 | 0.188 | 661.2 | 0.078 | 0.1662 | 0.2728 | -0.0060 | 0.0078 | 0.0075 | 29.3 |
| 4 | 1e-06 | 0.703 | 0.281 | 624.0 | 0.039 | 0.1664 | 0.3910 | 0.0529 | 0.0312 | 0.0077 | 27.6 |
| 5 | 1e-06 | 0.672 | 0.156 | 693.7 | 0.070 | 0.1610 | 0.1639 | 0.0141 | 0.0625 | 0.0076 | 31.4 |
| 6 | 1e-06 | 0.664 | 0.188 | 753.3 | 0.117 | 0.1718 | 0.1986 | -0.0137 | 0.0312 | 0.0076 | 33.4 |
| 7 | 1e-06 | 0.547 | 0.250 | 720.9 | 0.062 | 0.1779 | 0.1984 | 0.0051 | 0.0391 | 0.0078 | 30.8 |
| 8 | 1e-06 | 0.656 | 0.062 | 622.2 | 0.047 | 0.1712 | 0.1090 | 0.0053 | 0.0391 | 0.0081 | 30.1 |
| 9 | 1e-06 | 0.594 | 0.188 | 814.3 | 0.156 | 0.1619 | 0.1589 | 0.0122 | 0.0703 | 0.0075 | 35.0 |
| 10 | 1e-06 | 0.664 | 0.281 | 662.2 | 0.078 | 0.1683 | 0.2974 | 0.0395 | 0.0312 | 0.0078 | 29.6 |
| 11 | 1e-06 | 0.594 | 0.156 | 711.5 | 0.086 | 0.1793 | 0.4986 | -0.0277 | 0.0469 | 0.0079 | 30.9 |
| 12 | 1e-06 | 0.719 | 0.375 | 637.0 | 0.062 | 0.1768 | 0.5090 | -0.0269 | 0.0391 | 0.0081 | 28.2 |
| 13 | 1e-06 | 0.750 | 0.281 | 715.6 | 0.078 | 0.1649 | 0.2726 | -0.0158 | 0.0156 | 0.0074 | 31.2 |
| 14 | 1e-06 | 0.641 | 0.094 | 691.2 | 0.062 | 0.1663 | 0.2013 | 0.0398 | 0.0234 | 0.0072 | 29.6 |
| 15 | 1e-06 | 0.719 | 0.219 | 465.5 | 0.000 | 0.1371 | 0.4024 | 0.0157 | 0.0312 | 0.0071 | 22.0 |
| 16 | 1e-06 | 0.617 | 0.312 | 702.0 | 0.047 | 0.1657 | 0.2142 | -0.0338 | 0.0234 | 0.0073 | 29.5 |
| 17 | 1e-06 | 0.633 | 0.250 | 697.2 | 0.094 | 0.1826 | 0.3300 | -0.0611 | 0.0469 | 0.0080 | 30.0 |
| 18 | 1e-06 | 0.758 | 0.188 | 553.6 | 0.000 | 0.1494 | 0.2777 | 0.0425 | 0.0078 | 0.0073 | 24.1 |
| 19 | 1e-06 | 0.781 | 0.188 | 536.9 | 0.031 | 0.1641 | 0.3196 | 0.0081 | 0.0234 | 0.0081 | 24.9 |
| 20 | 1e-06 | 0.570 | 0.250 | 807.6 | 0.156 | 0.1931 | 0.2307 | 0.0135 | 0.0234 | 0.0083 | 34.3 |
| 21 | 1e-06 | 0.711 | 0.188 | 643.0 | 0.062 | 0.1684 | 0.4635 | -0.0086 | 0.0234 | 0.0077 | 29.3 |
| 22 | 1e-06 | 0.641 | 0.156 | 740.7 | 0.078 | 0.1886 | 0.1691 | 0.0160 | 0.0312 | 0.0081 | 32.2 |
| 23 | 1e-06 | 0.766 | 0.094 | 550.6 | 0.031 | 0.1423 | 0.2915 | 0.0358 | 0.0312 | 0.0070 | 25.3 |
| 24 | 1e-06 | 0.445 | 0.312 | 899.9 | 0.141 | 0.1871 | 0.2864 | 0.0257 | 0.0156 | 0.0081 | 37.2 |
| 25 | 1e-06 | 0.789 | 0.250 | 527.5 | 0.031 | 0.1389 | 0.3057 | 0.0749 | 0.0391 | 0.0067 | 24.9 |
| 26 | 1e-06 | 0.516 | 0.188 | 843.4 | 0.109 | 0.1987 | 0.1620 | 0.0264 | 0.0078 | 0.0082 | 37.0 |
| 27 | 1e-06 | 0.750 | 0.188 | 621.0 | 0.055 | 0.1657 | 0.1856 | -0.0072 | 0.0391 | 0.0076 | 28.1 |
| 28 | 1e-06 | 0.664 | 0.219 | 714.3 | 0.078 | 0.1589 | 0.2564 | 0.0009 | 0.0078 | 0.0073 | 30.0 |
| 29 | 1e-06 | 0.680 | 0.312 | 613.2 | 0.039 | 0.1596 | 0.3089 | 0.0026 | 0.0391 | 0.0078 | 27.1 |
| 30 | 1e-06 | 0.664 | 0.312 | 616.3 | 0.023 | 0.1843 | 0.2361 | 0.0064 | 0.0391 | 0.0080 | 27.3 |
| 31 | 1e-06 | 0.602 | 0.250 | 693.5 | 0.086 | 0.1812 | 0.2549 | -0.0305 | 0.0234 | 0.0080 | 30.3 |
| 32 | 1e-06 | 0.734 | 0.188 | 690.4 | 0.094 | 0.1756 | 0.2774 | 0.0040 | 0.0156 | 0.0078 | 30.0 |
| 33 | 1e-06 | 0.664 | 0.344 | 645.2 | 0.039 | 0.1819 | 0.2799 | 0.0027 | 0.0391 | 0.0082 | 29.4 |
| 34 | 1e-06 | 0.688 | 0.250 | 612.9 | 0.062 | 0.1728 | 0.2634 | -0.0281 | 0.0469 | 0.0082 | 27.4 |
| 35 | 1e-06 | 0.656 | 0.188 | 846.2 | 0.156 | 0.1705 | 0.2273 | -0.0209 | 0.0312 | 0.0073 | 34.7 |
| 36 | 1e-06 | 0.688 | 0.156 | 645.4 | 0.055 | 0.1536 | 0.1598 | 0.0518 | 0.0391 | 0.0073 | 28.4 |
| 37 | 1e-06 | 0.633 | 0.219 | 722.0 | 0.109 | 0.1686 | 0.2173 | -0.0001 | 0.0312 | 0.0073 | 31.9 |
| 38 | 1e-06 | 0.695 | 0.156 | 619.3 | 0.016 | 0.1684 | 0.2040 | -0.0132 | 0.0391 | 0.0074 | 27.9 |
| 39 | 1e-06 | 0.688 | 0.156 | 549.8 | 0.062 | 0.1526 | 0.1428 | 0.0126 | 0.0312 | 0.0075 | 26.2 |
| 40 | 1e-06 | 0.539 | 0.156 | 731.5 | 0.102 | 0.1893 | 0.1639 | 0.0262 | 0.0312 | 0.0082 | 32.2 |
| 41 | 1e-06 | 0.672 | 0.188 | 661.1 | 0.039 | 0.1601 | 0.1861 | 0.0303 | 0.0312 | 0.0072 | 28.7 |
| 42 | 1e-06 | 0.469 | 0.312 | 897.3 | 0.133 | 0.1935 | 0.1806 | 0.0320 | 0.0391 | 0.0082 | 37.1 |
| 43 | 1e-06 | 0.656 | 0.375 | 670.5 | 0.047 | 0.1777 | 0.2998 | -0.0149 | 0.0234 | 0.0081 | 28.9 |
| 44 | 1e-06 | 0.719 | 0.156 | 695.2 | 0.062 | 0.1692 | 0.1226 | 0.0005 | 0.0234 | 0.0079 | 30.6 |
| 45 | 1e-06 | 0.750 | 0.156 | 626.4 | 0.078 | 0.1612 | 0.2111 | -0.0147 | 0.0391 | 0.0076 | 27.5 |
| 46 | 1e-06 | 0.656 | 0.219 | 687.0 | 0.086 | 0.1957 | 0.2138 | -0.0027 | 0.0234 | 0.0081 | 30.6 |
| 47 | 1e-06 | 0.648 | 0.125 | 730.6 | 0.102 | 0.1870 | 0.1116 | 0.0052 | 0.0391 | 0.0079 | 30.9 |
| 48 | 1e-06 | 0.750 | 0.125 | 590.0 | 0.023 | 0.1720 | 0.1602 | 0.0032 | 0.0156 | 0.0077 | 26.3 |
| 49 | 1e-06 | 0.703 | 0.250 | 679.0 | 0.078 | 0.1799 | 0.1742 | -0.0008 | 0.0469 | 0.0082 | 30.3 |
| 50 | 1e-06 | 0.648 | 0.344 | 738.6 | 0.062 | 0.1795 | 0.3321 | -0.0221 | 0.0391 | 0.0078 | 30.8 |
| 51 | 1e-06 | 0.695 | 0.250 | 662.9 | 0.062 | 0.1999 | 0.2747 | 0.0029 | 0.0469 | 0.0084 | 28.4 |
| 52 | 1e-06 | 0.711 | 0.188 | 738.2 | 0.078 | 0.1927 | 0.2511 | -0.0127 | 0.0234 | 0.0080 | 31.5 |
| 53 | 1e-06 | 0.609 | 0.250 | 740.4 | 0.047 | 0.1824 | 0.2436 | 0.0478 | 0.0312 | 0.0077 | 31.4 |
| 54 | 1e-06 | 0.656 | 0.188 | 757.5 | 0.133 | 0.1935 | 0.2232 | 0.0026 | 0.0312 | 0.0083 | 32.9 |
| 55 | 1e-06 | 0.633 | 0.344 | 666.2 | 0.062 | 0.1706 | 0.3841 | -0.0384 | 0.0391 | 0.0079 | 28.8 |
| 56 | 1e-06 | 0.711 | 0.219 | 594.5 | 0.039 | 0.1883 | 0.3156 | 0.0112 | 0.0469 | 0.0083 | 26.3 |
| 57 | 1e-06 | 0.742 | 0.219 | 599.3 | 0.031 | 0.1572 | 0.2931 | 0.0320 | 0.0703 | 0.0075 | 29.0 |
| 58 | 1e-06 | 0.531 | 0.156 | 745.5 | 0.109 | 0.1751 | 0.2857 | -0.0533 | 0.0156 | 0.0074 | 31.8 |
| 59 | 1e-06 | 0.719 | 0.219 | 663.0 | 0.047 | 0.1650 | 0.1709 | -0.0293 | 0.0391 | 0.0077 | 29.1 |
| 60 | 1e-06 | 0.789 | 0.250 | 521.1 | 0.016 | 0.1607 | 0.3168 | -0.0061 | 0.0391 | 0.0079 | 25.0 |
| 61 | 1e-06 | 0.516 | 0.250 | 868.3 | 0.117 | 0.1760 | 0.1970 | -0.0255 | 0.0312 | 0.0073 | 36.0 |
| 62 | 1e-06 | 0.680 | 0.250 | 638.3 | 0.047 | 0.1993 | 0.2272 | -0.0386 | 0.0469 | 0.0087 | 30.6 |
| 63 | 1e-06 | 0.711 | 0.219 | 600.8 | 0.055 | 0.1645 | 0.2922 | 0.0379 | 0.0234 | 0.0077 | 27.1 |
| 64 | 1e-06 | 0.727 | 0.344 | 719.6 | 0.094 | 0.1725 | 0.3461 | 0.1697 | 0.0547 | 0.0075 | 30.9 |
| 65 | 1e-06 | 0.602 | 0.250 | 646.7 | 0.039 | 0.1794 | 0.2382 | 0.0338 | 0.0312 | 0.0082 | 27.3 |
| 66 | 1e-06 | 0.711 | 0.062 | 777.2 | 0.094 | 0.2027 | 0.1663 | 0.0450 | 0.0156 | 0.0082 | 33.0 |
| 67 | 1e-06 | 0.500 | 0.406 | 757.7 | 0.078 | 0.1797 | 0.2798 | -0.0069 | 0.0312 | 0.0078 | 31.3 |
| 68 | 1e-06 | 0.672 | 0.250 | 700.8 | 0.055 | 0.1794 | 0.2160 | 0.0018 | 0.0000 | 0.0079 | 30.9 |
| 69 | 1e-06 | 0.695 | 0.219 | 850.4 | 0.109 | 0.1719 | 0.2229 | 0.0616 | 0.0547 | 0.0075 | 34.6 |
| 70 | 1e-06 | 0.711 | 0.156 | 567.3 | 0.039 | 0.1688 | 0.2507 | -0.0059 | 0.0312 | 0.0079 | 25.4 |
| 71 | 1e-06 | 0.641 | 0.188 | 735.0 | 0.117 | 0.1993 | 0.2795 | 0.0021 | 0.0156 | 0.0088 | 32.1 |
| 72 | 1e-06 | 0.805 | 0.281 | 659.4 | 0.078 | 0.1563 | 0.2650 | 0.0866 | 0.0469 | 0.0071 | 29.3 |
| 73 | 1e-06 | 0.688 | 0.188 | 648.8 | 0.109 | 0.1595 | 0.2280 | -0.0315 | 0.0312 | 0.0072 | 29.2 |
| 74 | 1e-06 | 0.539 | 0.250 | 896.9 | 0.102 | 0.2196 | 0.1318 | 0.0312 | 0.0156 | 0.0086 | 35.8 |
| 75 | 1e-06 | 0.703 | 0.219 | 774.6 | 0.102 | 0.1670 | 0.2943 | 0.0354 | 0.0703 | 0.0074 | 34.9 |
| 76 | 1e-06 | 0.672 | 0.125 | 762.5 | 0.117 | 0.1865 | 0.1529 | 0.0009 | 0.0156 | 0.0080 | 34.5 |
| 77 | 1e-06 | 0.734 | 0.250 | 660.5 | 0.039 | 0.1949 | 0.3190 | 0.0434 | 0.0234 | 0.0081 | 29.1 |
| 78 | 1e-06 | 0.664 | 0.156 | 616.6 | 0.062 | 0.1762 | 0.3304 | -0.0083 | 0.0625 | 0.0080 | 27.9 |
| 79 | 1e-06 | 0.617 | 0.156 | 780.2 | 0.086 | 0.1903 | 0.2146 | 0.0036 | 0.0625 | 0.0084 | 32.3 |
| 80 | 1e-06 | 0.711 | 0.250 | 593.8 | 0.039 | 0.1832 | 0.3271 | 0.0004 | 0.0078 | 0.0079 | 26.7 |
| 81 | 1e-06 | 0.695 | 0.344 | 642.7 | 0.062 | 0.1870 | 0.3301 | 0.0934 | 0.0312 | 0.0083 | 28.7 |
| 82 | 1e-06 | 0.758 | 0.156 | 493.0 | 0.000 | 0.1554 | 0.2573 | -0.0057 | 0.0312 | 0.0076 | 22.2 |
| 83 | 1e-06 | 0.758 | 0.219 | 601.2 | 0.070 | 0.1550 | 0.1547 | -0.0059 | 0.0312 | 0.0074 | 28.2 |
| 84 | 1e-06 | 0.766 | 0.156 | 612.4 | 0.039 | 0.1679 | 0.2016 | -0.0349 | 0.0312 | 0.0073 | 27.7 |
| 85 | 1e-06 | 0.711 | 0.156 | 781.6 | 0.109 | 0.1658 | 0.1628 | 0.0073 | 0.0312 | 0.0072 | 33.0 |
| 86 | 1e-06 | 0.539 | 0.125 | 821.3 | 0.172 | 0.1833 | 0.1211 | 0.0111 | 0.0391 | 0.0077 | 35.3 |
| 87 | 1e-06 | 0.578 | 0.250 | 800.6 | 0.055 | 0.2027 | 0.2283 | -0.0038 | 0.0234 | 0.0086 | 32.9 |
| 88 | 1e-06 | 0.820 | 0.219 | 573.0 | 0.031 | 0.1693 | 0.2594 | -0.0076 | 0.0156 | 0.0080 | 26.0 |
| 89 | 1e-06 | 0.672 | 0.250 | 691.0 | 0.078 | 0.1721 | 0.2178 | 0.0199 | 0.0547 | 0.0078 | 29.5 |
| 90 | 1e-06 | 0.562 | 0.156 | 714.9 | 0.102 | 0.1903 | 0.1460 | -0.0027 | 0.0234 | 0.0081 | 30.5 |
| 91 | 1e-06 | 0.617 | 0.250 | 602.8 | 0.031 | 0.1729 | 0.2453 | 0.0037 | 0.0312 | 0.0078 | 26.8 |
| 92 | 1e-06 | 0.680 | 0.344 | 742.7 | 0.055 | 0.1828 | 0.2699 | -0.0136 | 0.0078 | 0.0080 | 31.3 |
| 93 | 1e-06 | 0.805 | 0.188 | 674.2 | 0.047 | 0.1672 | 0.2736 | -0.0219 | 0.0078 | 0.0075 | 29.0 |
| 94 | 1e-06 | 0.820 | 0.125 | 553.4 | 0.023 | 0.1582 | 0.2517 | 0.0025 | 0.0078 | 0.0074 | 25.0 |
| 95 | 1e-06 | 0.688 | 0.156 | 531.2 | 0.070 | 0.1476 | 0.3666 | 0.0983 | 0.0312 | 0.0072 | 26.6 |
| 96 | 1e-06 | 0.586 | 0.188 | 688.3 | 0.078 | 0.1613 | 0.2181 | -0.0041 | 0.0312 | 0.0074 | 30.7 |

汇总（第 1–8 步均值 → 第 89–96 步均值）：

| 指标 | 第 1–8 步 | 第 89–96 步 |
|---|---:|---:|
| 平均奖励 | 0.639 | 0.679 |
| 平均长度（token） | 679.8 | 649.8 |
| 熵 | 0.1698 | 0.1691 |
| IS 修改比例 | 0.0332 | 0.0244 |
| 有对有错占比 | 0.219 | 0.207 |
| 截断占比 | 0.071 | 0.061 |
| grad norm | 0.2407 | 0.2486 |

按遍看（每遍 32 步，同一批 1,024 道题）：

| 遍 | 步 | 平均奖励 | 平均长度 | 熵 | IS 修改比例 |
|---|---|---:|---:|---:|---:|
| 第 1 遍 | 1–32 | 0.660 | 674.6 | 0.1693 | 0.0300 |
| 第 2 遍 | 33–64 | 0.667 | 683.2 | 0.1760 | 0.0359 |
| 第 3 遍 | 65–96 | 0.679 | 686.0 | 0.1767 | 0.0295 |

每步是不同的 32 道题，题目难度本身会让这些数上下跳。

参数变化（第 96 步 − 初始）：`model.layers.0.self_attn.q_proj.weight` 差的范数 / 初始范数 = 2.65e-04；`model.layers.14.mlp.down_proj.weight` 差的范数 / 初始范数 = 3.09e-04；`model.layers.27.self_attn.o_proj.weight` 差的范数 / 初始范数 = 2.86e-04；全部参数差的范数 0.3725。

### 开发集（80 道 × 4 = 每个种子 320 个回答，3 个种子合起来 960）

| 模型 | 种子 | 正确率 | 可解析率（correct + wrong） | 截断率 | 平均长度（token） | error | multi_value / hedged |
|---|---|---|---|---|---:|---:|---|
| 初始模型 | 20261220 | 180 / 320 = 56.2% | 278 / 320 = 86.9% | 40 / 320 = 12.5% | 790.9 | 0 | 1 / 1 |
| 初始模型 | 20261221 | 181 / 320 = 56.6% | 281 / 320 = 87.8% | 33 / 320 = 10.3% | 769.9 | 0 | 4 / 1 |
| 初始模型 | 20261222 | 184 / 320 = 57.5% | 278 / 320 = 86.9% | 41 / 320 = 12.8% | 782.4 | 0 | 1 / 0 |
| 初始模型 | 3 个合起来 | 545 / 960 = 56.8% | 837 / 960 = 87.2% | 114 / 960 = 11.9% | 781.1 | 0 | 6 / 2 |
| 第 96 步 | 20261220 | 178 / 320 = 55.6% | 277 / 320 = 86.6% | 38 / 320 = 11.9% | 792.6 | 0 | 5 / 0 |
| 第 96 步 | 20261221 | 181 / 320 = 56.6% | 276 / 320 = 86.2% | 42 / 320 = 13.1% | 781.8 | 0 | 2 / 0 |
| 第 96 步 | 20261222 | 185 / 320 = 57.8% | 280 / 320 = 87.5% | 38 / 320 = 11.9% | 800.1 | 0 | 0 / 2 |
| 第 96 步 | 3 个合起来 | 544 / 960 = 56.7% | 833 / 960 = 86.8% | 118 / 960 = 12.3% | 791.5 | 0 | 7 / 2 |

### 训练题（128 道 × 4 = 每个种子 512 个回答，3 个种子合起来 1,536）

| 模型 | 种子 | 正确率 | 可解析率（correct + wrong） | 截断率 | 平均长度（token） | error | multi_value / hedged |
|---|---|---|---|---|---:|---:|---|
| 初始模型 | 20261220 | 346 / 512 = 67.6% | 477 / 512 = 93.2% | 35 / 512 = 6.8% | 636.8 | 0 | 0 / 0 |
| 初始模型 | 20261221 | 336 / 512 = 65.6% | 473 / 512 = 92.4% | 39 / 512 = 7.6% | 636.2 | 0 | 0 / 0 |
| 初始模型 | 20261222 | 342 / 512 = 66.8% | 482 / 512 = 94.1% | 30 / 512 = 5.9% | 633.7 | 0 | 0 / 0 |
| 初始模型 | 3 个合起来 | 1,024 / 1,536 = 66.7% | 1,432 / 1,536 = 93.2% | 104 / 1,536 = 6.8% | 635.5 | 0 | 0 / 0 |
| 第 96 步 | 20261220 | 348 / 512 = 68.0% | 474 / 512 = 92.6% | 38 / 512 = 7.4% | 670.1 | 0 | 0 / 0 |
| 第 96 步 | 20261221 | 345 / 512 = 67.4% | 468 / 512 = 91.4% | 43 / 512 = 8.4% | 674.9 | 0 | 1 / 0 |
| 第 96 步 | 20261222 | 341 / 512 = 66.6% | 473 / 512 = 92.4% | 39 / 512 = 7.6% | 676.1 | 0 | 0 / 0 |
| 第 96 步 | 3 个合起来 | 1,034 / 1,536 = 67.3% | 1,415 / 1,536 = 92.1% | 120 / 1,536 = 7.8% | 673.7 | 0 | 1 / 0 |

复现核对：初始模型、种子 20261220 的开发集答对 180 / 320，学习率试跑同一设置是 180 / 320；320 个回答里逐字相同的 320 个。

### 按题配对（第 96 步 − 初始；每题 3 个种子 × 4 = 12 次里答对几次）

| 题 | 题数 | 差的均值（次 / 12） | 标准误（按题） | 聚类标准误（按题组） | 折合正确率（百分点） | 变好 / 变差 / 不变（题） |
|---|---:|---:|---:|---:|---:|---|
| 开发集 | 80 | -0.013 | 0.147 | 0.152（40 个题组） | -0.1 | 14 / 14 / 52 |
| 训练题 | 128 | +0.078 | 0.102 | —（128 个题组，各一道，同按题） | +0.7 | 15 / 15 / 98 |

### 按事先定的规则判定

| 条件 | 满足？ | 数 |
|---|---|---|
| ① 没有 NaN / inf | 是 | loss、grad norm 全部有限：是（96 步） |
| ② grad norm ≤ 前 4 步中位数 × 10 | 是 | grad norm 最大 0.5090，前 4 步中位数 0.2960，1.72 倍（上限 10 倍） |
| ③ 平均长度变化 ≤ 50% | 是 | 平均长度相对第 1 步（648.4）最大变化 38.8%，在第 24 步（上限 50%） |
| ④ 开发集可解析率掉 < 5 个点 | 是 | 开发集可解析率 初始 87.2% → 第 96 步 86.8%（第 96 步 − 初始 = -0.4 个点；要求掉得 < 5 个点） |
| ⑤ 开发集截断率高 < 5 个点 | 是 | 开发集截断率 初始 11.9% → 第 96 步 12.3%（第 96 步 − 初始 = +0.4 个点；要求高得 < 5 个点） |
| 开发集涨：均值 > 2 × 聚类标准误 | 否 | -0.013 vs 2 × 0.152 = 0.305 |
| 训练题涨：均值 > 2 × 标准误 | 否 | +0.078 vs 2 × 0.102 = 0.204 |

**落在这一行：稳定，两边都不涨 → 下一步（用户定）：转向按通过率分层，提高训练信号密度。**

### 用时和费用

各段相加的 GPU 墙钟 3,513 秒 = 0.98 小时，按 5.59 元 / 小时约 5.45 元（2.5 小时预算内）。拷回的 `run_diag96.log` 停在 DONE 那行；之后的 PULL_WAIT、SHUTDOWN 两行是 Mac 写 PULLED 之后实例上才写的，没拷回，关机由 Mac 端确认（ssh 连不上），见 docs/PROJECT_STATE.md。

| 段 | 开始 | 结束 | 秒 | 退出码 |
|---|---|---|---:|---:|
| eval_init_s20261220 | 2026-12-22 00:17:35 | 2026-12-22 00:19:03 | 88 | 0 |
| eval_init_s20261221 | 2026-12-22 00:19:03 | 2026-12-22 00:20:30 | 87 | 0 |
| eval_init_s20261222 | 2026-12-22 00:20:30 | 2026-12-22 00:21:56 | 86 | 0 |
| train96 | 2026-12-22 00:21:56 | 2026-12-22 01:10:48 | 2932 | 0 |
| eval_96_s20261220 | 2026-12-22 01:10:48 | 2026-12-22 01:13:03 | 135 | 0 |
| eval_96_s20261221 | 2026-12-22 01:13:03 | 2026-12-22 01:14:36 | 93 | 0 |
| eval_96_s20261222 | 2026-12-22 01:14:36 | 2026-12-22 01:16:08 | 92 | 0 |

- 日志：`START 2026-12-22 00:17:35`
- 日志：`WATCHDOG_STARTED pid=33057 seconds=12600`
- 日志：`DELETED /root/autodl-tmp/step3/diag96/train96/final`
- 日志：`STATUS ok`
- 日志：`DONE 2026-12-22 01:16:09 total_seconds=3514`
- 权重处理记录（`deleted_weights.txt`）：2026-12-22 01:16:08 6893772410	/root/autodl-tmp/step3/diag96/train96/final

### 局限

- 只有一个训练种子（Trainer seed 20261222、vLLM 引擎 seed 0），没法分开「训练本身的随机性」和「配置的效果」。
- 3 遍里同一道训练题会见 3 次；训练题那张表测的是「训练过的题」，不代表没见过的题。
- 开发集只有 80 道（40 个题组），聚类标准误按 40 个题组算；评测的 3 个种子只覆盖采样的随机性。
- 96 步是唯一观察点，没有中间步的评测，看不出变化发生在哪一段。
- verifier 还有 7b 的已知漏洞（boxed 里写「cannot be determined … only if …」仍可能判对），训练奖励和评测都用同一份，两个模型受同样影响。

## 九、verifier 7b 新规则的重判，和 96 步训练回答的只读复算（12-22）

### 9.1 7b 新规则重判

规则见 `scripts/aplus/verifier.py` 文件开头 4c 和 docs/PROJECT_STATE.md 决定 19（用户 12-22 定）。脚本 `scripts/aplus/regrade_7b.py`（Claude Code 写），不调 API、不用 GPU、不重新采样。

- 新版 verifier sha256 `3b5c5c49e5fe8004c8df354d2960728aa48b24656eb5e218624b60d281881c23`；旧版 `592ffbd2eae0872750acbdba13db93b23f0a635a43e9bbba2e779bf607f0c107`（本地备份 `data/aplus/step3_evidence/verifier_strict_v2.py`）。
- 用例 `tests/test_verifier.py`：102 条全部一致。原来 89 条里只有 T20、T21 的预期改了（用户改规则），其余 87 条没动；新加 V01–V13。
改了预期的 2 条和新加的 13 条：

| 编号 | 类别 | 标准答案 | 回答 | finish_reason | 人工预期 | 实际结果 | 一致 | 谁定预期 |
|---|---|---|---|---|---|---|---|---|
| T20 | 7b approx.（12-22 用户改规则，原预期 1 correct） | `5` | `\boxed{\text{approx. } 5}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 approx. | 是 | 用户 12-22 定 |
| T21 | 7b only if（12-22 用户改规则，原预期 1 correct） | `7` | `\boxed{\text{It is }7\text{ mph only if equal times}}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 only if | 是 | 用户 12-22 定 |
| V01 | 7b 拒答词：pid 553778 原文 | `50` | `\boxed{\text{Cannot be determined uniquely as stated; requi…` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 cannot+only if | 是 | 用户 12-22 定 |
| V02 | 7b 拒答词：pid 549663 原文 | `133` | `\boxed{\text{No solution under the literal wording; }133\te…` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 no solution | 是 | 用户 12-22 定 |
| V03 | 7b 拒答词：pid 554395 原文 | `7` | `\boxed{\text{Running speed cannot be uniquely determined; e…` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 cannot+only if | 是 | 用户 12-22 定 |
| V04 | 7b 拒答词：没有数 | `3` | `\boxed{\text{No solution exists under the given conditions}}` | stop | 0 hedged side_match=False | 0 hedged side_match=False 限定词 no solution | 是 | 用户 12-22 定 |
| V05 | 7b 拒答词：no such | `5000` | `\boxed{\text{No such capacity exists}}` | stop | 0 hedged side_match=False | 0 hedged side_match=False 限定词 no such | 是 | 用户 12-22 定 |
| V06 | 7b 拒答词 + 猜的值 | `5` | `\boxed{\text{The answer is not uniquely determined, but lik…` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 not uniquely determined | 是 | 用户 12-22 定 |
| V07 | 7b 拒答词 + 猜的值 | `5` | `\boxed{\text{Insufficient information; }5\text{ is a guess}}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 insufficient | 是 | 用户 12-22 定 |
| V08 | 7b 限定词和数之间隔货币符号 | `5` | `\boxed{\text{about } \$5}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 about | 是 | 用户 12-22 定 |
| V09 | 7b 限定词后面是 \frac | `0.5` | `\boxed{\text{at least } \frac{1}{2}}` | stop | 0 hedged side_match=True | 0 hedged side_match=True 限定词 at least | 是 | 用户 12-22 定 |
| V10 | 7b 反例：more than 后面不是数 | `12` | `\boxed{12 \text{ more than before}}` | stop | 1 correct | 1 correct | 是 | 用户 12-22 定 |
| V11 | 7b 反例：under 后面不是数 | `20` | `\boxed{20 \text{ years under the plan}}` | stop | 1 correct | 1 correct | 是 | 用户 12-22 定 |
| V12 | 7b 反例：over 后面不是数 | `5` | `\boxed{5 \text{ hours over the week}}` | stop | 1 correct | 1 correct | 是 | 用户 12-22 定 |
| V13 | 7b 已知代价：限定词写在数后面 | `15` | `\boxed{15 \text{ at most}}` | stop | 1 correct | 1 correct | 是 | 用户 12-22 定 |

- 每条回答用新旧两版各判一次，「变了」是新版和旧版重跑比；旧版重跑再和当时记录的判定比，两者都一致才能把变化归到规则上。

| 批次 | 回答数 | status 变了 | 分数变了 | 旧版重跑和当时记录一致 |
|---|---:|---:|---:|---|
| 审查试跑 | 180 | 14 | 1 | 180 / 180 |
| 预采样 | 1,600 | 0 | 0 | 1,600 / 1,600 |
| 学习率试跑·训练 | 12,288 | 35 | 0 | 12,288 / 12,288 |
| 学习率试跑·开发集 | 1,280 | 4 | 2 | 1,280 / 1,280 |
| 诊断试跑·训练 | 12,288 | 19 | 0 | 12,288 / 12,288 |
| 诊断试跑·开发集 | 1,920 | 5 | 4 | 1,920 / 1,920 |
| 诊断试跑·训练题 | 3,072 | 0 | 0 | 3,072 / 3,072 |
| **合计** | 32,628 | 77 | 7 | 32,628 / 32,628 |

手上还有的其他回答（指令没列，一起判了）：

| 批次 | 回答数 | status 变了 | 分数变了 | 旧版重跑和当时记录一致 |
|---|---:|---:|---:|---|
| 新实例核对 | 1,792 | 7 | 2 | 1,792 / 1,792 |
| 冒烟测试 | 1,088 | 11 | 1 | 1,088 / 1,088 |
| pilot_run1 | 1,024 | 0 | 0 | 1,024 / 1,024 |
| error_test1 | 128 | 0 | 0 | 127 / 128 |

verifier 判不出（error）：新版 0 条、旧版 0 条。只有 side_match 变、status 没变的：0 条。

**分数变了的逐条（10 条）：**

| 批次 | 文件 / 模型 | 步 | pid | 标准答案 | 最后一个 boxed | 旧 | 新 | 命中的词 |
|---|---|---|---|---|---|---|---|---|
| 审查试跑 | deepseek-flash |  | 553778 | `50` | `\text{Cannot be determined uniquely as stated; requires a dollar–rupee conversion. It would be }50\text{ ps only if “\$” was intended to mean rupees.}` | correct（1） | hedged（0），side_match True | cannot+only if |
| 学习率试跑·开发集 | lrpilot/eval_init/completions.jsonl |  | 606284 | `8` | `\text{Draw 8 cards, at least one of which is even.}` | hedged（0），side_match True | correct（1） | — |
| 学习率试跑·开发集 | lrpilot/eval_lr1e-6/completions.jsonl |  | 606284 | `8` | `\text{To ensure that the product is even, 8 cards must be drawn, and it is guaranteed that at least one of them is even.}` | hedged（0），side_match True | correct（1） | — |
| 诊断试跑·开发集 | diag96/eval_init_s20261220/completions.jsonl |  | 606284 | `8` | `\text{Draw 8 cards, at least one of which is even.}` | hedged（0），side_match True | correct（1） | — |
| 诊断试跑·开发集 | diag96/eval_init_s20261221/completions.jsonl |  | 549271 | `9` | `\text{The cards are drawn such that at least one even number is included among the 9 drawn.}` | hedged（0），side_match True | correct（1） | — |
| 诊断试跑·开发集 | diag96/eval_96_s20261222/completions.jsonl |  | 606284 | `8` | `\text{Drawing 8 cards guarantees at least one even number, so the product is even.}` | hedged（0），side_match True | correct（1） | — |
| 诊断试跑·开发集 | diag96/eval_96_s20261222/completions.jsonl |  | 549271 | `9` | `\text{We must draw 9 cards, and at least one of them is even to ensure that the product is even.}` | hedged（0），side_match True | correct（1） | — |
| 其他·冒烟测试 | diag96_smoke/smoke96/C/completions.jsonl |  | 606284 | `8` | `\text{Draw 8 cards, at least one of which is even.}` | hedged（0），side_match True | correct（1） | — |
| 其他·新实例核对 | newinst_check/newinst_check/E/completions.jsonl |  | 606284 | `8` | `\text{Draw 8 cards, at least one of which is even.}` | hedged（0），side_match True | correct（1） | — |
| 其他·新实例核对 | newinst_check/newinst_check/E2/completions.jsonl |  | 606284 | `8` | `\text{Draw 8 cards, at least one of which is even.}` | hedged（0），side_match True | correct（1） | — |

status 变了、分数没变的（85 条，分数都是 0），按「旧 → 新」数：hedged → multi_value：1 条；hedged → wrong：1 条；multi_value → hedged：2 条；unparsable → hedged：1 条；wrong → hedged：80 条。逐条在 `data/aplus/step3_evidence/regrade_7b/status_changes.csv`（本地）。

**诊断试跑和学习率试跑评测的正确率，旧版 → 新版：**

| 评测 | 模型 | 旧 verifier | 新 verifier |
|---|---|---|---|
| 诊断试跑·开发集 | 初始模型 | 545 / 960 = 56.8% | 547 / 960 = 57.0% |
| 诊断试跑·开发集 | 第 96 步 | 544 / 960 = 56.7% | 546 / 960 = 56.9% |
| 诊断试跑·训练题 | 初始模型 | 1024 / 1536 = 66.7% | 1024 / 1536 = 66.7% |
| 诊断试跑·训练题 | 第 96 步 | 1034 / 1536 = 67.3% | 1034 / 1536 = 67.3% |
| 学习率试跑·开发集 | 初始模型 | 180 / 320 = 56.2% | 181 / 320 = 56.6% |
| 学习率试跑·开发集 | 1e-6 | 174 / 320 = 54.4% | 175 / 320 = 54.7% |
| 学习率试跑·开发集 | 3e-6 | 181 / 320 = 56.6% | 181 / 320 = 56.6% |
| 学习率试跑·开发集 | 1e-5 | 155 / 320 = 48.4% | 155 / 320 = 48.4% |

诊断试跑开发集按题配对（第 96 步 − 初始，次 / 12）和可解析率（初始 → 第 96 步）：旧版 配对差 -0.0125（聚类标准误 0.152），可解析率 87.2% → 86.8%；新版 配对差 -0.0125（聚类标准误 0.152），可解析率 87.4% → 87.0%。

预注册的判定（第八部分）仍以旧 verifier `592ffbd2…` 为准，不改。

- 起点模型 B 的预采样：可解析率（correct + wrong）743 / 800 = 92.9% → 743 / 800 = 92.9%；有对有错的题 55 / 200 = 27.5% → 55 / 200 = 27.5%。
- 审查试跑和标准答案的一致数（审查口径，分母 60）：hy4 45 → 45；kimi-k3.1-pro 48 → 48；deepseek-flash 46 → 46。

**标准答案里新加的词出现几次**（approx / approx. 不看位置，加上全部拒答词、条件词；只数个数）：

| 范围 | 标准答案数 | 命中 |
|---|---:|---:|
| 训练侧候选（合格题对里出现过的题） | 24,792 | 0 |
| 开发题组（合格题对里出现过的题） | 171 | 0 |
| 测试题组（合格题对里出现过的题） | 808 | 0 |
| 开发锁定清单（40 对，两边都算） | 80 | 0 |
| 测试锁定清单（200 对，两边都算） | 400 | 0 |

规则没覆盖的写法：限定词后面是 `\tfrac` 或 `\cfrac`（用户列的是 `\frac`、`\dfrac`、`\sqrt`，照字面实现），这 36,660 条回答的最后一个 boxed 里出现 0 次。

### 9.2 96 步训练回答的只读复算（探索性，事后加的）

**这一节是看过第八部分的结果之后才加的探索性分析，没有预注册，不改变第八部分的判定。** 脚本 `scripts/aplus/diag96_passes.py`（Claude Code 写），只读训练时存下的 12,288 个回答；分数是当时的训练奖励（verifier `592ffbd2…`），新 verifier 在这一批上分数变了 0 条，两版结果相同。

**1. 三遍是不是同一批题：** 是。第 1–32、33–64、65–96 步各把 `lrpilot_1024.csv` 的 1,024 道过了一遍，每遍每道恰好一次（4 个回答在同一步）。

**2. 按遍：**

| 遍（步） | 平均奖励 | 全对（4 / 4） | 全错（0 / 4） | 有对有错 | 截断率 | 平均长度 | 生成 token |
|---|---:|---:|---:|---:|---:|---:|---:|
| 第 1 遍（1–32） | 0.6597 | 553（54.0%） | 241（23.5%） | 230（22.5%） | 7.0% | 674.6 | 2,763,134 |
| 第 2 遍（33–64） | 0.6672 | 566（55.3%） | 227（22.2%） | 231（22.6%） | 7.0% | 683.2 | 2,798,531 |
| 第 3 遍（65–96） | 0.6787 | 583（56.9%） | 227（22.2%） | 214（20.9%） | 7.2% | 686.0 | 2,809,953 |
| 合计 | 0.6685 | | | | 7.1% | 681.3 | 8,371,618 |

分母：平均奖励、截断率、平均长度是每遍 4,096 个回答；全对、全错、有对有错是每遍 1,024 道题。截断记 0 分，所以全错里含截断。

**3. 同一道题配对（第 3 遍答对次数 − 第 1 遍答对次数，各 4 次）：**

| 题数 | 差的均值（次 / 4） | 标准误（按 1,024 道） | 折合百分点（± 标准误） | 变好 / 变差 / 不变 |
|---:|---:|---:|---:|---|
| 1,024 | +0.0762 | 0.0208 | +1.90 ± 0.52 | 148 / 97 / 779 |

第 1 遍采样时权重也在变（第 1 步是初始权重，第 32 步已经更新了 31 次），所以第 1 遍不等于初始模型，这个差也不是「训练后 − 训练前」。第八部分的训练题评测（128 道、每题 12 次、初始权重和第 96 步权重直接比）才是训练前后的对比。

**4. 转移表：第 1 遍答对几次的题，后面两遍还有没有对有错（用来定预采样 4 次够不够、怎么分层）：**

| 第 1 遍答对 | 题数 | 第 2 遍有对有错 | 第 3 遍有对有错 | 第 2、3 遍至少一遍有对有错 | 第 3 遍全错 / 全对 |
|---:|---:|---:|---:|---:|---:|
| 0 | 241 | 36（14.9%） | 35（14.5%） | 52（21.6%） | 205 / 1 |
| 1 | 67 | 49（73.1%） | 49（73.1%） | 56（83.6%） | 18 / 0 |
| 2 | 66 | 45（68.2%） | 42（63.6%） | 55（83.3%） | 4 / 20 |
| 3 | 97 | 48（49.5%） | 43（44.3%） | 63（64.9%） | 0 / 54 |
| 4 | 553 | 53（9.6%） | 45（8.1%） | 79（14.3%） | 0 / 508 |
| 1–3 小计 | 230 | 142（61.7%） | 134（58.3%） | 174（75.7%） | 22 / 74 |
| 合计 | 1,024 | 231（22.6%） | 214（20.9%） | 305（29.8%） | 227 / 583 |

括号里的占比以这一行的题数为分母。三遍的权重不同，所以这张表里混着「4 次采样的随机性」和「权重变化」，分不开。

**5. 按来源：**

| 来源 | 题数 | 12 次全对 | 12 次全错 | 12 次里有对有错 | 单遍 4 次：全对 / 全错 / 有对有错（三遍合计，分母 = 题数 × 3） | 截断率（分母 = 题数 × 12） |
|---|---:|---:|---:|---:|---|---|
| orca_math | 530 | 292（55.1%） | 46（8.7%） | 192（36.2%） | 65.6% / 11.2% / 23.2% | 39 / 6,360 = 0.6% |
| synthetic_math | 441 | 173（39.2%） | 125（28.3%） | 143（32.4%） | 46.9% / 33.2% / 19.9% | 701 / 5,292 = 13.2% |
| olympiads | 35 | 1（2.9%） | 15（42.9%） | 19（54.3%） | 5.7% / 62.9% / 31.4% | 117 / 420 = 27.9% |
| cn_k12 | 14 | 8（57.1%） | 0（0.0%） | 6（42.9%） | 76.2% / 2.4% / 21.4% | 3 / 168 = 1.8% |
| amc_aime | 2 | 0（0.0%） | 1（50.0%） | 1（50.0%） | 0.0% / 83.3% / 16.7% | 0 / 24 = 0.0% |
| aops_forum | 2 | 0（0.0%） | 2（100.0%） | 0（0.0%） | 0.0% / 100.0% / 0.0% | 9 / 24 = 37.5% |
| 合计 | 1,024 | 474（46.3%） | 189（18.5%） | 361（35.3%） | 55.4% / 22.6% / 22.0% | 869 / 12,288 = 7.1% |

题数很少的来源占比不稳：cn_k12（14 道）、amc_aime（2 道）、aops_forum（2 道）。

**6. 参数相对变化（最终权重 − 初始权重）：**

| 训练 | 步数 | 学习率调度 | 学习率累加（逐步相加） | 第 0 层 q_proj | 第 14 层 down_proj | 第 27 层 o_proj | 全部参数差的范数 |
|---|---:|---|---:|---:|---:|---:|---:|
| 诊断试跑 1e-6 | 96 | constant | 9.60e-05 | 2.65e-04 | 3.09e-04 | 2.86e-04 | 0.3725 |
| 学习率试跑 1e-6 | 32 | linear | 1.65e-05 | 1.19e-04 | 1.31e-04 | 1.23e-04 | 0.1587 |
| 学习率试跑 3e-6 | 32 | linear | 4.95e-05 | 3.65e-04 | 3.98e-04 | 3.62e-04 | 0.4799 |
| 学习率试跑 1e-5 | 32 | linear | 1.65e-04 | 1.19e-03 | 1.31e-03 | 1.22e-03 | 1.5856 |

三层的数是「差的范数 / 初始范数」；全部参数只存了差的范数，没存初始范数，所以没有整体的相对值。学习率试跑用的是默认 linear 调度（逐步降到 0），诊断试跑是常数，所以同样 1e-6 的两次，每步的平均学习率也不同。

## 十、按通过率分层的 96 步试跑（strat96，12-22 晚；规则用户 12-22 定）

代码由 Claude Code 写：`scripts/aplus/strat96_candidates.py`（候选题对）、`scripts/aplus/presample.py`（预采样，加了种子和题数两个选项）、`scripts/aplus/remote/strat96_select.py`（分档、疑似清单、选题单）、`scripts/aplus/remote/grpo_run.py`（训练，没改）、`scripts/aplus/remote/lr_eval.py`（评测，加了 `--no_dev`）、`scripts/aplus/remote/run_strat96.sh`（实例上的总脚本）、`scripts/aplus/strat96_report.py`（本节）。**设置和判定规则在任何 GPU 任务之前原样写进 docs/PROJECT_STATE.md 决定 20 和 strat96_report.py 文件开头，本地提交 `a7c243a`（预注册），跑完没改。** 判分用 verifier `3b5c5c49e5fe8004c8df354d2960728aa48b24656eb5e218624b60d281881c23`（7b 新规则）。没碰测试集。

运行结果：DONE 里的状态 `ok`（2026-12-22 20:34:40）。

### 10.1 预采样

候选 24,703 道 / 5,307 个题组；抽得出一对的题组 5,305 个（10,610 道），抽不出的 2 个：500473、505039（它们唯一的合格对里有一道是去掉的 623492 或 583019）。初始权重每题 4 次，种子 20261226，共 42,440 个回答、28,683,512 个生成 token，生成用时 2,733 秒（10,494 token / 秒）。

回答的判定（分母 42,440）：correct 27,373（64.5%）、wrong 11,809（27.8%）、unparsable 11（0.0%）、multi_value 150（0.4%）、hedged 37（0.1%）、no_boxed 5（0.0%）、truncated 3,055（7.2%）、error 0（0.0%）。

三档（k = 4 次里答对几次；截断算没答对）。来源按题对分：两道都是 orca_math、两道都是 synthetic_math、其他组合。

| 题对来源 | 哪一道 | 题数 | 全错（k = 0） | 中间（k = 1–3） | 全对（k = 4） | 有 error | 疑似错题 | 平均长度（token） | 截断率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部 | j | 5,305 | 1,347（25.4%） | 1,214（22.9%） | 2,744（51.7%） | 0 | 528（10.0%） | 672.9 | 7.1% |
| 全部 | i | 5,305 | 1,329（25.1%） | 1,206（22.7%） | 2,770（52.2%） | 0 | 485（9.1%） | 678.8 | 7.3% |
| 全部 | 合计 | 10,610 | 2,676（25.2%） | 2,420（22.8%） | 5,514（52.0%） | 0 | 1,013（9.5%） | 675.9 | 7.2% |
| orca_math | j | 2,664 | 395（14.8%） | 637（23.9%） | 1,632（61.3%） | 0 | 236（8.9%） | 460.5 | 0.8% |
| orca_math | i | 2,664 | 373（14.0%） | 646（24.2%） | 1,645（61.7%） | 0 | 209（7.8%） | 465.4 | 0.9% |
| orca_math | 合计 | 5,328 | 768（14.4%） | 1,283（24.1%） | 3,277（61.5%） | 0 | 445（8.4%） | 462.9 | 0.9% |
| synthetic_math | j | 2,340 | 791（33.8%） | 497（21.2%） | 1,052（45.0%） | 0 | 278（11.9%） | 833.0 | 11.3% |
| synthetic_math | i | 2,340 | 794（33.9%） | 487（20.8%） | 1,059（45.3%） | 0 | 256（10.9%） | 843.8 | 12.0% |
| synthetic_math | 合计 | 4,680 | 1,585（33.9%） | 984（21.0%） | 2,111（45.1%） | 0 | 534（11.4%） | 838.4 | 11.6% |
| 其他 | j | 301 | 161（53.5%） | 80（26.6%） | 60（19.9%） | 0 | 14（4.7%） | 1308.5 | 29.7% |
| 其他 | i | 301 | 162（53.8%） | 73（24.3%） | 66（21.9%） | 0 | 20（6.6%） | 1284.7 | 27.2% |
| 其他 | 合计 | 602 | 323（53.7%） | 153（25.4%） | 126（20.9%） | 0 | 34（5.6%） | 1296.6 | 28.4% |

j 是被去重删掉的那道，i 是触发它的保留题。k 的分布：k = 0：2,676、k = 1：623、k = 2：697、k = 3：1,100、k = 4：5,514。

### 10.2 疑似错题（只列清单，不下结论）

规则：k = 0，并且 4 个回答里至少 3 个解析出互相相等、但不等于标准答案的值。模型也可能稳定地做错，所以这只是疑似；没有调 API 复核。

| 题对来源 | 题对数 | 只有 j 命中 | 只有 i 命中 | 两边都命中 | 都没命中 |
|---|---:|---:|---:|---:|---:|
| 全部 | 5,305 | 348（6.6%） | 305（5.7%） | 180（3.4%） | 4,472（84.3%） |
| orca_math | 2,664 | 155（5.8%） | 128（4.8%） | 81（3.0%） | 2,300（86.3%） |
| synthetic_math | 2,340 | 187（8.0%） | 165（7.1%） | 91（3.9%） | 1,897（81.1%） |
| 其他 | 301 | 6（2.0%） | 12（4.0%） | 8（2.7%） | 275（91.4%） |

清单共 1013 道，在 `data/aplus/step3_evidence/strat96/select/suspect_gold.csv`（仅本地，不提交）。今晚的训练题单去掉了命中的题，候选池没删。比较两个回答是否相等时出错 0 次（出错当不相等）。

### 10.3 分层训练题单

每个题组从那一对里随机取一道（种子 20261227）：5,125 个题组取到了题，其中 341 个因为疑似错题或 error 换成了另一道；两道都不行、跳过的 180 个。这个池子里三档的道数：全错（k = 0） 895、中间（k = 1–3） 1,342、全对（k = 4） 2,888。

| | strat96 题单 | lrpilot_1024（diag96 用的） |
|---|---:|---:|
| 题数 / 题组数 | 1,024 / 1,024 | 1,024 / 1,024 |
| 中间（k = 1–3） | 819（80.0%） | 230（22.5%）（按训练第 1 遍的 4 次分，不是预采样） |
| 全对（k = 4） | 157（15.3%） | 553（54.0%）（按训练第 1 遍的 4 次分，不是预采样） |
| 全错（k = 0） | 48（4.7%） | 241（23.5%）（按训练第 1 遍的 4 次分，不是预采样） |
| 来源 orca_math | 530（51.8%） | 530（51.8%） |
| 来源 synthetic_math | 442（43.2%） | 441（43.1%） |
| 来源 olympiads | 37（3.6%） | 35（3.4%） |
| 来源 cn_k12 | 13（1.3%） | 14（1.4%） |
| 来源 amc_aime | 1（0.1%） | 2（0.2%） |
| 来源 aops_forum | 1（0.1%） | 2（0.2%） |
| role = j / i / j+i | 508 / 516 / 0 | 584 / 440 / 0 |

题长（题面字符数）：

| 题单 | 均值 | 最小 | 25% | 中位数 | 75% | 90% | 最大 |
|---|---:|---:|---:|---:|---:|---:|---:|
| strat96 | 197 | 29 | 128 | 180 | 244 | 310 | 1206 |
| lrpilot_1024 | 185 | 39 | 122 | 168 | 230 | 297 | 734 |
| strat96 中间（k = 1–3） | 203 | 29 | 131 | 186 | 248 | 318 | 1206 |
| strat96 全对（k = 4） | 161 | 43 | 112 | 151 | 194 | 249 | 392 |
| strat96 全错（k = 0） | 217 | 41 | 165 | 204 | 257 | 323 | 463 |

每一档的来源名额（按 530 : 441 : 53 分 → 实际）：中间（k = 1–3） orca_math 424 → 424、synthetic_math 353 → 353、其他 42 → 42，用别的来源补了 0 道；全对（k = 4） orca_math 81 → 81、synthetic_math 68 → 68、其他 8 → 8，用别的来源补了 0 道；全错（k = 0） orca_math 25 → 25、synthetic_math 21 → 21、其他 2 → 2，用别的来源补了 0 道。

两份题单重合：同一道题 64 道；同一个题组 201 个。

题单 sha256：训练 `33a050436052b9829851dea78c5705bcbcf2fe49d234161fe2511cc352bbdd50`（日志里开训前记的相同），评测 128 道 `287697765e5953f0f71d2910bf7929828d3790549339796000ec2acdcba0fc41`（相同；三档 中间（k = 1–3） 102、全对（k = 4） 20、全错（k = 0） 6）。在 Mac 上用同一份预采样回答重跑选题单，strat96_1024.csv 逐字节相同、strat96_train128.csv 逐字节相同、tiers.csv 逐字节相同、suspect_gold.csv 逐字节相同。

和开发、测试不相交：报告脚本里断言通过（题组、题都不相交，题组都在训练侧）。`split_check.py --train_list` 完整复查：`复查通过`（日志 `data/aplus/step3_evidence/strat96/split_check_train_list.log`）。

### 10.4 训练

启动核对（`train96/run_meta.json`）：

- 模板核对全部通过；第 1 步送进 vLLM 的 prompt 128 / 128 和题单渲染结果相同。
- 开训时逐步算的 96 个学习率：最小 1e-06、最大 1e-06，全部等于 1e-6：True；日志里 96 步全部等于 1e-6：True；warmup_steps 0。
- 停止原因：无；跑到第 96 步。verifier `3b5c5c49e5fe8004…`，题单 `33a050436052b982…`，grpo_run.py `02756711ce30d567…`。
- 生效配置和 diag96 逐项比：完全一样（除输出目录）；训练脚本同一份；版本 相同。

按遍和 diag96 并排（每遍 32 步、1,024 道、4,096 个回答；diag96 用旧 verifier 判分，新 verifier 在那批训练回答上分数变了 0 条）：

| 遍（步） | 有对有错：strat96 | diag96 | 平均奖励：strat96 | diag96 | 平均长度：strat96 | diag96 | 截断率：strat96 | diag96 | 生成 token：strat96 | diag96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 第 1 遍（1–32） | 518（50.6%） | 230（22.5%） | 0.6211 | 0.6597 | 720.8 | 674.6 | 5.3% | 7.0% | 2,952,591 | 2,763,134 |
| 第 2 遍（33–64） | 505（49.3%） | 231（22.6%） | 0.6401 | 0.6672 | 738.8 | 683.2 | 5.4% | 7.0% | 3,026,266 | 2,798,531 |
| 第 3 遍（65–96） | 499（48.7%） | 214（20.9%） | 0.6436 | 0.6787 | 766.0 | 686.0 | 6.4% | 7.2% | 3,137,483 | 2,809,953 |
| 合计 | 1,522（49.5%） | 675（22.0%） | 0.6349 | 0.6685 | 741.9 | 681.3 | 5.7% | 7.1% | 9,116,340 | 8,371,618 |

每步（每步 32 道、128 个回答；「/」左边 strat96、右边 diag96；两次的题单不同，同一步不是同样的题）：

| 步 | 有对有错（道 / 32） | 平均奖励 | 平均长度 | 截断率 | 生成 token | grad norm | loss | 用时（秒） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11 / 8 | 0.625 / 0.664 | 656 / 648 | 0.016 / 0.062 | 83,967 / 82,991 | 0.2990 | 0.0001 | 29.8 |
| 2 | 21 / 12 | 0.508 / 0.562 | 849 / 715 | 0.102 / 0.094 | 108,624 / 91,510 | 0.3110 | 0.0831 | 36.8 |
| 3 | 21 / 6 | 0.602 / 0.641 | 702 / 661 | 0.031 / 0.078 | 89,832 / 84,629 | 0.3723 | 0.0363 | 29.9 |
| 4 | 15 / 9 | 0.625 / 0.703 | 692 / 624 | 0.031 / 0.039 | 88,595 / 79,878 | 0.3277 | -0.0175 | 29.7 |
| 5 | 14 / 5 | 0.672 / 0.672 | 615 / 694 | 0.023 / 0.070 | 78,711 / 88,788 | 0.4707 | 0.0148 | 27.7 |
| 6 | 20 / 6 | 0.672 / 0.664 | 709 / 753 | 0.023 / 0.117 | 90,697 / 96,420 | 0.4422 | 0.0418 | 37.0 |
| 7 | 12 / 8 | 0.648 / 0.547 | 777 / 721 | 0.086 / 0.062 | 99,456 / 92,271 | 0.2875 | 0.0146 | 32.6 |
| 8 | 13 / 2 | 0.539 / 0.656 | 660 / 622 | 0.039 / 0.047 | 84,416 / 79,646 | 0.3205 | 0.0322 | 28.5 |
| 9 | 10 / 6 | 0.547 / 0.594 | 813 / 814 | 0.109 / 0.156 | 104,122 / 104,230 | 0.2710 | 0.0332 | 33.8 |
| 10 | 14 / 9 | 0.688 / 0.664 | 671 / 662 | 0.039 / 0.078 | 85,913 / 84,764 | 0.3731 | 0.0281 | 28.6 |
| 11 | 19 / 5 | 0.570 / 0.594 | 817 / 711 | 0.070 / 0.086 | 104,577 / 91,066 | 0.3539 | 0.0902 | 33.7 |
| 12 | 19 / 12 | 0.641 / 0.719 | 619 / 637 | 0.016 / 0.062 | 79,217 / 81,540 | 0.5069 | -0.0299 | 27.6 |
| 13 | 14 / 9 | 0.648 / 0.750 | 556 / 716 | 0.008 / 0.078 | 71,120 / 91,595 | 0.3920 | 0.0068 | 25.7 |
| 14 | 10 / 3 | 0.602 / 0.641 | 715 / 691 | 0.062 / 0.062 | 91,466 / 88,475 | 0.3161 | 0.0284 | 32.3 |
| 15 | 21 / 7 | 0.617 / 0.719 | 743 / 466 | 0.062 / 0.000 | 95,125 / 59,584 | 0.3258 | -0.0731 | 32.6 |
| 16 | 17 / 10 | 0.633 / 0.617 | 759 / 702 | 0.070 / 0.047 | 97,139 / 89,850 | 0.3433 | 0.0104 | 32.6 |
| 17 | 15 / 8 | 0.641 / 0.633 | 760 / 697 | 0.047 / 0.094 | 97,278 / 89,247 | 0.3819 | 0.0724 | 32.5 |
| 18 | 17 / 6 | 0.609 / 0.758 | 720 / 554 | 0.062 / 0.000 | 92,116 / 70,856 | 0.3630 | -0.0533 | 31.4 |
| 19 | 15 / 6 | 0.602 / 0.781 | 702 / 537 | 0.055 / 0.031 | 89,914 / 68,721 | 0.3516 | 0.0055 | 30.2 |
| 20 | 17 / 8 | 0.617 / 0.570 | 728 / 808 | 0.055 / 0.156 | 93,216 / 103,373 | 0.3349 | -0.0374 | 32.2 |
| 21 | 15 / 6 | 0.602 / 0.711 | 785 / 643 | 0.102 / 0.062 | 100,452 / 82,299 | 0.3154 | -0.0170 | 32.6 |
| 22 | 16 / 5 | 0.625 / 0.641 | 776 / 741 | 0.016 / 0.078 | 99,289 / 94,805 | 0.4481 | 0.0085 | 32.1 |
| 23 | 23 / 3 | 0.625 / 0.766 | 724 / 551 | 0.047 / 0.031 | 92,727 / 70,477 | 0.4948 | 0.0017 | 33.5 |
| 24 | 11 / 10 | 0.656 / 0.445 | 646 / 900 | 0.031 / 0.141 | 82,747 / 115,192 | 0.3938 | -0.0018 | 29.0 |
| 25 | 18 / 8 | 0.500 / 0.789 | 871 / 528 | 0.070 / 0.031 | 111,506 / 67,525 | 0.3326 | -0.0078 | 35.4 |
| 26 | 23 / 6 | 0.602 / 0.516 | 650 / 843 | 0.047 / 0.109 | 83,243 / 107,957 | 0.3580 | -0.0215 | 30.4 |
| 27 | 23 / 6 | 0.609 / 0.750 | 790 / 621 | 0.078 / 0.055 | 101,074 / 79,488 | 0.4054 | -0.0049 | 39.9 |
| 28 | 12 / 7 | 0.664 / 0.664 | 782 / 714 | 0.062 / 0.078 | 100,055 / 91,430 | 0.3162 | 0.0206 | 33.4 |
| 29 | 19 / 10 | 0.523 / 0.680 | 966 / 613 | 0.133 / 0.039 | 123,683 / 78,493 | 0.3170 | 0.0297 | 39.4 |
| 30 | 13 / 10 | 0.750 / 0.664 | 631 / 616 | 0.047 / 0.023 | 80,727 / 78,889 | 0.3814 | 0.0384 | 27.5 |
| 31 | 12 / 8 | 0.734 / 0.602 | 581 / 694 | 0.023 / 0.086 | 74,346 / 88,774 | 0.4802 | 0.0677 | 26.2 |
| 32 | 18 / 6 | 0.680 / 0.734 | 603 / 690 | 0.023 / 0.094 | 77,241 / 88,371 | 0.5008 | 0.0162 | 27.1 |
| 33 | 13 / 11 | 0.625 / 0.664 | 753 / 645 | 0.047 / 0.039 | 96,443 / 82,592 | 0.3883 | 0.0401 | 32.0 |
| 34 | 16 / 8 | 0.680 / 0.688 | 638 / 613 | 0.016 / 0.062 | 81,646 / 78,450 | 0.5336 | -0.1578 | 27.7 |
| 35 | 22 / 6 | 0.594 / 0.656 | 766 / 846 | 0.070 / 0.156 | 98,016 / 108,308 | 0.3844 | 0.0199 | 32.7 |
| 36 | 12 / 5 | 0.695 / 0.688 | 760 / 645 | 0.047 / 0.055 | 97,334 / 82,608 | 0.3613 | 0.0481 | 32.3 |
| 37 | 14 / 7 | 0.594 / 0.633 | 783 / 722 | 0.062 / 0.109 | 100,268 / 92,421 | 0.2449 | -0.0146 | 32.9 |
| 38 | 16 / 5 | 0.656 / 0.695 | 771 / 619 | 0.023 / 0.016 | 98,738 / 79,265 | 0.3761 | -0.0327 | 33.5 |
| 39 | 14 / 5 | 0.625 / 0.688 | 652 / 550 | 0.023 / 0.062 | 83,405 / 70,368 | 0.3609 | 0.0694 | 28.4 |
| 40 | 16 / 5 | 0.680 / 0.539 | 722 / 731 | 0.039 / 0.102 | 92,436 / 93,630 | 0.2901 | 0.0068 | 30.1 |
| 41 | 20 / 6 | 0.688 / 0.672 | 596 / 661 | 0.023 / 0.039 | 76,267 / 84,619 | 0.4469 | -0.0348 | 26.8 |
| 42 | 15 / 10 | 0.711 / 0.469 | 712 / 897 | 0.039 / 0.133 | 91,126 / 114,858 | 0.3020 | -0.0253 | 29.3 |
| 43 | 17 / 12 | 0.633 / 0.656 | 817 / 670 | 0.055 / 0.047 | 104,571 / 85,820 | 0.2814 | 0.0379 | 40.4 |
| 44 | 19 / 5 | 0.648 / 0.719 | 781 / 695 | 0.039 / 0.062 | 99,988 / 88,990 | 0.3440 | -0.0424 | 32.5 |
| 45 | 13 / 5 | 0.586 / 0.750 | 759 / 626 | 0.094 / 0.078 | 97,139 / 80,179 | 0.2838 | 0.0390 | 30.9 |
| 46 | 16 / 7 | 0.594 / 0.656 | 837 / 687 | 0.078 / 0.086 | 107,075 / 87,934 | 0.3069 | 0.0054 | 34.0 |
| 47 | 15 / 4 | 0.609 / 0.648 | 701 / 731 | 0.055 / 0.102 | 89,678 / 93,517 | 0.3919 | -0.0308 | 36.6 |
| 48 | 17 / 4 | 0.594 / 0.750 | 750 / 590 | 0.086 / 0.023 | 95,947 / 75,526 | 0.3940 | -0.0063 | 32.1 |
| 49 | 19 / 8 | 0.531 / 0.703 | 760 / 679 | 0.047 / 0.078 | 97,246 / 86,912 | 0.4018 | -0.0046 | 32.3 |
| 50 | 16 / 11 | 0.633 / 0.648 | 769 / 739 | 0.055 / 0.062 | 98,459 / 94,544 | 0.3782 | 0.0224 | 34.0 |
| 51 | 16 / 8 | 0.672 / 0.695 | 815 / 663 | 0.062 / 0.062 | 104,269 / 84,846 | 0.3755 | 0.0647 | 35.9 |
| 52 | 16 / 6 | 0.711 / 0.711 | 610 / 738 | 0.023 / 0.078 | 78,125 / 94,485 | 0.3269 | -0.0198 | 27.6 |
| 53 | 18 / 8 | 0.594 / 0.609 | 839 / 740 | 0.062 / 0.047 | 107,386 / 94,776 | 0.3277 | 0.0063 | 34.0 |
| 54 | 16 / 6 | 0.641 / 0.656 | 753 / 757 | 0.047 / 0.133 | 96,327 / 96,955 | 0.3184 | -0.0100 | 30.9 |
| 55 | 16 / 11 | 0.570 / 0.633 | 804 / 666 | 0.078 / 0.062 | 102,942 / 85,269 | 0.3007 | -0.0212 | 34.1 |
| 56 | 16 / 7 | 0.586 / 0.711 | 701 / 594 | 0.031 / 0.039 | 89,778 / 76,091 | 0.3627 | -0.0239 | 31.3 |
| 57 | 11 / 7 | 0.664 / 0.742 | 686 / 599 | 0.062 / 0.031 | 87,749 / 76,713 | 0.3120 | 0.0519 | 28.8 |
| 58 | 12 / 5 | 0.609 / 0.531 | 742 / 745 | 0.102 / 0.109 | 95,023 / 95,422 | 0.2828 | 0.0092 | 31.4 |
| 59 | 16 / 7 | 0.766 / 0.719 | 674 / 663 | 0.023 / 0.047 | 86,316 / 84,867 | 0.3561 | -0.0550 | 28.4 |
| 60 | 16 / 8 | 0.711 / 0.789 | 652 / 521 | 0.070 / 0.016 | 83,456 / 66,702 | 0.4024 | 0.0528 | 28.7 |
| 61 | 15 / 8 | 0.703 / 0.516 | 768 / 868 | 0.047 / 0.117 | 98,282 / 111,137 | 0.3553 | 0.0370 | 31.3 |
| 62 | 15 / 8 | 0.594 / 0.680 | 784 / 638 | 0.078 / 0.047 | 100,293 / 81,708 | 0.3499 | -0.0120 | 33.4 |
| 63 | 17 / 7 | 0.586 / 0.711 | 747 / 601 | 0.070 / 0.055 | 95,582 / 76,904 | 0.3778 | 0.0077 | 31.6 |
| 64 | 15 / 11 | 0.703 / 0.727 | 742 / 720 | 0.078 / 0.094 | 94,956 / 92,115 | 0.3313 | 0.0078 | 33.4 |
| 65 | 18 / 8 | 0.648 / 0.602 | 774 / 647 | 0.062 / 0.039 | 99,041 / 82,779 | 0.3950 | 0.0117 | 32.1 |
| 66 | 19 / 2 | 0.602 / 0.711 | 873 / 777 | 0.070 / 0.094 | 111,769 / 99,485 | 0.2860 | -0.0197 | 35.1 |
| 67 | 14 / 13 | 0.617 / 0.500 | 811 / 758 | 0.070 / 0.078 | 103,828 / 96,988 | 0.3993 | -0.0223 | 36.4 |
| 68 | 14 / 8 | 0.680 / 0.672 | 791 / 701 | 0.062 / 0.055 | 101,305 / 89,700 | 0.3247 | -0.0017 | 32.8 |
| 69 | 19 / 7 | 0.656 / 0.695 | 825 / 850 | 0.055 / 0.109 | 105,653 / 108,850 | 0.3549 | 0.0447 | 34.3 |
| 70 | 17 / 5 | 0.523 / 0.711 | 767 / 567 | 0.078 / 0.039 | 98,150 / 72,609 | 0.3469 | 0.0448 | 32.4 |
| 71 | 9 / 6 | 0.711 / 0.641 | 705 / 735 | 0.062 / 0.117 | 90,212 / 94,086 | 0.2289 | 0.0423 | 36.9 |
| 72 | 19 / 9 | 0.719 / 0.805 | 573 / 659 | 0.031 / 0.078 | 73,304 / 84,401 | 0.6565 | 0.1550 | 25.9 |
| 73 | 17 / 6 | 0.664 / 0.688 | 766 / 649 | 0.078 / 0.109 | 98,100 / 83,051 | 0.3322 | -0.0173 | 31.9 |
| 74 | 15 / 8 | 0.695 / 0.539 | 687 / 897 | 0.039 / 0.102 | 87,921 / 114,800 | 0.3180 | 0.0016 | 35.8 |
| 75 | 16 / 7 | 0.547 / 0.703 | 840 / 775 | 0.133 / 0.102 | 107,530 / 99,147 | 0.2893 | 0.0976 | 34.6 |
| 76 | 13 / 4 | 0.641 / 0.672 | 751 / 763 | 0.117 / 0.117 | 96,133 / 97,602 | 0.4825 | 0.1483 | 33.4 |
| 77 | 17 / 8 | 0.531 / 0.734 | 845 / 660 | 0.086 / 0.039 | 108,125 / 84,544 | 0.2667 | -0.0305 | 35.2 |
| 78 | 12 / 5 | 0.656 / 0.664 | 734 / 617 | 0.062 / 0.062 | 93,966 / 78,929 | 0.2981 | 0.0133 | 31.5 |
| 79 | 21 / 5 | 0.516 / 0.617 | 875 / 780 | 0.070 / 0.086 | 111,973 / 99,863 | 0.4670 | -0.0539 | 36.1 |
| 80 | 16 / 8 | 0.625 / 0.711 | 811 / 594 | 0.039 / 0.039 | 103,831 / 76,006 | 0.3429 | -0.0026 | 33.9 |
| 81 | 15 / 11 | 0.617 / 0.695 | 841 / 643 | 0.102 / 0.062 | 107,670 / 82,261 | 0.4748 | 0.0944 | 34.3 |
| 82 | 15 / 5 | 0.594 / 0.758 | 611 / 493 | 0.008 / 0.000 | 78,261 / 63,103 | 0.4458 | -0.0260 | 27.0 |
| 83 | 14 / 7 | 0.672 / 0.758 | 746 / 601 | 0.055 / 0.070 | 95,535 / 76,951 | 0.3276 | 0.0303 | 30.6 |
| 84 | 12 / 5 | 0.680 / 0.766 | 625 / 612 | 0.016 / 0.039 | 80,016 / 78,384 | 0.2791 | -0.0203 | 27.9 |
| 85 | 15 / 5 | 0.680 / 0.711 | 850 / 782 | 0.062 / 0.109 | 108,821 / 100,050 | 0.3006 | -0.0211 | 36.3 |
| 86 | 17 / 4 | 0.648 / 0.539 | 825 / 821 | 0.078 / 0.172 | 105,617 / 105,121 | 0.3435 | 0.0099 | 35.2 |
| 87 | 16 / 8 | 0.695 / 0.578 | 802 / 801 | 0.078 / 0.055 | 102,682 / 102,482 | 0.3999 | 0.1060 | 35.3 |
| 88 | 17 / 7 | 0.672 / 0.820 | 766 / 573 | 0.055 / 0.031 | 98,081 / 73,345 | 0.3241 | 0.0254 | 32.7 |
| 89 | 7 / 8 | 0.742 / 0.672 | 786 / 691 | 0.094 / 0.078 | 100,552 / 88,453 | 0.2304 | -0.0103 | 32.7 |
| 90 | 22 / 5 | 0.648 / 0.562 | 798 / 715 | 0.039 / 0.102 | 102,087 / 91,503 | 0.4387 | 0.0755 | 33.2 |
| 91 | 16 / 8 | 0.625 / 0.617 | 852 / 603 | 0.109 / 0.031 | 109,032 / 77,156 | 0.2746 | -0.0242 | 35.3 |
| 92 | 17 / 11 | 0.719 / 0.680 | 716 / 743 | 0.031 / 0.055 | 91,669 / 95,068 | 0.4808 | 0.0169 | 30.5 |
| 93 | 11 / 6 | 0.734 / 0.805 | 673 / 674 | 0.039 / 0.047 | 86,114 / 86,301 | 0.2828 | 0.0231 | 31.1 |
| 94 | 15 / 4 | 0.609 / 0.820 | 694 / 553 | 0.047 / 0.023 | 88,822 / 70,831 | 0.4525 | -0.0363 | 31.2 |
| 95 | 17 / 5 | 0.672 / 0.688 | 669 / 531 | 0.031 / 0.070 | 85,572 / 68,000 | 0.4306 | 0.0639 | 29.4 |
| 96 | 17 / 6 | 0.555 / 0.586 | 829 / 688 | 0.078 / 0.078 | 106,111 / 88,104 | 0.3278 | 0.0415 | 33.2 |

预采样的分档延续到训练里没有（描述性，不参与判定；每格 = 这一档的题在这一遍有对有错的道数）：

| 预采样的档 | 题数 | 第 1 遍 | 第 2 遍 | 第 3 遍 | 三遍合计 |
|---|---:|---:|---:|---:|---:|
| 中间（k = 1–3） | 819 | 490（59.8%） | 478（58.4%） | 476（58.1%） | 1,444（58.8%） |
| 全对（k = 4） | 157 | 24（15.3%） | 21（13.4%） | 18（11.5%） | 63（13.4%） |
| 全错（k = 0） | 48 | 4（8.3%） | 6（12.5%） | 5（10.4%） | 15（10.4%） |

参数变化（第 96 步 − 初始，差的范数 / 初始范数；括号里是 diag96）：`model.layers.0.self_attn.q_proj.weight` 2.87e-04（2.65e-04）；`model.layers.14.mlp.down_proj.weight` 3.24e-04（3.09e-04）；`model.layers.27.self_attn.o_proj.weight` 2.99e-04（2.86e-04）；全部参数差的范数 0.3920（0.3725）。

### 10.5 评测

初始模型的开发集没有重新采样：用 diag96 存下的 960 个回答按新 verifier 重判（重判前答对 545）。其余都是这次新采的。预采样的 4 次没有当训练前成绩。

开发集（80 道 × 4 = 每个种子 320 个回答，合起来 960）：

| 模型 | 种子 | 正确率 | 可解析率（correct + wrong） | 截断率 | 平均长度（token） | error | multi_value / hedged |
|---|---|---|---|---|---:|---:|---|
| 初始模型 | 20261220 | 181 / 320 = 56.6% | 279 / 320 = 87.2% | 40 / 320 = 12.5% | 790.9 | 0 | 1 / 0 |
| 初始模型 | 20261221 | 182 / 320 = 56.9% | 282 / 320 = 88.1% | 33 / 320 = 10.3% | 769.9 | 0 | 4 / 0 |
| 初始模型 | 20261222 | 184 / 320 = 57.5% | 278 / 320 = 86.9% | 41 / 320 = 12.8% | 782.4 | 0 | 0 / 1 |
| 初始模型 | 3 个合起来 | 547 / 960 = 57.0% | 839 / 960 = 87.4% | 114 / 960 = 11.9% | 781.1 | 0 | 5 / 1 |
| 第 96 步 | 20261220 | 193 / 320 = 60.3% | 277 / 320 = 86.6% | 42 / 320 = 13.1% | 828.7 | 0 | 1 / 0 |
| 第 96 步 | 20261221 | 189 / 320 = 59.1% | 274 / 320 = 85.6% | 44 / 320 = 13.8% | 820.5 | 0 | 0 / 2 |
| 第 96 步 | 20261222 | 189 / 320 = 59.1% | 278 / 320 = 86.9% | 40 / 320 = 12.5% | 814.8 | 0 | 2 / 0 |
| 第 96 步 | 3 个合起来 | 571 / 960 = 59.5% | 829 / 960 = 86.4% | 126 / 960 = 13.1% | 821.3 | 0 | 3 / 2 |

训练题（128 道 × 4 = 每个种子 512 个回答，合起来 1,536）：

| 模型 | 种子 | 正确率 | 可解析率（correct + wrong） | 截断率 | 平均长度（token） | error | multi_value / hedged |
|---|---|---|---|---|---:|---:|---|
| 初始模型 | 20261220 | 319 / 512 = 62.3% | 481 / 512 = 93.9% | 25 / 512 = 4.9% | 692.4 | 0 | 6 / 0 |
| 初始模型 | 20261221 | 334 / 512 = 65.2% | 486 / 512 = 94.9% | 22 / 512 = 4.3% | 685.7 | 0 | 2 / 1 |
| 初始模型 | 20261222 | 309 / 512 = 60.4% | 478 / 512 = 93.4% | 30 / 512 = 5.9% | 694.6 | 0 | 4 / 0 |
| 初始模型 | 3 个合起来 | 962 / 1,536 = 62.6% | 1,445 / 1,536 = 94.1% | 77 / 1,536 = 5.0% | 690.9 | 0 | 12 / 1 |
| 第 96 步 | 20261220 | 354 / 512 = 69.1% | 468 / 512 = 91.4% | 43 / 512 = 8.4% | 755.9 | 0 | 1 / 0 |
| 第 96 步 | 20261221 | 356 / 512 = 69.5% | 482 / 512 = 94.1% | 28 / 512 = 5.5% | 729.5 | 0 | 2 / 0 |
| 第 96 步 | 20261222 | 334 / 512 = 65.2% | 484 / 512 = 94.5% | 27 / 512 = 5.3% | 729.8 | 0 | 1 / 0 |
| 第 96 步 | 3 个合起来 | 1,044 / 1,536 = 68.0% | 1,434 / 1,536 = 93.4% | 98 / 1,536 = 6.4% | 738.4 | 0 | 4 / 0 |

按题配对（第 96 步 − 初始；每题 12 次里答对几次）：

| 题 | 题数 / 题组数 | 差的均值（次 / 12） | 标准误（按题） | 聚类标准误（按题组） | 折合百分点 | 变好 / 变差 / 不变（题） | 参与判定 |
|---|---:|---:|---:|---:|---:|---|---|
| 开发集 | 80 / 40 | +0.3000 | 0.1701 | 0.1496 | +2.50 | 19 / 14 / 47 | 是 |
| 训练题 | 128 / 128 | +0.6406 | 0.1732 | 0.1732 | +5.34 | 60 / 28 / 40 | 是 |
| 开发集去掉题组 616547 | 78 / 39 | +0.3462 | 0.1503 | 0.1460 | +2.88 | 18 / 13 / 47 | 否，只报 |

同一道题第 3 遍 − 第 1 遍的答对次数（各 4 次；不参与判定）：

| 试跑 | 题数 | 差的均值（次 / 4） | 标准误 | 折合百分点（± 标准误） | 变好 / 变差 / 不变 |
|---|---:|---:|---:|---:|---|
| strat96 | 1,024 | +0.0898 | 0.0333 | +2.25 ± 0.83 | 283 / 230 / 511 |
| diag96 | 1,024 | +0.0762 | 0.0208 | +1.90 ± 0.52 | 148 / 97 / 779 |

这次的题是按预采样挑的，但第 1、3 遍都是挑完以后新采的，所以可以这样比。第 1 遍采样时权重也在变（第 1 步是初始权重，第 32 步已经更新了 31 次），所以这个差不是「训练后 − 训练前」。

### 10.6 按事先定的规则判定

| 条件 | 满足？ | 数 |
|---|---|---|
| 稳定 ① 没有 NaN / inf | 是 | 96 步的 loss、grad norm 全部有限：是 |
| 稳定 ② grad norm ≤ 前 4 步中位数 × 10 | 是 | 最大 0.6565，前 4 步中位数 0.3194，2.06 倍 |
| 稳定 ③ 平均长度变化 ≤ 50% | 是 | 相对第 1 步（656.0）最大变化 47.3%，在第 29 步 |
| 稳定 ④ 开发集可解析率掉 < 5 个点 | 是 | 87.4% → 86.4%（-1.0 个点） |
| 稳定 ⑤ 开发集截断率高 < 5 个点 | 是 | 11.9% → 13.1%（+1.3 个点） |
| 信号密度提高：有对有错题次 ÷ 3,072 ≥ 35% | 是 | 1,522 / 3,072 = 49.5%（diag96：675 / 3,072 = 22.0%） |
| 开发集涨：均值 > 2 × 聚类标准误（40 个题组） | 是 | +0.3000 vs 0.2991 |
| 训练题涨：均值 > 2 × 标准误（128 道） | 是 | +0.6406 vs 0.3463 |

**落在这一行：稳定，信号提高，开发集涨 → 用这套分层规则建 U、V。**

### 10.7 用时和费用

各段相加 6,474 秒 = 1.80 小时，按 5.59 元 / 小时约 10.05 元（只算总脚本里的各段，不含开跑前的上传、冒烟测试和关机前的等待）。

| 段 | 开始 | 结束 | 秒 | 退出码 |
|---|---|---|---:|---:|
| presample_gen | 2026-12-22 18:46:46 | 2026-12-22 19:32:51 | 2765 | 0 |
| select_lists | 2026-12-22 19:32:51 | 2026-12-22 19:33:21 | 30 | 0 |
| eval_init_s20261220 | 2026-12-22 19:33:21 | 2026-12-22 19:34:23 | 62 | 0 |
| eval_init_s20261221 | 2026-12-22 19:34:23 | 2026-12-22 19:35:26 | 63 | 0 |
| eval_init_s20261222 | 2026-12-22 19:35:26 | 2026-12-22 19:36:30 | 64 | 0 |
| train96 | 2026-12-22 19:36:30 | 2026-12-22 20:29:03 | 3153 | 0 |
| eval_96_s20261220 | 2026-12-22 20:29:03 | 2026-12-22 20:31:27 | 144 | 0 |
| eval_96_s20261221 | 2026-12-22 20:31:27 | 2026-12-22 20:33:04 | 97 | 0 |
| eval_96_s20261222 | 2026-12-22 20:33:04 | 2026-12-22 20:34:40 | 96 | 0 |

- 日志：`START 2026-12-22 18:46:46 name=strat96`
- 日志：`WATCHDOG_STARTED pid=9029 seconds=16200`
- 日志：`VERIFIER_SHA256 3b5c5c49e5fe8004c8df354d2960728aa48b24656eb5e218624b60d281881c23`
- 日志：`INPUT_CHECK ok`
- 日志：`TRAIN_LIST_SHA256 33a050436052b9829851dea78c5705bcbcf2fe49d234161fe2511cc352bbdd50`
- 日志：`EVAL_LIST_SHA256 287697765e5953f0f71d2910bf7929828d3790549339796000ec2acdcba0fc41`
- 日志：`DELETED /root/autodl-tmp/step3/strat96/train96/final`
- 日志：`STATUS ok`
- 日志：`DONE 2026-12-22 20:34:40 total_seconds=6474`
- 权重处理记录（`deleted_weights.txt`）：2026-12-22 20:34:40 6893772410	/root/autodl-tmp/step3/strat96/train96/final

### 10.8 局限

- 只有一个训练种子（Trainer seed 20261222、vLLM 引擎 seed 0），分不开「训练本身的随机性」和「题单的效果」。
- 和 diag96 比，换题单的同时题目也变了，不只是难度构成变了（重合几道见 10.3）；verifier 也换成了 7b 新规则。
- 中间档 80% 是工程取值，没有调过，也没有实验证明它最好。
- 分档只看 4 次采样，k 有随机性；中间档的题后续不一定还有对有错（见 10.4 的延续表）。
- 疑似错题只按模型的回答筛，没有人工或强模型复核；去掉它们会让题单里「模型稳定做错」的题变少。
- 训练题评测测的是训练过的题；开发集只有 80 道（40 个题组），其中题组 616547 有一道题面给的条件是错的（见 PROJECT_STATE）。
- 96 步是唯一观察点，没有中间步的评测。
- verifier 已知漏洞：`about \tfrac{6}{2}` 这种限定词后面是 `\tfrac` 的接不住，会判对（存下的 36,660 条回答里出现 0 次）。

### 10.9 开发集那条过线的余量（事后加的，探索性）

**看过 10.6 的结果之后才加的，没有预注册，不改变判定。** 脚本 `scripts/aplus/strat96_margin.py`（Claude Code 写），只读存下的回答。

- 均值 +0.30000，2 × 聚类标准误 0.29914，只高出 0.00086（均值 / 标准误 = 2.006）。1 个回答的对错会让均值变 1 / 80 = 0.0125。
- 改动 1 个回答（第 96 步少对一个，或初始模型多对一个）：110 种改法里 106 种会掉到线下，4 种仍过线。
- 去掉任意一个题组：40 种里 27 种仍过线，13 种不过。
- 如果标准误按 80 道算（不聚类）是 0.1701，2 倍是 0.3401，均值没超过。预注册用的是按题组聚类的那个，判定以它为准。
- 开发集上两个第 96 步模型直接比（strat96 − diag96，都按新 verifier）：答对 571 对 546（分母 960），配对差 +0.3125 次 / 12（+2.60 个百分点），聚类标准误 0.1054，2 倍是 0.2109。

## 输入文件 sha256

- `data/aplus/step3_evidence/pilot_run1/completions.jsonl` `59c82afe0ae6b58c75f67b9949ea511345ed5957bd4698e6957f60fa55d88a87`
- `data/aplus/step3_evidence/pilot_run1/timing.jsonl` `eb4bc0fb34c4673459fca1287684f1ba2703d966fc2529c1972b5995d9622356`
- `data/aplus/step3_evidence/pilot_run1/trainer_log.jsonl` `fbcc31369e32461c794276979d70a839a434c4f40b6f01639a247d2cfcd2d6c5`
- `data/aplus/step3_evidence/pilot_run1/run_meta.json` `c8bf9929760b885be54006ad8e2f5df57b8ae7cb2e19689c048e674cd6e4520b`
- `data/aplus/step3_evidence/pilot_run1/weight_diff.json` `df93d9b4611fac75d40d0262ad5c83790c6149ce4901979ff980d92598e4f0b7`
- `data/aplus/step3_evidence/pilot_run1/prompt_first.txt` `7978931bc1797db095bb8789e5ceaab9e4215b605218e1bd9172913b1d8c9694`
- `data/aplus/presample/graded_strict.jsonl` `ded5a75555ffc66094825870c7623a75c8d94e225f1b853583257c4c237124da`
- `data/aplus/presample/presample_B.meta.json` `c39557d87d9e976bc137abff6c75d36826415fb49750944c1a77b4402ef08f2f`
- `data/aplus/pilot_128_manifest.json` `7c9f694acd10927438c60e6063e0bfe5e24c3b013aec82744feea4cde0e85b1c`
- `data/aplus/step3_sections/strict.md` `4403b045d33cb99f6ecaa76f1e18f78923a2f5b8876ee272276c1329a1cbefbf`
- `data/aplus/step3_evidence/test_verifier_strict.log` `7c9b90507f39702c9796f64295eb37a5aed2184a01618b09289c860707079a68`
- `data/aplus/step2_evidence/hf_official_files.json` `7ccd873f391aa58bd69e845753d350e6e78a49e121d8bbfeb2c571be311c4f9f`
- `data/aplus/step3_sections/strict2.md` `6751f411993f5ecc5ef7095c8125f576680bbdb3810d863829d7ae6f1db72cfa`
- `data/aplus/step3_evidence/test_verifier_strict2.log` `c46dc6bb902a73da3773ba87e75ac2f76cbce3ea42b1fbe2630712162b0df9e0`
- `data/aplus/step3_evidence/error_test1/error_check.jsonl` `1dbac312018656563c3dea19499d20901c16f5d8033e20e26529a00515d44d02`
- `data/aplus/step3_evidence/error_test1/completions.jsonl` `1661087ffc63c9941c01a30d0144606c03b38cb3ff2080b887abf5e8cc2df276`
- `data/aplus/step3_evidence/error_test1/run_meta.json` `2a505e85c65e9050309a5996aa1fdcbc42f6cfe78c8e7159fcd6f9a0dda9503f`
- `data/aplus/step3_evidence/error_test1/trainer_log.jsonl` `3bb1763cd824092ed565703c687574485206dc6795b9db411e4aa5a56c43845e`
- `data/aplus/step3_sections/lrpilot.md` `00a55cce77be2a0c845ab7254cc1c37c4464e276a77cd8395b30be2f4c460dd8`
- `data/aplus/step3_sections/incomplete.md` `45cb4950f4884a57f7b95c63a8a1111bc3f93de7417abc19e6d08891903d3679`
- `data/aplus/step3_sections/diag96.md` `28b4a25957e123decaacbb6ee9c21ea33f4db61c4e569097154d4bd212948797`
- `data/aplus/step3_sections/regrade7b.md` `c252c9b1e3aa9072a417af3f71f58a7fd4b8ac4c0b3af0a18a9acea9ead1ed9d`
- `data/aplus/step3_sections/diag96_passes.md` `8ffff95a1a73300dab8251cad1b6b7d0f75b2badad15dbeffa6b4e91087cc7bf`
- `data/aplus/step3_sections/strat96.md` `ecd9e808784fc19f8d6824031084be1fb7763d4a9dea30b0b011aece3eb7f36b`
- `data/aplus/step3_sections/strat96_margin.md` `9ec706181a90d08deee112e0be0ed269305098ac732b2a7296290e6224013047`
- 运行时的输入（实例上核过）：`data/aplus/pilot_128.csv` `d6c032924c96983e…`；`scripts/aplus/verifier.py` `7732d0b469cac372…`；`data/aplus/alt_answers_v1.csv` `1c7e12210822e709…`；`data/aplus/presample_200.csv` `14655daf1b1e7a92…`；`data/aplus/presample/presample_B.meta.json` `c39557d87d9e976b…`
