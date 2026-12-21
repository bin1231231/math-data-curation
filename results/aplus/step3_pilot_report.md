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
5. 严格口径留给用户定的三处：① 不是单个字母的变量名 = 值（如 `AB = 5`）按字面规则判 multi_value，而 `\text{Area} = 759.36` 因文字片段被去掉只剩一个值、判对（这次数据里 B 没有前一种回答）；② 第二部分末尾 3 条带保留说法的回答（规则 ① 把文字一起去掉了）；③ 旧核对表掉出的 10 道里有 4 道仍有模型标了题目有问题，建议照样人工看。**12-21 晚：①、② 用户定了 7a、7b，已补进 verifier；③ 的最新清单见第二部分（补）末尾。** 7b 的词表不含 cannot、no solution、only if，所以 ② 里 3 条只有 549663 因为「under the literal wording」里的 under 命中，553778 仍判对、554395 仍是 multi_value（见第二部分（补））。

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
- 运行时的输入（实例上核过）：`data/aplus/pilot_128.csv` `d6c032924c96983e…`；`scripts/aplus/verifier.py` `7732d0b469cac372…`；`data/aplus/alt_answers_v1.csv` `1c7e12210822e709…`；`data/aplus/presample_200.csv` `14655daf1b1e7a92…`；`data/aplus/presample/presample_B.meta.json` `c39557d87d9e976b…`
