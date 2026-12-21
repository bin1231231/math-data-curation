#!/bin/bash
# error 路径测试（Claude Code 写，12-21，用户定）：在实例上跑 1 步，第 1 步人为造 1 条 error（grpo_run.py --inject_error_step 1），
# 确认这条的优势是 0、token 不进 loss 分母。题单用 pilot_128.csv，不存权重。用法：bash run_error_test.sh <运行名>
# 仓库镜像在 $ROOT/step3/repo2（verifier 是补了 7a、7b 的版本；pilot_run1 用的 repo 不动），输出在 $ROOT/step3/<运行名>。
set -euo pipefail
ROOT=/root/autodl-tmp
RUN=${1:?运行名}
OUT=$ROOT/step3/$RUN
test -e $OUT && { echo "$OUT 已存在，不覆盖"; exit 1; }
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$ROOT/py312/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       HF_HOME=$ROOT/hf_home TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $ROOT/step3/repo2
$ROOT/grpo312/bin/python scripts/aplus/remote/grpo_run.py --repo $ROOT/step3/repo2 \
  --model_dir $ROOT/models/Qwen3-1.7B --out $OUT \
  --list data/aplus/pilot_128.csv --list_sha d6c032924c96983e95dd3d9808fe5ab97ab861662843d620f208118fbd89af9a \
  --verifier_sha 592ffbd2eae0872750acbdba13db93b23f0a635a43e9bbba2e779bf607f0c107 \
  --alt_sha 1c7e12210822e709750a04525bc73bc1394b96725543f4b28f3861a0de0f7a64 \
  --presample_sha 14655daf1b1e7a928f3a2072d374a036f182581653b8199f9d30bf5cc6b82f65 \
  --expect_steps 1 --max_steps 1 --inject_error_step 1 --no_save
