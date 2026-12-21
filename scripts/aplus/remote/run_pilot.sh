#!/bin/bash
# 第 3 步 GRPO 试跑的启动脚本（Claude Code 写，12-21）。在实例上跑：bash run_pilot.sh <运行名> [grpo_pilot.py 的额外参数]
# 仓库镜像在 $ROOT/step3/repo（只放用到的文件），输出在 $ROOT/step3/<运行名>，已存在就拒绝。
set -euo pipefail
ROOT=/root/autodl-tmp
RUN=${1:?运行名}; shift
OUT=$ROOT/step3/$RUN
test -e $OUT && { echo "$OUT 已存在，不覆盖"; exit 1; }
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$ROOT/py312/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       HF_HOME=$ROOT/hf_home TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $ROOT/step3/repo
$ROOT/grpo312/bin/python scripts/aplus/remote/grpo_pilot.py --repo $ROOT/step3/repo \
  --model_dir $ROOT/models/Qwen3-1.7B --out $OUT \
  --pilot_sha d6c032924c96983e95dd3d9808fe5ab97ab861662843d620f208118fbd89af9a \
  --verifier_sha 7732d0b469cac372cce13f92d3c3b189e4aed0dc4893b3fcd9e4d7ed51568883 \
  --alt_sha 1c7e12210822e709750a04525bc73bc1394b96725543f4b28f3861a0de0f7a64 \
  --presample_sha 14655daf1b1e7a928f3a2072d374a036f182581653b8199f9d30bf5cc6b82f65 "$@"
