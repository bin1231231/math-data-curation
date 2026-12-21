#!/bin/bash
# 学习率试跑（Claude Code 写，12-21；设计用户 12-21 定）。只用开发集，不碰测试集。用法：bash run_lrpilot.sh
# 顺序：初始模型评测 → 对 1e-6、3e-6、1e-5 各做「训练 32 步 → 开发集评测 → 删掉这次的权重」。
# GPU 总时间（从这个脚本开始算的墙钟时间，期间 GPU 一直被占着）超过 2 小时就停：每段都用剩余预算当 timeout，
# 用完了后面的段不再开始。每段的起止时间和退出码写进 $ROOT/step3/lrpilot/stages.tsv。
set -uo pipefail
ROOT=/root/autodl-tmp
BASE=$ROOT/step3/lrpilot
REPO=$ROOT/step3/repo2
MODEL=$ROOT/models/Qwen3-1.7B
BUDGET=7200
test -e $BASE && { echo "$BASE 已存在，不覆盖"; exit 1; }
mkdir -p $BASE
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$ROOT/py312/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       HF_HOME=$ROOT/hf_home TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $REPO
PY=$ROOT/grpo312/bin/python
VER=592ffbd2eae0872750acbdba13db93b23f0a635a43e9bbba2e779bf607f0c107
ALT=1c7e12210822e709750a04525bc73bc1394b96725543f4b28f3861a0de0f7a64
T0=$(date +%s)
printf 'stage\tstart\tend\tseconds\texit\n' > $BASE/stages.tsv

stage() {   # stage <名字> <命令…>：剩余预算当 timeout；返回命令的退出码（124 = 超时）
  local name=$1; shift
  local left=$(( BUDGET - ($(date +%s) - T0) ))
  if [ $left -le 0 ]; then echo "BUDGET_EXCEEDED before $name"; printf '%s\t-\t-\t-\tskipped_budget\n' $name >> $BASE/stages.tsv; return 99; fi
  local s=$(date +%s)
  echo "STAGE_START $name $(date '+%F %T') budget_left=${left}s"
  timeout --signal=TERM --kill-after=60 ${left}s "$@" > $BASE/$name.log 2>&1
  local rc=$?
  local e=$(date +%s)
  printf '%s\t%s\t%s\t%s\t%s\n' $name "$(date -d @$s '+%F %T')" "$(date -d @$e '+%F %T')" $((e - s)) $rc >> $BASE/stages.tsv
  echo "STAGE_END $name rc=$rc seconds=$((e - s))"
  return $rc
}

evalrun() {  # evalrun <名字> <权重目录>
  stage $1 $PY scripts/aplus/remote/lr_eval.py --repo $REPO --model_dir $2 --tokenizer_dir $MODEL --out $BASE/$1 \
    --dev_sha 50bdf39a65b059e67ad5f0520d1683a8ddd4648c388bcde298a0426f0efc5553 --verifier_sha $VER --alt_sha $ALT
}

evalrun eval_init $MODEL || { echo "STOP eval_init"; exit 1; }
for LR in 1e-6 3e-6 1e-5; do
  stage train_lr$LR $PY scripts/aplus/remote/grpo_run.py --repo $REPO --model_dir $MODEL --out $BASE/train_lr$LR \
    --list data/aplus/lrpilot_1024.csv --list_sha 3116cff875f360f0e5177c1dbc8dada8cee80cef19928e89c533766d7ebe9461 \
    --verifier_sha $VER --alt_sha $ALT \
    --presample_sha 14655daf1b1e7a928f3a2072d374a036f182581653b8199f9d30bf5cc6b82f65 \
    --epochs 1 --expect_steps 32 --lr $LR || { echo "STOP train_lr$LR"; exit 1; }
  evalrun eval_lr$LR $BASE/train_lr$LR/final || { echo "STOP eval_lr$LR"; exit 1; }
  W=$BASE/train_lr$LR/final
  case "$W" in /root/autodl-tmp/step3/lrpilot/train_lr*/final) ;; *) echo "STOP 路径不对：$W"; exit 1;; esac
  if [ -s $BASE/eval_lr$LR/completions.jsonl ] && grep -q EVAL_DONE $BASE/eval_lr$LR.log; then
    du -sb $W >> $BASE/deleted_weights.txt && rm -rf -- "$W" && echo "DELETED $W"
  fi
done
echo "LRPILOT_DONE total_seconds=$(( $(date +%s) - T0 ))"
