#!/bin/bash
# 96 步诊断试跑（Claude Code 写，12-22；设置和判定规则用户 12-21 定，见 docs/PROJECT_STATE.md 决定 18 和
# scripts/aplus/diag96_report.py 文件开头）。用户睡着、Mac 可能休眠，所以实例要能自己收尾。
# 用法（实例上）：setsid nohup bash scripts/aplus/remote/run_diag96.sh > /root/autodl-tmp/step3/diag96_launch.log 2>&1 < /dev/null &
# 顺序：起看门狗（3.5 小时后无论如何关机）→ 初始模型评测（种子 20261220、20261221、20261222）→ 训练 96 步（1e-6 常数）
#   → 第 96 步评测（同样 3 个种子）→ 删第 96 步权重（删前核路径和大小，记进 deleted_weights.txt；只有 3 次评测都成功才删，
#   否则留着以便白天补评）→ 写 DONE → 等 Mac 端写 PULLED（最多 30 分钟）→ /usr/bin/shutdown。
# GPU 墙钟（从这个脚本开始算）超过 2.5 小时：正在跑的段被 timeout 停掉，后面的段不再开始，直接写 DONE。
# 每次评测：开发集 80 道 + 训练题 128 道，每题 4 个回答（lr_eval.py，同一个 vLLM 引擎里先开发集、后训练题）。
# 全部输出在 $BASE；脚本自己的 stdout / stderr 写进 $BASE/run_diag96.log。
set -uo pipefail
ROOT=/root/autodl-tmp
BASE=$ROOT/step3/diag96
REPO=$ROOT/step3/repo3
MODEL=$ROOT/models/Qwen3-1.7B
BUDGET=9000
WATCHDOG=12600
PULL_WAIT=1800
test -e $BASE && { echo "$BASE 已存在，不覆盖"; exit 1; }
mkdir -p $BASE
exec > $BASE/run_diag96.log 2>&1
echo "START $(date '+%F %T')"
setsid nohup bash -c "sleep $WATCHDOG; echo \"WATCHDOG_SHUTDOWN \$(date '+%F %T')\" >> $BASE/watchdog.log; sync; /usr/bin/shutdown" > /dev/null 2>&1 < /dev/null &
echo "WATCHDOG_STARTED pid=$! seconds=$WATCHDOG"
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$ROOT/py312/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       HF_HOME=$ROOT/hf_home TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $REPO
PY=$ROOT/grpo312/bin/python
VER=592ffbd2eae0872750acbdba13db93b23f0a635a43e9bbba2e779bf607f0c107
ALT=1c7e12210822e709750a04525bc73bc1394b96725543f4b28f3861a0de0f7a64
DEV=50bdf39a65b059e67ad5f0520d1683a8ddd4648c388bcde298a0426f0efc5553
LIST=3116cff875f360f0e5177c1dbc8dada8cee80cef19928e89c533766d7ebe9461
T128=59ff419fce088f45a853e1d4fc17571c25225ad519a72d621e7e3a23fab6725a
PRE=14655daf1b1e7a928f3a2072d374a036f182581653b8199f9d30bf5cc6b82f65
SEEDS="20261220 20261221 20261222"
T0=$(date +%s)
printf 'stage\tstart\tend\tseconds\texit\n' > $BASE/stages.tsv

stage() {   # stage <名字> <命令…>：剩余预算当 timeout；返回命令的退出码（124 = 超时，99 = 预算用完没开始）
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

evalrun() {  # evalrun <名字> <权重目录> <种子>
  stage $1 $PY scripts/aplus/remote/lr_eval.py --repo $REPO --model_dir $2 --tokenizer_dir $MODEL --out $BASE/$1 \
    --dev_sha $DEV --verifier_sha $VER --alt_sha $ALT --seed $3 \
    --train_list data/aplus/diag96_train128.csv --train_sha $T128 --n_train 128
}

STATUS=ok
for S in $SEEDS; do
  evalrun eval_init_s$S $MODEL $S || { STATUS="eval_init_s$S 退出码 $?"; break; }
done
if [ "$STATUS" = ok ]; then
  stage train96 $PY scripts/aplus/remote/grpo_run.py --repo $REPO --model_dir $MODEL --out $BASE/train96 \
    --list data/aplus/lrpilot_1024.csv --list_sha $LIST --verifier_sha $VER --alt_sha $ALT --presample_sha $PRE \
    --epochs 3 --expect_steps 96 --lr 1e-6 --scheduler constant --require_const_lr
  rc=$?
  if [ $rc -ne 0 ]; then STATUS="train96 退出码 $rc"
  elif ! grep -q '^PILOT_DONE' $BASE/train96.log; then STATUS="train96 没跑完：$(grep -m1 PILOT_STOPPED $BASE/train96.log)"; fi
fi
W=$BASE/train96/final
N_EVAL96=0
if [ "$STATUS" = ok ] && [ -s $W/model.safetensors ]; then
  for S in $SEEDS; do
    evalrun eval_96_s$S $W $S || { STATUS="eval_96_s$S 退出码 $?"; break; }
    N_EVAL96=$((N_EVAL96 + 1))
  done
elif [ "$STATUS" = ok ]; then STATUS="没有第 96 步权重"; fi
if [ $N_EVAL96 -eq 3 ] && [ -d "$W" ]; then
  case "$W" in
    /root/autodl-tmp/step3/diag96/train96/final)
      { date '+%F %T'; ls -la $W; du -sb $W; } >> $BASE/deleted_weights.txt
      rm -rf -- "$W" && echo "DELETED $W";;
    *) echo "NOT_DELETED 路径不对：$W";;
  esac
elif [ -d "$W" ]; then
  echo "KEPT $W（第 96 步评测没全部完成，权重留着）"; { date '+%F %T'; echo KEPT; du -sb $W; } >> $BASE/deleted_weights.txt
fi
echo "STATUS $STATUS"
printf '%s\n%s\n' "$STATUS" "$(date '+%F %T')" > $BASE/DONE
echo "DONE $(date '+%F %T') total_seconds=$(( $(date +%s) - T0 ))"
w=0
while [ $w -lt $PULL_WAIT ] && [ ! -e $BASE/PULLED ]; do sleep 10; w=$((w + 10)); done
echo "PULL_WAIT seconds=$w pulled=$([ -e $BASE/PULLED ] && echo yes || echo no)"
echo "SHUTDOWN $(date '+%F %T')"
sync
/usr/bin/shutdown
