#!/bin/bash
# 按通过率分层的 96 步试跑（Claude Code 写，12-22；规则用户 12-22 定，见 docs/PROJECT_STATE.md 决定 20 和
# scripts/aplus/strat96_report.py 文件开头）。实例自己跑完、自己关机，不等人。
# 用法（实例上）：setsid nohup bash scripts/aplus/remote/run_strat96.sh > /root/autodl-tmp/step3/strat96_launch.log 2>&1 < /dev/null &
# 顺序：起看门狗（4.5 小时后无论如何关机）→ 核 verifier 等输入的 sha256（对不上就不跑）→ 预采样 10,610 道 × 4 →
#   判分、分档、疑似清单、选题单（中间档 < 614 道就不训练）→ 题单 sha256 进日志 → 初始模型评 128 道 × 3 个种子 →
#   训练 96 步（最多 2 小时）→ 第 96 步评测（开发集 80 道 + 训练题 128 道，3 个种子）→ 删第 96 步权重（删前核路径和大小；
#   只有 3 次评测都成功才删）→ 写 DONE → 等 Mac 端写 PULLED（最多 30 分钟）→ /usr/bin/shutdown。
# 每段的时限 = min(这一段的上限, 剩余预算)；预算 14,100 秒 = 看门狗 16,200 − 等 PULLED 1,800 − 余量 300，保证 DONE 写在看门狗之前。
# SMOKE=1：开跑前的冒烟测试（320 道 → 32 道题单、1 步、1 个种子，输出到 strat96_smoke，不起看门狗、不关机），不进正式证据。
# 全部输出在 $BASE；脚本自己的 stdout / stderr 写进 $BASE/run_strat96.log。
set -uo pipefail
ROOT=/root/autodl-tmp
REPO=$ROOT/step3/repo4
MODEL=$ROOT/models/Qwen3-1.7B
REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e（huggingface.co commit；文件和 12-20 预采样 B 用的是同一份，sha256 见 run_meta.json 的 model_files）"
VER=3b5c5c49e5fe8004c8df354d2960728aa48b24656eb5e218624b60d281881c23
ALT=1c7e12210822e709750a04525bc73bc1394b96725543f4b28f3861a0de0f7a64
DEV=50bdf39a65b059e67ad5f0520d1683a8ddd4648c388bcde298a0426f0efc5553
PRE=14655daf1b1e7a928f3a2072d374a036f182581653b8199f9d30bf5cc6b82f65
WATCHDOG=16200
BUDGET=14100
PULL_WAIT=1800
if [ "${SMOKE:-0}" = 1 ]; then
  NAME=strat96_smoke; CAND=data/aplus/strat96_smoke_cand.csv; CAND_SHA=${SMOKE_CAND_SHA:?}; N_CAND=320; PSEED=1
  SEL_ARGS="--n_list 32 --n_mid 26 --min_mid 10 --n_eval 16"; N_EVAL=16; EPOCHS=1; STEPS=1; SEEDS="20261220"
else
  NAME=strat96; CAND=data/aplus/strat96_candidates.csv; N_CAND=10610; PSEED=20261226
  CAND_SHA=b675002883d7328b5cf5a4ecb619dd448f2fab5c1dc60a30ab749f8190fb718d
  SEL_ARGS=""; N_EVAL=128; EPOCHS=3; STEPS=96; SEEDS="20261220 20261221 20261222"
fi
BASE=$ROOT/step3/$NAME
LIST_F=data/aplus/${NAME}_1024.csv
EVAL_F=data/aplus/${NAME}_train128.csv
test -e $BASE && { echo "$BASE 已存在，不覆盖"; exit 1; }
mkdir -p $BASE
exec > $BASE/run_strat96.log 2>&1
echo "START $(date '+%F %T') name=$NAME"
if [ $NAME = strat96 ]; then
  setsid nohup bash -c "sleep $WATCHDOG; echo \"WATCHDOG_SHUTDOWN \$(date '+%F %T')\" >> $BASE/watchdog.log; sync; /usr/bin/shutdown" > /dev/null 2>&1 < /dev/null &
  echo "WATCHDOG_STARTED pid=$! seconds=$WATCHDOG"
fi
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$ROOT/py312/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       HF_HOME=$ROOT/hf_home TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY312=$ROOT/py312/bin/python      # 预采样：和 12-20 预采样同一个环境
PY=$ROOT/grpo312/bin/python       # 训练、评测：和 diag96 同一个环境
T0=$(date +%s)
printf 'stage\tstart\tend\tseconds\texit\n' > $BASE/stages.tsv

stage() {   # stage <名字> <上限秒> <命令…>；返回命令的退出码（124 = 超时，99 = 预算用完没开始）
  local name=$1 cap=$2; shift 2
  local left=$(( BUDGET - ($(date +%s) - T0) ))
  if [ $left -le 0 ]; then echo "BUDGET_EXCEEDED before $name"; printf '%s\t-\t-\t-\tskipped_budget\n' $name >> $BASE/stages.tsv; return 99; fi
  [ $left -gt $cap ] && left=$cap
  local s=$(date +%s)
  echo "STAGE_START $name $(date '+%F %T') limit=${left}s"
  timeout --signal=TERM --kill-after=60 ${left}s "$@" > $BASE/$name.log 2>&1
  local rc=$?
  local e=$(date +%s)
  printf '%s\t%s\t%s\t%s\t%s\n' $name "$(date -d @$s '+%F %T')" "$(date -d @$e '+%F %T')" $((e - s)) $rc >> $BASE/stages.tsv
  echo "STAGE_END $name rc=$rc seconds=$((e - s))"
  return $rc
}

evalrun() {  # evalrun <名字> <权重目录> <种子> [--no_dev]
  local n=$1 w=$2 s=$3; shift 3
  stage $n 900 $PY scripts/aplus/remote/lr_eval.py --repo $REPO --model_dir $w --tokenizer_dir $MODEL --out $BASE/$n \
    --dev_sha $DEV --verifier_sha $VER --alt_sha $ALT --seed $s --train_list $EVAL_F --train_sha $EVAL_SHA --n_train $N_EVAL "$@"
}

s256() { sha256sum "$1" | cut -d' ' -f1; }

# ---------- 0. 核输入 ----------
STATUS=ok
cd $REPO || STATUS="没有 $REPO"
echo "VERIFIER_SHA256 $(s256 scripts/aplus/verifier.py)"
echo "VERIFIER_EXPECT $VER"
for spec in "scripts/aplus/verifier.py $VER" "data/aplus/alt_answers_v1.csv $ALT" "data/aplus/dev_eval_80.csv $DEV" \
            "data/aplus/presample_200.csv $PRE" "$CAND $CAND_SHA"; do
  set -- $spec
  [ "$(s256 $1)" = "$2" ] || STATUS="$1 的 sha256 对不上，不跑"
done
for f in $LIST_F $EVAL_F; do [ -e $f ] && STATUS="$f 已存在，不覆盖"; done
find scripts data -type f -not -path '*__pycache__*' | sort | xargs sha256sum > $BASE/repo_sha256.txt
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader
echo "INPUT_CHECK $STATUS"

# ---------- 1. 预采样（初始权重，每题 4 次） ----------
if [ "$STATUS" = ok ]; then
  mkdir -p $BASE/presample
  stage presample_gen 5400 $PY312 scripts/aplus/presample.py --tag B --model_dir $MODEL --revision "$REV" --input $CAND --input_sha256 $CAND_SHA \
    --expect_n $N_CAND --seed $PSEED --out $BASE/presample/presample_B || STATUS="预采样 退出码 $?"
fi
# ---------- 2. 判分、分档、选题单 ----------
TRAIN=no
if [ "$STATUS" = ok ]; then
  stage select_lists 1200 $PY scripts/aplus/remote/strat96_select.py --repo $REPO --cand $CAND --cand_sha $CAND_SHA \
    --presample $BASE/presample/presample_B.jsonl --verifier_sha $VER --alt_sha $ALT --dev_sha $DEV --out $BASE/select $SEL_ARGS || STATUS="选题单 退出码 $?"
fi
if [ "$STATUS" = ok ]; then
  if grep -q '^SELECT_DONE train=yes' $BASE/select_lists.log; then
    TRAIN=yes
    cp -n $BASE/select/strat96_1024.csv $LIST_F && cp -n $BASE/select/strat96_train128.csv $EVAL_F
    LIST_SHA=$(s256 $BASE/select/strat96_1024.csv); EVAL_SHA=$(s256 $BASE/select/strat96_train128.csv)
    echo "TRAIN_LIST_SHA256 $LIST_SHA"
    echo "EVAL_LIST_SHA256 $EVAL_SHA"
    [ "$(s256 $LIST_F)" = "$LIST_SHA" ] && [ "$(s256 $EVAL_F)" = "$EVAL_SHA" ] || STATUS="题单拷进镜像后 sha256 对不上"
    grep -q "\"strat96_1024.csv\": \"$LIST_SHA\"" $BASE/select/select_manifest.json || STATUS="题单 sha256 和 select_manifest 对不上"
  elif grep -q '^SELECT_DONE train=no' $BASE/select_lists.log; then STATUS="中间档不够，按规则不训练"
  else STATUS="选题单没写 SELECT_DONE"; fi
fi
# ---------- 3. 初始模型评 128 道（开发集用 diag96 存下的，不重新采样） ----------
if [ "$STATUS" = ok ]; then
  for S in $SEEDS; do
    evalrun eval_init_s$S $MODEL $S --no_dev || { STATUS="eval_init_s$S 退出码 $?"; break; }
  done
fi
# ---------- 4. 训练 ----------
if [ "$STATUS" = ok ]; then
  stage train96 7200 $PY scripts/aplus/remote/grpo_run.py --repo $REPO --model_dir $MODEL --out $BASE/train96 \
    --list $LIST_F --list_sha $LIST_SHA --verifier_sha $VER --alt_sha $ALT --presample_sha $PRE \
    --epochs $EPOCHS --expect_steps $STEPS --lr 1e-6 --scheduler constant --require_const_lr
  rc=$?
  if [ $rc -ne 0 ]; then STATUS="train96 退出码 $rc（124 = 超时）"
  elif ! grep -q '^PILOT_DONE' $BASE/train96.log; then STATUS="train96 没跑完：$(grep -m1 PILOT_STOPPED $BASE/train96.log)"; fi
fi
# ---------- 5. 第 96 步评测，删权重 ----------
W=$BASE/train96/final
N_OK=0; N_SEED=$(echo $SEEDS | wc -w)
if [ "$STATUS" = ok ] && [ -s $W/model.safetensors ]; then
  for S in $SEEDS; do
    evalrun eval_96_s$S $W $S || { STATUS="eval_96_s$S 退出码 $?"; break; }
    N_OK=$((N_OK + 1))
  done
elif [ "$STATUS" = ok ]; then STATUS="没有第 96 步权重"; fi
if [ -d "$W" ]; then
  if [ $N_OK -eq $N_SEED ]; then
    case "$W" in
      /root/autodl-tmp/step3/strat96/train96/final|/root/autodl-tmp/step3/strat96_smoke/train96/final)
        { date '+%F %T'; ls -la $W; du -sb $W; } >> $BASE/deleted_weights.txt
        rm -rf -- "$W" && echo "DELETED $W";;
      *) echo "NOT_DELETED 路径不对：$W";;
    esac
  else
    echo "KEPT $W（第 96 步评测没全部完成，权重留着）"; { date '+%F %T'; echo KEPT; du -sb $W; } >> $BASE/deleted_weights.txt
  fi
fi
echo "STATUS $STATUS"
printf '%s\n%s\n' "$STATUS" "$(date '+%F %T')" > $BASE/DONE
echo "DONE $(date '+%F %T') total_seconds=$(( $(date +%s) - T0 ))"
[ $NAME = strat96 ] || exit 0
w=0
while [ $w -lt $PULL_WAIT ] && [ ! -e $BASE/PULLED ]; do sleep 10; w=$((w + 10)); done
echo "PULL_WAIT seconds=$w pulled=$([ -e $BASE/PULLED ] && echo yes || echo no)"
echo "SHUTDOWN $(date '+%F %T')"
sync
/usr/bin/shutdown
