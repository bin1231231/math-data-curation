#!/bin/bash
# 第 3 步 GRPO 试跑环境（Claude Code 写，12-21）。
# 预采样用的 py312 不动：另建 venv grpo312，--system-site-packages 继承 py312 已装的 torch 2.13.0 / vLLM 0.31.0 /
# transformers 5.17.0，只在 grpo312 里新增 TRL 和 verifier 要的包。
# 约束文件 = py312 当前的 pip freeze，pip 想升降这些已装包时直接报错，不会悄悄换版本。
set -euo pipefail
ROOT=/root/autodl-tmp
VENV=$ROOT/grpo312
IDX=https://mirrors.cloud.tencent.com/pypi/simple
test -e $VENV && { echo "$VENV 已存在，不覆盖"; exit 1; }
mkdir -p $ROOT/step3
$ROOT/py312/bin/python -m pip freeze > $ROOT/step3/py312_freeze_before.txt
$ROOT/py312/bin/python -m venv --system-site-packages $VENV
$VENV/bin/python -m pip install -q -c $ROOT/step3/py312_freeze_before.txt --index-url $IDX \
  trl==1.20.0 math-verify==0.9.0 latex2sympy2_extended==1.11.0 antlr4-python3-runtime==4.13.2
$ROOT/py312/bin/python -m pip freeze > $ROOT/step3/py312_freeze_after.txt
cmp $ROOT/step3/py312_freeze_before.txt $ROOT/step3/py312_freeze_after.txt && echo "py312 未改动"
$VENV/bin/python -m pip freeze --local > $ROOT/step3/grpo312_local_freeze.txt
cat $ROOT/step3/grpo312_local_freeze.txt
$VENV/bin/python - <<PY
import sys, torch, vllm, transformers, trl, accelerate, datasets, math_verify
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__,
      "transformers", transformers.__version__, "trl", trl.__version__, "accelerate", accelerate.__version__,
      "datasets", datasets.__version__, torch.cuda.get_device_name(0))
from trl.import_utils import is_vllm_available
print("trl is_vllm_available", is_vllm_available())
from trl import GRPOTrainer, GRPOConfig
print("GRPO import ok")
PY
echo GRPO_ENV_DONE
