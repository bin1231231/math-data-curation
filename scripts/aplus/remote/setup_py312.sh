#!/bin/bash
# vLLM 0.31.0 在 Python 3.10 上起不来（3.10 的 inspect.getsourcelines 遇到装饰器参数里的 lambda + 嵌套括号会截断源码，
# triton 3.7.1 找不到 def 行）。改用 conda 建 Python 3.12 环境重装。（Claude Code 写，12-20）
set -euo pipefail
ROOT=/root/autodl-tmp
/root/miniconda3/bin/conda create -y -q -p $ROOT/py312 python=3.12 --override-channels -c https://mirrors.nju.edu.cn/anaconda/pkgs/main
$ROOT/py312/bin/python -m pip install -q -U pip --index-url https://mirrors.cloud.tencent.com/pypi/simple
$ROOT/py312/bin/python -m pip install -q vllm==0.31.0 pandas --index-url https://mirrors.cloud.tencent.com/pypi/simple
$ROOT/py312/bin/python - <<PY
import sys, torch, vllm, transformers
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__, "transformers", transformers.__version__, torch.cuda.get_device_name(0))
PY
echo PY312_DONE
