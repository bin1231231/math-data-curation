#!/bin/bash
# A+ 第 2 步三：在 AutoDL 上依次跑预采样 A、B（Claude Code 写，12-20）。每个模型一个进程，跑完释放显存再跑下一个。
# 用法（实例上）：cd /root/autodl-tmp/step2 && nohup bash run_presample.sh > ../logs/presample.log 2>&1 < /dev/null &
# 模型从 ModelScope 下载，文件已逐个对照 huggingface.co 官方 revision 核过（verify_models.py）；revision 记 HF commit。
set -uo pipefail
cd /root/autodl-tmp/step2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# FlashInfer 的 top-k / top-p 采样 kernel 要现场用 ninja + nvcc 编译（第二次失败就卡在这）。我们 top_p = 1、top_k 不限，
# 用不上截断，改走 vLLM 自带的 PyTorch 采样；PATH 里加上 py312/bin，别的地方要 ninja 时能找到。
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=/root/autodl-tmp/py312/bin:$PATH
PY=/root/autodl-tmp/py312/bin/python   # Python 3.12（setup_py312.sh）；3.10 的 venv 起不来 vLLM 0.31.0
SHA=14655daf1b1e7a928f3a2072d374a036f182581653b8199f9d30bf5cc6b82f65
nvidia-smi
$PY -c "import torch, vllm, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'vllm', vllm.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"
$PY -m pip list 2>/dev/null | grep -iE "^(nvidia-cuda-runtime|nvidia-cublas|nvidia-cuda-nvrtc|triton|flashinfer-python|torch) "
for spec in "A Qwen3-1.7B-Base ea980cb0a6c2ae4b936e82123acc929f1cec04c1 b0786a09cd6ee101cd8c90e30a5727beb8230544" \
            "B Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e 4855588ea1a12789f2e965e5f52a9e4a24c94b2a"; do
  set -- $spec
  echo "== $1 开始 $(date '+%F %T')"
  $PY presample.py --tag $1 --model_dir /root/autodl-tmp/models/$2 \
      --revision "$3（huggingface.co commit；文件从 ModelScope $4 下载，逐个按这个 commit 的官方清单核对一致）" --input presample_200.csv --input_sha256 $SHA \
      --out presample_$1 > ../logs/presample_$1.log 2>&1
  rc=$?
  echo "== $1 结束 $(date '+%F %T') 退出码 $rc"
done
echo PRESAMPLE_DONE
