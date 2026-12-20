#!/bin/bash
# A+ 第 2 步三：AutoDL 上的预采样环境（Claude Code 写，12-20）。在实例上用 nohup 跑：
#   nohup bash setup_presample.sh > /root/autodl-tmp/logs/setup3.log 2>&1 < /dev/null &
# ① 模型下载。AutoDL 12 月起停了学术加速，实例直连 huggingface.co 被重置；第一次改走 hf-mirror.com，
#    实测约 0.6 MB/s 且镜像提示出口流量将被限，20:20 停掉。这一版改从 ModelScope（Qwen 官方组织）下载，
#    固定 ModelScope commit；下载前已在本地核对：两边 LFS 文件（权重、Qwen3-1.7B 的 tokenizer.json）sha256 相同、
#    其余文件大小相同。下完用 verify_models.py 对照 huggingface.co 官方 revision 的文件清单逐个核校验值
#    （.gitattributes 两边不同、不参与加载，不下也不核；ModelScope 多出的 configuration.json 不下）。
# ② 装 vllm==0.31.0（依赖 torch 2.13.0，自带 CUDA 13.0.3 运行时；驱动 590.48 支持到 CUDA 13.1），走阿里云 PyPI 镜像（https）。
# ①② 并行；两边都成功才打印 SETUP_DONE。
set -euo pipefail
ROOT=/root/autodl-tmp
mkdir -p $ROOT/logs $ROOT/models $ROOT/step2 $ROOT/pipcache
export PIP_CACHE_DIR=$ROOT/pipcache
[ -d $ROOT/venv ] || /root/miniconda3/bin/python -m venv $ROOT/venv

download() {  # $1 = 目录名，$2 = HF commit，$3 = ModelScope commit，其余 = 文件
  local name=$1 hf=$2 ms=$3; shift 3
  local d=$ROOT/models/$name
  mkdir -p $d
  for f in "$@"; do
    curl -sSfL --retry 8 --retry-delay 10 --retry-all-errors -C - -o "$d/$f" \
      "https://modelscope.cn/api/v1/models/Qwen/$name/repo?Revision=$ms&FilePath=$f"
    echo "下好 $name/$f $(stat -c %s "$d/$f") 字节"
  done
  printf 'huggingface.co Qwen/%s %s\nmodelscope.cn Qwen/%s %s\n' $name $hf $name $ms > $d/revision.txt
}

(
  download Qwen3-1.7B-Base ea980cb0a6c2ae4b936e82123acc929f1cec04c1 b0786a09cd6ee101cd8c90e30a5727beb8230544 \
    LICENSE README.md config.json generation_config.json merges.txt model.safetensors \
    tokenizer.json tokenizer_config.json vocab.json
  download Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e 4855588ea1a12789f2e965e5f52a9e4a24c94b2a \
    LICENSE README.md config.json generation_config.json merges.txt model-00001-of-00002.safetensors \
    model-00002-of-00002.safetensors model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json
  $ROOT/venv/bin/python $ROOT/verify_models.py $ROOT/hf_official_files.json
  echo MODELS_OK
) > $ROOT/logs/setup3_models.log 2>&1 &
PM=$!

(
  $ROOT/venv/bin/pip install -q -U pip --index-url https://mirrors.aliyun.com/pypi/simple
  $ROOT/venv/bin/pip install -q vllm==0.31.0 pandas --index-url https://mirrors.aliyun.com/pypi/simple
  $ROOT/venv/bin/python -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'vllm', vllm.__version__, 'gpu', torch.cuda.get_device_name(0), torch.cuda.is_available())"
  echo PIP_OK
) > $ROOT/logs/setup3_pip.log 2>&1 &
PP=$!

rc=0
wait $PM || { echo "模型下载或核对失败，见 logs/setup3_models.log"; rc=1; }
wait $PP || { echo "vllm 安装失败，见 logs/setup3_pip.log"; rc=1; }
[ $rc = 0 ] && echo SETUP_DONE
exit $rc
