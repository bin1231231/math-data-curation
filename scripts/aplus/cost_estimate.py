"""
A+ 第 2 步四：按预采样实测的吞吐，估 U、V 各训练一次加试跑的生成 token、GPU 小时和费用（Claude Code 写，12-20）。

实测（读 presample.py 的输出）：每个回答平均生成 token、平均 prompt token、vLLM 生成吞吐（200 道 × 4 个回答一次性交给
  vLLM，不含加载和预热）、vLLM 加载用时。
推测（今天测不到，12-21 试跑后用实测替换；每个都给低 / 中 / 高三档）：
  - 训练时的生成吞吐：训练每一步只交一批题，并发比预采样的 800 个少，中间还要同步权重 → 实测吞吐 × 系数
  - 反向传播等训练计算：每个 token 约 k × N 次浮点运算。N = 参数量；k = 6（策略模型前向 + 反向）+ 2（参考模型前向，
    算 KL 时）+ 2（旧策略前向，算重要性比时；每批只更新一次的框架可以省）；token = prompt + 回答
  - A800 bf16 峰值 312 TFLOPS（按 A100 规格；A800 是 A100 的出口版、算力相同，A800 PCIe 的官方表没查到）× MFU
  - 每次训练的固定开销：建训练进程、加载两份模型、初始化 vLLM、存 checkpoint
  - 训练过程中回答长度会变；另给一个上界：所有回答都到 max_tokens 2048
待用户定：试跑规模（这里先按 1 次、128 道 × 4 个回答）。不含评测（测试、开发集上的生成）。
价格：AutoDL A800 80GB 按量 5.59 元 / 小时（用户 12-20 告知）。
输出（已存在就拒绝写）：data/aplus/step2_sections/cost.md
用法（仓库根目录）：python scripts/aplus/cost_estimate.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

DIR = Path('data/aplus/presample')
OUT = Path('data/aplus/step2_sections/cost.md')
PRICE = 5.59                       # 元 / GPU 小时
RUN_PROBLEMS, N_SAMPLES = 1024, 4  # 示例规模（用户 12-20）：每组 1,024 道 × 4 个回答，1 个 epoch
TRIAL_PROBLEMS = 128               # 待用户定
N_PARAMS = 3_441_185_608 / 2       # Qwen3-1.7B-Base model.safetensors 字节数 ÷ 2（bf16），约 1.72e9
PEAK = 312e12
# 三档：(训练时生成吞吐 / 实测, k, MFU, 每次固定开销小时)
CASES = {'低': (1.0, 6, 0.40, 0.15), '中': (0.6, 8, 0.25, 0.25), '高': (0.35, 10, 0.15, 0.5)}


def main():
    if OUT.exists():
        sys.exit(f'拒绝：{OUT} 已存在，不覆盖')
    L = ['## 四、GPU 和费用', '',
         '### 实测（来自预采样，A800 80GB PCIe 一张，vLLM，200 道 × 4 个回答一次性提交）', '',
         '| | A | B |', '|---|---|---|']
    m = {}
    for t in ['A', 'B']:
        meta = json.loads((DIR / f'presample_{t}.meta.json').read_text(encoding='utf-8'))
        g = pd.read_json(DIR / f'presample_{t}.jsonl', lines=True)
        m[t] = dict(gen=g['n_gen_tokens'].mean(), prompt=g['n_prompt_tokens'].mean(),
                    thr=meta['gen_tokens_per_second'], gen_s=meta['generate_seconds'], load=meta['load_seconds'],
                    n=len(g), gpu=meta['gpu'], trunc=(g['finish_reason'] == 'length').mean())
    for key, name in [('gpu', 'GPU'), ('n', '回答数'), ('gen', '平均生成 token / 回答'), ('prompt', '平均 prompt token'),
                      ('trunc', '截断占比（finish_reason = length）'), ('thr', '生成吞吐（token / 秒）'),
                      ('gen_s', '800 个回答生成用时（秒）'), ('load', 'vLLM 加载用时（秒）')]:
        f = (lambda v: f'{v:.1%}') if key == 'trunc' else (lambda v: f'{v:,.1f}' if isinstance(v, float) else str(v))
        L.append(f'| {name} | {f(m["A"][key])} | {f(m["B"][key])} |')

    L += ['', '### 推测用的假设（12-21 试跑后用实测替换）', '',
          '| 档 | 训练时生成吞吐 / 预采样实测 | 每 token 训练计算 k × N | MFU | 每次训练固定开销 |', '|---|---|---|---|---|']
    for c, (r, k, mfu, oh) in CASES.items():
        L.append(f'| {c} | {r:.0%} | {k} × {N_PARAMS / 1e9:.2f}e9 | {mfu:.0%} | {oh * 60:.0f} 分钟 |')
    L += ['', f'峰值算力按 {PEAK / 1e12:.0f} TFLOPS（bf16，A100 规格；A800 PCIe 官方表未查到）。'
          f'N = Base 权重文件 3,441,185,608 字节 ÷ 2。试跑按 1 次 × {TRIAL_PROBLEMS} 道 × {N_SAMPLES} 个回答（规模待用户定）。',
          '', '### 估算（单卡顺序跑；U、V 各 1 次 + 试跑 1 次）', '',
          '| 起点模型 | 档 | 每次训练：生成 token | 生成 GPU 小时 | 训练计算 GPU 小时 | 固定开销 | 每次合计（小时） | '
          'U + V + 试跑（小时） | 费用（元） |', '|---|---|---:|---:|---:|---:|---:|---:|---:|']

    def one(t, n_prob, gen_len, case):
        r, k, mfu, oh = CASES[case]
        n_resp = n_prob * N_SAMPLES
        gen_tok = n_resp * gen_len
        h_gen = gen_tok / (m[t]['thr'] * r) / 3600
        h_train = n_resp * (gen_len + m[t]['prompt']) * k * N_PARAMS / (PEAK * mfu) / 3600
        return gen_tok, h_gen, h_train, oh, h_gen + h_train + oh

    for t in ['A', 'B']:
        for c in CASES:
            gen_tok, h_gen, h_train, oh, h_run = one(t, RUN_PROBLEMS, m[t]['gen'], c)
            h_all = 2 * h_run + one(t, TRIAL_PROBLEMS, m[t]['gen'], c)[4]
            L.append(f'| {t} | {c} | {gen_tok / 1e6:.2f}M | {h_gen:.2f} | {h_train:.2f} | {oh:.2f} | {h_run:.2f} | '
                     f'{h_all:.2f} | {h_all * PRICE:.0f} |')
        gen_tok, h_gen, h_train, oh, h_run = one(t, RUN_PROBLEMS, 2048, '高')
        h_all = 2 * h_run + one(t, TRIAL_PROBLEMS, 2048, '高')[4]
        L.append(f'| {t} | 上界：回答全到 2048 + 高档 | {gen_tok / 1e6:.2f}M | {h_gen:.2f} | {h_train:.2f} | {oh:.2f} | '
                 f'{h_run:.2f} | {h_all:.2f} | {h_all * PRICE:.0f} |')
    L += ['', '- 每次训练的回答数 = 1,024 × 4 = 4,096；生成 token = 4,096 × 预采样实测的平均生成长度（上界行按 2,048）。',
          '- 生成 GPU 小时 = 生成 token ÷（实测吞吐 × 系数）；训练计算 GPU 小时 = 4,096 ×（平均 prompt + 平均回答）× k × N'
          ' ÷（312 TFLOPS × MFU）。两者都是推测，分母和系数见上表。',
          '- 不含：评测生成、多次重跑、排错时间、实例开着没跑任务的时间（按量计费，开机就计费）。']
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('x', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
