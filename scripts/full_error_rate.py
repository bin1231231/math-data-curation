"""
用途：用 LLM 判定的全量结果，算 t = 0.85 近似去重删掉的 66,151 道题里，模型判定删错的比例。
输入：data/judge_all_085_fixed.jsonl（scripts/fix_failed.py 的输出，每个 (j, i, swapped) 一行），
  用到 j, i, swapped, status, rule_label 五列。
判定：
  一对 (j, i)：两遍（A = j、B = i 和 A = i、B = j）都是 SAME 才算 SAME；有一遍 failed，或者第一遍 SAME
    但缺第二遍，算 FAILED；其余算 NOT_SAME。
  一道被删的题 j：它的触发对里有一对 SAME → same（删对）；没有 SAME 但有 FAILED → failed（判定失败）；
    其余 → diff（删错）。
输出：打印 same、diff、failed 各多少道，删错率 = diff / (same + diff)，failed 不进分母。
  这是全量，不是抽样，没有抽样误差；误差来自模型判错（留出集 70 道上二分类 70/70）。
用法（仓库根目录）：python scripts/full_error_rate.py
"""
import pandas as pd

ALL = 'data/judge_all_085_fixed.jsonl'
N_DELETED = 66151   # t = 0.85 删掉的题数


def pair_state(rows):
    """同一对 (j, i) 的所有行：第一遍一行；第一遍判了 SAME 的，还有第二遍一行。返回三种之一：
    'FAILED'：有一行 status 不是 ok；或者只有一行、它判了 SAME（第二遍缺了）
    'SAME'：两行，rule_label 都是 SAME
    'NOT_SAME'：其余情况（只有第一遍一行、不是 SAME；或者第二遍不是 SAME）"""
    if (rows['status'] != 'ok').any():
        return 'FAILED'
    if len(rows) == 1:
        assert not rows.iloc[0]['swapped'], '只有一行时它应该是第一遍（swapped=False），却是第二遍'
        if rows.iloc[0]['rule_label'] == 'SAME':
            return 'FAILED'
    if len(rows) == 2:
        if (rows['rule_label'] == 'SAME').all():
            return 'SAME'
    return 'NOT_SAME'


def item_state(states):
    """一道题所有触发对的 pair_state 列表 → 'same' / 'failed' / 'diff'
    有一个 'SAME' → 'same'；没有 SAME 但有 'FAILED' → 'failed'；其余 → 'diff'"""
    states = list(states)
    if 'SAME' in states:
        return 'same'
    elif 'FAILED' in states:
        return 'failed'
    return 'diff'


def main():
    df = pd.read_json(ALL, lines=True)
    # 0. 每个 (j, i, swapped) 只能有一行，有重复就 raise
    if df.duplicated(['j', 'i', 'swapped']).any():
        raise ValueError('有重复的 (j, i, swapped)')
    # 1. 按 (j, i) 分组，每组调 pair_state → 每对一行：j, i, state
    df_ji = df.groupby(['j', 'i']).apply(pair_state).reset_index(name='state')
    # 2. 按 j 分组，每组调 item_state → 每道题一行：j, state
    df_j = df_ji.groupby('j')['state'].apply(item_state)
    # 3. 题数必须等于 N_DELETED，不等就 raise
    if len(df_j) != N_DELETED:
        raise ValueError(f'题数 {len(df_j)}，应该是 {N_DELETED}')
    # 4. 打印删对、删错、判定失败各多少道；删错率 = 删错 / (删对 + 删错)
    res = df_j.value_counts()
    same_num = res.get('same', 0)
    diff_num = res.get('diff', 0)
    failed_num = res.get('failed', 0)
    print(f'same:{same_num}, diff:{diff_num}, failed:{failed_num}')
    print(f'删错率:{diff_num / (same_num + diff_num):.1%}')


if __name__ == '__main__':
    main()
