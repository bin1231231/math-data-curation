import pandas as pd
from exact_dedup import normalize, group_exact
from collections import Counter
import random   # 放到文件开头

df = pd.read_parquet('data/raw/numinamath15.parquet')
df['norm'] = df['problem'].map(normalize)
norm_len = df["norm"].str.len()
df = df[norm_len!=0].reset_index(drop=True)
groups = group_exact(list(df['norm']))
sources = list(df['source'])
cols = ['source','answer','problem_is_valid','solution_is_valid']   
shown = 0
for value in groups.values():
    # 条件是组里不止 1 条、第一条是 amc_aime、后面那几条里有 aops_forum
    if len(value)>1 and sources[value[0]] == 'amc_aime' and 'aops_forum' in [sources[i] for i in value[1:]]:
        for i in value:
            print(df.iloc[i][cols].to_dict())
            print('solution:', str(df.iloc[i]['solution'])[:300])
        print('-----')
        shown += 1
        if shown == 3:
            break

has_checkable = list(df['solution'].notna() & df['answer'].notna() & ~df['answer'].isin(['','proof','notfound']))   # 每行 True / False
df['has_checkable'] = has_checkable
print(df.groupby('source')['has_checkable'].mean().round(3).sort_values())

def pick_keep(value, has_checkable):
    """
    输入：一组的位置列表 value；has_checkable（solution 不是 NaN，且 answer 不是 NaN、''、proof、notfound 时为 True，即有可自动核对的最终答案）
    输出：这组留下哪一行（返回位置）。
    规则：多份满足时留文件里最靠前的那份，都不满足时留 value[0]。
    """
    for i in value:
        if has_checkable[i]:
            return i
    return value[0]

assert pick_keep([0,2,4],[False,True,True,False,True]) == 2
assert pick_keep([0,2,4],[False,False,False,False,False]) == 0

# 统计：有多少个重复组，pick_keep 选的不是 value[0]
count = 0
for value in groups.values():
    if len(value) > 1:
        pick = pick_keep(value,has_checkable)
        if pick != value[0]:
            count += 1
print(count)

big = max(groups.values(), key=len)
for i in big:
    print(sources[i])
    print(df.iloc[i]['answer'])
    print(str(df.iloc[i]['solution'])[:150])
    print('-------------')


answers = list(df['answer'])


def answers_conflict(value, has_checkable, answers):
    """
    输入：一组的位置列表 value；has_checkable；answers（每行的 answer）。
    输出：True / False。组里有答案的那几份，answer 不止一种 → True；有答案的不到 2 份 → False。
    """
    # 你来写（提示：几种不同的 answer，用 set 来数）
    different_answer = set()
    for i in value:
        if has_checkable[i]:
            different_answer.add(answers[i])
            
    return len(different_answer) > 1

assert answers_conflict([0, 1, 2],[True, True, False],['1', '2', 'x']) == True
assert answers_conflict([0, 1],[True, True],['1', '1']) == False
assert answers_conflict([0, 1],[True, False],['1', 'x']) == False
# 统计：重复组里有多少组 answers_conflict 为 True；这些组按 value[0] 的 source 用 Counter 计数
c = Counter()
answers_conflict_count = 0
conflict_list = []
for value in groups.values():
    if len(value)>1 and answers_conflict(value,has_checkable,answers):
        answers_conflict_count += 1
        c[sources[value[0]]] += 1
        conflict_list.append(value)
print(answers_conflict_count,c)

random.seed(0)
for value in random.sample(conflict_list, 10):
    print(sources[value[0]])
    temp = []
    for i in value:
        if has_checkable[i]:
            temp.append(answers[i])
    print(temp)
    print('-----')