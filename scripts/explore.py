import pandas as pd

path = 'data/raw/numinamath15.parquet'
df = pd.read_parquet(path)
print('行数：',df.shape[0])
print('列名：',df.columns)
print()

print(df.value_counts('source'))
print()

problems = df['problem']
problem_len = problems.str.len()
print(problem_len.describe())
print()

samples = df.sample(3, random_state=0)
sample_problems = samples['problem']
sample_source = samples['source']
print('样例：')
for i in range(len(samples)):
    print(sample_source.iloc[i])
    print(sample_problems.iloc[i][:300])
    print()


empty = df[problem_len == 0]
print('空题数量：', len(empty))
empty_first2 = empty.head(2)
for i in range(len(empty_first2)):
    print(empty_first2['source'].iloc[i])
    print(repr(empty_first2['problem'].iloc[i]))
print()

less20 = df[problem_len<20]
print("problem长度小于20的数量：",len(less20))
less20_first2 = less20.head(2)
for i in range(len(less20_first2)):
    print(less20_first2['source'].iloc[i])
    print(less20_first2['problem'].iloc[i])
print()


maxlen_id = problem_len.idxmax()
print('最长问题的source：',df['source'].loc[maxlen_id])
print('最长问题的前300个字符：',problems.loc[maxlen_id][:300])
print()

print(df.value_counts('synthetic'))
print()

print(pd.crosstab(df['source'], df['synthetic']))