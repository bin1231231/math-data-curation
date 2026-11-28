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
    
    
    
