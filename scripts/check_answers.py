"""开场检查（工具脚本）：
1. answer 里不含任何数字的值，按出现次数排，看 NaN、''、proof、notfound 之外有没有别的占位写法
2. answer 是 notfound 的行里，solution 带 \\boxed 的有多少
"""
import pandas as pd

df = pd.read_parquet('data/raw/numinamath15.parquet')
ans = df['answer']

# 1. 不含数字的 answer（NaN 单独数，不进表）
s = ans.dropna().astype(str)
no_digit = s[~s.str.contains(r'\d', regex=True)]
print('answer 总行数:', len(ans), ' NaN:', ans.isna().sum())
print('不含数字的行数:', len(no_digit), ' 不同的值:', no_digit.nunique())
vc = no_digit.value_counts()
print('\n前 40 个（repr 显示，能看出空格和反斜杠）:')
for value, count in vc.head(40).items():
    print(f'{count:>8,}  {value!r}')

# 2. notfound 的行里，solution 带 \boxed 的比例
nf = df[ans == 'notfound']
has_boxed = nf['solution'].fillna('').str.contains(r'\boxed', regex=False)
print(f'\nnotfound 行数: {len(nf):,}  其中 solution 带 \\boxed: {has_boxed.sum():,} ({has_boxed.mean():.1%})')
