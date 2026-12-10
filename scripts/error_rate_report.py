"""
用途：读标注表，算 t = 0.85 的删错率、Wilson 95% 区间，以及 unsure 全算 diff / 全算 same 时的上下界。
输入：results/labels_085.csv（make_label_sheet.py 生成，label 列自己填 same / diff / unsure）
用法：python scripts/error_rate_report.py
"""
import pandas as pd

from error_rate import wilson


def main():
    df = pd.read_csv('results/labels_085.csv')
    total = len(df)
    df = df[df['label'].notna()]          # 只看标过的
    marked = len(df)
    print(f'已标{marked}道,共{total}道')
    ok = df['label'].isin(['same', 'diff', 'unsure'])
    assert ok.all(), f'label 里有不合法的值：{df.loc[~ok, "label"].unique()}'
    for col in ['label', 'reason', 'note']:
        print(df[col].value_counts(dropna=False), '\n')
    # 下面你写：same、diff、unsure 各几道 → 删错率（分母只算 same + diff）→ Wilson 区间
    #           → 上下界：unsure 全算 diff 时、全算 same 时的删错率各是多少
    same_num = (df['label']=='same').sum()
    diff_num = (df['label']=='diff').sum()
    unsure_num = (df['label']=='unsure').sum()
    assert same_num + diff_num > 0, '没有 same 或 diff 的标注，删错率的分母为 0'
    wrong_delete_rate = diff_num/(same_num+diff_num)
    lo, hi = wilson(diff_num, same_num+diff_num)
    print(f'删错率 {wrong_delete_rate:.1%}，95% 区间 [{lo:.1%}, {hi:.1%}]')
    wrong_delete_rate_all_diff = (diff_num+unsure_num)/(same_num+diff_num+unsure_num)
    wrong_delete_rate_all_same = diff_num/(same_num+diff_num+unsure_num)
    print(f'unsure全算diff删错率 {wrong_delete_rate_all_diff:.1%}')
    print(f'unsure全算same删错率 {wrong_delete_rate_all_same:.1%}')


if __name__ == '__main__':
    main()
