# judge_agreement.py 的测试。用法（在仓库根目录）：
#   python scripts/test_judge_agreement.py
import sys
import traceback

import pandas as pd

from judge_agreement import pair_label, model_same, top_label, human3

judge = pd.read_csv('results/judge_085_v3.csv')
labels = pd.read_csv('results/labels_085.csv')
fails = 0


def check(name, fn, want):
    global fails
    try:
        got = fn()
    except Exception:
        fails += 1
        print(f'ERROR {name}')
        traceback.print_exc()
        print()
        return
    try:
        ok = bool(got == want)
    except Exception:
        ok = False
    if ok:
        print(f'ok    {name}')
    else:
        fails += 1
        print(f'FAIL  {name}\n      想要：{want!r}\n      得到：{got!r}')


rows = judge[judge.order == 14]
bad_label = rows.copy()
bad_label['rule_label'] = ['SAME', 'VARIANT']
bad_status = rows.copy()
bad_status['status'] = ['ok', 'error']
check('pair_label 正常', lambda: pair_label(rows), 'VARIANT')
check('pair_label 只剩一行', lambda: pair_label(rows.iloc[:1]), 'FAILED')
check('pair_label 两种顺序不一样', lambda: pair_label(bad_label), 'INCONSISTENT')
check('pair_label 有一行失败', lambda: pair_label(bad_status), 'FAILED')

check('model_same 有一对 SAME', lambda: model_same(['VARIANT', 'SAME']), True)
check('model_same 没有 SAME', lambda: model_same(['DIFFERENT', 'INCONSISTENT']), False)
check('model_same 空列表', lambda: model_same([]), False)

t = pd.DataFrame({'i': [7, 3, 5], 'J': [0.95, 0.95, 0.90],
                  'label': ['DIFFERENT', 'VARIANT', 'SAME']})
check('top_label J 一样取 i 小的', lambda: top_label(t), 'VARIANT')
check('top_label 行倒过来', lambda: top_label(t.iloc[::-1]), 'VARIANT')

check('human3 same', lambda: human3(labels[labels.order == 9].iloc[0]), 'SAME')
check('human3 condition', lambda: human3(labels[labels.order == 23].iloc[0]), 'DIFFERENT')
check('human3 number', lambda: human3(labels[labels.order == 25].iloc[0]), 'VARIANT')

print('\n全部通过' if fails == 0 else f'\n{fails} 个没过')
sys.exit(1 if fails else 0)
