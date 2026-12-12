# judge_agreement.py 的测试。只用自己造的小数据，不读 results/ 里的文件：
# 重跑 judge 或改标注都不会让测试挂掉。
# 用法（在仓库根目录）：python scripts/test_judge_agreement.py
import sys
import traceback

import pandas as pd

from judge_agreement import binary, check_complete, human3, model_same, pair_label, three_class, top_label

NAN = float('nan')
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


def check_raises(name, fn, exc):
    global fails
    try:
        fn()
    except exc:
        print(f'ok    {name}')
        return
    except Exception as e:
        fails += 1
        print(f'FAIL  {name}\n      想要抛 {exc.__name__}，抛的是 {type(e).__name__}：{e}')
        return
    fails += 1
    print(f'FAIL  {name}\n      想要抛 {exc.__name__}，没抛')


def calls(rule_labels, statuses=None):
    """同一对的几次调用：status、rule_label 两列"""
    return pd.DataFrame({'status': statuses or ['ok'] * len(rule_labels), 'rule_label': rule_labels})


# pair_label
check('pair_label 两种顺序一样', lambda: pair_label(calls(['VARIANT', 'VARIANT'])), 'VARIANT')
check('pair_label 只剩一行', lambda: pair_label(calls(['VARIANT'])), 'FAILED')
check('pair_label 两种顺序不一样', lambda: pair_label(calls(['SAME', 'VARIANT'])), 'INCONSISTENT')
check('pair_label 有一行失败', lambda: pair_label(calls(['VARIANT', 'VARIANT'], ['ok', 'failed'])), 'FAILED')
check('pair_label 失败优先于不一致', lambda: pair_label(calls(['SAME', 'VARIANT'], ['ok', 'failed'])), 'FAILED')

# model_same
check('model_same 有一对 SAME', lambda: model_same(['VARIANT', 'SAME']), True)
check('model_same 没有 SAME', lambda: model_same(['DIFFERENT', 'INCONSISTENT']), False)
check('model_same 空列表', lambda: model_same([]), False)
check('model_same 传 Series（整数索引，groupby 给的就是这种）', lambda: model_same(pd.Series(['VARIANT', 'SAME'])), True)
check('model_same 传 Series 看值不看索引', lambda: model_same(pd.Series(['VARIANT'], index=['SAME'])), False)

# top_label
t = pd.DataFrame({'i': [7, 3, 5], 'J': [0.95, 0.95, 0.90], 'label': ['DIFFERENT', 'VARIANT', 'SAME']})
check('top_label J 一样取 i 小的', lambda: top_label(t), 'VARIANT')
check('top_label 行倒过来', lambda: top_label(t.iloc[::-1]), 'VARIANT')

# human3
check('human3 same', lambda: human3({'order': 1, 'label': 'same', 'reason': NAN}), 'SAME')
check('human3 number', lambda: human3({'order': 1, 'label': 'diff', 'reason': 'number'}), 'VARIANT')
check('human3 condition', lambda: human3({'order': 1, 'label': 'diff', 'reason': 'condition'}), 'DIFFERENT')
check('human3 number_condition',
      lambda: human3({'order': 1, 'label': 'diff', 'reason': 'number_condition'}), 'DIFFERENT')
check_raises('human3 unsure 要报错', lambda: human3({'order': 1, 'label': 'unsure', 'reason': NAN}), ValueError)
check_raises('human3 diff 没填 reason 要报错', lambda: human3({'order': 1, 'label': 'diff', 'reason': NAN}), ValueError)

# 三道题：1 一道触发人工 same；2 两道触发人工 same（J 高的那对模型判 VARIANT，J 低的判 SAME）；3 人工 diff/number
labels = pd.DataFrame({'order': [1, 2, 3], 'n_triggers': [1, 2, 1], 'label': ['same', 'same', 'diff'],
                       'reason': [NAN, NAN, 'number']})
pairs = pd.DataFrame({'order': [1, 2, 2, 3], 'i': [10, 20, 21, 30], 'J': [0.9, 0.9, 0.88, 0.9],
                      'label': ['SAME', 'VARIANT', 'SAME', 'INCONSISTENT']})

# check_complete
check('check_complete 齐全不报错', lambda: check_complete(labels, pairs), None)
check_raises('check_complete 缺一对要报错', lambda: check_complete(labels, pairs.iloc[:3]), ValueError)
check_raises('check_complete 整道题缺要报错', lambda: check_complete(labels, pairs[pairs.order != 1]), ValueError)

# binary：题 2 有一对 SAME 就算模型 same；题 3 INCONSISTENT 不算 SAME
check('binary model_same', lambda: binary(labels, pairs)['model_same'].tolist(), [True, True, False])
check('binary human_same', lambda: binary(labels, pairs)['human_same'].tolist(), [True, True, False])

# three_class：去掉题 2；题 3 的 INCONSISTENT 照样留在表里（算错）
check('three_class 去掉多道触发且人工 same', lambda: three_class(labels, pairs)[1], 1)
check('three_class 留下的题', lambda: three_class(labels, pairs)[0]['order'].tolist(), [1, 3])
check('three_class 模型取 J 最高那对', lambda: three_class(labels, pairs)[0]['model'].tolist(),
      ['SAME', 'INCONSISTENT'])
check('three_class 人工', lambda: three_class(labels, pairs)[0]['human'].tolist(), ['SAME', 'VARIANT'])

print('\n全部通过' if fails == 0 else f'\n{fails} 个没过')
sys.exit(1 if fails else 0)
