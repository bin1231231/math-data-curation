import unicodedata
import pandas as pd

trans_table = str.maketrans({"。": ".", "“":'"',"”":'"'})
def normalize(text, nfkc=True, space='remove'):
    """
    nfkc：是否先做 NFKC。
    space：'remove' 去掉所有空白；'collapse' 连续空白合并成一个空格（首尾的空白去掉）。
    """
    if nfkc:
        text = unicodedata.normalize("NFKC", text)
    text = text.translate(trans_table)
    tokens = text.lower().split()
    if space == 'remove':
        return ''.join(tokens)
    else:
        return ' '.join(tokens)
        
    

def group_exact(norm_texts):
    """
    输入：规范化后的题目列表。
    输出：dict，key 是规范化文本，value 是这段文本出现的位置列表。
    例：['a', 'b', 'a', 'a'] -> {'a': [0, 2, 3], 'b': [1]}
    """
    groups = {}
    for i, t in enumerate(norm_texts):
        if t in groups:
            groups[t].append(i)
        else:
            groups[t] = [i]       
    return groups

def test_normalize():
    assert normalize("  Find   x. ") == normalize("find x.")
    assert normalize("Ｆｉｎｄ　ｘ＋１＝２") == normalize("find x+1=2")
    assert normalize("求 x，使得 x＞1") == normalize("求 x,使得 x>1")
    assert normalize("Tom has 5 apples.") != normalize("Tom has 6 apples.")
    assert normalize("") == ""
    assert normalize("求x。") == normalize("求x.")
    assert normalize("“x”") == normalize('"x"')
    assert normalize("Find  x . ", space='collapse') == "find x ."
    assert normalize("Find  x . ") == "findx."
    assert normalize("x²") == normalize("x2")
    assert normalize("x²", nfkc=False) != normalize("x2", nfkc=False)
    print("all tests passed")


if __name__ == "__main__":
    test_normalize()
    assert group_exact(['a', 'b', 'a', 'a']) == {'a': [0, 2, 3], 'b': [1]}
    df = pd.read_parquet('data/raw/numinamath15.parquet')
    df['norm'] = df['problem'].map(normalize)
    norm_len = df["norm"].str.len()
    norm_empty_count = (norm_len == 0).sum()
    print("norm为空的数量：",norm_empty_count)
    df = df[norm_len!=0].reset_index(drop=True)
    groups = group_exact(list(df['norm']))
    total_problems_num = len(df)
    different_problems_num = len(groups)
    need_to_delete = total_problems_num - different_problems_num
    repeat_rate = round(need_to_delete/total_problems_num*100,2)
    repeat_group_num = 0
    groups_value = list(groups.values())
    for x in groups_value:
        if len(x) > 1:
            repeat_group_num += 1
    groups_value.sort(key=lambda x:len(x),reverse=True)       
    
    print('过滤后的总题数：',total_problems_num)
    print('不同的题目数量：',different_problems_num)
    print('精确去重要删掉的题目数量：',need_to_delete)
    print('重复率：',repeat_rate,"%")
    print('重复组数量：',repeat_group_num)
    
    for x in groups_value[:3]:
        first_pos = x[0]
        size = len(x)
        print('组大小：',size)
        print('source：',df.iloc[first_pos]['source'])
        print('problem：',df.iloc[first_pos]['problem'][:200])
        print()