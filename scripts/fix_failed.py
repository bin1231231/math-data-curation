"""
用途：处理 judge_all.py 全量里重跑也救不回来的 failed 行。不改 data/judge_all_085.jsonl，结果另存。
  失败原因：题目原文里有 OCR 留下的控制字符（\\x0c 原本是 fi 连字，\\x02 原本是 \\times），模型在 reason 里原样
  抄了出来；json.loads 默认不接受字符串里的控制字符，所以解析失败。temperature 是 0，重判还是一样。
做法：
  1. 读原文件全部行，多加一列 note（原有的行是 null）。
  2. 每个 (j, i, swapped) 如果没有一行 ok：取它最后一行，用 json.loads(raw, strict=False) 重新解析，
     再交给 judge_pairs.check 做和原来一样的字段检查，套 rule_label。成功就把这一行改成 ok，note=reparsed。
     strict=False 也解析不了的（被 max_tokens 截断的）保持 failed，不重试。
  3. 第一遍（swapped=False）重新解析出 rule_label 是 SAME、第二遍还没有 ok 的：补调第二遍（A = i、B = j），
     调用用 judge_pairs.judge()，和全量完全一样。成功 note=recalled；失败再用 strict=False 解析它返回的 raw 兜底，
     成功 note=recalled+reparsed，还不行就记 failed、note=recalled。
  4. 每个 (j, i, swapped) 只留一行：有 ok 的留 ok（原文件里每个 key 最多一行 ok，脚本会检查），
     没有 ok 的留最后一次的 failed。留下的行按在原文件里的位置排，补调的行接在末尾。
     同一对更早那几次失败的调用不留；它们花的 token 也就不在新文件里，算总花费要看原文件。
输出：data/judge_all_085_fixed.jsonl，列 = judge_all_085.jsonl 的列 + note。先写临时文件再替换，重跑会覆盖。
key：只在要补调时读环境变量 DEEPSEEK_API_KEY，不打印、不落盘。
用法（仓库根目录）：python scripts/fix_failed.py
"""
import json
import os
import re
import sys

from openai import APIStatusError, OpenAI

from judge_all import FIELDS, MODEL_FIELDS, OUT, PROMPT, USAGE, cost, ok_keys, read_rows
from judge_pairs import BASE_URL, check, fill, judge, rule_label
from lsh_pairs import load_docs

SRC = OUT
DST = 'data/judge_all_085_fixed.jsonl'
OUT_FIELDS = FIELDS + ['note']


def key(r):
    return (r['j'], r['i'], r['swapped'])


def reparse(raw):
    """strict=False 解析 raw；解析出来再 dumps 成标准 JSON（控制字符会转义成 \\u000c 这类），交给 check 做同样的字段检查。
    返回 (obj, None) 或 (None, 出错原因)。"""
    if raw is None or not raw.strip():
        return None, '空内容'
    try:
        obj = json.loads(raw, strict=False)
    except json.JSONDecodeError as e:
        return None, f'strict=False 也解析失败：{e}'
    return check(json.dumps(obj, ensure_ascii=False))


def set_ok(row, obj, note):
    rl = rule_label(obj)
    row.update({k: obj[k] for k in MODEL_FIELDS}, rule_label=rl, consistent=(rl == obj['label']),
               status='ok', note=note)


def show(s):
    """打印用：控制字符显示成 \\x0c 这样，不直接输出到终端"""
    return re.sub(r'[\x00-\x1f]', lambda m: repr(m.group())[1:-1], s or '')


def main():
    rows, bad = read_rows(SRC)
    if bad:
        sys.exit(f'{SRC} 里有 {bad} 行不是完整的 json，先看一下再处理')
    for r in rows:
        extra = set(r) - set(FIELDS)
        assert not extra, f'{key(r)} 有多出来的列 {extra}'
    rows = [{**dict.fromkeys(OUT_FIELDS), **r} for r in rows]
    n_src = len(rows)

    # 2. 没有一行 ok 的 key：重新解析它最后一行
    ok = ok_keys(rows)
    last = {}
    for n, r in enumerate(rows):
        last[key(r)] = n
    reparsed, still_failed = [], []
    for k, n in last.items():
        if k in ok:
            continue
        obj, err = reparse(rows[n]['raw'])
        if obj is None:
            still_failed.append((k, err))
        else:
            set_ok(rows[n], obj, 'reparsed')
            reparsed.append(n)

    print(f'{SRC}：{n_src} 行，{len(last)} 个 (j, i, swapped)，其中没有一行 ok 的 {len(reparsed) + len(still_failed)} 个')
    print(f'\n重新解析成功 {len(reparsed)} 行（note=reparsed）：')
    for n in reparsed:
        r = rows[n]
        print(f'  j={r["j"]} i={r["i"]} swapped={r["swapped"]}：label={r["label"]} rule_label={r["rule_label"]} '
              f'consistent={r["consistent"]}\n    reason：{show(r["reason"])}')
    print(f'\n重新解析也不行、保持 failed 的 {len(still_failed)} 个：')
    for k, err in still_failed:
        print(f'  j={k[0]} i={k[1]} swapped={k[2]}：{err}')

    # 3. 第一遍重新解析出 SAME、第二遍还没有 ok 的：补调第二遍
    ok = ok_keys(rows)
    need = [rows[n] for n in reparsed
            if not rows[n]['swapped'] and rows[n]['rule_label'] == 'SAME' and (rows[n]['j'], rows[n]['i'], True) not in ok]
    print(f'\n要补调第二遍的 {len(need)} 对')
    spent = dict.fromkeys(USAGE, 0)
    if need:
        api_key = os.environ.get('DEEPSEEK_API_KEY')
        if not api_key:
            sys.exit('环境变量 DEEPSEEK_API_KEY：没读到，退出（还没写出文件）')
        print('环境变量 DEEPSEEK_API_KEY：读到了（不打印）')
        with open(PROMPT, encoding='utf-8') as f:
            template = f.read()
        docs = load_docs()
        client = OpenAI(api_key=api_key, base_url=BASE_URL, timeout=60)
        for p1 in need:
            j, i = p1['j'], p1['i']
            prompt = fill(template, docs.loc[i, 'problem'], docs.loc[j, 'problem'])     # A = i、B = j
            try:
                obj, usage, err, raw = judge(client, prompt)
            except APIStatusError as e:
                sys.exit(f'HTTP {e.status_code}（致命错误），退出（还没写出文件）')
            for k in USAGE:
                spent[k] += usage[k]
            row = dict.fromkeys(OUT_FIELDS)
            row.update(j=j, i=i, J=p1['J'], swapped=True, status='failed', raw=raw, note='recalled', **usage)
            if obj is not None:
                set_ok(row, obj, 'recalled')
            else:
                obj2, err2 = reparse(raw)
                if obj2 is not None:
                    set_ok(row, obj2, 'recalled+reparsed')
                else:
                    err = f'{err}；strict=False 兜底也不行：{err2}'
            rows.append(row)
            got = (f'label={row["label"]} rule_label={row["rule_label"]} consistent={row["consistent"]}'
                   if row['status'] == 'ok' else f'failed：{err}')
            print(f'  j={j} i={i} swapped=True：{got}（note={row["note"]}）\n    reason：{show(row["reason"])}')

    # 4. 每个 (j, i, swapped) 只留一行：有 ok 留 ok，没有留最后一次 failed
    pick = {}
    for n, r in enumerate(rows):
        k = key(r)
        if r['status'] == 'ok':
            assert k not in pick or rows[pick[k]]['status'] != 'ok', f'{k} 有两行 ok'
            pick[k] = n
        elif k not in pick or rows[pick[k]]['status'] != 'ok':
            pick[k] = n
    kept = [rows[n] for n in sorted(pick.values())]
    n_drop = len(rows) - len(kept)

    tmp = DST + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in kept:
            f.write(json.dumps({k: r[k] for k in OUT_FIELDS}, ensure_ascii=False) + '\n')
    os.replace(tmp, DST)

    # 检查新文件
    new, bad = read_rows(DST)
    assert bad == 0 and len(new) == len(kept)
    assert len(new) == len({key(r) for r in new}), '有 (j, i, swapped) 出现了不止一行'
    assert {key(r) for r in new} == {key(r) for r in rows}, '有 (j, i, swapped) 丢了'
    ok_rows = [r for r in new if r['status'] == 'ok']
    okk = ok_keys(new)
    failed_keys = sorted(key(r) for r in new if r['status'] != 'ok')
    p1_same = {(r['j'], r['i']) for r in ok_rows if not r['swapped'] and r['rule_label'] == 'SAME'}
    p2_missing = sorted(p for p in p1_same if (p[0], p[1], True) not in okk)
    print(f'\n{DST}：{len(new)} 行 = 原文件 {n_src} 行 + 补调 {len(rows) - n_src} 行 - 同一对多出来的 {n_drop} 行'
          f'（更早那几次失败的调用）')
    print(f'  第一遍 {sum(1 for r in new if not r["swapped"])} 行、第二遍 {sum(1 for r in new if r["swapped"])} 行')
    print(f'  status=failed 的行：{len(failed_keys)} 行 {failed_keys}')
    print(f'  第一遍 ok {sum(1 for k in okk if not k[2])} 对，其中 SAME {len(p1_same)} 对；'
          f'第一遍 SAME 但第二遍没有 ok 的 {len(p2_missing)} 对 {p2_missing}')
    print(f'  note 计数：' + '、'.join(f'{v} {sum(r["note"] == v for r in new)}'
                                      for v in ['reparsed', 'recalled', 'recalled+reparsed']))
    print(f'  补调花费：prompt {spent["prompt_tokens"]}（缓存命中 {spent["cache_hit_tokens"]}）、'
          f'completion {spent["completion_tokens"]}，约 {cost(**spent):.4f} 元')


if __name__ == '__main__':
    main()
