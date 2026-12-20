"""对照 huggingface.co 官方 API 给的文件清单（本地查好上传），核对下载下来的每个文件：
LFS 文件比 sha256，其余比 git blob sha1（sha1("blob <大小>\\0" + 内容)）。缺文件或对不上就退出 1（Claude Code 写，12-20）
.gitattributes 只是 git 的配置，模型加载不读；ModelScope 上这个文件和 HF 不同，所以不下、不核，跑的时候打印出来。"""
import hashlib, json, sys
from pathlib import Path
SKIP = {'.gitattributes'}
spec = json.load(open(sys.argv[1]))
bad = 0
for repo, info in spec.items():
    d = Path('/root/autodl-tmp/models') / repo.split('/')[1]
    for name, f in info['files'].items():
        if name in SKIP:
            print('跳过', repo, name); continue
        p = d / name
        if not p.is_file():
            print('缺文件', repo, name); bad += 1; continue
        b = p.read_bytes()
        ok = hashlib.sha256(b).hexdigest() == f['lfs_sha256'] if f['lfs_sha256'] else \
            hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest() == f['git_sha1']
        if not ok:
            print('对不上', repo, name); bad += 1
    print(repo, info['revision'], f'{len(info["files"])} 个文件', '全部一致' if not bad else f'有 {bad} 个问题', flush=True)
sys.exit(1 if bad else 0)
