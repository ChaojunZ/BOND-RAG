from __future__ import annotations
import hashlib
import json
from pathlib import Path
import os
from urllib.request import Request,urlopen
from urllib.error import URLError


DATA_URLS=[
    'https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/main/hotpot_dev_distractor_v1.json',
    'http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json',
]
DATA_NAME='hotpot_dev_distractor_v1.json'


def validate_hotpot_json(path:Path)->dict:
    data=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data,list) or not data:raise ValueError('Expected HotpotQA distractor list')
    for row in (data[0],data[len(data)//2],data[-1]):
        for key in ('question','answer','context','supporting_facts'):
            if key not in row:raise ValueError(f'Missing HotpotQA key {key}')
    return {'n':len(data),'size':path.stat().st_size,
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def download_data(root:Path):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    dest=root/DATA_NAME
    if dest.is_file():
        try:return {'path':str(dest),'status':'cached',**validate_hotpot_json(dest)}
        except Exception:dest.unlink()
    errors=[]
    endpoint=os.environ.get('HF_ENDPOINT','https://huggingface.co').rstrip('/')
    urls=[f'{endpoint}/datasets/namlh2004/hotpotqa/resolve/main/{DATA_NAME}',*DATA_URLS]
    for url in dict.fromkeys(urls):
        partial=dest.with_suffix('.json.partial')
        try:
            with urlopen(Request(url,headers={'User-Agent':'BOND-RAG/1.0'}),timeout=120) as src,partial.open('wb') as dst:
                while True:
                    chunk=src.read(1024*1024)
                    if not chunk:break
                    dst.write(chunk)
            validated=validate_hotpot_json(partial)
            partial.replace(dest)
            return {'path':str(dest),'status':'downloaded','url':url,**validated}
        except Exception as e:
            errors.append(f'{url}: {e}')
            partial.unlink(missing_ok=True)
    raise RuntimeError('HotpotQA download failed:\n'+'\n'.join(errors))


def download_models(root:Path,token=None):
    from huggingface_hub import snapshot_download
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    mapping={'BAAI/bge-m3':'bge-m3','Qwen/Qwen2.5-7B-Instruct':'Qwen2.5-7B-Instruct'}
    result={}
    for repo,name in mapping.items():
        target=root/name
        revision=os.getenv('BOND_EMBED_REVISION' if repo.startswith('BAAI/') else 'BOND_QWEN_REVISION') or None
        snapshot_download(repo_id=repo,local_dir=str(target),token=token,max_workers=4,revision=revision)
        if not (target/'config.json').is_file():raise RuntimeError(f'Incomplete model download {target}')
        result[repo]={'path':str(target),'requested_revision':revision or 'default branch',
                      'config_sha256':hashlib.sha256((target/'config.json').read_bytes()).hexdigest()}
    (root/'download_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result
