"""Build a NEW working root. Mount this directory as /root only in a disposable Linux container."""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
PACK=Path(__file__).resolve().parents[1]
SRC=PACK/'src/root'
HISTORY=PACK/'manifests/history'
G47='v2_g47_1219_a'
G83='v2_g83_1220_a'
MARKER='.g112-reproduction-v1'

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as fh:
        for chunk in iter(lambda:fh.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

def initialize(root):
    if root.exists() or root.is_relative_to(PACK):
        raise FileExistsError('Need a NEW directory outside the package')
    root.mkdir(parents=True,exist_ok=False)
    for p in SRC.iterdir():
        if p.name in (G47,G83):continue
        shutil.copytree(p,root/p.name)
    project=root/'autodl-tmp/ML_test'
    for item in ('datasets','submissions','v2_workspace/stage1','v2_workspace/analysis_g50_1219'):
        (project/item).mkdir(parents=True,exist_ok=True)
    (project/'v2_workspace/stage1/single_gpu.lock').touch(exist_ok=False)
    for n in range(54,114):
        (project/'v2_workspace'/f'analysis_g{n}_1220').mkdir(exist_ok=True)
    for f in ('start','allow_full'):
        (root/'v2_g43_1219_a'/f).touch(exist_ok=False)
    (root/MARKER).write_text('fresh isolated work tree\n')
    print('Initialized:',root)

def bind(root,allow_new):
    # Do not alter any existing source tree or claim that a refit is the historical model.
    assert (root/MARKER).is_file() and not (root/G47).exists() and not (root/G83).exists()
    pairs={}
    for k in (28,29):
        b=root/f'v2_g{k}_1219_a/B'
        def pin(path):
            r=json.loads((path/'epoch_020.json').read_bytes())
            return r['dual']['ema_sha256'] if k==28 else r['ema']['sha256']
        expected=pin(HISTORY/f'G{k}/B')
        current=pin(b)
        assert current==digest(b/'ema_020.pt')
        if not allow_new and expected!=current:
            raise ValueError('History differs. Use bind-new only for an independent retraining run.')
        pairs[expected]=current
    for d in (G47,G83):
        original=SRC/d
        dest=root/d
        dest.mkdir()
        for f in original.iterdir():
            if f.name in ('frozen.sha256','predict.sha256') and d==G83:continue
            if f.name in ('core47.py','zoom83.py'):
                data=f.read_bytes()
                for old,new in pairs.items():data=data.replace(old.encode(),new.encode())
                (dest/f.name).write_bytes(data)
            elif f.is_file():shutil.copyfile(f,dest/f.name)
    for name in ('frozen.sha256','predict.sha256'):
        raw=(SRC/G83/name).read_bytes()
        for item in raw.decode().splitlines():
            h,rel=item.split('  ',1)
            assert (SRC/G83/rel).resolve().is_relative_to(SRC/G83) and digest(SRC/G83/rel)==h
            raw=raw.replace(h.encode(),digest(root/G83/rel).encode())
        (root/G83/name).write_bytes(raw)
    info=dict(mode='refit' if allow_new else 'historical',historical_to_run=pairs,
              changed=any(k!=v for k,v in pairs.items()),g83_freeze=digest(root/G83/'frozen.sha256'))
    (root/'G112_run_identity.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['init','bind-history','bind-new'])
    ap.add_argument('path',type=Path)
    a=ap.parse_args();root=a.path.resolve()
    if a.action=='init':initialize(root)
    else:bind(root,a.action=='bind-new')
