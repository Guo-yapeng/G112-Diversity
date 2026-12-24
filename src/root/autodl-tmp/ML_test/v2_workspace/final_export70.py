"""Reproduce the frozen four-view baseline and the two preselected tile fusions, offline."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import t05
import t09_tiles as tile
import t810_focus as focus
from t12_fusion import _view
from v2_entry import HERE, PROJECT, require, sha
from v2_run import read, dump, identity, event, now
from final_views70 import TEST, DEST, NAMES_HASH, MODELS, SOURCE

OUT = DEST/'exports'
KEYS = ['native','flip','small','large']
NAMES = sorted(p.name for p in (TEST/'visible').iterdir())
HIGH = [n for n in NAMES if n.endswith('.png')]
SELF = Path(__file__).resolve()
CHECK = PROJECT/'scripts/check_submit.py'
SCALE = 10**12


def check_setup():
    t05.self_test()
    tile.self_test()
    require(len(NAMES)==1000 and len(HIGH)==845 and len(set(Path(n).stem.casefold() for n in NAMES))==1000
            and hashlib.sha256(('\n'.join(NAMES)+'\n').encode()).hexdigest()==NAMES_HASH, 'Name mismatch')
    require(t05.WEAK==tile.WEAK==frozenset([4,7,8,9]) and tile.MATCH_IOU==t05.THRESHOLD==.6 and
            tile.DEDUP_IOU==.75 and tile.EDGE_PX==2 and t05.VARIANTS['T05-D']==('weak4', KEYS), 'Rule drift')
    require(sha(CHECK)=='0a78d2a00a6f6fc40905be6d56b38533c2c783261a4e613267f693513b33287b', 'Submission validator changed')
    for name, expected in {
        't05.py':'49c3de2a3f9ebfe0de71c157521b23de2c0effab78d232090a8aa2592eba7d78',
        't09_tiles.py':'000056346b56eef7c35c6e219adbb6cdf3b71f11ec3f5404864487daa7d72029',
        't12_fusion.py':'9ea33c22306a5bbe3f9647d84c4e3ad21469ffe1d46cabec24d75b15ce74df11',
        't810_focus.py':'49db7c57d6c8657c5c073366e82e9645c45bf310782da43d1b1e005adf6902d9'
    }.items():
        require(sha(HERE/name)==expected,'Previous fusion code mismatch: '+name)


def load(tag,summary):
    item = summary['views'][tag]
    meta = item['snapshot']
    path = DEST/(tag+'.json.gz')
    require(path.name==meta['file'] and sha(path)==meta['sha256'] and read(DEST/(tag+'.json'))==item, 'View digest')
    with gzip.open(path,'rt') as f:
        rows = json.load(f)
    names = HIGH if tag=='F02_tiles' else NAMES
    require(len(rows)==item['images']==len(names) and [r['name'] for r in rows]==names,'View coverage')
    return rows


def merge(arm,summary):
    pred = {key:load(arm+'_'+key,summary) for key in KEYS}
    result = t05.merge_views(pred,KEYS,'weak4')
    require([r['name'] for r in result]==NAMES,'Merge roster')
    return result


def serialize(pred):
    # Round edges inward only when independent 12-decimal rounding would move a border outside the image.
    _view(pred)
    require(all(a[5]>=b[5] for a,b in zip(pred,pred[1:])), 'Score order')
    parts = []
    for c,x,y,w,h,s in pred:
        cx,cy,bw,bh = [round(t*SCALE) for t in (x,y,w,h)]
        bw = min(bw,2*cx,2*(SCALE-cx))
        bh = min(bh,2*cy,2*(SCALE-cy))
        require(bw>0 and bh>0 and abs(bw/SCALE-w)<2e-12 and abs(bh/SCALE-h)<2e-12,'Coordinate precision')
        parts.append(f'{int(c)} {cx/SCALE:.12f} {cy/SCALE:.12f} {bw/SCALE:.12f} {bh/SCALE:.12f} {s:.14f}\n')
    return ''.join(parts).encode('ascii')


def export(key,rows):
    out = OUT/key
    out.mkdir(mode=0o700,exist_ok=False)
    target = out/'results.zip'
    contents = {Path(r['name']).stem+'.txt':serialize(r['pred']) for r in rows}
    require(len(contents)==len(rows)==1000,'Unexpected number of output files')
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in sorted(contents.items()):
            info=zipfile.ZipInfo(name)
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,data)
    with zipfile.ZipFile(target) as z:
        require(z.testzip() is None and z.namelist()==sorted(contents) and
                all(z.read(k)==v for k,v in contents.items()),'Output ZIP mismatch')
    check = subprocess.check_output([sys.executable,'-B',str(CHECK),str(target)],text=True).strip()
    require(check=='PASS: 1000 prediction files','Format check failed')
    counts=[len(r['pred']) for r in rows]
    item=dict(sha256=sha(target), size=target.stat().st_size, images=len(contents),boxes=sum(counts),
              empty=counts.count(0),max_boxes=max(counts),min_boxes=min(counts),check=check)
    event(DEST,'package_checked',variant=key,**item)
    return item


def run():
    check_setup()
    require(DEST.resolve()==DEST and OUT.resolve()==OUT,'Invalid output folder')
    cutoff=time.monotonic()+2400
    while not (DEST/'complete.json').is_file():
        status=read(DEST/'status.json')
        require(status['event']!='failed' and time.monotonic()<cutoff, 'Inference stopped or timed out')
        time.sleep(5)
    summary=read(DEST/'complete.json')
    plan=summary['plan']
    require(plan['code'][SOURCE.name]==sha(SOURCE) and plan['names_sha256']==NAMES_HASH and plan['parity']==8,
            'Wrong inference plan')
    require(summary['input_digest']==identity(read(DEST/'inputs.json')) and len(summary['views'])==9,'View coverage')
    require(plan['outputs']=={'SD':'F01 four views','T10-C':[4,7,8,9],'X-8':[4,7]},'Variant drift')
    for arm,(folder,tag,digest) in MODELS.items():
        require(plan['source'][arm]['sha256']==sha(folder/(tag+'.pt'))==digest,'Source changed')
    OUT.mkdir(mode=0o700,exist_ok=False)
    shutil.copyfile(SELF,DEST/SELF.name)
    event(DEST,'fusing',variants=['SD','T10-C','X-8'])
    base=merge('F02',summary)
    raw=load('F02_tiles',summary)
    boxes={r['name']:tile.project(r['tiles']) for r in raw}
    require(len(boxes)==845 and all(len(r['tiles'])==4 for r in raw),'Tile count')
    del raw
    four=focus.selective(base,boxes,[4,7,8,9])
    two=focus.selective(base,boxes,[4,7])
    for orig,a,b in zip(base,four,two,strict=True):
        name=orig['name']
        require(name==a['name']==b['name'],'Image association drift')
        if name in boxes:
            require(a['pred']==tile.combine(orig['pred'],boxes[name],'weak'),'T10-C parity')
        else:
            require(a==b==orig,'Fallback mismatch')
    results = {'T10-C':export('T10-C',four),'X-8':export('X-8',two),'SD':export('SD',merge('F01',summary))}
    changed = sum(a['pred']!=b['pred'] for a,b in zip(four,two,strict=True))
    report = dict(finished=now(), input_receipt=sha(DEST/'complete.json'), code=sha(SELF),check_code=sha(CHECK),
                  packages=results,changed_tiled_frames=changed,identity_fallback=155,passed=True)
    dump(DEST/'verified.json', report)
    event(DEST,'exports_verified',sha256=sha(DEST/'verified.json'))


if __name__=='__main__':
    os.umask(0o077)
    try:
        run()
    except BaseException as exc:
        dump(DEST/'export_error.json',dict(time=now(),error=repr(exc)))
        raise
