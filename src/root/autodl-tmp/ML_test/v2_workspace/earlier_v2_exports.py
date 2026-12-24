"""Direct export for the earlier v2 runs. No scoring, submission checks or platform access."""
import gc,gzip,json,os,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import g09_infer as o
from v2_run import read,dump,now,event

BASE=o.ROOT.parent/'earlier_v2_1218_a'
G09=o.DEST/read(o.DEST/'complete.json')['attempt']
HEAD=read(o.ROOT/'G06/H12_pooled.json')
NAMES=o.export.NAMES
DS=SimpleNamespace(names=NAMES)
REFERENCE=o.ROOT.parent/'g13_export_v2_1218_a'

def load(folder,key):
    with gzip.open(folder/(key+'.json.gz'),'rt') as f:
        return json.load(f)

def pack(folder,name,rows):
    out=folder/'exports'/name
    out.mkdir(parents=True,exist_ok=False)
    # Preserve the production decimal representation, including clipping float32 border roundoff.
    scale=10**12
    def write(pred):
        lines=[]
        for c,x,y,w,h,s in pred:
            cx,cy,bw,bh=[round(t*scale) for t in (x,y,w,h)]
            bw=min(bw,2*cx,2*(scale-cx))
            bh=min(bh,2*cy,2*(scale-cy))
            lines.append(f'{int(c)} {cx/scale:.12f} {cy/scale:.12f} {bw/scale:.12f} {bh/scale:.12f} {s:.14f}\n')
        return ''.join(lines).encode('ascii')
    with zipfile.ZipFile(out/'results.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for r in rows:
            z.writestr(Path(r['name']).stem+'.txt',write(r['pred']))
    event(folder,'exported',variant=name)

def anchor(views,tiles):
    four=o.t05.merge_views(views,o.VIEWS,'weak4')
    return [dict(name=r['name'],pred=o.tile.combine(r['pred'],tiles[r['name']],'weak')
                 if r['name'] in tiles else r['pred']) for r in four]

def fusion(folder,memory,arms):
    tiles={x['name']:o.tile.project(x['tiles']) for x in load(G09,'F02_tiles')}
    f02=[load(G09,'F02_'+k) for k in o.VIEWS]
    aux=[load(G09,'G08_12'),load(G09,'G08_8')]
    for name in arms:
        views={k:load(folder,name+'_'+k) for k in o.VIEWS}
        raw=anchor(views,tiles)
        arr=o.tables(folder,memory,[raw,*aux],[*views.values(),*f02])
        h12=o.rank.apply(DS,arr,HEAD)
        pack(folder,name+'-F0-H12',h12)
        del arr,views,raw,h12
        gc.collect()

def main():
    import fcntl
    from unittest.mock import patch
    os.umask(0o077)
    folder=BASE/'fold0'
    folder.mkdir(mode=0o700,parents=True)
    source=o.v.HERE/'dual_runs/g15_g16_v2_1218_a'
    arms=['G15','G16']
    dump(folder/'plan.json',dict(started=now(),arms=arms,main='Fold 0 v2 EMA epoch 4',
        support='full v2 F02 tiles, G08 epochs 12/8, H12 pooled',views=o.VIEWS,submitted=False))
    with (o.v.HERE/'stage1/single_gpu.lock').open('rb') as lock,patch.object(o.frames,'DEST',folder):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        o.environment(42)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        memory,_=o.frames.preload(NAMES)
        states={a:torch.load(source/a/'ema_04.pt',map_location='cpu',weights_only=True)['ema'] for a in arms}
        for w,keys in [(1536,['native','flip']),(1024,['small']),(2048,['large'])]:
            o.frames.execute(memory,NAMES,states,w,keys)
        del states
    fusion(folder,memory,arms)
    event(folder,'complete',submitted=False)

if __name__=='__main__':
    main()
