"""Offline G34/G36 inference on the same revised v2 test projection as G25."""
from pathlib import Path
import os,fcntl
from unittest.mock import patch
import torch
import numpy as np
import g31_view as a
import v2_entry as v
import v2_validate as val
import v2_run as r
import g36_branch as branch
import g34_heads as earlier
import g26_export as prod

ROOT=Path(os.environ['SUB36'])
DEST=ROOT/'native'
frames=prod.o.frames
NAMES=prod.old.NAMES


def source(k,ep):
    folder=Path(os.environ[k])/'train'
    meta=r.read(folder/'summary.json')
    assert v.sha(folder/'summary.json')==r.read(folder/'status.json')['sha256']
    assert meta['plan']['v2']==v.INPUT_HASH and meta['plan']['weights']==a.checkpoint()[1]
    assert all(v.sha(v.HERE/p)==z for p,z in meta['plan']['code'].items())
    ck=folder/f'ep_{ep:03d}.pt'
    digest=v.sha(ck)
    assert digest==meta['epochs'][ep-1]['checkpoint']
    state=torch.load(ck,map_location='cpu',weights_only=True)
    assert state['epoch']==ep and state['plan']['fold']==0
    return state['heads'],digest


@torch.no_grad()
def main():
    a.initialize()
    assert __debug__ and len(NAMES)==1000 and len(set(NAMES))==1000
    assert all(sorted(p.name for p in (frames.TEST/k).iterdir())==NAMES for k in ('visible','infrared','depth'))
    assert v.sha(prod.g.PREV/'export/summary.json')==prod.g.EXPORT
    assert v.sha(prod.IR/'summary.json')==prod.curve.G21
    v.verify_inputs()
    model=a.build()
    a.position(model)
    audit={}
    pair={}
    for i in (2,4):
        state,audit[str(i)]=source('G36',i)
        pair[i]=branch.setup(model)
        for k,m in pair[i].items():
            m.restore(state[k])
    state,audit['G34']=source('G34',4)
    g34=earlier.Heads().cuda().eval()
    g34.load_state_dict(state,strict=True)
    ex=branch.Trunk(model)
    tap=earlier.Extractor(model)
    with patch.object(frames,'unpack',prod.e.g21_ir.unpack),patch.object(frames,'DEST',DEST):
        memory,digest=frames.preload(NAMES)
    assert digest==r.identity(r.read(prod.IR/'inputs.json'))==r.read(prod.g.PREV/'export/summary.json')['plan']['inputs']
    plan=dict(start=r.now(),test=True,train=False,submitted=False,images=1000,fold=0,weights=a.checkpoint()[1],
        adapters=audit,input_digest=digest,v2=v.INPUT_HASH,width=1536,batch=8,code=v.sha(v.HERE/'g36_submit_checked.py'))
    r.dump(DEST/'plan.json',plan)
    original=Path('/root/v2_g24_1218_b/export')
    assert v.sha(original/'G01_native.json.gz')=='d9e0bd9ffb3225f808cf10145274935feeedb74e3a21a2148bd8cb127f292ddc'
    ref=prod.old.load(original,'G01_native')
    arms={k:[] for k in ('C04','C02','B04','B02','G34C04')}
    index=0
    observed=[]
    for names,pixels in frames.batches(memory,NAMES,1536,False):
        x=pixels.contiguous().cuda()
        assert list(x.shape)==[8,7,864,1536]
        d=ex(x)
        batch={}
        for ep,heads in pair.items():
            for name,m in heads.items():
                batch[f'{name}{ep:02d}']=val.decode(m(d,ex.decoder))
        z=tap(x)
        check=earlier.local.unpack(z,g34.five(z,4))
        assert check['control']==val.decode(ex.original(d))
        assert names==[z['name'] for z in ref[index:index+len(names)]]
        hist=np.asarray([q['pred'] for q in ref[index:index+len(names)]])
        current=np.asarray(check['control'])
        observed.append(np.abs(hist-current))
        if not index:
            print('first',np.quantile(observed[-1][:,:,5],[.5,.95,.99,1]),flush=True)
        batch['G34C04']=check['B']
        for k,rows in batch.items():
            assert all(len(p)==100 for p in rows)
            arms[k].extend(dict(name=n,pred=p) for n,p in zip(names,rows,strict=True))
        index+=len(names)
        if index%200==0:
            r.event(DEST,'predicted',images=index)
        del d,z,x,pixels
    ex.close()
    tap.close()
    diff=np.concatenate(observed)
    stats=dict(median=float(np.median(diff[:,:,5])),p99=float(np.percentile(diff[:,:,5],99)),cls_same=float((diff[:,:,0]==0).mean()),changed=int((diff!=0).any((1,2)).sum()))
    r.dump(DEST/'historical.json',stats)
    assert stats['median']<.001 and stats['p99']<.01 and stats['cls_same']>.90
    results={}
    for k,rows in arms.items():
        assert [t['name'] for t in rows]==NAMES
        snap=a.tv.save_records(DEST,k,rows)
        results[k]=dict(snapshot=snap,images=index,width=1536,flip=False)
        r.dump(DEST/(k+'.json'),results[k])
    assert len({m['snapshot']['sha256'] for m in results.values()})==5
    r.dump(DEST/'summary.json',dict(plan=plan,views=results,end=r.now(),reference_exact=index,historical=stats))
    r.event(DEST,'complete',sha256=v.sha(DEST/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    DEST.mkdir(mode=0o700)
    try:
        with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            r.event(DEST,'checking')
            main()
    except BaseException as e:
        r.event(DEST,'failed',reason=repr(e))
        raise
