"""Independent export from a fresh frozen G01. Disable the detail path only at inference."""
import os,fcntl,time
from pathlib import Path
import torch
from g36_train import a,h,v,r,val,dv,require,CONTROL

ROOT=Path(os.environ['G36'])
OUT=ROOT/'verify'


def wait():
    deadline=time.monotonic()+7200
    while time.monotonic()<deadline:
        path=ROOT/'train/status.json'
        if path.exists():
            status=r.read(path)['event']
            require(status!='failed','Training failed')
            if status=='complete':
                return
        time.sleep(6)
    raise TimeoutError('No completed G36 run')


@torch.no_grad()
def run():
    assert __debug__
    a.initialize()
    train=ROOT/'train'
    summary=r.read(train/'summary.json')
    plan=summary['plan']
    assert summary['control']==CONTROL and not plan['test']
    assert all(v.sha(v.HERE/k)==d for k,d in plan['code'].items())
    data=a.loader()
    model=a.build()
    a.position(model)
    ex=h.Trunk(model)
    require(r.parameter_digest(model)==plan['frozen'],'Detector drift')
    heads={}
    meta={}
    for ep in (2,4):
        source=train/f'ep_{ep:03d}.pt'
        digest=v.sha(source)
        assert digest==summary['epochs'][ep-1]['checkpoint']
        ck=torch.load(source,weights_only=True,map_location='cpu')
        assert ck['epoch']==ep and ck['plan']['frozen']==plan['frozen']
        pair=h.setup(model)
        for k,arm in pair.items():
            arm.restore(ck['heads'][k])
        heads[ep]=pair
        meta[ep]=dict(checkpoint=digest)
        del ck
    frames={ep:{k:[] for k in ['B','C','disabled']} for ep in heads}
    control=[]
    try:
        for x,_,info in data:
            d=ex(x.cuda(non_blocking=True))
            orig=val.decode(ex.original(d))
            control.extend(dict(name=m['name'],pred=y) for m,y in zip(info,orig,strict=True))
            for ep,pair in heads.items():
                for k in frames[ep]:
                    arm=pair['C' if k=='disabled' else k]
                    pred=val.decode(arm(d,ex.decoder,disable=(k=='disabled')))
                    frames[ep][k].extend(dict(name=t['name'],pred=p) for t,p in zip(info,pred,strict=True))
            del x,d
    finally:
        ex.close()
    for ep,group in frames.items():
        assert len(group['disabled'])==667
        ref=r.read(train/f'e{ep:02d}/summary.json')
        digests={}
        for name in ('control','B','C'):
            checksum=dv.digest(control if name=='control' else group[name])
            assert checksum==ref['arms'][name]['scores']['dual']['predictions_sha256']
            digests[name]=checksum
        scores=dv.score_predictions(group['disabled'],0)
        assert scores['dual']['predictions_sha256']!=digests['C']
        a.tv.check_scores(scores,ref['arms']['control']['scores'])
        snapshot=a.tv.save_records(OUT,f'disabled{ep}',group['disabled'])
        meta[ep].update(restored=digests,snapshot=snapshot,scores=scores)
        r.event(OUT,'restored',epoch=ep,disabled=scores['map'],v2=scores['dual']['v2']['map'])
    r.dump(OUT/'summary.json',dict(code=v.sha(v.HERE/'g36_recheck.py'),input=v.INPUT_HASH,
           images=667,fold=0,test=False,epochs=meta,restored=True))
    r.event(OUT,'complete',sha256=v.sha(OUT/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(mode=0o700)
    try:
        r.event(OUT,'waiting')
        wait()
        with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            r.event(OUT,'validating')
            run()
    except BaseException as e:
        r.event(OUT,'failed',reason=repr(e))
        raise
