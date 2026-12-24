"""CPU-only, pooled top-100 DET measurements after a checkpoint is frozen."""
import sys,gzip,functools
from data54 import *
import v2_metrics as met

@functools.lru_cache(maxsize=4096)
def gt(n,lab):
    check(lab in ('v2','official'),'GT version')
    return np.loadtxt((v.V2 if lab=='v2' else v.RAW)/'labels'/Path(n).with_suffix('.txt'),encoding='utf-8-sig',dtype=float,ndmin=2).reshape(-1,5)

def read_hard(ep,only_val=False):
    s=split('Hard');run=O/'B';rec=r.read(run/f'epoch_{ep:03d}.json');audit=rec['dual'];ema=audit['ema_sha256']
    src=run/audit['file'];check(digest(src)==audit['predictions_sha256'] and digest(run/f'ema_{ep:03d}.pt')==ema,'prior artifact drift')
    rows=r.json.loads(gzip.decompress(src.read_bytes()));check([q['name'] for q in rows]==s['val'],'Hard historical order')
    val=np.asarray([q['pred'] for q in rows],float)
    if only_val:return val
    tr={}
    for src,size in [(S/f'train_{ep:03d}.npz',512),((S if ep>=20 else D/'Hard')/f'extra_{ep:03d}.npz',821)]:
        with np.load(src) as f:
            ns=f['names'].tolist();b=f['pred'];check(b.shape==(size,100,6) and len(set(ns))==len(ns)==size and f['ema'].item()==ema and not set(ns)&set(tr),'wrong Hard train cache')
            tr.update(zip(ns,b))
    check(set(tr)==set(s['train']),'incomplete training set')
    return np.stack([tr[n] for n in s['train']]),val,ema,rec['loss']

def read_pair(tag,ep):
    s=split(tag);check(ep in EPOCHS,'epoch')
    if tag=='Hard':return read_hard(ep)
    run=D/tag;out=C/tag;proof=r.read(run/f'eval_{ep:03d}.json');file=out/f'pred_{ep:03d}.npz'
    check(proof['epoch']==ep and proof['plan']==r.identity(r.read(run/'plan.json')) and proof['pred']==digest(file) and proof['ema']==digest(out/f'ema_{ep:03d}.pt'),'cache/checkpoint identity')
    with np.load(file) as f:
        check(f['names'].tolist()==s['train']+s['val'] and f['ema'].item()==proof['ema'] and f['plan'].item()==proof['plan'],'evaluation identity')
        arr=f['pred']
    check(arr.shape==(2000,100,6) and np.isfinite(arr).all(),'invalid predictions')
    return arr[:1333],arr[1333:],proof['ema'],r.read(run/f'epoch_{ep:03d}.json')['loss']

def assess(ns,p,lab):
    check(len(p)==len(ns)==len(set(ns)) and np.isfinite(p).all() and np.all(np.diff(p[...,5],axis=1)<=0),'pred order/shape')
    out=met.evaluate(dict(name=n,pred=b,gt=gt(n,lab)) for n,b in zip(ns,p))
    check(out['invalid_pred']==out['truncated_pred']==0 and out['pred']==len(ns)*100,'bad DET rows');return out

def measure(tag,ep):
    met.self_test();s=split(tag);tr,va,ema,loss=read_pair(tag,ep);ans={}
    for role,p in [('train',tr),('val',va)]:
        ans[role]={lab:assess(s[role],p,lab) for lab in ('v2','official')}
        check(all(all(u['gt']>0 for u in m['per_class']) for m in ans[role].values()),'missing class')
    check(tuple(ans[k]['v2']['gt'] for k in ('train','val'))==COUNTS[tag],'wrong evaluation labels')
    if tag=='Hard':
        ref=r.read(O/'B'/f'epoch_{ep:03d}.json')['dual']
        for lab in ('v2','official'):check(abs(ans['val'][lab]['map']-ref[lab])<1.e-10,'Hard replay mismatch')
    row=dict(split=tag,epoch=ep,ema=ema,loss=loss,roster=PINS[tag],metrics=ans,code=digest(Path(__file__).resolve()),metric_source=digest(v.HERE/'v2_metrics.py'))
    path=D/tag/f'score_{ep:03d}.json'
    if path.exists():check(r.read(path)==row,'stale score')
    else:r.dump(path,row)
    print('scored',tag,ep,[(k,lab,round(x['map']*100,4),round(x['ap75']*100,4)) for k,l in ans.items() for lab,x in l.items()],flush=True)
    return row

if __name__=='__main__':measure(sys.argv[1],int(sys.argv[2]))
