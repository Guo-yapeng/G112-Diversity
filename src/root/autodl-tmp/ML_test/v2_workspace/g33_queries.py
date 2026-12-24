"""G33-A. Audit all 300 queries on Fold 0 using only the frozen v2 control."""
import os,fcntl,sys
from pathlib import Path
import numpy as np
import torch
import g31_view as a
import dual_validate as dv
import v2_validate as val
import v2_run as r
from v2_entry import require,sha,HERE,V2
from t06_hits import _assign

CONTROL='e63eb44785b906b33016c615bfdf0f05a13cf792f3c9b0828633957be841c0c0'


def trace(p,s,gt):
    # Input: clipped xyxy and class probabilities, invalid rows scored -1.
    order=np.argsort(-s.ravel(),kind='stable')
    ids,cls=np.divmod(order[:100],12)
    ok=s.max(1)>=0
    assert ok[ids].all()
    x=np.c_[(p[:,:2]+p[:,2:])/2,p[:,2:]-p[:,:2]]
    rows=np.c_[cls,x[ids],s[ids,cls]]
    best=s.argmax(1)
    used=np.zeros(len(p),bool)
    used[ids]=True
    l=gt[:,None,1:3]-gt[:,None,3:5]/2
    h=gt[:,None,1:3]+gt[:,None,3:5]/2
    inter=(np.minimum(h,p[None,:,2:])-np.maximum(l,p[None,:,:2])).clip(min=0).prod(2)
    ov=inter/(gt[:,None,3:5].prod(2)+x[None,:,2:].prod(2)-inter)
    ov[:,~ok]=0.
    k=gt[:,0:1].astype(int)
    top=(ov[:,ids]*(k==cls)).max(1)
    selected=ov[:,ids].max(1)
    arg=(ov*(k==best)).max(1)
    extra=(ov*(k==best)*(~used)).max(1)
    full=ov.max(1)
    ranks=np.argsort(order).reshape(s.shape)+1
    winner=ov.argmax(1)
    hit=np.zeros((len(gt),3),bool)
    for c in np.unique(k):
        j=k[:,0]==c
        hit[j]=_assign(rows[cls==c],gt[j])>=0
    return np.c_[gt,top,selected,arg,extra,full,ranks[winner,k[:,0]],best[winner],
                 s[winner,k[:,0]],hit],len(set(ids.tolist()))


@torch.no_grad()
def run(out):
    a.initialize()
    require(sha(a.REFERENCE)==a.COMPARISON,'Changed reference')
    loader=a.loader()
    net=a.build()
    a.position(net)
    path,w=a.checkpoint()
    recs,boxes,scores=[],[],[]
    for i,(x,_,meta) in enumerate(loader,1):
        raw=net(x.cuda(non_blocking=True))
        rows=val.decode(raw)
        recs.extend(dict(name=m['name'],pred=p) for m,p in zip(meta,rows,strict=True))
        b=raw['pred_boxes'].float()
        l,h=(b[:,:,:2]-b[:,:,2:]/2).clamp(0,1),(b[:,:,:2]+b[:,:,2:]/2).clamp(0,1)
        s=raw['pred_logits'].float().sigmoid().masked_fill(~(h>l).all(-1,keepdim=True),-1.)
        boxes.append(torch.cat([l,h],-1).cpu().numpy())
        scores.append(s.cpu().numpy())
        if i%24==0:
            r.event(out,'query',batch=i)
    names=[z['name'] for z in recs]
    assert names==loader.dataset.data.names
    snap=a.tv.save_records(out,'control',recs)
    require(snap['sha256']==CONTROL,'Different paired control')
    dual=dv.score_predictions(recs,0)
    a.tv.check_scores(dual,r.read(a.REFERENCE)['views']['native']['scores'])
    b,s=np.concatenate(boxes),np.concatenate(scores)
    assert b.shape==(667,300,4) and s.shape==(667,300,12)
    stat={}
    for lab in ('official','v2'):
        t,counts,queries=[],[],[]
        for i,name in enumerate(names):
            y=(val.official(name) if lab=='official' else
               np.loadtxt(V2/'labels'/Path(name).with_suffix('.txt'),encoding='utf-8-sig',ndmin=2).reshape(-1,5))
            z,n=trace(b[i].astype(float),s[i].astype(float),y)
            counts.append(len(y))
            t.append(z)
            queries.append(n)
        a0=stat[lab]=np.concatenate(t)
        stat['n_'+lab]=np.asarray(counts)
        small=np.minimum(a0[:,3]*1536,a0[:,4]*864)<32
        for label,scope in [('all',np.ones(len(a0),bool)),('small',small)]:
            miss=scope&(a0[:,5]<.75)
            r.event(out,'coverage',labels=lab,scope=label,gt=int(scope.sum()),no_top=int(miss.sum()),
                any300=int((miss&(a0[:,9]>=.75)).sum()),removed_primary=int((miss&(a0[:,8]>=.75)).sum()),
                coarse=int((miss&(a0[:,9]<.75)&(a0[:,9]>=.50)).sum()))
    stat['queries']=np.asarray(queries)
    r.write_atomic(out/'trace.npz',lambda f:np.savez_compressed(f,**stat))
    r.write_atomic(out/'queries.npz',lambda f:np.savez_compressed(f,names=np.array(names),xyxy=b,prob=s))
    assert sha(path)==w
    meta=dict(start=r.read(out/'start.json'),end=r.now(),frozen=w,control=snap,scores=dual,fold=0,
        shape=a.HW,batch=8,images=667,queries=300,labels=['official','v2'],raw=a.v.SOURCE_HASH,
        data=a.v.INPUT_HASH,precision='FP32',tf32=False,train=False,test=False,seed=42,
        trace=sha(out/'trace.npz'),predictions=sha(out/'queries.npz'),code=sha(HERE/'g33_queries.py'),
        columns=['class','cx','cy','w','h','top100_same','top100_any','argmax300','excluded_argmax',
                 'best300','true_pair_rank','winner_cls','true_score','hit50','hit75','hit90'])
    r.dump(out/'summary.json',meta)
    r.event(out,'complete',sha256=sha(out/'summary.json'))


if __name__=='__main__':
    os.umask(0o077)
    out=Path(sys.argv[1]).resolve()
    with (HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir(mode=0o700,parents=True)
        r.dump(out/'start.json',r.now())
        try:
            r.event(out,'setup',pid=os.getpid())
            run(out)
        except BaseException as exc:
            r.event(out,'failed',error=repr(exc))
            raise
