"""Ablation grid and paired bootstrap on validation scenes, re-matching at every IoU."""
from fit49 import estimates,adjust
from refine49 import *
from itertools import chain

ROUTE='G49-Route';RSCORE='G49-RouteRank'
GUARD='G49-Guard';OPEN='G49-Open';EDGE='G49-Edge';PAIR='G49-Pair';FLEX='G49-Flex'

def predict(split):
    _,p,_=frozen(split)
    ev=estimates(split,False)['evidence']
    ids,shifts=infer(split)
    # Exploratory follow-up: limit edge regression to person and animal, the two large classes.
    # Candidate masks are computed on the original rank, never after score changes.
    use=np.isin(p[tuple(ids.T)][:,0],(0,2))
    edge=apply_edges(p,ids[use],shifts['edges'][use],.5)
    assert np.array_equal(active(edge),active(p))
    arms={BASE:p,GUARD:adjust(p,ev,1.,True),OPEN:adjust(p,ev,1.,False),EDGE:edge,
          PAIR:adjust(edge,ev,1.,True),FLEX:adjust(edge,ev,1.,False)}
    # Hypothesis proposed after the first stratified comparison (exploratory).
    # If reliable references exist protect high confidence; otherwise rescore freely.
    ref=frozen(split)[2][:,None,None]
    arms[RSCORE]=np.where(ref,arms[GUARD],arms[OPEN])
    arms[ROUTE]=np.where(ref,arms[PAIR],arms[FLEX])
    for k,q in arms.items():
        assert q.shape==p.shape and np.isfinite(q).all() and np.all(np.diff(q[:,:,5],axis=1)<=0)
        assert np.array_equal(q[np.isin(q[:,:,0],(7,11))],p[np.isin(p[:,:,0],(7,11))])
        for a,b in zip(p,q):
            if k in [GUARD,OPEN,RSCORE]:assert sorted(map(tuple,a[:,:5]))==sorted(map(tuple,b[:,:5]))
            if k in [GUARD,PAIR]:assert np.array_equal(a[a[:,5]>=.50,5],b[b[:,5]>=.50,5])
    return arms

def weights(scenes,y):
    names,sk=np.unique(scenes,return_inverse=True);n=len(names)
    counts={}
    for lab,g in y.items():
        a=np.zeros((n,12),int)
        for i,t in zip(sk,g):a[i]+=np.bincount(t[:,0].astype(int),minlength=12)
        counts[lab]=a
    draws=np.random.default_rng(20261218).integers(0,n,(400,n))
    samples=np.stack([np.bincount(row,minlength=n) for row in draws])
    good=np.logical_and.reduce([(samples@c>0).all(1) for c in counts.values()])
    b=np.vstack([np.ones(n,int),samples[good]])
    return sk,b,{lab:b@c for lab,c in counts.items()}

def weighted(score,h,ix,w,total):
    # Repeated scenes contribute repeated rows in globally stable score order.
    # Only TPs can set an interpolated precision maximum. Cross-check by literal repetition.
    m=w[:,ix].astype(np.int32);rank=m.cumsum(axis=1,dtype=np.int32)
    result=np.zeros((len(w),10))
    for j,k in enumerate(h.T):
        if not k.any():continue
        times=m[:,k];tp=times.cumsum(1)
        prec=np.divide(tp,rank[:,k],out=np.zeros_like(tp,dtype=float),where=times>0)
        env=np.maximum.accumulate(prec[:,::-1],axis=1)[:,::-1]
        stop=np.searchsorted(met.RECALL,tp/total[:,None],side='right')
        result[:,j]=(env*np.diff(stop,prepend=0,axis=1)).sum(1)/101
    for b in (0,1,len(w)-1):
        expected=met._ap([(np.repeat(score,m[b]),np.repeat(h,m[b],axis=0))],total[b])
        np.testing.assert_allclose(result[b],expected,rtol=0,atol=1e-12)
    return result

def check(task):
    tag,lab=task;p=arms[tag];g=y[lab];ref=frozen('val')[2]
    h=targets(p,g);samples=[]
    for c in range(12):
        idx=np.where(p[:,:,0]==c);s=p[idx][:,5];order=np.argsort(-s,kind='stable')
        samples.append(weighted(s[order],h[idx][order],sk[idx[0]][order],w,total[lab][:,c]))
    score=np.stack(samples,axis=1)*100
    sections={'all':None,'matched':ref,'unmatched':~ref,'exclude_g0000':scenes!='g0000'}
    rows=[]
    for name,scope in sections.items():
        r=assess(p,g,scope)
        rows.append(dict(tag=tag,labels=lab,scope=name,images=r['images'],classes=sum(u['gt']>0 for u in r['per_class']),map_pct=100*r['map'],ap50=100*r['ap50'],ap75=100*r['ap75']))
        if name=='all':
            np.testing.assert_allclose(score[0].mean(1),[u['ap']*100 for u in r['per_class']],rtol=0,atol=1e-10)
    print(tag,lab,round(rows[0]['map_pct'],6),flush=True)
    return rows,score,h.sum((0,1))

if __name__=='__main__':
    arms=predict('val');y,scenes,folds=validation();sk,w,total=weights(scenes,y)
    print('bootstrap',len(w)-1);jobs=[(a,b) for a in arms for b in y]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        res=dict(zip(jobs,pool.map(check,jobs)))
    summary=[];contrasts=[];classes=[];thresholds=[]
    for k,lab in jobs:
        rows,score,hits=res[k,lab];baseline,control,old=res[BASE,lab]
        for r,b in zip(rows,baseline):summary.append(dict(**r,delta_pp=r['map_pct']-b['map_pct']))
        for i,name in enumerate(CATS):
            classes.append(dict(tag=k,labels=lab,cls=i,name=name,ap=score[0,i].mean(),delta_pp=(score[0,i]-control[0,i]).mean(),ap50=score[0,i,0],ap75=score[0,i,5]))
        for i,thr in enumerate(met.IOU):
            thresholds.append(dict(tag=k,labels=lab,threshold=thr,ap=score[0,:,i].mean(),delta_pp=(score[0,:,i]-control[0,:,i]).mean(),hits=hits[i],net_hits=hits[i]-old[i]))
        for other in arms:
            if k==other:continue
            delta=(score-res[other,lab][1]).mean((1,2))
            lo,hi=np.quantile(delta[1:],[.025,.975])
            contrasts.append(dict(tag=k,ref=other,labels=lab,delta_pp=delta[0],lo=lo,hi=hi,n=len(delta)-1,positive_fraction=(delta[1:]>0).mean()))
    for file,rows in [('scores',summary),('paired',contrasts),('classes',classes),('thresholds',thresholds)]:save_csv(file+'.csv',rows)
    np.savez_compressed('pred_val.npz',names=frozen('val')[0],**arms)
