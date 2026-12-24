"""G45-C selection only. The quality model and output scores are fixed.

columns 0-5: class, cx, cy, w, h, source confidence
columns 6-9: views with IoU>=.55, mean IoU, mean confidence, source index
columns 10-12: best same-class IoU against base scores>=.004 and against all
base rows, then index of the closest base row.
"""
import numpy as np

LOCK=(7,11)
MODES=('fixed','quota','main')

def _self_iou(b):
    lo=b[:,1:3]-.5*b[:,3:5]
    hi=b[:,1:3]+.5*b[:,3:5]
    size=b[:,3:5].prod(1)
    inter=(np.minimum(hi[:,None],hi[None])-np.maximum(lo[:,None],lo[None])).clip(0).prod(2)
    return (inter/(size[:,None]+size[None]-inter).clip(1e-15))*(b[:,None,0]==b[None,:,0])

def density(a):
    # Count distinct strong detections, not their low-score geometric alternatives.
    heads=a[(a[:,5]>=.08)&(~np.isin(a[:,0],LOCK))]
    ov=_self_iou(heads)
    keep=np.ones(len(heads),bool)
    for i in range(len(heads)):
        if keep[i]:
            keep[i+1:] &= ov[i,i+1:]<.55
    retained=ov[keep][:,keep]
    neighbours=int(((retained>=.10).sum(1)>1).sum())
    return int(keep.sum()),neighbours

def _quota(n,crowd):
    # The count ignores proposals and thus cannot be inflated by repeated views.
    return min(28,4+(9*n+4)//5+(crowd+1)//2)

def _priority(q,v):
    # Comparison only. No changes to calibrated probabilities or coordinates.
    n=q[:,6].clip(1.,4.)
    agreement=((q[:,7]*n-1.)/(n-1.).clip(1.)).clip(0.,1.)
    dependable=(n-1.)/3.*agreement*np.sqrt(q[:,8].clip(0.,1.))
    prior=q[:,10].clip(0.,1.)
    # Backed by another detector or strong base observation in the same area.
    # Discount nearly identical localizations, especially with many proposals.
    aligned=((prior-.3)/.4).clip(0.,1.)
    proximity=((q[:,11]-.86)/.095).clip(0.,1.)
    novelty=1.-.24*proximity
    consensus=.82+.38*dependable+.15*aligned
    return v*consensus*novelty

def apply(base,parts,values,mode='main'):
    """Return a fresh array plus JSON-serializable selection statistics.

    fixed: per-image quota 14. quota: count depends on base density.
    main: quota plus proposal priority from alternative-view support and IoU.
    """
    if mode not in MODES:raise ValueError(mode)
    p=np.asarray(base)
    if p.ndim!=3 or p.shape[1:]!=(100,6) or not len(p)==len(parts)==len(values):
        raise ValueError('G45 shape or image count mismatch')
    if p.dtype.kind!='f' or not np.isfinite(p).all() or np.any(np.diff(p[...,5],axis=1)>0):
        raise ValueError('Expected finite descending float base detections')
    out=p.copy()
    counts=np.zeros(12,dtype=np.int64)
    budgets=[]; actual=[]; max_drop=0.; crowded=limited=multi=0
    for original,a,raw,probs in zip(p,out,parts,values):
        q=np.asarray(raw,dtype=np.float64)
        v=np.asarray(probs,dtype=np.float64)
        if v.shape!=(len(q),):raise ValueError('Value count mismatch')
        n,crowd=density(original)
        budget=14 if mode=='fixed' else _quota(n,crowd)
        budgets.append(budget)
        crowded+=int(crowd>0)
        actual.append(0)
        drop=np.flatnonzero((original[:,5]<.004)&~np.isin(original[:,0],LOCK))[::-1]
        if not len(q) or not len(drop): continue
        if q.ndim!=2 or q.shape[1]<13 or not np.isfinite(q[:,:13]).all() or not np.isfinite(v).all():
            raise ValueError('Invalid proposal or value')
        if not (np.isin(q[:,0],np.arange(12)).all() and (q[:,3:5]>0).all()):
            raise ValueError('Invalid class or size')
        ok=(v>=.003)&(q[:,11]<.955)&~np.isin(q[:,0],LOCK)
        if not ok.any(): continue
        q=q[ok];v=v[ok]
        key=_priority(q,v) if mode=='main' else v
        order=np.argsort(-key,kind='stable')
        byparent={}; keep=[]
        sim=_self_iou(q)
        cap=min(budget,len(drop))
        for i in order:
            if len(keep)>=cap:break
            j=int(q[i,12])
            if byparent.get(j,0)>=2:continue
            if keep and sim[i,keep].max()>.90:continue
            keep.append(i)
            byparent[j]=byparent.get(j,0)+1
        if not keep:continue
        # Match by unmodified score so every accepted proposal beats its removed row.
        choose=np.asarray(keep)
        choose=choose[np.argsort(-v[choose],kind='stable')]
        score=np.minimum(v[choose],.10).astype(a.dtype)
        take=int((score>original[drop[:len(choose)],5]).sum())
        if not take:continue
        ids=choose[:take]
        rem=drop[:take]
        a[rem]=np.column_stack([q[ids,:5],score[:take]])
        a[:]=a[np.argsort(-a[:,5],kind='stable')]
        counts+=np.bincount(q[ids,0].astype(int),minlength=12)
        actual[-1]=take
        limited+=int(take==budget)
        multi+=int((q[ids,6]>=2).sum())
        max_drop=max(max_drop,float(original[rem,5].max()))
        if not np.array_equal(a[np.isin(a[:,0],LOCK)],original[np.isin(original[:,0],LOCK)]):
            raise AssertionError('Protected class moved')
    return out,dict(mode=mode,changed=int(np.count_nonzero(actual)),added=int(counts.sum()),
        hist=counts.tolist(),max_removed=max_drop,filled_quota=limited,crowded_images=crowded,
        multi_support=multi,quota_counts=np.bincount(budgets,minlength=29).tolist(),
        additions_counts=np.bincount(actual,minlength=29).tolist())
