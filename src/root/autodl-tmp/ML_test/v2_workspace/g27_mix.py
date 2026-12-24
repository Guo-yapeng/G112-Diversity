"""G27 held-out and test rule shared verbatim. Input is predictions only."""
from collections import Counter
import numpy as np
from t12_fusion import _pairs

TARGET=(4,8,9)
ARMS=('B','Tile','C','BC','Fill')
SETTINGS=dict(focus=TARGET,match=.60,weights=[.25,.25,.50],score='odds *= 1 + 2*weighted sum(iou*confidence)',
    box='interpolate towards score and IoU weighted mean, share <= 0.30',
    tile='score only, tile only, fall back to baseline for low-resolution',
    fill='reserve all other classes, one per class at most. G03/G08 + specialist tiles and whole image',
    fill_thresholds=dict(iou=.55,minimum=.08,exclude=.35,min_base=.015,cap=.18),
    primary='B',arms=ARMS)

def array(a):
    x=np.asarray(a,dtype=float).reshape(-1,6)
    assert np.isfinite(x).all() and ((x[:,5]>=0)&(x[:,5]<=1)).all()
    return x

def pair_iou(a,b):
    lo=np.maximum(a[:,1:3]-.5*a[:,3:5],b[:,1:3]-.5*b[:,3:5])
    hi=np.minimum(a[:,1:3]+.5*a[:,3:5],b[:,1:3]+.5*b[:,3:5])
    inter=(hi-lo).clip(min=0).prod(1)
    return inter/(a[:,3:5].prod(1)+b[:,3:5].prod(1)-inter)

def support(a,b,t=.60):
    i,j=_pairs(a,b,t)
    signal=np.zeros(len(a))
    xy=np.zeros_like(a[:,1:5])
    signal[i]=pair_iou(a[i],b[j])*b[j,5]
    xy[i]=b[j,1:5]
    return signal,xy

def score(p,e):
    return p*(1+2*e)/(1+2*p*e)

def fill(p,views,detector):
    z=p.copy()
    tiles=views[2]
    if not len(tiles):return z
    s1,_=support(tiles,detector,.55)
    s2,_=support(tiles,views[0],.55)
    s3,_=support(tiles,views[1],.55)
    vote=np.stack([tiles[:,5],s1,np.maximum(s2,s3)])
    eligible=vote.min(0)>=.08
    conf=np.minimum(.18,.45*vote.prod(0)**(1/3))
    for c in TARGET:
        a=np.flatnonzero(p[:,0]==c)
        if not len(a) or p[a[-1],5]>=.015:continue
        for j in np.argsort(-conf,kind='stable'):
            if not eligible[j] or tiles[j,0]!=c:continue
            if pair_iou(p[a],tiles[j:j+1]).max()>=.35:continue
            z[a[-1],1:5]=tiles[j,1:5]
            z[a[-1],5]=conf[j]
            break
    return z

def one(rows,peers,frcnn):
    p=array(rows)
    assert len(p)==100 and np.all(np.diff(p[:,5])<=0)
    ids=np.flatnonzero(np.isin(p[:,0],TARGET))
    x=p[ids]
    full,tiles=peers
    views=[array(v) for v in [*full,tiles]]
    assert len(views)==3 and all(len(v)==100 for v in views[:2])
    data=[support(x,v) for v in views]
    signal=np.stack([j[0] for j in data])
    w=np.array(SETTINGS['weights'] if len(tiles) else [.5,.5,0])[:,None]
    evidence=(w*signal).sum(0)
    xy=(np.stack([j[1] for j in data])*(w*signal)[:,:,None]).sum(0)
    use=evidence>0
    new=x[:,1:5].copy()
    alpha=.30*evidence[use]/(evidence[use]+x[use,5]+1e-9)
    new[use]+=alpha[:,None]*(xy[use]/evidence[use,None]-new[use])
    out={k:p.copy() for k in ARMS}
    for k in ('B','BC'):
        out[k][ids,5]=score(x[:,5],evidence)
    out['Tile'][ids,5]=score(x[:,5],signal[2])
    for k in ('C','BC'):
        out[k][ids,1:5]=new
    out['Fill']=fill(p,views,array(frcnn))
    assert np.array_equal(out['B'][:,:5],p[:,:5]) and np.array_equal(out['Tile'][:,:5],p[:,:5])
    assert np.array_equal(out['C'][:,5],p[:,5])
    counts={}
    for k,a in out.items():
        change=np.any(p!=a,axis=1)
        assert np.array_equal(a[:,0],p[:,0]) and np.isin(p[change,0],TARGET).all()
        assert np.isfinite(a).all() and a[:,5].min()>=0 and a[:,5].max()<=1
        counts[k]=int(change.sum())
    return out,counts

def apply(rows,peers,frcnn):
    groups={k:[] for k in ARMS}
    stats={k:Counter() for k in ARMS}
    for r,peer,det in zip(rows,peers,frcnn,strict=True):
        assert r['name']==det['name']
        n=r['name']
        out,change=one(r['pred'],peer,det['pred'])
        for k,a in out.items():
            b=a[np.argsort(-a[:,5],kind='stable')]
            stats[k].update(changed=change[k],images=int(change[k]>0))
            groups[k].append(dict(name=n,pred=[[int(c),x,y,w,h,s] for c,x,y,w,h,s in b.tolist()]))
    return groups,stats

def self_test():
    anchor=[[4,.5,.5,.12,.12,.40],[4,.1,.2,.06,.1,.01]]+[[0,.45,.35,.3,.3,.001]]*98
    peer=[[4,.51,.5,.12,.12,.91],[4,.9,.2,.05,.10,.67]]+anchor[2:]
    out,count=one(anchor,([peer,peer],peer),peer)
    assert count=={k:1 for k in ARMS} and out['B'][0,5]>.4 and .5<out['C'][0,1]<.51
    assert out['Fill'][1,1]==.9 and out['Fill'][1,5]==.18
    out,count=one(anchor,([peer,peer],[]),peer)
    assert not count['Tile'] and not count['Fill'] and count['B']==1
    out,count=one([anchor[-1]]*100,([peer,peer],peer),peer)
    assert all(n==0 for n in count.values())

if __name__=='__main__':
    self_test()
    print('G27 rule checks passed')
