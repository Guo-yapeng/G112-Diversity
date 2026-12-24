"""G45 full-frame proposals. Everything here is label-free."""
from pathlib import Path
import hashlib,json,os
import numpy as np
D=Path(__file__).resolve().parent
PIN='5bc25519ba858ab7c799999f6f3bc3effaca8f430ec0b54ebed99d3de1f5d9ef'
NAMES={'val':'c4d34808f71fcd5014d5f246d0240b5d182b0731c068d49e35a47722a187b5e5',
       'test':'dee27ca0cadef40a5fcd1ed716809714dfd24934eb38149eafc4f9bc31638b60'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(tag):
    path=D/'reference.npz'
    if not path.exists():path=D.parent/'analysis_g44_1219'/'G44-B.npz'
    assert sha(path)==PIN
    with np.load(path) as f:b=f[tag]
    with np.load(D/f'{tag}_views.npz') as f:
        names=f['names'].tolist()
        pred=f['pred']
    assert len(names)==len(b)==len(set(names))
    assert hashlib.sha256('\n'.join(names).encode()).hexdigest()==NAMES[tag]
    assert pred.shape==(len(b),4,100,6) and np.isfinite(pred).all()
    assert (pred[...,3:5]>0).all() and np.all(np.diff(pred[...,5],axis=2)<=0)
    rect=corners(pred)
    assert rect.min()>=-1e-7 and rect.max()<=1+1e-7
    return names,b,pred
def corners(x):
    return np.concatenate([x[...,1:3]-.5*x[...,3:5],x[...,1:3]+.5*x[...,3:5]],-1)
def iou(p,q):
    a,b=corners(p)[:,None],corners(q)[None]
    intersection=np.maximum(0.,np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])).prod(2)
    return intersection/(p[:,None,3:5].prod(-1)+q[None,:,3:5].prod(-1)-intersection).clip(1e-12)
def overlap(p,q):return iou(p,q)*(p[:,None,0]==q[None,:,0])
def features(b,v):
    """Original boxes only, in full-frame normalized xywh. v0=1536, v1=flip, v2=2048, v3=flip."""
    flat=v.reshape(-1,6)
    views=np.repeat(np.arange(4),v.shape[1])
    mask=(flat[:,5]>.015)&~np.isin(flat[:,0],(7,11))
    pool,source=flat[mask],views[mask]
    # Retain lower scoring entries as evidence, never as new boxes.
    idx=np.flatnonzero(pool[:,5]>=.04)
    p=pool[idx]
    all_iou=iou(p,b)
    same=p[:,None,0]==b[None,:,0]
    cov=all_iou*same
    peak=cov.max(1)
    ok=peak<.955
    p=p[ok];idx=idx[ok];primary=source[idx]
    cov=cov[ok];same=same[ok];all_iou=all_iou[ok];peak=peak[ok]
    u=np.arange(len(p));s=p[:,5]
    overlap_pool=overlap(p,pool)
    ps=pool[:,5]
    boxes=np.repeat(p[:,None,1:5],4,axis=1)
    prob=np.zeros((len(p),4))
    ov=np.zeros_like(prob)
    for j in range(4):
        sel=np.flatnonzero(source==j)
        if not len(sel):continue
        weight=overlap_pool[:,sel]*(.8+.2*ps[sel])
        pick=sel[weight.argmax(1)]
        pick[primary==j]=idx[primary==j]
        score=overlap_pool[u,pick]
        good=score>=.55
        ov[:,j]=np.where(good,score,0)
        prob[:,j]=np.where(good,ps[pick],0)
        boxes[good,j]=pool[pick[good],1:5]
    count=(ov>0).sum(1)
    assert (count>=1).all()
    mean_i=ov.sum(1)/count
    mean_p=prob.sum(1)/count
    top=(cov*(b[None,:,5]>=.004)).max(1)
    parent=cov.argmax(1)
    parent=np.where(peak>0,parent,-1)
    q=np.column_stack((p,count,mean_i,mean_p,primary,top,peak,parent))
    nearest=b[parent]
    paired=primary^1
    rivals=(all_iou*~same*b[None,:,5]).max(1)
    below=(cov>.01)&(cov<.50)
    bs=b[None,:,5]
    sibling=(cov*(bs>=.08)).max(1)
    support=(cov*bs).max(1)
    rel=np.column_stack([top,peak,sibling,support,rivals,nearest[:,5]*(peak>.1),
          (bs*(cov>.5)).max(1),(bs*below).max(1),(bs*same*(cov<.05)).max(1)])
    signed=(boxes-p[:,None,1:5])/np.tile(p[:,None,3:5],2)
    avg=signed.sum(1)/count[:,None]
    spread=np.abs(signed).sum(1)/count[:,None]
    hw=np.log((p[:,3:5]/.05).clip(1e-3)).clip(-3,3)
    size=hw.mean(1)
    shift=(p[:,1:5]-nearest[:,1:5])/np.tile(p[:,3:5],2)
    shift=shift.clip(-.5,.5)*(peak[:,None]>.35)
    votes=np.column_stack([mean_p,mean_i,count/4,prob.max(1),prob.std(1),ov[u,paired],prob[u,paired],
        (prob[:,:2].max(1)>0)&(prob[:,2:].max(1)>0),ov[:,:2].mean(1),ov[:,2:].mean(1),
        s*mean_i,mean_i*top,mean_p*top,s*(1-top),np.abs(s-mean_p),s*peak])
    geom=np.column_stack([hw,size,np.abs(hw),size*size*.25,np.min(np.minimum(corners(p),1-corners(p)),1)<.001,
          3*avg,3*spread,2*np.abs(shift),2*shift])
    x=np.column_stack([np.ones(len(q)),s,np.sqrt(s),np.log(s),rel,np.sqrt(rel),np.log1p(rel*30),
            peak**2,top**2,votes,geom,np.eye(4)[primary],.5*np.eye(12)[p[:,0].astype(int)],
            *[np.minimum(1,(cov>=t).sum(1)/3) for t in (.35,.55,.70,.80,.90)],
            *[np.maximum(0.,top-t)*5 for t in (.50,.70,.85,.90)]])
    assert np.isfinite(x).all()
    return q,x
def design(base,pred):
    pairs=[features(b,v) for b,v in zip(base,pred,strict=True)]
    return [z[0] for z in pairs],np.vstack([z[1] for z in pairs])
def direct(q):
    # A. Fixed, label-free score. Agreement and source confidence support the
    # proposal; near-exact copies receive less weight. Same outer cap as B.
    s=q[:,5]
    return .09*s*(.35+.65*q[:,6]/4)*np.sqrt(q[:,7]*q[:,8])*(1-.65*q[:,10]**4)
