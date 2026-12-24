"""G55 non-destructive evidence transfer. Only normalized detector rows enter."""
import numpy as np
from gate55 import features,box,apply,MODES
from probe55 import ov
from score50 import iou
from scipy.special import expit,logit
PROTECTED=(7,11)
ARMS=['base','rank','loc','recover','fusion','combined','global','wrong','fixed']
def quality(w,x):
    est=np.mean([apply(q,x) for q in w],axis=0) if isinstance(w,list) else apply(w,x)
    return est[:,0],est[:,1:3].mean(1),est[:,3]
def vote(p,z,mode,w,fixed=False):
    b=box(z,mode);a=b[:,5];s=p[:,5];ind=z[:,1].astype(int)
    if fixed:
        u=a;v=a*.78;r=a*.6
    else:u,v,r=quality(w,features(z,mode))
    both=iou(p,b);iou0=both*(p[:,None,0]==b[:,0]);valid=~np.isin(b[:,0],PROTECTED);lim=(s>=.008)&~np.isin(p[:,0],PROTECTED)
    # Only one match per detection for each reference. The ranking is independent of GT.
    affinity=iou0*(.32+.68*np.sqrt(s[:,None]))*(.3+.7*np.sqrt(v))
    good=(iou0>=.34)&lim[:,None]&valid&(u>.14);ii,jj=np.nonzero(good);used=np.zeros((len(p),3),bool);taken=np.zeros(len(b),bool)
    co=np.zeros((len(p),4));total=np.zeros(len(p));gain=np.zeros((len(p),3))
    for k in np.argsort(-affinity[ii,jj],kind='stable'):
        i=ii[k];j=jj[k];slot=ind[j]
        if used[i,slot] or taken[j]:continue
        used[i,slot]=True;taken[j]=True
        iou_q=iou0[i,j];over=np.clip((iou_q-.34)/.36,0,1);v0=v[j]
        wt=(r[j]**1.65)*over**1.45*(.50+.50*v0);total[i]+=wt;co[i]+=wt*(b[j,1:5]-p[i,1:5])
        # Within-class evidence, not score averaging; cap for correlated observations.
        gain[i,slot]=over*np.clip((v0-.095)/.60,0,1)*np.clip((u[j]-.1)/.42,0,1)
    mass=np.maximum(gain.max(1),0);mass=np.minimum(1.,mass+.18*(gain.sum(1)-mass));adj=mass*np.clip((.9-s)/.6,0,1)*np.clip(s/.08,0,1)*1.18
    rank=p.copy();m=adj>0;rank[m,5]=expit(logit(s[m])+adj[m]);loc=p.copy();alpha=np.minimum(.42,total/(.75+1.6*s+total));m=(alpha>0)&(s>=.02)
    loc[m,1:5]+=co[m]*((alpha[m]/total[m])[:,None]);fused=loc.copy();fused[:,5]=rank[:,5]
    # Recovery is optional and scored separately from feature transfer.
    strong=(iou0[s>=.065].max(0,initial=0)<.33)&(iou0.max(0,initial=0)<.58)&(both[s>=.25].max(0,initial=0)<.62)
    novelty=np.flatnonzero(strong&valid&(a>.3)&(u>.48)&(v>.225));new=[]
    for j in novelty[np.argsort(-v[novelty],kind='stable')]:
        if new and (iou(b[[j]],b[new])>.36).any():continue
        new.append(j)
        if len(new)==4:break
    extra=b[new].copy();extra[:,5]=(.33*v[new]**1.5).clip(.035,.24)
    return rank,loc,fused,extra
def add(p,q):
    y=p.copy();free=np.flatnonzero(~np.isin(p[:,0],PROTECTED));order=free[np.argsort(p[free,5],kind='stable')]
    for i,x in zip(order,q):
        if x[5]>p[i,5]:y[i]=x
    return y
def sort(p):return p[np.argsort(-p[:,5],kind='stable')]
def infer(ns,base,models,library,neg=None,full=True):
    arms=ARMS if full else ['base','rank','loc','fusion','combined'];out={k:base.copy() for k in arms}
    for i,(n,p) in enumerate(zip(ns,base,strict=True)):
        z=library[n]
        if len(z):
            a,b,c,d=vote(p,z,'local',models['local']);out['rank'][i]=sort(a);out['loc'][i]=b;out['fusion'][i]=sort(c);out['combined'][i]=sort(add(c,d))
            if full:
                out['recover'][i]=sort(add(p,d));out['global'][i]=sort(vote(p,z,'global',models['global'])[2]);out['fixed'][i]=sort(vote(p,z,'local',models['local'],True)[2])
        if full and len(neg[n]):out['wrong'][i]=sort(vote(p,neg[n],'local',models['local'])[2])
    for k,a in out.items():
        assert a.shape==base.shape and np.isfinite(a).all() and (a[:, :,3:5]>0).all() and (a[:,:,1:]<=1.).all() and (a[:,:,1:]>=0.).all() and (np.diff(a[:,:,5],axis=1)<=0).all()
        assert np.array_equal(a[np.isin(a[:,:,0],PROTECTED)],base[np.isin(base[:,:,0],PROTECTED)])
        if k=='rank':assert all(sorted(map(tuple,p[:,:5]))==sorted(map(tuple,r[:,:5])) for p,r in zip(base,a))
        if k=='loc':assert np.array_equal(a[:,:,[0,5]],base[:,:,[0,5]])
        if k not in ('recover','combined'):assert np.array_equal(np.sort(a[:,:,0],axis=1),np.sort(base[:,:,0],axis=1))
    return out
