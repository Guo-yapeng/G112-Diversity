# Portable subset: functions verbatim; see manifests/kernels.json for source offsets.
from .candidates45 import corners as corners
import numpy as np
from scipy.special import expit
from scipy.special import logit
from . import local68 as l
from .local68 import ramp as ramp
ARMS=['track', 'fresh', 'loc', 'rank', 'no_loc', 'strict', 'push', 'flow', 'teacher', 'permuted', 'open']
RARE=[7, 11]
def compose(p,bank,route,arms=ARMS):
    out={'base':p,**{k:p.copy() for k in arms}};added={k:0 for k in arms};eligible=np.array([len(x)>0 for x in bank]);assert len(eligible)==len(p)
    for i in np.flatnonzero(eligible):
        items={'track':components(p[i],bank[i],route)}
        for k in arms:
            v=k if k in ('flow','teacher','permuted','open') else 'track'
            if v not in items:items[v]=components(p[i],bank[i],route,v)
            out[k][i],n=apply(p[i],items[v],k,route);added[k]+=n
    for k,x in out.items():
        assert np.array_equal(x[~eligible],p[~eligible]) and np.isfinite(x).all() and (np.diff(x[:,:,5],axis=1)<=0).all() and (x[:,:,3:5]>0).all() and x[:,:,1:].min()>=0 and x[:,:,1:].max()<=1 and corners(x).min()>=-1e-9 and corners(x).max()<=1.+1e-9,k
        if k!='open':assert np.array_equal(x[np.isin(x[:,:,0],RARE)],p[np.isin(p[:,:,0],RARE)]),k
        if k=='loc':assert np.array_equal(x[:,:,[0,5]],p[:,:,[0,5]])
        if k=='rank':assert all(sorted(map(tuple,u[:,:5]))==sorted(map(tuple,j[:,:5])) for u,j in zip(x,p))
    return out,added

def apply(p,raw,arm,route):
    rank,loc,ex,quality=raw;x=p.copy();coef={'strict':.62,'push':1.65}.get(arm,1.);n=0
    if arm not in ('fresh','loc'):
        i=rank!=0;x[i,5]=expit(logit(p[i,5].clip(.00001,.99999))+coef*rank[i])
    if arm not in ('fresh','rank','no_loc'):
        m=np.any(loc!=0,1);x[m,1:5]+=coef*loc[m];box=corners(x[m]).clip(0,1);x[m,1:5]=np.c_[(box[:,:2]+box[:,2:])*.5,box[:,2:]-box[:,:2]]
    if arm not in ('loc','rank'):
        threshold={'strict':.67,'push':.27}.get(arm,.46);extra=ex[quality>=threshold].copy();available=np.flatnonzero(~np.isin(p[:,0],RARE)&(p[:,5]<(.018 if route else .055))&(rank==0)&(abs(loc).sum(1)==0))[::-1];n=min(len(available),len(extra));extra[:n,5]*=coef;x[available[:n]]=extra[:n]
    return x[np.argsort(-x[:,5],kind='stable')],n

def components(p,a,route,mode='track'):
    b=a[:,2:8].copy();b[:,1:5]=a[:,20:24] if mode=='flow' else b[:,1:5];s=p[:,5];o=l.ov(p,b);t=b[:,5];slots=a[:,1].astype(int);teacher=np.where(t>.5,1.,np.where(t<.26,-1.,0.));role={'teacher':teacher,'permuted':a[:,9]}.get(mode,a[:,8]);r=confidence(a);allowed=np.ones(len(t),bool) if mode=='open' else ~np.isin(b[:,0],RARE);r=r*allowed
    # One anchor for each scan, and one scan per reference slot for each anchor.
    pick=(o*(.24+np.sqrt(s))[:,None]).argmax(0);j=np.arange(len(t));support=o[pick,j];w=r*ramp(support,.28,.62)*(.70+.30*ramp(t,.17,.58));up=np.zeros((100,3));down=up.copy();good=(role>0)&(w>0);bad=(role<0)&(w>0)
    np.maximum.at(up,(pick[good],slots[good]),w[good]);np.maximum.at(down,(pick[bad],slots[bad]),w[bad]);pool=lambda x:x.max(1)+.24*(1-x.max(1))*(x.sum(1)-x.max(1)).clip(0,1)
    dup=np.tril(l.ov(p,p),-1).max(1)>.55;pre=(~dup)*ramp(1.-s,.054,.48)*ramp(s,.002 if route else .02,.030 if route else .090)
    rank=(1.32*pool(up)-1.70*pool(down))*pre
    # Consensus in LTRB-normalized units. No new class assignment for existing detections.
    weight=(role>0)*w*ramp(t,.27,.68)*ramp(support,.39,.73);d=np.zeros((100,4));weights=np.zeros(100);np.add.at(d,pick,(b[:,1:5]-p[pick,1:5])*weight[:,None]);np.add.at(weights,pick,weight)
    delta=d/weights.clip(min=1.)[:,None];lim=np.tile(p[:,3:5],2)*[.13,.13,.20,.20];delta=np.clip(delta,-lim,lim)*((~dup)*ramp(s,.005,.065)*(.23+.24*ramp(.65-s,0,.6)))[:,None]
    # Newly detected template peaks must be distinct from existing and proposed detections.
    alt=o[s>=(.035 if route else .090)].max(0,initial=0);occupied=o.max(0);agree=l.ov(b,b);val=r*(role>0)*ramp(t,.20,.62);friends=(agree>.51)&(slots[None,:]!=slots[:,None]);other=(friends*val[None,:]).max(1);q=val+.48*(1-val)*other*(val>.1);q*=np.where(np.isin(b[:,0],[0,2,5,7,10,11]),.84,1.);q*=1.-.35*ramp(occupied,.32,.52)
    vacant=(alt<.32)&(occupied<.51)&(q>.27);ids=np.argsort(-q,kind='stable');accepted=[]
    for jj in ids[vacant[ids]]:
        if accepted and agree[jj,accepted].max()>.35:continue
        accepted.append(jj)
        if len(accepted)==5:break
    extra=b[accepted].copy();quality=q[accepted];extra[:,5]=(.022+.21*quality**1.8) if route else (.052+.39*quality**1.8)
    return rank,delta,extra,quality

def confidence(a):
    cc,center,edge,mad,tex,prom,jump,ratio,corr,flow=a[:,10:20].T;sim=.36*cc+.34*center+.30*edge
    rel=ramp(sim,.39,.89)*ramp(center,.15,.64)*ramp(edge,.12,.52)*ramp(tex,4,14)*ramp(prom,1.15,2.4)*np.exp(-.40*mad-1.85*jump**2-.94*abs(ratio-1))*(.78+.22*ramp(corr,.59,.89));return rel

