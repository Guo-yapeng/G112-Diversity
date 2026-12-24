"""Training-only visual prototypes, without per-instance annotations or query labels."""
from expert57 import *
ARMS=['base','cosine','contrast','wrong','protected','small','strong','rival_only']
def match(ns,p,lib,bank,floor):
    ix,z,e,x=extract(ns,p,lib,floor);ix0=z[:,0].astype(int);cls=z[:,1].astype(int);assert np.array_equal(z[:,1:7],p[ix,ix0]);qual=z[:,10];s=z[:,6];a=NORM(x-bank['center'])
    allids={n:i for i,n in enumerate(b.a.ALL+b.a.TEST)};ids=np.array([allids[n] for n in ns])[ix];assert not set(ids)&set(bank['ids'])
    use=bank['quality']>.25;bc=bank['labels'][use];h=bank['tokens'][use];assert np.bincount(bc,minlength=12).min()>0
    # All-fold-gallery retrieval. Compute counterfactual with the same gallery and class frequencies, but shuffle class labels.
    shuffled=np.random.default_rng(5751).permutation(bc);resp=np.zeros((len(ix),2,2));m=np.flatnonzero(qual>0)
    for start in range(0,len(m),400):
        i=m[start:start+400];sim=a[i]@h.T
        for j,lbl in enumerate((bc,shuffled)):
            same=cls[i,None]==lbl;resp[i,j,0]=np.max(sim,axis=1,where=same,initial=-1.);resp[i,j,1]=np.max(sim,axis=1,where=~same,initial=-1.)
    return ix,ix0,cls,s,qual,resp
def shifts(ns,p,lib,bank,route=False):
    ix,j,cl,s,quality,x=match(ns,p,lib,bank,.008 if route else .055);rare=np.isin(cl,RARE);low=np.clip((.78-s)/.38,0,1);nonzero=quality>.0
    def get(a):
        own,other=a.T;positive=np.maximum(0,own-.70)*3.3*quality;agree=np.clip((own-other+.025)/.10,0,1);disagree=np.maximum(0,other-.79)*3.5*quality*(1.-agree)
        return positive,(positive*(.40+.60*agree)-disagree)*low,disagree
    sim,ctrl,opp=get(x[:,0]);bad=get(x[:,1])[1];masks=dict(cosine=sim,contrast=ctrl,wrong=bad,protected=ctrl*~rare,small=ctrl*np.isin(cl,TINY),strong=ctrl*1.8,rival_only=-opp*low)
    outs={'base':p}
    for name,d in masks.items():
        q=p.copy();keep=d!=0;assert np.all(nonzero[keep]);q[ix[keep],j[keep],5]=expit(logit(s[keep].clip(.00001,.99999))+d[keep]);assert np.array_equal(q[:,:,:5],p[:,:,:5]) and (q[:,:,5]<1.000001).all() and np.isfinite(q).all();outs[name]=sort(q)
    assert list(outs)==ARMS;return outs
