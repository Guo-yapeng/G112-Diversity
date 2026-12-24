"""Reliability model: predict registered object quality, no query detection or identity as input."""
import numpy as np,sys,time,hashlib
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import track55 as t
import flow55 as f
from probe55 import table,ov
from measure54 import split,read_pair,gt
from core49 import met
from flow55 import D,sha,dump,read,atomic
from audit51 import scenes
MODES=('local','global')
def box(z,mode):
    return z[:,8:14] if mode=='local' else z[:,2:8]
def features(z,mode):
    assert mode in MODES
    a=box(z,mode);c,x,y,w,h,s=a.T;C=dict(zip(t.NAMES,z[:,14:].T));count=C['count'];cl=C['corr'];co=np.log(np.maximum(.001,1-cl));minedge=np.minimum.reduce([x/w,y/h,(1-x)/w,(1-y)/h]);size=(np.log(w*h)+6)/2
    if mode=='local':
        cor,edge,ma=C['ncc'],C['gcor'],C['mad'];aux=np.c_[C['nccc'],C['nccc']-cor,C['contrast'],C['valid'],C['agree'],C['fb'],C['photo'],C['speed'],C['spread'],np.sqrt(C['shift']),np.sqrt(C['frac']),C['good'],cor-C['ncc0'],edge-C['gcor0'],C['mad0']-ma]
    else:cor,edge,ma=C['ncc0'],C['gcor0'],C['mad0'];aux=np.empty((len(a),0))
    q=logit(s.clip(.03,.97));po=np.isin(c,[0,1,2,5,6,7,10,11]);tex=C['texture'];u=np.maximum(0,edge-.4)
    basic=np.c_[q,q*q,s,x,y,np.minimum(minedge,2),size,np.log(w/h),cl,co,count,C['err'],z[:,1],tex,cor,edge,ma,np.sqrt(ma),cor*edge,cor**2,edge**2,q*edge,q*cor,size*edge,co*edge,tex*cor,tex*edge,u,po*edge,po*cor,po*cl,po*size]
    return np.c_[basic,aux,np.eye(12)[c.astype(int)]]
def outcomes(z,y,mode):
    best=ov(box(z,mode),y).max(1,initial=0);h=best[:,None]>=met.IOU
    return np.c_[h[:,0],h[:,:5].mean(1),h[:,5:].mean(1),h[:,5]]
def fit(x,y):
    # Multi-task regularized logistic regression; normalize and shrink interactions.
    mu=x.mean(0);sd=x.std(0).clip(.08);a=np.c_[np.ones(len(x)),((x-mu)/sd).clip(-4,4)];t=y.shape[1];eps=35.
    def obj(v):
        w=v.reshape(-1,t);z=a@w;loss=np.sum(np.logaddexp(0,z)-z*y)+eps/2*(w[1:]**2).sum();grad=a.T@(expit(z)-y);grad[1:]+=eps*w[1:]
        return loss,grad.ravel()
    sol=minimize(obj,np.zeros(a.shape[1]*t),method='L-BFGS-B',jac=True,options={'ftol':2.e-11,'maxiter':350,'maxcor':18});assert sol.success,sol.message
    return np.vstack([mu,sd,sol.x.reshape(-1,t).T[:,1:],np.repeat(sol.x.reshape(-1,t)[0,:,None],len(mu),1)])
def apply(model,x):
    mu,sd=model[:2];return expit(((x-mu)/sd).clip(-4,4)@model[2:6].T+model[6:,0])
def folds(s):
    ns=s['train'];ix={n:i for i,n in enumerate(ns)};edges=[(i,ix[r]) for i,n in enumerate(ns) for r,_,_ in s['refs'][n][:3]];first={}
    for i,g in enumerate(scenes(ns)):edges.append((i,first.setdefault(g,i)))
    i,j=np.array(edges).T;N=len(ns);nc,b=connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(N,N)),directed=False)
    num=np.bincount(b,weights=[len(s['refs'][n][:3]) for n in ns]);y=np.zeros(nc,int);cnt=np.zeros(5,int)
    for u in np.argsort(-num,kind='stable'):
        k=cnt.argmin();y[u]=k;cnt[k]+=int(num[u])
    fid=y[b];assert np.array_equal(fid[i],fid[j]) and len(set(fid))==5
    return fid
def train(s,trainbank,tag):
    ns=s['train'];assert set(trainbank)==set(ns) and not set(ns)&set(s['val']);dest=D/tag;dest.mkdir(exist_ok=True)
    data=np.vstack([trainbank[n] for n in ns]);fid=folds(s);groups=np.repeat(fid,[len(trainbank[n]) for n in ns]);models={};out=[]
    for mode in MODES:
        x=features(data,mode);y=np.vstack([outcomes(trainbank[n],gt(n,'v2'),mode) for n in ns]);assert np.isfinite(x).all() and x.shape[0]==len(y)==len(groups)
        models[mode]=fit(x,y);pred=np.zeros_like(y)
        for k in range(5):
            val=groups==k;pred[val]=apply(fit(x[~val],y[~val]),x[val])
        print(mode,'fit',x.shape,'folds',np.bincount(groups),'oof p50 Brier',round(((pred[:,0]-y[:,0])**2).mean(),5),'p75',round(((pred[:,3]-y[:,3])**2).mean(),5),flush=True)
        for j in range(10):
            sel=(pred[:,0]*10).astype(int)==j
            if sel.sum():out.append(dict(mode=mode,bucket=j,n=int(sel.sum()),pred50=pred[sel,0].mean(),real50=y[sel,0].mean(),pred75=pred[sel,3].mean(),real75=y[sel,3].mean(),pred_quality=pred[sel,1:3].mean(),real_quality=y[sel,1:3].mean()))
    path=dest/'gate.npz'
    if not path.exists():atomic(path,lambda h:np.savez(h,**models,train=ns,fold=fid))
    with np.load(path) as a:
        assert a['train'].tolist()==ns and np.array_equal(a['fold'],fid)
        for m in MODES:np.testing.assert_allclose(a[m],models[m],atol=1e-10,rtol=0)
    table(dest/'gate_holdout.csv',out);return models
def loader(tag):
    s=split(tag);p,a,ema,_=read_pair(tag,20);bank=t.tracks(tag,s,p,ema);neg=t.tracks(tag,s,p,ema,True)
    models=train(s,{n:bank[n] for n in s['train']},tag)
    return s,a,ema,models,{n:bank[n] for n in s['val']},neg
def diagnostic(ns,models,lib):
    allz=np.vstack([lib[n] for n in ns]);out=[]
    for mode in MODES:
        a=apply(models[mode],features(allz,mode));y=np.vstack([outcomes(lib[n],gt(n,'v2'),mode) for n in ns])
        for cut in (0,.25,.5,.75,.9):
            mask=a[:,0]>=cut
            if mask.any():out.append(dict(mode=mode,cut=cut,n=int(mask.sum()),pred50=a[mask,0].mean(),actual50=y[mask,0].mean(),pred75=a[mask,3].mean(),actual75=y[mask,3].mean(),brier50=((a[mask,0]-y[mask,0])**2).mean()))
    return out
if __name__=='__main__':
    tag=sys.argv[1];s,p,ema,models,lib,neg=loader(tag);table(D/tag/'held_quality.csv',diagnostic(s['val'],models,lib))
