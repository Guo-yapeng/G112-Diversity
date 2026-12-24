"""Positive and ambiguous prototype banks over the whole gallery. No reference annotations."""
from source58 import *
from scipy.special import softmax
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from gate55 import fit,apply
from probe55 import table
RARE=(7,11)
def unit(x):return (x/np.maximum(1.e-6,np.linalg.norm(x,axis=-1,keepdims=True))).astype('f')
def token(z):
    rows=np.arange(len(z['idx']))[:,None];idx=z['idx'];l=z['l'][rows,idx];s=expit(l);a=z['b'][rows,idx];e=np.concatenate([a[...,:2]-.5*a[...,2:],a[...,:2]+.5*a[...,2:]],axis=-1).clip(0,1);a=np.concatenate([e[...,:2]*.5+e[...,2:]*.5,e[...,2:]-e[...,:2]],axis=-1)
    return dict(score=s,box=a,label=s.argmax(2),prob=s.max(2))
def examples(t,n):
    prob=t['prob'][:n];pos=np.nonzero(prob>=.48);neg=np.nonzero((prob>=.07)&(prob<.33)&(np.arange(96)[None,:]<32));idx,sl=np.concatenate([pos[0],neg[0]]),np.concatenate([pos[1],neg[1]]);mask=np.arange(len(idx))<len(pos[0]);return idx,sl,mask
def match(p,t,inds,start,route):
    # Match the existing top100 multiview/base rows to a visual token. Class index alone cannot identify a query.
    rows=[]
    for r,q in enumerate(p):
        i=start+r;s=t['score'][i];a=t['box'][i];sub=np.flatnonzero(q[:,5]>=(.008 if route else .055));v=q[sub];c=v[:,0].astype(int);mat=iou(v,np.c_[t['label'][i],a]);u=np.arange(len(v));best=mat*(.33+np.sqrt(s[:,c].T));j=best.argmax(1);over=mat[u,j];score=s[j,c];own=np.where(t['label'][i,j]==c,score,0)
        use=(over>=.40)&(score>=.018);rows.append(np.c_[np.full(len(sub),r),sub,np.full(len(sub),i),j,c,v[:,5],over,score,own,t['prob'][i,j]][use])
    return np.vstack(rows)
def embed(z,idx,sl,mu=None):
    a=z['q'][idx,sl].astype('f');r=z['roi'][idx,sl].astype('f');s=z['sen'][idx,sl].astype('f');edges=z['edge'][idx,sl].astype('f');e=np.log1p(18*edges.clip(0,1));e=np.concatenate([e.mean(3).reshape(len(e),-1),e.mean(2).reshape(len(e),-1)],1)
    if mu is None:mu=[x.mean(0) for x in (a,r,s,e)]
    return [unit(x-center) for x,center in zip([a,r,s,e],mu)],mu
def prepare(z,t,n,p,route,start=None):
    gi,gj,yes=examples(t,n);labels=t['label'][gi,gj];keys,_mu=embed(z,gi,gj);a=match(p,t,None,n if start is None else start,route);ii,jj=a[:,2:4].T.astype(int);v,_=embed(z,ii,jj,_mu)
    assert gi.max()<n and len(gi)==len(set(zip(gi,gj))) and all(np.isfinite(u).all() for u in keys+v)
    return dict(s=gi,labels=labels,yes=yes,keys=keys,query=v,z=a)
def worker(j):
    rows,sign=j;u=ctx['z'];ci=np.flatnonzero(u[:,4]==rows);ii=u[ci,2].astype(int);g=np.flatnonzero((ctx['labels']==rows)&(ctx['yes']==sign));gallery=ctx['s'][g]
    out=np.zeros((len(ci),5,3),'f');other=np.zeros_like(out)
    if not len(g) or not len(ci):return ci,sign,out
    src=[np.ascontiguousarray(x[g]) for x in ctx['keys']]
    for start in range(0,len(ci),400):
        ix=ci[start:start+400];exclude=gallery==ii[start:start+400,None];dest=out[start:start+len(ix)];u0=[q[ix]@k.T for q,k in zip(ctx['query'],src)];allv=u0[0]*.29+u0[1]*.57+u0[2]*.07+u0[3]*.07
        for k,s in enumerate(u0+[allv]):
            s[exclude]=-1.1;cnt=min(3,len(g));v=np.sort(np.partition(s,-cnt,axis=1)[:,-cnt:],axis=1);top=v[:,-1].clip(0,1);mean=v.clip(0,1).mean(1);assert not (exclude[np.arange(len(ix)),s.argmax(1)]&(top>0)).any()
            dest[:,k]=np.c_[top,mean,top-mean]
    return ci,sign,out
def retrieve(dataset):
    global ctx
    ctx=dataset;s=np.zeros((len(ctx['z']),2,5,3),'f');now=time.monotonic();jobs=[(k,x) for k in range(12) for x in [True,False]]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        for ix,sign,out in pool.map(worker,jobs):s[ix,int(sign)]=out
    a=ctx['z'];del ctx;print('retrieved',len(a),int(dataset['yes'].sum()),len(dataset['yes']),round(time.monotonic()-now,2),flush=True);return a,s
def deltas(a,s):
    # A positive/ambiguous margin controls support; similar-looking low-score examples can cancel it.
    pos=s[:,1,:,0];neg=s[:,0,:,0];margin=pos-neg;combined=pos[:,4];v=a[:,5];cls=a[:,4].astype(int);ok=~np.isin(cls,RARE);strength=np.clip((a[:,6]-.40)/.40,0,1)*np.clip(a[:,7]/.12,0,1)
    taper=np.clip((.87-v)/.46,0,1);amp=strength*taper
    def conf(k):return np.clip((pos[:,k]-.56)*1.9,0,1)
    def adj(k):return np.clip(margin[:,k]*4.,-.85,.85)*amp
    return dict(roi=adj(1),query=adj(0),sensor=adj(2),edge=adj(3),joint=adj(4),positive=conf(4)*amp,protected=adj(4)*ok,precise=adj(4)*conf(4),tiny=adj(4)*np.isin(cls,[4,7,8]))
def shift(p,a,adj):
    i,j=a[:,:2].T.astype(int);s=p[i,j,5];assert np.array_equal(s,a[:,5]);q=p.copy();m=adj!=0;q[i[m],j[m],5]=expit(logit(s[m].clip(1.e-7,1.-1.e-7))+adj[m]);assert np.array_equal(q[:,:,:5],p[:,:,:5]);return sort(q)
def evaluate(z,t,n,p,route=False):
    info=prepare(z,t,n,p,route);a,s=retrieve(info);d=deltas(a,s);return dict(base=p,**{k:shift(p,a,r) for k,r in d.items()}),a,s
