"""G45 supplementary quality experiment. Rank eligible mid/low scores, geometry locked."""
from joint45 import *
def descriptors(a,t):
    probs=[]; boxes=[]; conflicts=[]; matches=[]
    for v in t:
        ov=iou(a,v)
        same=a[:,None,0]==v[None,:,0]
        sim=ov*same
        j=(sim*np.sqrt(v[None,:,5])).argmax(1)
        best=sim[np.arange(len(a)),j]
        s=v[j,5]*(best>.38)
        probs.append(s)
        matches.append(best)
        boxes.append(np.where((s>0)[:,None],v[j,1:5],a[:,1:5]))
        conflicts.append((ov*(~same)*v[None,:,5]).max(1))
    prob,coord,alt,match=(np.stack(v,1) for v in (probs,boxes,conflicts,matches))
    delta=(coord-a[:,None,1:5])/np.tile(a[:,None,3:5],2)
    spread=np.abs(delta).clip(0,1).sum(2)
    joint=prob*match
    features=np.stack([prob,match,np.sqrt(joint),np.sqrt(alt),spread],axis=1)
    s=a[:,5]
    ok=(prob>0)
    total=ok.sum(1)
    avg=(match*ok).sum(1)/total.clip(min=1)
    cen=features.mean(2)
    grade=np.column_stack([cen,features.min(2),features.max(2),features.std(2),features[:,:,:2].mean(2),
                        features[:,:,2:].mean(2),total/4,avg,(avg-.8)*s,prob.max(1)*s,(total==4)*s,avg**3,
                        np.abs(cen[:,0]-s),np.abs(cen[:,0]-s)*s,avg*cen[:,0],cen*s[:,None]])
    return grade,cen
def design_rank(a,fine,extra):
    s=a[:,5]
    size=np.log(a[:,3:5].clip(min=.0005)/.05).clip(-5,4)
    c=a[:,0].astype(int)
    u=np.eye(12)[c]
    l=np.log(s/(1.-s)).clip(-7,7)
    first,old=descriptors(a,fine)
    novelty,new=descriptors(a,extra)
    own=overlap(a,a)
    alt=iou(a,a)*(c[:,None]!=c[None,:])
    stronger=s[:,None]<s[None,:]
    peer=np.column_stack([(alt*s[None]).max(1),(own*stronger).max(1),
           (s[None,:]*own*stronger).max(1),(s[None,:]*(own>.6)*stronger).max(1)])
    prior=np.column_stack([s,s**2,np.sqrt(s),l,np.maximum(l,0),np.ones(len(s)),size,np.abs(size),
        u,u*s[:,None],peer,peer**2,np.sqrt(peer),first])
    add=np.column_stack([novelty,new-old,np.abs(new-old),old*new])
    return prior,add
def fit_priors(x,y,l,reg):
    def fn(beta):
        q=beta.reshape(-1,2)
        z=l[:,None]+x@q
        return np.sum(np.logaddexp(z,0)-z*y)+.5*reg*beta.dot(beta),(x.T@(expit(z)-y)+reg*q).ravel()
    sol=minimize(fn,np.zeros(x.shape[1]*2),jac=True,method='L-BFGS-B',options=dict(maxiter=700,ftol=1e-10))
    assert sol.success,sol.message
    return sol.x.reshape(-1,2)
def rank_data(tag):
    names,b,t=load(tag)
    old=oldviews(tag,names)
    active=(b[...,5]>=.004)&~np.isin(b[...,0],(7,11))
    x,z=map(np.vstack,zip(*(design_rank(a[m],f,q) for a,m,f,q in zip(b,active,old,t,strict=True) if m.any())))
    s=b[...,5][active]
    return names,b,active,x,np.column_stack([x,z]),np.log(s/(1.-s))
def calibrate(tag):
    names,b,active,x,z,logs=rank_data(tag)
    path=D/'rank_weights.npz'
    if tag=='val':
        sys.path.insert(0,str(W))
        import v2_metrics as metrics
        _,folds,_,gt=layout(names)
        labels=np.zeros((*active.shape,10))
        for i,(p,y) in enumerate(zip(b,gt)):
            for k in np.unique(p[:,0]):
                keep=p[:,0]==k
                labels[i,keep]=metrics._match(p[keep],y[y[:,0]==k])
        labels=labels[active]
        y=np.column_stack([labels[:,:5].mean(1),labels[:,5:].mean(1)])
        g=np.repeat(folds,active.sum(1))
        models={}
        for name,u in [('base',x),('extended',z)]:
            weights=[]
            for k in range(5):
                f=g!=k
                weights.append(fit_priors(u[f],y[f],logs[f],12.))
            models[name]=np.stack(weights)
        with path.open('xb') as file:np.savez(file,**models,folds=folds)
    with np.load(path) as f:
        vals=[]
        for name,u in [('base',x),('extended',z)]:
            pred=np.zeros((len(u),2))
            for k,beta in enumerate(f[name]):
                use=(g==k) if tag=='val' else slice(None)
                pred[use]+=expit(logs[use,None]+u[use]@beta)/(1 if tag=='val' else 5)
            vals.append(pred)
    delta=np.zeros((*active.shape,2))
    for j,weight in enumerate((.5,2/3)):
        def change(q):
            w=q[:,0]*(1-weight)+q[:,1]*weight
            return np.log(w.clip(min=1e-9)/(1.-w).clip(min=1e-9))
        delta[:,:,j][active]=change(vals[1])-change(vals[0])
    return delta
def update(base,extra,direction,strength):
    # Scores below .004 and >=.5, every class 7/11 row and every new proposal are immutable.
    p=extra.copy()
    for a,b,d in zip(p,base,direction):
        offsets={tuple(x):e for x,e in zip(b,d) if .004<=x[5]<.5 and x[0] not in (7,11)}
        adjust=np.array([offsets.get(tuple(r),0.) for r in a])
        take=np.abs(adjust)>1e-9
        s=a[take,5]
        edge=np.minimum(np.minimum((.50-s)/.12,1.),(s-.004)/.015)
        new=expit(np.log(s/(1.-s))+edge*(strength*adjust[take]).clip(-.65,.65))
        a[take,5]=new.clip(.004,.499999)
        a[:]=a[np.argsort(-a[:,5],kind='stable')]
    return p
def run_rank(tag):
    now=time.time()
    with threadpool_limits(limits=1):
        delta=calibrate(tag)
    b=load(tag)[1]
    with np.load(D/f'{tag}_arms.npz') as f:
        e=f['equal']
    arms={'rank':update(b,e,delta[:,:,1],1.),'half':update(b,e,delta[:,:,1],.5),
          'only':update(b,b,delta[:,:,1],1.),'even':update(b,e,delta[:,:,0],1.)}
    for q in arms.values():
        for src,z in zip(b,q):
            keep=lambda a:a[(a[:,5]>=.5)|np.isin(a[:,0],(7,11))]
            assert np.array_equal(keep(src),keep(z))
    path=D/f'{tag}_rank.npz'
    with path.open('xb') as f:np.savez_compressed(f,delta=delta,**arms)
    log('saved',name=tag,code=sha(Path(__file__)),ck=sha(D/'rank_weights.npz'),sha256=sha(path),seconds=round(time.time()-now,2))
if __name__=='__main__':
    for tag in sys.argv[1:] or ('val','test'):
        start=time.time()
        while not any('"event": "saved"' in s and f'"name": "{tag}"' in s for s in (D/'learn.log').read_text().splitlines()):
            if time.time()-start>1600:raise TimeoutError()
            time.sleep(2)
        run_rank(tag)
