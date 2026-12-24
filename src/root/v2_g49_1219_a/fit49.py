"""New scoring layer: only v2 training annotations, 5 disjoint scene groups."""
from rank49 import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


def fit(args):
    name,k=args
    tr=group!=k
    x=X[tr,:dims[name]].copy(order='F');y=Y[tr];w=wt[tr,None];l=logs[tr,None]
    # Center/scale with training-fold statistics only. Ridge regularized offset logits.
    center=x.mean(0);scale=np.maximum(.16,x.std(0));center[29]=0.;scale[29]=1.
    x-=center;x/=scale
    reg=115.
    def loss(b):
        beta=b.reshape(-1,2);z=l+x@beta
        g=x.T@((expit(z)-y)*w)+reg*beta
        return (w*(np.logaddexp(0.,z)-z*y)).sum()+.5*reg*b.dot(b),g.ravel()
    r=minimize(loss,np.zeros(x.shape[1]*2),jac=True,method='L-BFGS-B',options={'maxiter':350,'ftol':1e-9})
    assert r.success,r.message
    beta=r.x.reshape(-1,2)/scale[:,None]
    beta[29]-=center@beta
    print(name,k,round(r.fun,2),r.nit,flush=True)
    return beta


def features_for(split,sensor=True):
    keys=('context','views','sensors')[:2+int(sensor)]
    with np.load(D/f'{split}_features.npz') as f: parts=[f[u] for u in keys]
    return np.column_stack(parts),dict(zip(keys,np.cumsum([a.shape[1] for a in parts])))


def runfit():
    global group,X,wt,logs,dims,Y
    truth,scenes,folds=validation();p=frozen('val')[1]
    use=active(p);ix=np.where(use)[0]
    group=folds[ix];logs=logit(p[...,5][use]);counts=Counter(scenes)
    wt=np.array([counts[g]**(-.25) for g in scenes])[ix];wt/=wt.mean()
    y=targets(p,truth['v2'])[use]
    Y=np.column_stack([y[:,:5].mean(1),y[:,5:].mean(1)])
    X,dims=features_for('val');assert len(X)==len(Y) and np.all(X[:,29]==1.)
    tasks=[(g,k) for g in dims for k in range(5)]
    with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
        ws=dict(zip(tasks,pool.map(fit,tasks)))
    np.savez(D/'weights49.npz',folds=folds,**{g:np.stack([ws[g,k] for k in range(5)]) for g in dims})


def estimates(split,sensor=True):
    p=frozen(split)[1];use=active(p);logs=logit(p[...,5][use]);x,d=features_for(split,sensor)
    with np.load(D/'weights49.npz') as f:
        if split=='val': group=f['folds'][np.where(use)[0]]
        scores={}
        for name,n in d.items():
            vals=np.zeros((len(x),2))
            for k,b in enumerate(f[name]):
                ix=group==k if split=='val' else slice(None)
                vals[ix]+=expit(logs[ix,None]+x[ix,:n]@b)/(1 if split=='val' else 5)
            # Keep the G45 proposal set and combine two equally sized IoU bands.
            scores[name]=logit(vals.mean(1).clip(1e-7,1-1e-7))-logs
    scores['evidence']=scores['views']-scores['context']
    if sensor:scores['ablation']=scores['sensors']-scores['views']
    return scores


def adjust(p,residual,strength,guard=False):
    keep=active(p);q=p.copy();s=q[:,:,5][keep]
    d=(residual*strength).clip(-1.1,1.1)
    out=expit(logit(s)+d).clip(.002,.999999)
    if guard:out=np.where(s>=.5,s,np.minimum(out,.499999))
    q[:,:,5][keep]=out
    return sort(q)


def sweep():
    p=frozen('val')[1];truth=validation()[0];sc=estimates('val');base=assess(p,truth['v2'])
    rows=[]
    for g,step,guard in [('context',.6,False),('views',.6,False),('sensors',.6,False),('evidence',1.,False),('ablation',1.,False),('views',.6,True),('sensors',.6,True)]:
        q=adjust(p,sc[g],step,guard);v=assess(q,truth['v2'])
        row=dict(mode=g,strength=step,guard=int(guard),mAP=100*v['map'],delta=100*(v['map']-base['map']),
                 **{c['name']:100*(c['ap']-b['ap']) for b,c in zip(base['per_class'],v['per_class'])})
        print(g,step,guard,'delta',round(row['delta'],4));rows.append(row)
    save_csv('sweep.csv',rows)

if __name__=='__main__':
    runfit();sweep()
