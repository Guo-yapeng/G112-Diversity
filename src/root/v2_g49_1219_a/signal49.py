"""Evaluate boundary strength as evidence for score, not a displacement."""
import fit49 as ft
from refine49 import *
from fit49 import estimates,adjust

def build(split):
    x,_=ft.features_for(split,False)
    p=frozen(split)[1];keep=active(p)
    with np.load(D/f'edges_{split}.npz') as f: ids=f['ij'];edge=f['edge'].astype(float)
    idx=(keep.ravel().cumsum().reshape(keep.shape)-1)[tuple(ids.T)]
    assert np.all(keep[tuple(ids.T)])
    a=p[tuple(ids.T)];s=a[:,5,None]
    edge=edge[:,:,[0,3,6]]
    by_side=[]
    for width in (.018,.05):
        w=np.exp(-.5*(GRID/width)**2);w/=w.sum()
        near=edge@w
        by_side.extend([near,near-edge.mean(-1)])
    by_side.extend([edge.max(-1),edge.std(-1)])
    z=np.concatenate(by_side,axis=2)
    stat=np.column_stack([z.mean(1),z.min(1),z.max(1),z.std(1)])
    delta=np.column_stack([stat,stat*s,stat[:,:18]*np.log(a[:,3:5].prod(1,keepdims=True)/.008)])
    return idx,x[idx],np.column_stack([x[idx],delta])

def fit():
    truth,scenes,folds=validation();p=frozen('val')[1];use=active(p)
    idx,u,x=build('val');ix=np.where(use)[0][idx]
    ft.group=folds[ix];ft.logs=logit(p[...,5][use][idx]);counts=Counter(scenes)
    ft.wt=np.array([counts[g]**(-.25) for g in scenes])[ix];ft.wt/=ft.wt.mean()
    y=targets(p,truth['v2'])[use][idx]
    ft.Y=np.column_stack([y[:,:5].mean(1),y[:,5:].mean(1)])
    ft.X=x;ft.dims=dict(prior=u.shape[1],plus=x.shape[1]);assert np.array_equal(u,x[:,:u.shape[1]])
    tasks=[(name,k) for name in ft.dims for k in range(5)]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:
        ws=dict(zip(tasks,pool.map(ft.fit,tasks)))
    np.savez(D/'signal_weights.npz',folds=folds,**{g:np.stack([ws[g,k] for k in range(5)]) for g in ft.dims})

def correction(split):
    idx,u,x=build(split);p=frozen(split)[1];keep=active(p);l=logit(p[...,5][keep][idx])
    with np.load(D/'signal_weights.npz') as f:
        if split=='val':g=f['folds'][np.where(keep)[0][idx]]
        scores=[]
        for key,design in [('prior',u),('plus',x)]:
            z=np.zeros((len(u),2))
            for k,b in enumerate(f[key]):
                take=g==k if split=='val' else slice(None)
                z[take]+=expit(l[take,None]+design[take]@b)/(1 if split=='val' else 5)
            scores.append(logit(z.mean(1).clip(1e-7,1-1e-7)))
    add=np.zeros(keep.sum());add[idx]=scores[1]-scores[0]
    return add

if __name__=='__main__':
    fit();delta=correction('val');p=frozen('val')[1];y=validation()[0]['v2']
    r=assess(p,y);ev=estimates('val',False)['evidence'];rows=[]
    for guard in (True,False):
        for i,j in [(0,1),(1,0),(1,.5),(1,1.)]:
            q=adjust(p,i*ev+j*delta,1,guard);s=assess(q,y)
            row=dict(guard=guard,evidence=i,signal=j,**{k:100*(s[k]-r[k]) for k in ('map','ap50','ap75')},**{a['name']:100*(a['ap']-b['ap']) for a,b in zip(s['per_class'],r['per_class'])})
            rows.append(row);print(guard,i,j,*(round(row[k],5) for k in ('map','ap50','ap75')))
    save_csv('signal.csv',rows)
