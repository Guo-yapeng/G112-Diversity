"""Learn outward shifts in fractions of width/height. Scene-held-out pseudo-Huber regression."""
from edge49 import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

def edge_features(split):
    names,p,_=frozen(split)
    with np.load(D/f'edges_{split}.npz') as f:
        ids,delta,io,s,pr=[f[k] for k in ('ij','delta','ov','conf','edge')]
    rows,cols=ids.T;a=p[rows,cols];n=len(a)
    assert np.array_equal(ids,np.array([(i,j) for i,q in enumerate(p) for j in primary(q)]))
    cat=np.repeat(a[:,0],4).astype(int);score=np.repeat(a[:,5],4)
    size=np.tile(a[:,3:5],2);bd=corners(a);room=np.where(DIR<0,bd,1-bd)/size
    span=np.log((size*[1536.,864.,1536.,864.]).clip(min=2.)/64.).ravel()
    side=np.tile(np.eye(4),(n,1));cls=np.eye(12)[cat];axis=side[:,1]+side[:,3]
    gap=room.ravel();free=gap>.002
    bi=np.column_stack([np.ones(4*n),score,span,side,cls,axis[:,None]*cls,score[:,None]*side,
         np.minimum(.15,gap)*6,gap<.025,gap<.1,np.maximum(0,-span),span[:,None]*side])
    # Weighted offsets by predictor family. A missing family supplies no shift.
    d=delta.reshape(-1,18).clip(-.16,.16)*20
    ov=np.repeat(io,4,axis=0);conf=np.repeat(s,4,axis=0)
    w=ov**2*np.sqrt(conf)*(ov>=.45)*(conf>=.02)
    votes=[]
    for lo,hi in [(0,18),(0,6),(4,6),(6,10),(10,18)]:
        b=w[:,lo:hi];z=d[:,lo:hi];den=b.sum(1).clip(min=.15)
        mean=(b*z).sum(1)/den
        spread=(b*np.abs(z-mean[:,None])).sum(1)/den
        votes+= [np.column_stack([mean,spread,(b*np.sign(z)).sum(1)/den,mean*score,mean*axis,
                 mean*spread,b.mean(1),(b>0).mean(1),mean*np.tanh(span)])]
    geo=np.column_stack([bi,*votes,d*w])
    prof=pr.reshape(-1,9,25).astype(float)
    # Signed asymmetry of gradients along each normalized boundary normal.
    obs=[]
    for sigma in (.024,.05,.10):
        weight=np.exp(-.5*(GRID/sigma)**2)
        mean=(prof@(weight*GRID))/(prof@weight+.6)*20
        obs.extend([mean,mean*np.tanh(span[:,None]),mean*score[:,None]])
    signal=np.column_stack([*obs,(prof[:,:,13:]-prof[:,:,:12][:,:,::-1]).reshape(n*4,-1)])
    return ids,geo,signal,free

def target(ids,p,truth):
    z=np.full((len(p),100,4),np.nan)
    for i,(q,g) in enumerate(zip(p,truth)):
        mid=assign(q,g)[0][:,0];ok=mid>=0
        z[i,ok]=(corners(g[mid[ok]])-corners(q[ok]))/np.tile(q[ok,3:5],2)*DIR
    return z[tuple(ids.T)].reshape(-1)

def regress(job):
    kind,k=job
    keep=(group!=k)&free&np.isfinite(targ)
    x=feat[keep,:width[kind]].copy(order='F')
    scale=np.maximum(.20,x.std(0));x/=scale
    t=targ[keep]*20;wt=weight[keep]
    reg=350.
    def objective(b):
        err=x@b-t
        v=np.sqrt(err*err+.55**2)
        return np.dot(wt,v)+.5*reg*(b@b),x.T@(wt*err/v)+reg*b
    res=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1.e-10,'maxiter':280})
    assert res.success,res.message
    return res.x/scale

def train():
    global feat,group,free,targ,width,weight
    p=frozen('val')[1];truth,scenes,fold=validation();ids,a,b,free=edge_features('val')
    feat=np.column_stack([a,b]);width={'geometry':a.shape[1],'edges':feat.shape[1]}
    group=np.repeat(fold[ids[:,0]],4);targ=target(ids,p,truth['v2'])
    count=Counter(scenes);w=np.array([count[x]**(-.22) for x in scenes])
    weight=np.repeat(w[ids[:,0]],4);weight/=weight.mean()
    jobs=[(key,k) for key in width for k in range(5)]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:
        coefs=dict(zip(jobs,pool.map(regress,jobs)))
    np.savez(D/'edge_weights49.npz',folds=fold,**{k:np.stack([coefs[k,j] for j in range(5)]) for k in width})

def infer(split):
    ids,geo,sig,free=edge_features(split)
    with np.load(D/'edge_weights49.npz') as f:
        if split=='val':group=np.repeat(f['folds'][ids[:,0]],4)
        out={}
        for k,x in [('geometry',geo),('edges',np.column_stack([geo,sig]))]:
            z=x@f[k].T
            pred=z[np.arange(len(x)),group] if split=='val' else z.mean(1)
            out[k]=(pred*free/20).reshape(-1,4).clip(-.055,.055)
    return ids,out

def apply_edges(p,ids,delta,strength):
    out=p.copy();a=p[tuple(ids.T)];wh=np.tile(a[:,3:5],2)
    box=(corners(a)+wh*DIR*delta*strength).clip(0.,1.)
    change=box[:,2:]-box[:,:2]
    assert np.all(change>0)
    out[ids[:,0],ids[:,1],1:5]=np.column_stack([(box[:,:2]+box[:,2:])*.5,change])
    assert np.array_equal(p[:,:,[0,5]],out[:,:,[0,5]])
    return out

if __name__=='__main__':
    train();ids,d=infer('val');p=frozen('val')[1];y=validation()[0]['v2'];base=assess(p,y)
    rows=[]
    for mode in ['geometry','edges']:
        for rate in [.5,1.]:
            q=apply_edges(p,ids,d[mode],rate);r=assess(q,y)
            row=dict(mode=mode,rate=rate,**{k:100*(r[k]-base[k]) for k in ('map','ap50','ap75')},**{a['name']:100*(a['ap']-b['ap']) for a,b in zip(r['per_class'],base['per_class'])})
            rows.append(row);print(mode,rate,*(round(row[k],5) for k in ('map','ap50','ap75')))
    save_csv('refinement.csv',rows)
