"""G45-B and G45-C. Train on v2 only. Run in the same folder as infer45."""
import sys,time,csv
from collections import Counter
from scipy.special import expit
from scipy.optimize import minimize
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    from contextlib import nullcontext
    def threadpool_limits(limits):
        assert limits==1 and os.environ.get('OPENBLAS_NUM_THREADS')=='1'
        return nullcontext()
from candidates45 import *
import dynamic45 as dy
def log(k,**x):print(json.dumps(dict(time=time.strftime('%F %T'),event=k,**x)),flush=True)
W=Path('/root/autodl-tmp/ML_test/v2_workspace')
V=W/'processed_data/v2'
if not V.is_dir():V=D.parents[2]/'processed_data/v2'
FOLD_PIN='ca9a42d0a5dee9de08db4b8600b9e936de4d23953abddddba721b264dc94a710'
def layout(names):
    info={r['image_id']:r for r in csv.DictReader((V/'metadata/images.csv').open(encoding='utf-8-sig'))}
    assert set(names)=={n for n,r in info.items() if r['val_fold']=='0'}
    scenes=[info[n]['scene_group'] for n in names]
    counts=Counter(scenes)
    assert len(counts)==291
    rng=np.random.default_rng(42)
    order=sorted(rng.permutation(sorted(counts)),key=lambda g:-counts[g])
    loads=np.zeros(5,dtype=int)
    membership={}
    for g in order:
        k=int(rng.choice(np.flatnonzero(loads==loads.min())))
        loads[k]+=counts[g]
        membership[str(g)]=k
    folds=np.array([membership[g] for g in scenes])
    assert hashlib.sha256(folds.astype('i8').tobytes()).hexdigest()==FOLD_PIN
    weights=np.array([counts[g]**(-.25) for g in scenes])
    gt=[np.fromstring((V/'labels'/Path(n).with_suffix('.txt')).read_text(encoding='utf-8-sig'),sep=' ').reshape(-1,5) for n in names]
    assert sum(map(len,gt))==4588
    return np.array(scenes),folds,weights,gt
def targets(b,q,y):
    # For each threshold estimate whether a candidate covers a same-class GT
    # the reference's confident predictions have not yet covered.
    cover=(overlap(b,y)*(b[:,None,5]>=.004)).max(0)
    i=overlap(q,y)
    t=np.arange(50,96,5)/100
    ok=((i[:,:,None]>=t)&(cover[None,:,None]<t)).any(1)
    return np.column_stack([ok[:,:5].mean(1),ok[:,5:].mean(1)])
def estimate(x,y,w):
    # Regularization anchors the low rate of additional hits for tail proposals.
    w=w[:,None]/w.mean()
    def objective(theta):
        beta=theta.reshape(-1,2)
        z=x@beta-4.65
        return ((np.logaddexp(0,z)-y*z)*w).sum()+2.5*theta.dot(theta),(x.T@((expit(z)-y)*w)+5.*beta).ravel()
    sol=minimize(objective,np.zeros(2*x.shape[1]),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=700,ftol=1e-10))
    assert sol.success and np.isfinite(sol.x).all(),sol.message
    return sol.x.reshape(-1,2),dict(iterations=sol.nit,loss=sol.fun,grad=float(np.abs(sol.jac).max()))
def learn(names,b,parts,x):
    scenes,folds,w,gt=layout(names)
    lens=list(map(len,parts))
    y=np.vstack([targets(row,q,t) for row,q,t in zip(b,parts,gt,strict=True)])
    log('labels',means=y.mean(0).tolist(),rows=len(y),gt=4588,scenes=len(set(scenes)))
    g=np.repeat(folds,lens)
    weights=np.repeat(w,lens)
    oof=np.empty_like(y)
    beta=[]
    for k in range(5):
        assert not set(scenes[folds==k])&set(scenes[folds!=k])
        keep=g!=k
        model,info=estimate(x[keep],y[keep],weights[keep])
        oof[~keep]=expit(x[~keep]@model-4.65)
        beta.append(model)
        log('fitted',fold=k,n_fit=int(keep.sum()),held_images=int((folds==k).sum()),**info)
    return dict(beta=np.stack(beta),oof=oof,folds=folds,lens=lens)
def score(model,x):
    return np.mean([expit(x@beta-4.65) for beta in model['beta']],axis=0)
def build(b,p,probs):
    # A has no new calibration. B and C weight the stricter band 2:1.
    cut=np.cumsum(list(map(len,p)))[:-1]
    def split(z):return np.split(z,cut)
    raw=[direct(q) for q in p]
    learned=split((probs[:,0]+2.*probs[:,1])/3.)
    for tag,values,mode in [('A',raw,'fixed'),('B',learned,'fixed'),('C',learned,'main'),
          ('quota',learned,'quota'),('equal',split(probs.mean(1)),'fixed')]:
        out,stats=dy.apply(b,p,values,mode)
        yield tag,out,stats
def run(tag):
    now=time.time()
    names,b,pred=load(tag)
    log('start',name=tag,files={p:sha(D/p) for p in ['candidates45.py','learn45.py','dynamic45.py',f'{tag}_views.npz']})
    p,x=design(b,pred)
    log('features',name=tag,shape=x.shape,seconds=round(time.time()-now,2))
    ck=D/'models45.npz'
    with threadpool_limits(limits=1):
        if tag=='val':
            model=learn(names,b,p,x)
            with ck.open('xb') as f:np.savez_compressed(f,**model)
            prob=model['oof']
        else:
            with np.load(ck) as f:
                prob=score(f,x)
    log('model',tag=tag,sha256=sha(ck),means=prob.mean(0).tolist())
    data={'prob':prob,'lengths':list(map(len,p))}
    reports={}
    for key,arr,stats in build(b,p,prob):
        assert stats['max_removed']<.004 and np.all(np.diff(arr[...,5],axis=1)<=0)
        reports[key]=stats
        data[key]=arr
        log('arm',name=tag,arm=key,added=stats['added'],images=stats['changed'],max_drop=stats['max_removed'])
    path=D/f'{tag}_arms.npz'
    with path.open('xb') as f:np.savez_compressed(f,**data)
    (D/f'{tag}_stats.json').write_text(json.dumps(reports,indent=1))
    log('saved',name=tag,sha256=sha(path),seconds=round(time.time()-now,2))
if __name__=='__main__':
    for tag in sys.argv[1:] or ('val','test'):
        assert tag in ('val','test')
        start=time.time()
        while not any('"event": "archive"' in s and f'"tag": "{tag}"' in s for s in (D/'infer.log').read_text().splitlines()):
            if time.time()-start>1700 or 'Traceback' in (D/'infer.log').read_text():raise RuntimeError('missing inference archive')
            time.sleep(2)
        run(tag)
