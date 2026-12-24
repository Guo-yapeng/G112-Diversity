"""Multi-sensor visual residual learning, fit separately for each split. No reference coordinate lookup."""
import combine81 as c,local68 as l
from chips80 import *
from patches63 import roi
from scipy.linalg import solve
D=Path(os.environ['G84']);C=Path(os.environ['CACHE84']);BETA=4.4;RIDGE=.13
def verify(key='fit.sha256'):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';c.check();c.check('frozen.sha256')
    for line in (D/key).read_text().splitlines():
        s,p=line.split('  ');assert sha(D/p)==s,p
    return sha(D/key)
def descriptors(x,z):
    # 10x10 block averages plus a 20x20 luminance edge field, per sensor contrasts and reliability.
    def unit(v,eps=1.e-6):
        v=v.reshape(len(x),-1);return v/np.sqrt((v*v).sum(1,keepdims=True)+eps)
    def norm(v):
        return unit(v-v.mean((1,2),keepdims=True),.035)
    a=x.astype('f')/255.;b=a.reshape(len(a),20,2,20,2,7).mean((2,4));s=b.reshape(len(a),10,2,10,2,7).mean((2,4));gray=b[:,:,:,:3].mean(3);mid=gray[:,3:17,3:17];dx=gray[:,:,2:]-gray[:,:,:-2];dy=gray[:,2:]-gray[:,:-2];clr=s[:,:,:,:3];clr=clr-clr.mean(3,keepdims=True);ir=s[:,:,:,3];dm=s[:,:,:,4];g=s[:,:,:,5];h=s[:,:,:,6]
    def sensor(v,mask):
        m=(v*mask).sum((1,2),keepdims=True)/mask.sum((1,2),keepdims=True).clip(1);return unit((v-m)*mask,.14)
    desc=unit(np.c_[norm(gray)*.55,norm(mid)*.51,unit(dx,.19)*.29,unit(dy,.19)*.29,unit(clr,.09)*.18,sensor(ir,g)*.25,sensor(dm,h)*.18,unit(np.c_[np.ones(len(z),'f'),z[:,:3]])*.29]).astype('f');assert np.isfinite(desc).all();return desc
def fitrows(n,p):
    truth=gt(n,'v2');o=ov(p,truth);idx=o.argmax(1);y=truth[idx];dup=np.tril(ov(p,p),-1).max(1)>.55;mask=(p[:,5]>=.135)&(o.max(1)>=.55)&~dup&(p[:,3:5].min(1)>.0009);q=p[mask,:5].copy();y=y[mask];d=(corners(y)-corners(q))/np.tile(q[:,3:5],2);keep=(abs(d).max(1)<.225);q=q[keep];y=y[keep]
    # A perturbed proposal, never a GT crop: train against independent detector residuals from the training fold only.
    rng=np.random.default_rng([84003,int(hashlib.sha256(n.encode()).hexdigest()[:8],16)]);q2=q.copy();q2[:,1:3]+=q[:,3:5]*rng.normal(0,.021,(len(q),2));q2[:,3:5]*=np.exp(rng.normal(0,.043,(len(q),2)));q=np.vstack((q,q2));y=np.vstack((y,y));d=(corners(y)-corners(q))/np.tile(q[:,3:5],2);d=np.tanh(d/.16)*.16;return q,np.c_[q[:,0],d].astype('f')
def work(job):
    n,q,y,role=job
    if not len(q):return None,None,'-'
    data,h=g21_ir.unpack(DATA/role,n);x,z=roi(data,q);return descriptors(x,z),y,','.join(h)
def features(ns,jobs,role):
    parts=[];digest=hashlib.sha256();assert len(set(ns))==len(ns)==len(jobs);tic=time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        for j,(x,y,h) in enumerate(pool.map(work,[(n,*job,role) for n,job in zip(ns,jobs)])):
            if x is not None:parts.append((x,y))
            digest.update((ns[j]+' '+h+'\n').encode())
            if (j+1)%500==0:print('input',j+1,'sec',round(time.monotonic()-tic,1),flush=True)
    x,y=map(np.concatenate,zip(*parts));print('visual',x.shape,y.shape,round(time.monotonic()-tic,1),flush=True);return x,y,digest.hexdigest()
def kernel(x,y):return np.exp(BETA*((x@y.T).clip(-1.,1.)-1.))
def fit(x,u):
    rng=np.random.default_rng(841);names=u[:,0].astype(int);weights=np.zeros((len(u),8),'f');log=[]
    for k in range(12):
        sel=np.flatnonzero(names==k);assert len(sel)>0;z=x[sel];K=kernel(z,z);K.flat[::len(z)+1]+=RIDGE;t=u[sel,1:];p=rng.permutation(t);w=solve(K,np.c_[t,p],assume_a='pos',check_finite=False);weights[sel]=w
        log.append(dict(cls=k,n=len(z),init=float(abs(t).mean()),fit=float(abs(RIDGE*w[:,:4]).mean())))
    assert np.isfinite(weights).all();return dict(visual=x,cls=names,weights=weights),log
def predict(model,x,lab):
    out=np.zeros((len(x),10),'f')
    for k in range(12):
        ix=np.flatnonzero(lab==k);m=model['cls']==k;v=model['visual'][m];w=model['weights'][m]
        for start in range(0,len(ix),512):
            j=ix[start:start+512];z=kernel(x[j],v);out[j,:8]=z@w;out[j,8]=z.max(1);out[j,9]=np.square(z).sum(1)
    assert np.isfinite(out).all();return out
def train(tag):
    plan=verify();s,lib,_,ema=l.get_bank(tag);tr,ns=s['train'],s['val'];assert len(tr)==(2000 if tag=='TestFull' else 1333) and not set(tr)&set(ns);bank,r=c.load(tag,ns);assert r['meta']['proposals']==sig(lib) and r['meta']['ema']==ema;dest=D/tag;dest.mkdir(exist_ok=True);file=D/tag/'visual.npz';note=dest/'model.json';spec=dict(tag=tag,plan=plan,train=hashlib.sha256(repr(tr).encode()).hexdigest(),teacher=ema,proposal=sig(lib))
    if not note.exists():
        jobs=[fitrows(n,p) for n,p in zip(tr,lib)];x,y,h=features(tr,jobs,'train');tic=time.monotonic();model,log=fit(x,y);table(dest/'train.csv',log);print('solved',len(x),round(time.monotonic()-tic,1),flush=True);assert not file.exists();atomic(file,lambda fd:np.savez_compressed(fd,**model));dump(note,dict(spec=spec,sha=sha(file),images=h,labels=sig(y),curve=sha(dest/'train.csv')))
    info=read(note);assert info['spec']==spec and info['sha']==sha(file);path=C/(tag+'_query.npz');receipt=dest/'query.json'
    if receipt.exists():
        old=read(receipt);assert old['sha']==sha(path) and old['model']==sha(note) and old['tracks']==r['sha'];return
    with np.load(file) as f:model={k:f[k] for k in f.files}
    jobs=[(a[:,2:7],np.c_[np.full(len(a),j),np.arange(len(a)),a[:,2]]) for j,a in enumerate(bank)];x,y,h=features(ns,jobs,'test' if tag=='TestFull' else 'train');assert np.array_equal(y,np.vstack([a[1] for a in jobs]));o=predict(model,x,y[:,2]);assert not path.exists();atomic(path,lambda fd:np.savez_compressed(fd,names=ns,y=y,output=o));
    with np.load(path) as f:np.testing.assert_array_equal(f['output'],o);np.testing.assert_array_equal(f['y'],y)
    dump(receipt,dict(model=sha(note),tracks=r['sha'],sha=sha(path),pixels=h,count=len(o),query_labels=False));print('verified',tag,o.shape,'sim',np.quantile(o[:,8],[.1,.5,.9]),'corr',np.quantile(abs(o[:,:4]).mean(1),[.1,.5,.9]),flush=True)
if __name__=='__main__':train(sys.argv[1])
