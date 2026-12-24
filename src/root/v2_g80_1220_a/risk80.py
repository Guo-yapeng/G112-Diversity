from chips80 import *
from apply63 import move
from paired57 import compare
from paired79 import hits
from scipy.special import expit
STR=.48
def bounds(x):return np.clip(x,0.,1.)
def fields(f):
    d,s,a,p=np.split(f.astype(float),4,1);return d,s,a,p
def feat(f,z,score):
    d,s,a,p=fields(f);t=np.abs(d);mu=t.mean(1);sigma=s.mean(1);peak=p.mean(1);noise=a.mean(1);r=t/(s+.012);m=score.clip(.03,.98);c=(d[:,2:]+d[:,:2])*.5;h=(d[:,2:]-d[:,:2])*.5
    return np.c_[m,m**2,z[:,:3],z[:,3:],t.max(1),mu,mu**2,sigma,s.min(1),s.max(1),noise,peak,peak**2,p.max(1),np.abs(c).mean(1),np.abs(h).mean(1),r.max(1),r.mean(1),r.mean(1)**2,mu*peak,mu*m,mu*noise,sigma*m,m*r.mean(1),d[:,2:]-d[:,:2],(t/(a+s*.30+.006)).mean(1)]
def proposal(f):
    d,s,a,p=fields(f);return (STR*d).clip(-.072,.072)
def aligned_iou(t,p):
    q=t+[0,0,1,1];u=p+[0,0,1,1];area=lambda x:(x[:,2:]-x[:,:2]).clip(0).prod(1);i=area(np.c_[np.maximum(q[:,:2],u[:,:2]),np.minimum(q[:,2:],u[:,2:])]);return i/(area(q)+area(u)-i).clip(.0001)
def outcomes(y,f):
    valid=y[:,2]>=.30;before=y[:,2];after=aligned_iou(y[:,5:9],proposal(f));base=aligned_iou(y[:,5:9],np.zeros_like(f[:,:4]));np.testing.assert_allclose(base[valid],before[valid],atol=2.e-5);th=np.arange(.50,.96,.05);d=(expit((after[:,None]-th)/.013)-expit((before[:,None]-th)/.013))*valid[:,None];return np.c_[d.clip(0),(-d).clip(0)]
def fit_gate(y,z,f):
    assert np.all(y[:,1]==1);a=feat(f,z,y[:,4]);t=outcomes(y,f);mu=a.mean(0);sig=a.std(0).clip(min=.00005);x=np.c_[np.ones(len(a)),((a-mu)/sig).clip(-4,4)];pen=np.eye(x.shape[1])*len(y)*.05;pen[0,0]=0;w=np.linalg.solve(x.T@x+pen,x.T@t);return dict(mu=mu,sig=sig,w=w)
def gate(model,z,f,score):
    a=feat(f,z,score);x=np.c_[np.ones(len(a)),((a-model['mu'])/model['sig']).clip(-4,4)];p=(x@model['w']).clip(0,1);g,l=np.split(p,2,1);w=np.array([1.25,1,1,1,1,1.2,1,1,1,1]);win=g@w;loss=l@w
    # Net benefit with a surcharge for crossing an existing good threshold downwards.
    return bounds(((win-1.10*loss)/(.04+win+loss))/.34),win,loss
def arms80(p,idx,z,f,rgb,model,ns,route):
    i,j=idx.astype(int).T;u=p[i,j];s=u[:,5];sz=size(u);assert (sz<64).all() and not np.isin(u[:,0],RARE).any();taper=bounds((64-sz)/22)*bounds(s/(.045 if route else .11));sc=np.clip(s**(.74 if route else .9),0,1);g,win,loss=gate(model,z,f,sc);d=proposal(f)*taper[:,None];q=d*g[:,None];c=(q[:,:2]+q[:,2:])*.5;c=np.tile(c,2);rg=gate(model,z,rgb,sc)[0];mass=np.abs(q).sum()/max(1.e-8,np.abs(d).sum())
    def put(a):return move(p,i,j,a)
    # Pixel lattice control uses only the query's known native resolution.
    wh=np.array([[640.,360. ] if n.endswith('.jpg') else [1920.,1080.] for n in ns])[i];native=np.tile(wh,2);corn=corners(u);snap=(np.rint(corn*native)/native-corn)/np.tile(u[:,3:5],2)
    v=dict(base=p,guard=put(q),fixed=put(d),equal_mass=put(d*mass),reverse=put(-q),center=put(c),size=put(q-c),strong=put((1.75*q).clip(-.11,.11)),rgb=put(proposal(rgb)*(taper*rg)[:,None]),lattice=put(snap))
    for k,r in v.items():
        loc=np.any(p!=r,2);assert np.array_equal(p[:,:,[0,5]],r[:,:,[0,5]]) and np.isfinite(r).all() and not np.isin(p[loc,0],RARE).any() and (size(p[loc])<64).all() and (r[:,:,3:5]>0).all() and (corners(r[loc])>=-1e-8).all() and (corners(r[loc])<=1+1e-8).all()
    return v,dict(examined=len(i),moved=int((g>0).sum()),fraction_mass=float(mass),pred_gain=float(win.mean()),pred_loss=float(loss.mean()))
def sizes(ns,variants):
    base,s,_=hits(ns,variants['base']);rows=[]
    for arm,p in variants.items():
        m,t,best=hits(ns,p);assert np.array_equal(s,t);change=np.any(p!=variants['base'],axis=2)
        for name,mask in [('small',s<32),('near',(s>=32)&(s<64)),('all',s>0)]:
            r=dict(arm=arm,size=name,changed=int(change.sum()),gt=int(mask.sum()),ceiling75=int((best[mask]>=.75).sum()));a=m[mask];b=base[mask]
            for u,col in [(50,0),(75,5),(90,8)]:r.update({f'hit{u}':int(a[:,col].sum()),f'won{u}':int((a[:,col]&~b[:,col]).sum()),f'lost{u}':int((b[:,col]&~a[:,col]).sum())})
            rows.append(r)
    return rows
def load(tag):
    meta=read(D/tag/'model.json');file=C/(tag+'_features.npz');assert meta['sha']==sha(file) and meta['plan']==check() and all(sha(D/tag/k)==v for k,v in meta['files'].items());ns,cases,sources=validation(tag);assert meta['sources']==sources
    with np.load(file) as z:
        assert ns==z['names'].tolist();arr={k:z[k] for k in z.files if k!='names'}
    np.testing.assert_array_equal(arr['idx'],np.vstack([v for k,v in queries(cases)]));return ns,cases,arr,meta
def run(tag):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='';check('frozen.sha256');ns,cases,a,meta=load(tag);model=fit_gate(a['train_y'],a['train_z'],a['held']);f=a['all'].mean(0);rgb=a['rgb'].mean(0);path=D/tag/'gate.npz'
    if not path.exists():atomic(path,lambda fd:np.savez(fd,**model))
    with np.load(path) as old:
        for k,v in model.items():np.testing.assert_allclose(old[k],v,rtol=1.e-11,atol=1.e-11)
    for k,(kind,p) in enumerate(cases.items()):
        (D/kind).mkdir(exist_ok=True);m=a['idx'][:,0]==k;arms,info=arms80(p,a['idx'][m,1:],a['z'][m],f[m],rgb[m],model,ns,kind=='Route');print(kind,info,flush=True);table(D/kind/'sizes.csv',sizes(ns,arms));extra=dict(model=sha(D/tag/'model.json'),gate=sha(path),features=meta['sha'],**info);compare(D,C,kind,tag,ns,arms,'guard',extra,['fixed','equal_mass','reverse','center','size','rgb'],False)
if __name__=='__main__':run(sys.argv[1])
