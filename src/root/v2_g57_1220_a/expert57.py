"""COCO semantic evidence and retrieved appearance prototypes, no reference label coordinates."""
from survey57 import *
from scipy.special import expit,logit
from gate55 import fit,apply
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from core49 import sort
from data54 import PINS
COCO=((0,),(8,),tuple(range(14,24)),(56,13),(11,),(1,3),(2,5,7),(32,),(9,),(),(),())
WLOOK=np.zeros((12,80),'f')
for k,spec in enumerate(COCO):WLOOK[k,list(spec)]=1
RARE=(7,11);TINY=(4,7,8)
NORM=lambda x:x/np.maximum(1.e-8,np.linalg.norm(x,axis=-1,keepdims=True))
def labelset(tag):
    s=split(tag);tr,p,ema,_=read_pair(tag,20);return s,tr,p,ema
def load_early(tag):
    if tag=='Hard':return b.cached(4,False)
    s=split(tag);x,_,_,_=read_pair(tag,4);return s['train'],x
def frame(p,pair,floor):
    # No training labels: proposals, overlap with frozen COCO, local tokens and predicted rivals.
    ids=np.flatnonzero(p[:,5]>=floor)
    if len(ids)==0:ids=np.array([0])
    q=p[ids];c=q[:,0].astype(int);s=q[:,5];boxes,z=pair;N=len(q);e=iou(q,np.c_[np.zeros(len(z)),boxes]);prob=expit(z[:,448:528].astype('f'));top=prob.max(1);j=(e*(.6+top[None,:])).argmax(1);o=e[np.arange(N),j];sem=np.zeros_like(e);clsprob=np.zeros_like(e)
    for k in np.unique(c):
        ci=c==k;cl=list(COCO[k]);clsprob[ci]=prob[:,cl].max(1,initial=0);sem[ci]=prob[:,WLOOK[k]==0].max(1)
    sup=clsprob*np.maximum(0.,(e-.25)/.75)**1.5;comp=sem*np.maximum(0.,(e-.30)/.70)**1.5;good=sup.max(1);rival=comp.max(1);h=sup.argmax(1);maxo=e.max(1)
    peak=(e**2.5*top).max(1);quality=np.clip((o-.15)/.6,0,1);rel=(np.log1p(good*40)-np.log1p(rival*12))*quality
    zz=z[j].astype('f');r=zz[:,224:448];a=zz[:,:224];ca=zz[:,448:528];spec=np.c_[good,rival,maxo,o,peak,quality,np.sqrt(good),np.sqrt(rival),rel,(e*clsprob).max(1),np.log1p(peak*40),np.log1p(good*40),np.log1p(rival*40),good*maxo**4,rival*maxo**4]
    # cosine embeddings keep channels separate; center on the query features for each gallery instance later.
    x=np.c_[NORM(r)*.85,NORM(a)*.55,NORM(ca-ca.mean(1,keepdims=True))*.55];data=np.c_[ids,q,c,good,rival,quality,peak,boxes[h],e[np.arange(N),h]]
    return data,spec,x.astype('f')
def extract(ns,p,lib,floor):
    m=[frame(a,lib[n],floor) for n,a in zip(ns,p,strict=True)];n=[len(v[0]) for v in m];data,spec,x=map(np.vstack,zip(*m));return np.repeat(np.arange(len(ns)),n),data,spec,x
def memory(ns,p,lib):
    ix,data,vs,x=extract(ns,p,lib,.43);m=(data[:,6]>=.43)&(data[:,10]>=.12);labels=data[:,7].astype(int);center=x[m].mean(0);iid=np.array([b.a.ALL.index(n) for n in ns]);assert len(set(iid))==len(iid)==len(ns)
    return dict(tokens=NORM(x[m]-center),ids=iid[ix[m]],labels=labels[m],quality=data[m,10].astype('f'),center=center)
def attach(ns,p,lib,bank,floor):
    ix,z,basic,x=extract(ns,p,lib,floor);idx=z[:,0].astype(int);cls=z[:,1].astype(int);assert np.array_equal(z[:,1:7],p[ix,idx]);qual=z[:,10];s=z[:,6]
    allids={n:i for i,n in enumerate(b.a.ALL+b.a.TEST)};ids=np.array([allids[n] for n in ns])[ix];v=NORM(x-bank['center']);K=len(z);proto=np.zeros((K,8),'f');cnt=0
    # Retrieve by predicted class. No matching image can supply its own reference.
    for cl in range(12):
        ii=np.flatnonzero((cls==cl)&(qual>.0));j=(bank['labels']==cl)&(bank['quality']>.25);src=bank['tokens'][j];uid=bank['ids'][j]
        if not len(ii) or len(src)<4:continue
        for start in range(0,len(ii),768):
            ti=ii[start:start+768];a=v[ti]@src.T;a[ids[ti,None]==uid]=-1;top=np.sort(np.partition(a,-4,axis=1)[:,-4:],axis=1);cnt+=len(ti)
            assert not np.any(uid[a.argmax(1)]==ids[ti]);sim=top[:,-1];mu=top.mean(1);q=qual[ti];proto[ti]=np.c_[sim,mu,top[:,-1]-top[:,-2],sim-mu,q*sim,q*mu,(sim> .80)*q,(sim>.92)*q]
    context=qfeatures(p,ix,idx,z);v=np.c_[basic,proto];v=np.c_[v,v*s[:,None],np.eye(12)[cls]*basic[:,8,None],np.eye(12)[cls]*proto[:,4,None]]
    assert np.isfinite(v).all();return dict(row=ix,idx=idx,cls=cls,z=z,core=context,aux=v,proto=proto)
def qfeatures(p,ix,idx,z):
    s=z[:,6];q=z[:,1:7];c=q[:,0].astype(int);e=corners(q);br=np.minimum(e,1-e).min(1);ar=np.log(q[:,3]*16/(q[:,4]*9));size=np.log(np.prod(q[:,3:5],axis=1))+6
    # Per-row duplicates are explanatory only. No boxes are removed.
    others=[]
    for i,g in enumerate(np.split(idx,np.flatnonzero(np.diff(ix))+1)):
        orig=p[i];a=orig[g];v=iou(a,orig);same=a[:,None,0]==orig[:,0];up=np.arange(100)<g[:,None];conf=orig[:,5];r=(v*same*up);w=(v*~same)
        others.append(np.c_[r.max(1),(r*conf).max(1),w.max(1),(w*conf).max(1)])
    flags=np.eye(12)[c];return np.c_[logit(s.clip(.002,.998)),s,s**2,np.sqrt(s),np.log1p(idx),np.minimum(1,br*12),ar,np.abs(ar),size,np.vstack(others),flags,flags*ar[:,None],flags*s[:,None]]
def target(ns,p,rec):
    y=np.stack([assign(a,gt(n,'v2'))[0]>=0 for n,a in zip(ns,p,strict=True)])[rec['row'],rec['idx']];return np.c_[y[:,0],y[:,:5].mean(1),y[:,5:].mean(1),y[:,5]]
def train(tag,s,tr,lib):
    bank=memory(s['train'],tr,lib);train0=load_early(tag);assert set(train0[0])<=set(s['train']) and not set(train0[0])&set(s['val']);xs=[];us=[];ys=[]
    for ns,p in [train0,(s['train'],tr)]:
        rec=attach(ns,p,lib,bank,.095);x=rec['core'];u=rec['aux'];y=target(ns,p,rec);xs.append(x);us.append(u);ys.append(y)
    x,u,y=map(np.vstack,(xs,us,ys));print(tag,'gallery',len(bank['tokens']),np.bincount(bank['labels'],minlength=12),'train',x.shape,u.shape,flush=True)
    return bank,dict(core=fit(x,y),semantic=fit(np.c_[x,u],y))
def signal(rec,models):
    def logits(k,x):return logit(apply(models[k],x)[:,1:3].mean(1).clip(.002,.998))
    x=rec['core'];return (logits('semantic',np.c_[x,rec['aux']])-logits('core',x)).clip(-1.25,1.25)
def predict(ns,p,models,bank,lib,route=False):
    rec=attach(ns,p,lib,bank,.008 if route else .055);r,c=rec['row'],rec['idx'];z=rec['z'];sem=signal(rec,models);cls=rec['cls'];s=z[:,6];good=z[:,8];rival=z[:,9];peak=z[:,11];quality=z[:,10];proto=rec['proto'];valid=np.asarray([bool(COCO[x]) for x in cls]);common=~np.isin(cls,RARE);tail=~common
    # Separate manual, learned and geometry controls. Preserve label and coordinate values in ranking-only branches.
    direct=(np.log1p(30*good)*.46-np.log1p(12*rival)*.28).clip(-.8,1.25)*valid;direct*=np.clip((.96-s)/.26,0,1)
    shape=np.log(z[:,4]*16/(z[:,5]*9));ball=cls==7;roundness=(.45-np.abs(shape)*2.45).clip(-1.35,.4)*ball
    def rank(q,d):
        b=q.copy();use=d!=0;rr,cc=r[use],c[use];b[rr,cc,5]=expit(logit(s[use].clip(.0001,.9999))+d[use]);return sort(b)
    def locate(q):
        a=q.copy();frac=np.minimum(.27,good*.45)*np.clip((z[:,16]-.5)/.35,0,1)*valid;frac*=.65 if route else 1.;m=frac>0;val=a[r[m],c[m],1:5];a[r[m],c[m],1:5]=np.clip(val+frac[m,None]*(z[m,12:16]-val),1.e-5,1.);return a
    trend=np.maximum(0.,proto[:,0]-.7)*3.3*quality;trained=sem*(.58 if route else .76);vote=.55*direct+.6*trained;d=vote+.70*roundness
    loc=locate(p);out={'base':p,'direct':rank(p,direct),'prior_shape':rank(p,roundness),'prototype':rank(p,trend),'trained':rank(p,trained),'rank':rank(p,d),'loc':loc,'both':rank(loc,d),'common':rank(p,d*common),'rare':rank(p,d*tail)}
    for k,a in out.items():
        assert np.isfinite(a).all() and (np.diff(a[:,:,5],axis=1)<=0).all() and (a[:,:,3:5]>0).all() and np.array_equal(np.sort(a[:,:,0],axis=1),np.sort(p[:,:,0],axis=1))
        if k not in ['loc','both']:assert all(sorted(map(tuple,v[:,:5]))==sorted(map(tuple,u[:,:5])) for v,u in zip(a,p))
    return out,rec
