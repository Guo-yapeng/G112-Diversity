"""Meta-validation only: OOF split each detector holdout by scene/reference components."""
import vote88 as v
from vote88 import sha,read,dump,atomic,Path,os,np,sys,ramp,RARE,size,sig,f,table,compare,confirm
from audit51 import scenes
from core49 import assign,sort
from report54 import gt
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=Path(os.environ['G89']);C=Path(os.environ['CACHE89']);SEED=8933

def check():
    v.check()
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,n=row.split('  ');assert sha(D/n)==h,n
    return sha(D/'frozen.sha256')

def groups(tag,ns):
    dataset=f.split(tag);assert ns==dataset['val'];scenes_all=dict(zip(dataset['train']+ns,scenes(dataset['train']+ns)));keys={};edges=[];keysets=[]
    for i,name in enumerate(ns):
        keys_i={('scene',scenes_all[name])}|{('ref',j[0]) for j in dataset['refs'][name][:3]};keysets.append(keys_i)
        for k in keys_i:edges.append((i,keys.setdefault(k,i)))
    j,l=np.array(edges).T;n,g=connected_components(coo_matrix((np.ones(len(j)),(j,l)),shape=(len(ns),len(ns))),directed=False);balance=np.zeros(5,int);ids=np.zeros(len(g),int);cnt=np.bincount(g)
    for k in np.argsort(-cnt,kind='stable'):
        a=int(balance.argmin());ids[g==k]=a;balance[a]+=cnt[k]
    assert min(balance)>40;assert (ids[j]==ids[l]).all()
    for a in range(5):assert not set.union(*[x for x,y in zip(keysets,ids) if y==a])&set.union(*[x for x,y in zip(keysets,ids) if y!=a])
    print(tag,'scene components',n,balance,'max',cnt.max(),flush=True);return ids

def data(kind,ns,p):
    root=v.D/kind;path=v.C/(kind+'_evidence.npz');note=read(root/'evidence.json');meta=note['meta'];assert meta['plan']==v.check() and meta['pred']==sig(p) and not meta['query_annotations'] and note['sha']==sha(path)
    with np.load(path) as z:
        assert z['names'].tolist()==ns;idx=z['idx'];e=z['x'].astype(float)
    assert e.shape==(len(idx),54);route=kind in ('Route','TestFull');a=p[idx[:,0],idx[:,1]];valid=(a[:,5]>(.0021 if route else .028))&~np.isin(a[:,0],RARE);return idx[valid],e[valid],note['sha']

def inputs(p,idx,x,route):
    a=p[idx[:,0],idx[:,1]];s=a[:,5];c=a[:,0].astype(int);z=logit(s.clip(.0001,.9999));cl=np.eye(12)[c];sz=np.log2(size(a).clip(5,160)/48);ratio=np.log(a[:,3]/a[:,4]*16/9).clip(-2,2);r=np.sqrt(s);lf=x[:,53];dup=x[:,52];whole=x[:,0];local=x[:,1];u=x[:,:32];pr=x[:,12:16];jh=x[:,36:40];rel=x[:,48:51];best=np.maximum(whole,local);contrast=local-whole;heat=x[:,9];gain=1.-ramp(s,.48,.91);bg=(1.-ramp(best,.01,.17));occl=x[:,17];lik=np.sqrt((u[:,:16]).clip(0,1));spread=x[:,32:48].clip(0,.25)
    b=np.c_[np.ones(len(a)),z,cl,sz,ratio,sz**2,z.clip(-2.,2.),r,(cl.T*sz).T];box=np.c_[x[:,51:],np.abs(ratio),sz,sz*sz,s,dup*r,lf*r];visual=np.c_[u,lik,spread*5,rel,heat*local,best,bg,bg*occl,best-s,contrast,(whole*local)**.5,heat*bg,pr.max(1),jh.mean(1)*5,local*(1-occl)]
    joined=np.c_[visual,visual*(sz[:,None].clip(-1.,1.)),visual*(s[:,None]-.4),visual*lf[:,None],box];assert np.isfinite(joined).all() and np.isfinite(b).all();return b,box,visual,joined,c,z

def label(ns,p,idx):
    y=[]
    for name,q in zip(ns,p,strict=True):
        ids=assign(q,gt(name,'v2'),True)[0]>=0;y.append(np.c_[ids.mean(1),ids[:,0],ids[:,5]])
    return np.stack(y)[idx[:,0],idx[:,1]]

def optimize(x,y,w,reg,bias):
    def fun(a):
        t=x@a+bias;v=(np.logaddexp(0,t)-y*t)@w+.5*((a*a)@reg);grad=(w*(expit(t)-y))@x+reg*a;return v,grad
    r=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':180,'ftol':2.e-10,'gtol':1.e-5});assert np.isfinite(r.fun) and np.isfinite(r.x).all() and (r.success or np.max(np.abs(r.jac))<.12),r.message;return r.x

def standard(x,mask,floor):
    mu=x[mask].mean(0);sd=x[mask].std(0).clip(min=floor);return ((x-mu)/sd).clip(-4.,4.),mu,sd

def expected(x,state):
    t=(x-state['mu'])/state['sd'];return (t.clip(-4.,4.)@state['coef'])/state['slope']

def regressor(b,x,y,c,z,tr,te,reg):
    # Fit nuisance log-odds first, then isolate what the new predictors say conditional on score/class.
    u=b[tr];cat=c[tr];weights=(np.bincount(cat,minlength=12)[cat]+250.)**-.29;weights/=weights.mean();prior=np.full(u.shape[1],5.);prior[0]=.002;prior[1]=.1;phi=optimize(u,y[tr],weights,prior,0.);log=u@phi;slope=np.clip(phi[1],.67,1.7);v0,mu,sd=standard(x,tr,.075);xx=v0[tr];o=expit(log);w=weights*(o*(1-o)+.018);u1=(u*w[:,None]).T;project=np.linalg.solve(u1@u+np.diag(prior),u1@xx);xx=xx-u@project;beta=optimize(xx,y[tr],weights,np.full(xx.shape[1],reg),log);state=dict(mu=mu,sd=sd,coef=beta,slope=np.array(slope),proj=project)
    residual=(v0[te]-b[te]@project)@beta/slope;return residual,state

def apply_state(b,x,st):return (((x-st['mu'])/st['sd']).clip(-4.,4.)-b@st['proj'])@st['coef']/st['slope']

def params(branch,x,y):
    b,box,visual,joined,c,z=x;rate={'micro':180.,'smooth':850.,'weak':1400.,'context':200.}.get(branch,430.);m={'visual':visual,'context':box}.get(branch,joined);target={'precision':y[:,2],'recall':y[:,1],'uniform':y[:,0]}.get(branch,.60*y[:,0]+.25*y[:,1]+.15*y[:,2]);return b,m,target,c,z,rate

def prediction(x,y,train,test,k,fold):
    b,q,tar,c,z,rate=params(k,x,y);assert not np.any(train&test)
    if k=='shuffle':
        rng=np.random.default_rng([SEED,fold]);bins=np.floor(z/.75)+c*90;t=tar.copy()
        for a in np.unique(bins[train]):
            sel=(bins==a)&train;t[sel]=rng.permutation(t[sel])
        tar=t
    res,model=regressor(b,q,tar,c,z,train,test,rate);np.testing.assert_allclose(res,apply_state(b[test],q[test],model),rtol=1e-10,atol=1.e-9);return res,model

def compose(p,idx,offset,route):
    i,j=idx.T;s=p[i,j,5];z=logit(s.clip(.0001,.9999));gate=ramp(s,.0021 if route else .028,.014 if route else .08)*(1.-.55*ramp(s,.48,.92));variants={k:q for k,q in offset.items()};key=offset['joint'];variants.update(reverse=-key,half=key*.50,double=key*1.66,positive=np.maximum(0,key),negative=np.minimum(0,key));arms={'base':p}
    for name,r in variants.items():
        x=p.copy();x[i,j,5]=expit(z+.71*gate*r.clip(-1.55,1.55));x=sort(x);np.testing.assert_array_equal(x[np.isin(x[:,:,0],RARE)],p[np.isin(p[:,:,0],RARE)]);arms[name]=x
    return arms

def run(tag):
    assert tag!='TestFull';check();ns,cases=f.sources(tag);fold=groups(tag,ns)
    for kind,p in cases.items():
        dest=D/kind;dest.mkdir(exist_ok=True);idx,e,h=data(kind,ns,p);x=inputs(p,idx,e,kind=='Route');y=label(ns,p,idx);offset={k:np.zeros(len(e)) for k in ['joint','shuffle','visual','context','precision','recall','micro','smooth']};route=fold[idx[:,0]];assert len(set(route))==5;print('OOF',kind,len(e),x[3].shape,flush=True)
        for i in range(5):
            train=route!=i;test=~train
            for k in offset:offset[k][test],model=prediction(x,y,train,test,k,i)
            print('held scene fold',i,int(test.sum()),np.quantile(offset['joint'][test],[.05,.5,.95]),flush=True)
        arms=compose(p,idx,offset,kind=='Route');rec=dict(parent=sig(p),evidence=h,fold=fold.tolist(),meta_crossfit=True,training_labels='v2',test_labels=False);compare(D,C,kind,tag,ns,arms,'joint',rec,['shuffle','visual','context','half','reverse'],True);confirm(D,C,kind,ns,arms)
if __name__=='__main__':run(sys.argv[1])
