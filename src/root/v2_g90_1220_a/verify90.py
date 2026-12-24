"""Supervised dual-scale patch verification from the training split's own real proposals."""
import visual84 as g,focus86 as f
from chips80 import np,os,Path,sys,hashlib,sha,read,dump,atomic,table,ov,gt,g21_ir,DATA,ThreadPoolExecutor,sig,RARE,cv,time
from local68 import ramp
from scipy.special import expit,logit
from core49 import sort
from hashbench87 import compare,confirm
D=Path(os.environ['G90']);C=Path(os.environ['CACHE90']);cv.setNumThreads(1)
def check():
    g.verify();f.check()
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,n=row.split('  ');assert sha(D/n)==h,n
    return sha(D/'frozen.sha256')
def select(p,role):
    lo={'Route':.0030,'TestFull':.0030,'train':.014}.get(role,.032);ix=np.flatnonzero((np.tril(ov(p,p),-1).max(1)<.57)&(p[:,5]>=lo)&(p[:,3:5].min(1)>.0009))
    if role=='train':ix=ix[:32]
    return ix

def train_rows(names,det):
    jobs=[]
    for i,(n,p) in enumerate(zip(names,det,strict=True)):
        u=select(p,'train');a=p[u];v=ov(a,gt(n,'v2')).max(1,initial=0);use=(v>.51)|(v<.23);a=a[use];v=v[use];score=a[:,5];cls=a[:,0];quality=(v[:,None]>=np.arange(.50,.99,.05)).mean(1);jobs.append((a[:,:5],np.c_[np.full(len(a),i),cls,score,v>.51,quality]))
    return jobs

def query_rows(cases):
    jobs=[]
    for i in range(len(next(iter(cases.values())))):
        xs=[];ids=[]
        for j,(kind,q) in enumerate(cases.items()):
            p=q[i];idx=select(p,kind);xs.append(p[idx,:5]);ids.append(np.c_[np.full(len(idx),j),np.full(len(idx),i),idx,p[idx,0]])
        jobs.append((np.vstack(xs),np.vstack(ids)))
    return jobs

def extract(job):
    n,q,y,split=job
    if not len(q):return None,None,'-'
    d,h=g21_ir.unpack(DATA/split,n);x=q.copy();x[:,3:5]*=1.86;crop=np.vstack((q,x));raw,z=g.roi(d,crop);a,b=np.split(g.descriptors(raw,z),2);return np.concatenate([a,b],1),y,','.join(h)
def inputs(ns,jobs,split):
    pieces=[];digest=hashlib.sha256();now=time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        for j,(x,y,h) in enumerate(pool.map(extract,[(n,*jobs[i],split) for i,n in enumerate(ns)])):
            if x is not None:pieces.append((x,y))
            digest.update((ns[j]+' '+h+'\n').encode());
            if (j+1)%500==0:print(split,j+1,round(time.monotonic()-now,1),flush=True)
    x,y=map(np.concatenate,zip(*pieces));return x,y,digest.hexdigest()

def estimate(tr,y,q,idx):
    outputs=np.zeros((len(idx),15),np.float32);rng=np.random.default_rng(9068);target=np.array(y[:,3:5],dtype='f');scores=y[:,2];bins=np.searchsorted([.022,.035,.05,.075,.11,.16,.24,.35,.48,.62,.77,.88],scores);cls=y[:,1].astype(int);sz=len(tr);centroid=np.zeros_like(target);perm=target.copy()
    # Estimate conditional priors within score strata; store no annotation or ROI coordinates.
    for group in np.unique(bins):
        m=bins==group;mean=target[m].mean(0)
        for k in range(12):
            j=m&(cls==k);centroid[j]=(target[j].sum(0)+16*mean)/(j.sum()+16);perm[j]=rng.permutation(target[j])
    for k in range(12):
        keep=cls==k;test=np.flatnonzero(idx[:,3]==k);a,b=np.split(tr[keep],2,axis=1);assert len(a)>=18;t=target[keep];c=centroid[keep];val=np.c_[t,t-c,perm[keep]-c,2*perm[keep,:1]-1];Y=val.astype('f');pstart=time.monotonic();
        for start in range(0,len(test),384):
            ii=test[start:start+384];u,v=np.split(q[ii],2,axis=1);s=u@a.T;context=v@b.T;both=.62*s+.38*context;m=both.max(1);w=np.exp(19.*(both-m[:,None]));w/=w.sum(1,keepdims=True).clip(1.e-9);e=w@Y;fg=t[:,0].astype(bool);pos=both[:,fg].max(1,initial=0);neg=both[:,~fg].max(1,initial=0);pos1=s[:,fg].max(1,initial=0);neg1=s[:,~fg].max(1,initial=0);pos2=context[:,fg].max(1,initial=0);neg2=context[:,~fg].max(1,initial=0);near=both.argmax(1);outputs[ii]=np.c_[e,pos,neg,pos1,neg1,pos2,neg2,w.max(1),scores[keep][near]]
        print('feature',k,len(test),len(a),round(time.monotonic()-pstart,2),flush=True)
    assert np.isfinite(outputs).all();return outputs

def bank(tag,ns,cases):
    dest=D/tag;dest.mkdir(exist_ok=True);note=dest/'verify.json';file=C/(tag+'_logits.npz');spec=dict(plan=check(),query_labels=False,parents={k:sig(q) for k,q in cases.items()});rows=query_rows(cases);ix=np.vstack([z for _,z in rows]);
    if not note.exists():
        s,lib,_,ema=g.l.get_bank(tag);names=s['train'];assert s['val']==ns and not set(ns)&set(names) and len(names)==(2000 if tag=='TestFull' else 1333);tr,y,t=inputs(names,train_rows(names,lib),'train');q,idx,u=inputs(ns,rows,'test' if tag=='TestFull' else 'train');np.testing.assert_array_equal(ix,idx);print(tag,'size',tr.shape,q.shape,flush=True);out=estimate(tr,y,q,idx);assert not file.exists();atomic(file,lambda fd:np.savez_compressed(fd,names=ns,idx=idx,out=out));dump(note,dict(spec=spec,sha=sha(file),train=t,query=u,teacher=ema,proposal=sig(lib),templates=len(tr),query_count=len(out)))
    rec=read(note);assert spec==rec['spec'] and rec['sha']==sha(file)
    with np.load(file) as z:
        assert ns==z['names'].tolist();np.testing.assert_array_equal(ix,z['idx']);w=z['out']
    return [(ix[ix[:,0]==i,1:3].astype(int),w[ix[:,0]==i].astype(float)) for i in range(len(cases))],rec

def compose(kind,p,ix,e):
    i,j=ix.T;route=kind in ('Route','TestFull');a=p[i,j];s=a[:,5];fg,quality,fpd,qd,pr,pq,pf,pos,neg,pi,ni,po,no,con,teacher=e.T;best=np.maximum(pos,neg);margin=pos-neg;contrast=(ramp(pi,.47,.86)-ramp(ni,.47,.86));sur=(ramp(po,.48,.88)-ramp(no,.48,.88));rel=ramp(best,.48,.88)*(.56+.44*ramp(con,.035,.54));strength=rel*(.53*np.tanh(6.*margin)+.47*(2.*fg-1.));prior=rel*(fpd*1.65+qd*.76);gate=ramp(s,.003 if route else .032,.018 if route else .072)*(1.-.64*ramp(s,.40,.92));normal=~np.isin(a[:,0],RARE);v=.64*strength+.36*prior;arms={'base':p}
    variants=dict(dual=v,shuffled=rel*(.64*pf+.36*(pr*1.65+pq*.76)),anti=-v,prior=prior,absolute=strength,inner=contrast,surround=sur,quality=rel*qd*2.3,teacher=rel*(teacher-.32)*1.7,positive=v.clip(0.),negative=v.clip(max=0.),strict=v*ramp(best,.75,.93),force=v*1.66,all=v)
    for k,d in variants.items():
        r=d*gate*(1. if k=='all' else normal);mask=r!=0;x=p.copy();x[i[mask],j[mask],5]=expit(logit(s[mask].clip(1.e-10,1.-1.e-10))+r[mask]);x=sort(x);arms[k]=x
        if k!='all':np.testing.assert_array_equal(x[np.isin(x[:,:,0],RARE)],p[np.isin(p[:,:,0],RARE)])
    return arms

def run(tag):
    ns,cases=f.sources(tag);items,rec=bank(tag,ns,cases)
    if tag=='TestFull':return
    for (kind,p),(ix,e) in zip(cases.items(),items,strict=True):
        arms=compose(kind,p,ix,e);print(kind,'max',np.quantile(e[:,7:9].max(1),[.25,.50,.75,.95]),flush=True);compare(D,C,kind,tag,ns,arms,'dual',rec,['anti','prior','absolute','shuffled','teacher','surround'],True);confirm(D,C,kind,ns,arms)
if __name__=='__main__':run(sys.argv[1])
