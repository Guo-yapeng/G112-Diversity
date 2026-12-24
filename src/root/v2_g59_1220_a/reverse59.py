"""Object-level background memory: can visually identical train regions refute detections?"""
import os,csv,sys,time,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import flow55 as f,track55 as tr
from track55 import np,cv,WH,S,GRID0,EDGES,SIDE,local,vis,warp,corr,agree,read,sha,dump,atomic
from measure54 import split,read_pair,gt
from score50 import baseline,iou
from core49 import sort,assign,met
from probe55 import ov,table
import audit51 as b
from scipy.special import expit,logit
D=Path(os.environ['G59']);C=Path(os.environ['CACHE59']);RARE=(7,11)
def init(s,p):
    global mem,bank
    assert p.shape==(len(s['train']),100,6) and not set(s['train'])&set(s['val']);mem=dict(zip(s['train'],p))
    if 'bank' not in globals():f.load();bank=f.bank();tr.fixture()
    assert set(mem)<=set(f.ns[:2000])
def prob(q,r):
    o=ov(q,r);p=r[:,5];support=p*np.clip((o-.20)/.46,0,1);j=support.argmax(1);ii=np.arange(len(o));a=(o>.40).any(1)
    return np.c_[support.max(1),o[ii,j]*a,p[j]*a,(o*p).max(1)]
def evidence(q,k,r,wrong):
    # Low response is informative only if the target itself is visually consistent with the gallery region.
    H=f.project[k];Hi=np.linalg.inv(H);i,j=f.pair[k];assert f.ns[j]==r and f.ns[i]!=r;im=f.src[i];ref=f.src[j]
    b=q[:,1:5]*S;coords=b[:,None,:2]+b[:,None,2:]*GRID0;edges=b[:,None,:2]+b[:,None,2:]*EDGES;h=warp(edges,Hi)
    w0=h[:,1,0]-h[:,0,0];h0=h[:,3,1]-h[:,2,1];sx=(h[:,0,0]+h[:,1,0])*.5;sy=(h[:,2,1]+h[:,3,1])*.5;f0=np.c_[sx,sy,w0,h0]
    ok=np.all((f0[:,:2]>0)&(f0[:,:2]<WH)&(f0[:,2:]>1.)&(f0[:,2:]<WH*1.05),1);ok&=np.all((f0[:,2:]/b[:,2:]>.36)&(f0[:,2:]/b[:,2:]<2.75),1)
    tracks=bank[k//f.BS][k%f.BS];d=np.stack([local(x,k,tracks)[0] if use else np.zeros(2) for x,use in zip(f0,ok)])
    base=warp(coords,Hi);dest=warp(coords-d[:,None,:],Hi);x=vis(coords,im);y0=vis(base,ref);y=vis(dest,ref)
    cc0,g0,m0=agree(x,y0);cc,g,m=agree(x,y);prefer=(cc+.7*g-.15*m)>(cc0+.7*g0-.15*m0)
    d[~prefer]=0;dest[~prefer]=base[~prefer];y[~prefer]=y0[~prefer];cc,g,m=agree(x,y);center=np.abs(GRID0).max(1)<.335;cent=corr(x[:,center],y[:,center])
    enough=((dest>=0)&(dest<WH)).all(2).mean(1);ok&=enough>=.85;tex=np.sqrt(np.maximum(.0,x.std(1)*y.std(1)))
    new=warp(edges-d[:,None,:],Hi);cx=(new[:,0,0]+new[:,1,0])*.5;cy=(new[:,2,1]+new[:,3,1])*.5;size=np.c_[new[:,1,0]-new[:,0,0],new[:,3,1]-new[:,2,1]]
    geo=np.c_[cx,cy,size];ok&=np.all((geo[:,:2]>0)&(geo[:,:2]<WH)&(size>1),1);geo[~ok]=b[~ok]
    query=q.copy();query[:,1:5]=geo/S;pos=prob(query,mem[r]);neg=prob(query,mem[wrong]) if wrong else 0*pos
    row=np.c_[ok,np.full(len(q),f.geo['corr'][k]),cc,cent,g,m,tex,enough,np.linalg.norm(d/b[:,2:],axis=1),pos,neg];assert row.shape==(len(q),17) and np.isfinite(row).all();return row
def worker(job):
    n,q,refs,bad,th=job;idx=np.flatnonzero(q[:,5]>=th)
    if not refs or not len(idx):return idx[:0],np.empty((0,3,17))
    out=np.zeros((len(idx),3,17));assert n not in mem and all(r in mem and n!=r for r in refs)
    for j,r in enumerate(refs):
        if bad:assert bad[j] in mem and bad[j] not in refs
        out[:,j]=evidence(q[idx],f.lookup[n,r],r,bad[j] if bad else None)
    return idx,out
def get(tag,s,q,route):
    ns=s['val'];prior={}
    if tag!='TestFull':
        for u in csv.DictReader((Path(os.environ['G52'])/('links_'+tag+'.csv')).open(encoding='utf-8-sig')):
            n=u['image'];assert u['matched'].split('|')==[a[0] for a in s['refs'][n][:3]];prior[n]=u['random'].split('|')
        assert set(prior)=={n for n in ns if s['refs'][n]}
    jobs=[(n,x,[a[0] for a in s['refs'][n][:3]],prior.get(n),.010 if route else .055) for n,x in zip(ns,q,strict=True)];now=time.monotonic()
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:out=list(pool.map(worker,jobs,chunksize=10))
    i=np.repeat(np.arange(len(ns)),[len(j) for j,v in out]);idx=np.concatenate([j for j,v in out]);z=np.vstack([v for j,v in out]);assert len(i)==len(z)==len(idx) and np.isfinite(z).all()
    print('evidence',tag,len(z),'pairs',int((z[:,:,0]>0).sum()),'sec',round(time.monotonic()-now,1),flush=True);return i,idx,z
def policy(q,i,j,z,route,controls=True):
    cls=q[i,j,0].astype(int);s=q[i,j,5];ok,scene,cc,center,edge,err,tex,seen,shift=z[:,:,:9].transpose(2,0,1);g=z[:,:,9];bad=z[:,:,13]
    def ramp(v,l,h):return np.clip((v-l)/(h-l),0,1)
    # Very similar scene is not sufficient. Require a same-place edge and interior appearance match.
    score=.37*cc+.26*center+.37*edge;valid=ok*ramp(tex,3,14)*ramp(score,.38,.84)*ramp(center,.18,.68)*ramp(scene,.58,.87)*np.exp(-.48*err)
    duplicate=np.zeros(len(i),bool)
    for k in np.unique(i):
        u=np.flatnonzero(i==k);jj=j[u];link=ov(q[k,jj],q[k]);duplicate[u]=((link>.52)&(np.arange(100)<jj[:,None])).any(1)
    taper=ramp(1-s,.09,.50)*ramp(s,.008 if route else .05,.04 if route else .15)*(~duplicate);eligible=(~np.isin(cls,RARE))*taper
    def branch(w,y):
        total=w.sum(1);best=w.max(1);mean=(w*y).sum(1)/np.maximum(total,1.e-12);gain=best+.27*np.clip(total-best,0,1)*(1-best)
        pos=ramp(mean,.29,.77)*gain;absent=ramp(.35-mean,.09,.31)*gain**1.24
        return pos,absent
    up,dn=branch(valid,g);net=1.05*up-1.3*dn;changes={'consistent':net*eligible,'allclass':net*taper}
    if controls:
        a0,b0=branch(ok*ramp(scene,.6,.99),g);a1,b1=branch(valid,bad);changes.update(pos=1.05*up*eligible,absent=-1.3*dn*eligible,wrong=(1.05*a1-1.3*b1)*eligible,scene=(1.05*a0-1.3*b0)*eligible,static=net*eligible*np.isin(cls,[3,4,8,9]))
    arms={'base':q};diagnostics={}
    for name,d in changes.items():
        a=q.copy();m=d!=0;a[i[m],j[m],5]=expit(logit(s[m].clip(1.e-7,1-1.e-7))+d[m]);assert np.array_equal(a[:,:,:5],q[:,:,:5]);arms[name]=sort(a);diagnostics[name]=dict(up=int((d>0).sum()),down=int((d<0).sum()),strong_up=int((d>.45).sum()),strong_down=int((d<-.45).sum()))
    return arms,diagnostics
