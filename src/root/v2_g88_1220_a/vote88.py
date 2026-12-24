"""Collect paired view evidence once; keep the G81 ranking, diagnose G83 as a geometric expert."""
import focus86 as f
from focus86 import os,sys,np,Path,read,dump,sha,sig,atomic,table,size,corners,RARE,ramp,ov,move,sizes
from hashbench87 import compare,confirm
D=Path(os.environ['G88']);C=Path(os.environ['CACHE88']);A=['geometry','detail','original','amplified','flip','soft','tight','global','size','center','rare','familiar','novel','recover']
def check():
    f.check()
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,n=row.split('  ');assert sha(D/n)==h,n
    return sha(D/'frozen.sha256')
def evidence(p,v,r,route,mem):
    dup=np.tril(ov(p,p),-1).max(1);ix=np.flatnonzero((dup<=.58)&(p[:,5]>(.0015 if route else .011))&(size(p)<140));x=p[ix];obs=f.matches(x,v,r);u,rival,heat,prec,vis,delta,inter,con=obs;rank,old=f.signal(x,obs,route,'focus');s=x[:,5];sz=size(x);wh=x[:,3:5];unit=np.tile(wh,2);d=delta/unit[:,None,:];thick=1-ramp(sz,28.,116.);gate=ramp(s,.006 if route else .024,.055 if route else .13);z=vis*prec*(.52+.48*ramp(heat,.03,.52));local=np.broadcast_to((np.arange(6)>0)[None,:],z.shape);weight=local*z;ws=weight.sum(1);loc=(d*weight[:,:,None]).sum(1)/ws.clip(.001)[:,None];div=np.abs(d-loc[:,None,:]);unc=(div*weight[:,:,None]).sum(1)/ws.clip(.001)[:,None];count=(weight>.16).sum(1);tv=1.-ramp(unc,.015,.065);level=np.clip(ws,.0,1.);agree=(np.abs(loc-d[:,0,:]).mean(1));global_w=z[:,0]*ramp(1.-agree,.87,.985);cross=np.minimum(level,global_w);quality=(.69+.31*ramp(ws,.2,1.6))[:,None]*(.40+.60*tv);share=((.40-.19*thick)*global_w)[:,None];local_w=level[:,None]*quality;mix=(local_w*loc+share*d[:,0,:])/(local_w+share).clip(1.);gain=gate*(.15+.85*thick)*(.27 if route else .41);fam=mem[ix];reduce=1.-.50*fam
    vector={}
    vector['geometry']=mix*gain[:,None]*unit*reduce[:,None];vector['original']=old;vector['detail']=loc*gain[:,None]*unit*local_w;vector['global']=d[:,0,:]*gain[:,None]*unit*z[:,0,None];vector['tight']=mix*gain[:,None]*unit*((count>=2)|(cross>.35))[:,None];vector['familiar']=old*fam[:,None];vector['novel']=old*(~fam)[:,None]
    vector['amplified']=old*1.53;vector['soft']=old*.48;vector['flip']=-old;vector['center']=old*[1,1,0,0];vector['size']=old*[0,0,1,1];vector['rare']=old;vector['recover']=old
    def local_stats(y):
        w=y[:,1:];a=vis[:,1:];return np.c_[y[:,0],w.max(1),(w*a).sum(1)/a.sum(1).clip(1.),np.sort(w,axis=1)[:,-2]]
    mm=ramp(inter,.28,.66);feat=np.c_[local_stats(u),local_stats(rival),local_stats(heat),local_stats(prec),local_stats(vis),local_stats(inter*mm),local_stats(con*mm),local_stats(u*heat),np.abs(loc),unc,np.abs(d[:,0,:])*z[:,0,None],np.abs(old/unit),cross,ws,agree*cross,rank,dup[ix],fam]
    assert np.isfinite(feat).all();return ix,vector,feat,f.fresh(p,v,r,route)

def familiar(tag,kind,ns,p):
    if tag=='TestFull':
        n,_,q,_,_=f.replay(tag);assert n==ns
    else:_,(q,)=f.get(81,kind,ns,'base')
    return (np.abs(p-q).max(2)>1e-10)

def image(p,ix,vector,extra,route,k):
    z=np.zeros((len(p),4));z[ix]=vector[k]
    if k!='rare':z[np.isin(p[:,0],RARE)]=0
    x=move(p,z)
    if k=='recover':
        select=np.flatnonzero(~np.isin(p[:,0],RARE)&(p[:,5]<(.005 if route else .026))&(np.abs(z).sum(1)==0))[::-1];n=min(len(select),len(extra));x[select[:n]]=extra[:n];x=x[np.argsort(-x[:,5],kind='stable')]
    return x

def compose(p,v,r,fam,route,keys=A):
    arms={'base':p,**{k:p.copy() for k in keys}};features=[];index=[]
    for i,(x,y,b,h) in enumerate(zip(p,v,r,fam,strict=True)):
        ix,vec,features_i,ex=evidence(x,y,b,route,h);features.append(features_i);index.append(np.c_[np.full(len(ix),i),ix]);
        for k in keys:arms[k][i]=image(x,ix,vec,ex,route,k)
    for k,x in arms.items():
        assert (x[:,:,3:5]>0).all() and corners(x).min()>=-1.e-9 and corners(x).max()<=1.+1.e-9 and np.isfinite(x).all()
        if k!='recover':np.testing.assert_array_equal(p[:,:,[0,5]],x[:,:,[0,5]])
        if k!='rare':np.testing.assert_array_equal(p[np.isin(p[:,:,0],RARE)],x[np.isin(x[:,:,0],RARE)])
    return arms,np.vstack(index),np.vstack(features).astype('f')

def cache(kind,ns,p,idx,feat,note):
    dest=D/kind;dest.mkdir(exist_ok=True);path=C/(kind+'_evidence.npz');rec=dest/'evidence.json';meta=dict(plan=check(),pred=sig(p),view=note['sha'],query_annotations=False)
    if not rec.exists():
        assert not path.exists();atomic(path,lambda fd:np.savez_compressed(fd,names=ns,idx=idx,x=feat));dump(rec,dict(meta=meta,sha=sha(path)))
    t=read(rec);assert t['meta']==meta and sha(path)==t['sha']
    with np.load(path) as a:assert a['names'].tolist()==ns;np.testing.assert_array_equal(a['idx'],idx);np.testing.assert_array_equal(a['x'],feat)
    return t

def run(tag):
    ns,cases=f.sources(tag);v,r,note=f.load(tag,ns);check()
    for kind,p in cases.items():
        fam=familiar(tag,kind,ns,p);arms,idx,x=compose(p,v,r,fam,kind in ('Route','TestFull'));rec=cache(kind,ns,p,idx,x,note);print(kind,x.shape,flush=True)
        if tag=='TestFull':continue
        if (f.D/kind/'receipt.json').exists():
            _,(b1,x1)=f.get(86,kind,ns,'base','loc');np.testing.assert_array_equal(p,b1);np.testing.assert_array_equal(arms['original'],x1);print('replayed G86 loc',flush=True)
        table(D/kind/'sizes.csv',sizes(ns,arms));compare(D,C,kind,tag,ns,arms,'geometry',rec,['original','detail','global','tight','flip','recover'],False);confirm(D,C,kind,ns,arms)
if __name__=='__main__':run(sys.argv[1])
