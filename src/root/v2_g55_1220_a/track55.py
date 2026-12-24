"""G55. Local residual flow on reference predictions; zero access to query labels."""
import os,time,csv,sys,multiprocessing as mp,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2 as cv
import flow55 as f
from flow55 import D,C,sha,read,dump,atomic
WH=np.array([640.,360.]);S=np.tile(WH,2);GRID=f.GRID
SIDE=18
GRID0=(np.stack(np.meshgrid(*(2*[np.arange(SIDE)])),axis=-1).reshape(-1,2)+.5)/SIDE-.5
EDGES=np.array([[-.5,0],[.5,0],[0,-.5],[0,.5]])
NAMES='corr count err radius valid good agree fb photo speed frac spread cx cy texture contrast ncc gcor mad shift ncc0 gcor0 mad0 nccc'.split()
L=len(NAMES);assert L==24
def xywh(x):
    a=x[...,:2]-x[...,2:]/2;b=a+x[...,2:];return np.concatenate([a,b],axis=-1)
def vis(p,img):
    a=p.reshape(-1,SIDE**2,2).astype('f');return cv.remap(img,a,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype('f')
def corr(a,b):
    x=a-a.mean(1,keepdims=True);y=b-b.mean(1,keepdims=True)
    return (x*y).mean(1)/np.sqrt(((x*x).mean(1)+1)*((y*y).mean(1)+1))
def grad(x):
    r=x.reshape(-1,SIDE,SIDE);return np.c_[np.diff(r,axis=1).reshape(len(x),-1),np.diff(r,axis=2).reshape(len(x),-1)]
def agree(x,y):
    return corr(x,y),corr(grad(x),grad(y)),np.abs(x-y).mean(1)/40
def warp(x,h):
    return cv.perspectiveTransform(np.ascontiguousarray(x,dtype=np.float64).reshape(1,-1,2),h).reshape(x.shape)
def local(b,k,a):
    # robust estimate of translation after H. Only reliable forward-backward tracks vote.
    x,y,w,h=b;lo=np.maximum(0,np.ceil(([x,y]-np.maximum([w*.55,h*.55],7.5)-4)/8).astype(int));hi=np.minimum([80,45],np.floor(([x,y]+np.maximum([w*.55,h*.55],7.5)-4)/8).astype(int)+1)
    sl=np.s_[lo[1]:hi[1],lo[0]:hi[0]];xy=GRID.reshape(45,80,2)[sl].reshape(-1,2);z=a.reshape(45,80,4)[sl].reshape(-1,4)
    u=(z[:,2]>=0)&(z[:,2]<112)&(z[:,3]<352);num=u.sum();count=len(u);zero=np.zeros(2)
    if num==0:return zero,[0,0,0,0,2,1.5,0,0,2,0,0]
    q=(xy[u]-b[:2])/np.maximum(b[2:],15);d=z[u,:2]/32;fb=z[u,2]/64;err=z[u,3]/16
    g=np.exp(-4.5*(q*q).sum(1))/(1+fb**2+(err/10)**2)
    m=np.median(d,axis=0);tol=np.clip(np.sqrt(w*h)*.035,.85,4)
    for _ in range(3):
        dst=np.linalg.norm(d-m,axis=1);rob=g/(1+(dst/tol)**2);m=(rob@d)/max(1e-12,rob.sum())
    spread=np.median(np.linalg.norm(d-m,axis=1));consensus=g[dst<tol*1.75].sum()/g.sum()
    rel=np.linalg.norm(m/np.maximum(b[2:],4));coef=min(1.,num/2)*min(1.,consensus*1.4)
    if rel>1.75:coef=0.
    return m*coef,[np.log1p(count),num/count,np.log1p(num),consensus,np.median(fb),np.mean(err)/16,np.log1p(np.linalg.norm(m)),min(2.,rel),np.log1p(spread),*np.clip(m/np.maximum(b[2:],4),-2,2)]
def block(k,r,rank,random=False):
    qi,ri=f.pair[k];pred=gallery[r];p=pred[pred[:,5]>=.16][:45].copy()
    if not len(p):return np.empty((0,2+6*2+L))
    b=p[:,1:5]*S;H=f.project[k];e=warp(b[:,None,:2]+EDGES*b[:,None,2:],H)
    wh=np.c_[e[:,1,0]-e[:,0,0],e[:,3,1]-e[:,2,1]];cx=np.c_[(e[:,1,0]+e[:,0,0])/2,(e[:,3,1]+e[:,2,1])/2]
    use=np.all((wh>1)&(wh<WH*1.15)&(cx>0)&(cx<WH),axis=1)&np.all((wh/b[:,2:]>.35)&(wh/b[:,2:]<2.85),axis=1)
    b,p,wh,cx=(t[use] for t in [b,p,wh,cx]);n=len(b)
    if not n:return np.empty((0,2+6*2+L))
    tracks=BANK[k//f.BS][k%f.BS];offset,aux=map(np.array,zip(*(local(t,k,tracks) for t in b)))
    pt=b[:,None,:2]+GRID0*b[:,None,2:];glob=warp(pt,H);dst=glob+offset[:,None]
    src=f.src[f.ix[r]];img=f.src[qi];x=vis(pt,src);yy=vis(glob,img);y=vis(dst,img)
    cc,ge,ma=agree(x,y);cc0,ge0,ma0=agree(x,yy)
    # reject shifts which visibly worsen agreement, or lose the centre of the box
    valid=((cc+.55*ge-.18*ma)>=(cc0+.55*ge0-.18*ma0)-.025)&np.all(((cx+offset)>0)&((cx+offset)<WH),axis=1)
    offset[~valid]=0;y[~valid]=yy[~valid];cc[~valid]=cc0[~valid];ge[~valid]=ge0[~valid];ma[~valid]=ma0[~valid]
    cent=(np.abs(GRID0).max(1)<.335);cc2=corr(x[:,cent],y[:,cent]);shift=np.linalg.norm(offset/wh,axis=1)
    vals=[f.geo[t][k] for t in ['corr','inliers','error']];g=np.tile([vals[0],np.log1p(vals[1]),vals[2]],(n,1))
    z=np.c_[g,aux,np.log1p(x.std(1)),np.log((1+y.std(1))/(1+x.std(1))),cc,ge,ma,shift,cc0,ge0,ma0,cc2]
    def box(center):
        a=np.clip(center-wh/2,0,WH);w=np.clip(center+wh/2,0,WH)-a
        return np.c_[p[:,0],(a+w*.5)/WH,w/WH,p[:,5]]
    aa=np.c_[np.full(n,k),np.full(n,rank),box(cx),box(cx+offset),z];assert aa.shape==(n,14+L) and np.isfinite(aa).all() and (aa[:,[5,6,11,12]]>0).all()
    return aa
def item(job):return block(*job)
def init(lib,p):
    global BANK,gallery
    if 'BANK' not in globals():f.load();BANK=f.bank()
    assert len(lib)==len(p)==len(set(lib)) and p.shape[1:]==(100,6) and np.isfinite(p).all() and np.all(np.diff(p[:,:,5],axis=1)<=0)
    gallery=dict(zip(lib,p));assert set(gallery)<=set(f.ns[:2000])
def fixture():
    fake=np.zeros((3600,4),np.int16);fake[:,:2]=[112,-56];b=np.array([320.,180.,32.,30.]);m,a=local(b,0,fake)
    np.testing.assert_allclose(m,[3.5,-1.75]);fake[:,2]=-1;assert not np.any(local(b,0,fake)[0]);np.testing.assert_array_equal(warp(GRID,np.eye(3)),GRID)
    for k in [0,40,1556,6000]:
        z=warp(GRID,f.project[k]);np.testing.assert_allclose(z/WH,warp(GRID/WH,f.geo['H'][k]),atol=1e-5)
def jobs(tag,s,rnd):
    if rnd:
        data=list(csv.DictReader((Path(os.environ['G52'])/('links_'+tag+'.csv')).open(encoding='utf-8-sig')))
        neg={x['image']:x['random'].split('|') for x in data};assert set(neg)=={n for n in s['val'] if s['refs'][n]}
        for x in data:assert x['matched'].split('|')==[t[0] for t in s['refs'][x['image']][:3]]
    queries=([] if rnd or tag=='TestFull' else s['train'])+s['val'];ls=[];idx=[0]
    for n in queries:
        rr=s['refs'][n];ex={x[0] for x in rr}
        if rnd and rr:assert len(set(neg[n]))==min(3,len(rr)) and not ex.intersection(neg[n])
        for j,(r,c,m) in enumerate(rr[:3]):
            k=f.lookup[n,r];t=neg[n][j] if rnd else r
            assert t in gallery and t!=n and r in gallery and abs(f.geo['corr'][k]-c)<1e-6 and f.geo['inliers'][k]==m
            ls.append((k,t,j,rnd))
        idx.append(len(ls))
    return queries,ls,idx
def tracks(tag,s,p,ema,rnd=False):
    init(s['train'],p);fixture();ns,t,idx=jobs(tag,s,rnd);where=C/(tag+('_wrong' if rnd else '')+'.npz');note=where.with_suffix('.json')
    meta=dict(src=sha(Path(__file__).resolve()),cache=sha(D/'motion.json'),ema=ema,pred=hashlib.sha256(np.ascontiguousarray(p)).hexdigest(),refs=hashlib.sha256(repr(t).encode()).hexdigest(),n=len(ns),pairs=len(t),rnd=rnd)
    if note.is_file():
        record=read(note);assert meta==record['meta'] and sha(where)==record['sha']
        with np.load(where) as data:
            assert data['names'].tolist()==ns and data['cols'].tolist()==NAMES;z=data['tracks'];off=data['off']
    else:
        now=time.monotonic();control=[item(j) for j in t[:4]]
        with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:out=list(pool.map(item,t,chunksize=12))
        for a,c in zip(out[:4],control):np.testing.assert_array_equal(a,c)
        z=np.concatenate(out);off=np.cumsum([0]+list(map(len,out)))[idx]
        atomic(where,lambda h:np.savez_compressed(h,names=ns,tracks=z,off=off,cols=NAMES));dump(note,dict(meta=meta,sha=sha(where),rows=len(z),seconds=time.monotonic()-now))
    assert len(z)==off[-1] and len(off)==len(ns)+1 and off[0]==0 and np.isfinite(z).all() and np.array_equal(z[:,[2,7]],z[:,[8,13]])
    print(tag,'wrong' if rnd else 'real',len(ns),len(t),z.shape,'motion nonzero',int((z[:,33]>0).sum()),'time',round(read(note)['seconds'],2),flush=True)
    return {n:z[i:j] for n,i,j in zip(ns,off[:-1],off[1:],strict=True)}
def main(tag):
    from measure54 import split,read_pair
    s=split(tag);p,_,ema,_=read_pair(tag,20);print('init',tag,flush=True)
    for rnd in [False,True]:tracks(tag,s,p,ema,rnd)
if __name__=='__main__':main(sys.argv[1])
