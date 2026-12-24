"""Fold-local chip extraction. Proposals only for queries; no query labels."""
import os,sys,hashlib,time,json,copy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2 as cv
from patches63 import DATA,m,g21_ir,corners,sha,atomic,dump,read,split,read_pair,gt,table
from gate55 import folds
from probe55 import ov
from data54 import PINS,acquire,space
from register65 import get
from export77 import data as views
D=Path(os.environ['G80']);C=Path(os.environ['CACHE80']);SEED=80037;N=64;RARE=[7,11];cv.setNumThreads(1)
def sig(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def check(plan='fit.sha256'):
    for row in (D/plan).read_text().splitlines():
        h,k=row.split('  ');assert sha(D/k)==h,k
    return sha(D/plan)
def size(x):return np.sqrt(x[...,3]*x[...,4]*(1536*864))
def subset(p,role):
    lo,sz={'train':(.062,88),'Route':(.012,64),'views':(.027,64)}[role]
    ix=np.flatnonzero((size(p)<sz)&(p[:,5]>=lo)&(p[:,3]*1536>=3)&(p[:,4]*864>=3)&~np.isin(p[:,0],RARE))
    # Higher ranked same-class duplicates do not supervise, or receive corrections.
    dup=((ov(p[ix],p)>.56)&(np.arange(len(p))<ix[:,None])).any(1);return ix[~dup]
def grouped(s):
    f=folds(s);bins=np.zeros(3,int);mapping={}
    for i in np.argsort(-np.bincount(f)):
        v=int(bins.argmin());mapping[i]=v;bins[v]+=int((f==i).sum())
    return np.array([mapping[i] for i in f])
def samples(n,p,bucket):
    g=gt(n,'v2');rng=np.random.default_rng([SEED,int(hashlib.sha256(n.encode()).hexdigest()[:8],16)])
    ix=subset(p,'train');v=ov(p[ix],g);mt=v.max(1);good=(mt>=.30);bg=np.flatnonzero(~good);keep=good.copy();keep[bg[:4]]=True
    ix=ix[keep];v=v[keep];real=p[ix];u=g[v.argmax(1)];best=v.max(1)
    t=g[(size(g)<100)&~np.isin(g[:,0],RARE)&(g[:,3]*1536>=3)&(g[:,4]*864>=3)];a=np.repeat(t,5,axis=0);s=np.tile([.022,.043,.066,.099,.137],len(t))[:,None];offset=(s*(rng.normal(size=(len(a),4))*.85+np.tile(rng.normal(size=(len(a),2)),2)*.52)).clip(-.185,.185)
    box=(corners(a)+offset*np.tile(a[:,3:5],2)).clip(0,1);j=np.c_[a[:,0],(box[:,:2]+box[:,2:])*.5,box[:,2:]-box[:,:2],np.zeros(len(a))]
    q=np.vstack((real,j));u=np.vstack((u,a));d=(corners(u)-corners(q))/np.tile(q[:,3:5],2);d[:len(real)][best<.30]=0
    m=np.r_[best,np.ones(len(j))];loc=(m>=.38)&(abs(d).max(1)<.255);assert np.all(q[:,3:5]>0)
    # fold, real, anchor overlap, localizable, score, normalized target LTRB
    y=np.c_[np.full(len(q),bucket),np.arange(len(q))<len(real),m,loc,q[:,5],d].astype('f');return q[:,:5],y
def validation(tag):
    ns,arms,rec=views(tag);cases={tag:arms['blend']};sources={tag:rec['sha']}
    if tag=='Hard':
        h,(route,)=get(68,'Route',ns,'neighbor');cases={'Route':route,**cases};sources.update(Route=h)
    return ns,cases,sources
def queries(cases):
    jobs=[]
    for i in range(len(next(iter(cases.values())))):
        boxes=[];indices=[]
        for k,(name,p) in enumerate(cases.items()):
            j=subset(p[i],'Route' if name=='Route' else 'views');boxes.append(p[i,j,:5]);indices.append(np.c_[np.full(len(j),k),np.full(len(j),i),j])
        jobs.append((np.vstack(boxes),np.vstack(indices)))
    return jobs
def chip(job):
    n,q,y,role=job;data,dig=g21_ir.unpack(DATA/role,n);col,ir,dep,im,dm,lo,hi,jpg=data
    if not len(q):return None,None,y,dig
    sz=np.array(col.shape[1::-1]);wh=q[:,3:5]*sz;xy=q[:,1:3]*sz;axis=(xy[:,:,None]+wh[:,:,None]*((np.arange(N)+.5)/32.-1)-.5).astype('f');shape=(len(q),N,N)
    x=np.broadcast_to(axis[:,0,None,:],shape).copy().reshape(-1,N);v=np.broadcast_to(axis[:,1,:,None],shape).copy().reshape(-1,N);assert len(x)<32767
    def remap(a,interp=cv.INTER_NEAREST):return cv.remap(a,x,v,interp,borderMode=cv.BORDER_REPLICATE)
    a=remap(col,cv.INTER_LINEAR);b=remap(im)==255;c=remap(dm)==255
    t=(m.ir_values(remap(ir),lo,hi)*255*b).clip(0,255).round().astype('uint8');d=(m.depth_values(remap(dep),jpg)*255*c).clip(0,255).round().astype('uint8')
    z=np.c_[np.log2(np.maximum(wh,1)/32).clip(-4,4)/3.,np.full(len(q),float(jpg)),np.eye(12)[q[:,0].astype(int)]]
    return np.dstack([a,t,d,b.astype('u1')*255,c.astype('u1')*255]).reshape(*shape,7),z.astype('f'),y,dig
def extract(ns,jobs,role='train',workers=6):
    assert len(set(ns))==len(ns)==len(jobs) and role in ('train','test');tic=time.monotonic();hh=hashlib.sha256();arr=[]
    with ThreadPoolExecutor(workers) as pool:
        for i,(x,z,y,h) in enumerate(pool.map(chip,[(n,*a,role) for n,a in zip(ns,jobs,strict=True)])):
            hh.update((ns[i]+','+','.join(h)+'\n').encode());
            if x is not None:arr.append((x,z,y))
            if (i+1)%400==0 or i+1==len(ns):print('read',i+1,len(ns),round(time.monotonic()-tic,1),flush=True)
    x,z,y=map(np.concatenate,zip(*arr));assert len(x)==len(z)==len(y) and x.dtype==np.uint8 and np.isfinite(z).all() and np.isfinite(y).all();print('chips',x.shape,'MiB',round(x.nbytes/2**20),flush=True);return x,z,y,hh.hexdigest()
def training(tag,mini=False):
    s=split(tag);tr=s['train'];p,_,ema,_=read_pair(tag,20);grp=grouped(s);assert all(len(set(np.where(grp==k)[0]))>200 for k in range(3));print(tag,'groups',np.bincount(grp),flush=True)
    if mini:tr=tr[::15];p=p[::15];grp=grp[::15]
    jobs=[samples(*a) for a in zip(tr,p,grp,strict=True)];x,z,y,h=extract(tr,jobs);meta=dict(tag=tag,roster=PINS[tag],ema=ema,proposal=sig(p),folds=sig(grp),pixels=h,target=sig(y),examples=len(x),actual=int(y[:,1].sum()),loc=int(y[:,3].sum()));print('train',meta,flush=True);return x,z,y,meta
if __name__=='__main__':training('Hard',True)
