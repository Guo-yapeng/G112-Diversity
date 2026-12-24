"""Localizer training RGB/IR/Depth chips, no privileged features for inference."""
import os,sys,csv,time,json,hashlib,math
from pathlib import Path
import numpy as np,cv2 as cv
from concurrent.futures import ThreadPoolExecutor
from score50 import baseline,iou,corners
from measure54 import split,read_pair,gt
from flow55 import sha,atomic,dump,read
from probe55 import table
from train_prep import modalities as m
import g21_ir
import audit51 as b
D=Path(os.environ['G63']);C=Path(os.environ['CACHE63']);W=Path(os.environ['W']);DATA=W.parent/'datasets';V=W/'processed_data/v2';cv.setNumThreads(1)
N=40;AXIS=((np.arange(N,dtype='f')+.5)/N-.5)*(5./3.);REPS=6;SEED=63007
def roi(data,boxes):
    col,ir,dep,im,dm,lo,hi,jpg=data;size=np.array(col.shape[1::-1]);p=boxes[:,1:3]*size;wh=boxes[:,3:5]*size
    axis=(p[:,:,None]+wh[:,:,None]*AXIS-.5).astype('f');h=len(boxes);shape=(h,N,N);x=np.broadcast_to(axis[:,0,None,:],shape).copy().reshape(-1,N);y=np.broadcast_to(axis[:,1,:,None],shape).copy().reshape(-1,N)
    assert len(x)<32767 and (wh>0).all() and len(x)>0
    def sample(a,how=cv.INTER_NEAREST):return cv.remap(a,x,y,how,borderMode=cv.BORDER_REPLICATE)
    color=sample(col,cv.INTER_LINEAR);valid_ir=(sample(im)==255);valid_d=(sample(dm)==255)
    t=(m.ir_values(sample(ir),lo,hi)*255*valid_ir).clip(0,255).round().astype('uint8');d=(m.depth_values(sample(dep),jpg)*255*valid_d).clip(0,255).round().astype('uint8')
    arr=np.dstack([color,t,d,valid_ir.astype('uint8')*255,valid_d.astype('uint8')*255]);assert arr.dtype==np.uint8
    aux=np.c_[np.log2(np.maximum(wh,1)/48).clip(-4,4)/3.,np.full(h,float(jpg)),np.eye(12)[boxes[:,0].astype(int)]]
    return arr.reshape(h,N,N,7),aux.astype('f')
def jitter(g,rng):
    u=np.repeat(g,REPS,axis=0);base=corners(u);scale=np.tile(u[:,3:5],(1,2));n=len(u)
    std=np.tile([.02,.035,.052,.077,.11,.145],len(g))[:,None];err=.87*rng.normal(size=(n,4))+.5*np.tile(rng.normal(size=(n,2)),(1,2));d=(err*std).clip(-.215,.215)
    altered=(base+d*scale).clip(0,1);wh=altered[:,2:]-altered[:,:2];assert (wh>0).all()
    target=(base-altered)/np.tile(wh,(1,2));q=np.c_[u[:,0],(altered[:,:2]+altered[:,2:])*.5,wh];assert np.abs((corners(q)+target*np.tile(q[:,3:5],(1,2)))-base).max()<1.e-8
    return q,target.astype('f')
def frame(job):
    n,pred,mode=job;assert mode in ['fit','val','test'];path=DATA/('test' if mode=='test' else 'train');data,dig=g21_ir.unpack(path,n);code=','.join(dig)
    if mode=='fit':
        assert pred is None;g=gt(n,'v2');assert len(g)>0;code+=','+hashlib.sha256(g.tobytes()).hexdigest();rng=np.random.default_rng([SEED,int.from_bytes(hashlib.sha256(n.encode()).digest()[:4],'little')]);q,meta=jitter(g,rng)
        for modality,im in zip(('infrared','depth'),data[3:5]):assert np.array_equal(im,cv.imread(str(V/'masks'/modality/Path(n).with_suffix('.png')),0))
    else:
        # No evaluation labels are accessed by this branch. All candidate rows are provided by their own detector.
        assert pred is not None;q,meta=pred
    if not len(q):return None,None,meta,code
    x,z=roi(data,q);return x,z,meta,code
def stream(names,pred,mode,workers=4):
    assert len(set(names))==len(names)==len(pred);jobs=[(k,p,mode) for k,p in zip(names,pred,strict=True)];tic=time.monotonic();h=hashlib.sha256();parts=[]
    with ThreadPoolExecutor(workers) as pool:
        for i,(a,z,y,dig) in enumerate(pool.map(frame,jobs)):
            h.update((names[i]+' '+dig+'\n').encode())
            if a is not None:parts.append((a,z,y))
            if (i+1)%250==0 or i+1==len(names):print('chips',mode,i+1,len(names),round(time.monotonic()-tic,1),flush=True)
    x,z,y=(np.concatenate(u) for u in zip(*parts));assert len(x)==len(z)==len(y) and np.isfinite(z).all() and np.isfinite(y).all()
    return x,z,y,h.hexdigest()
def evaljobs(arms,route):
    names=list(arms);allp=[arms[k] for k in names];jobs=[]
    for i in range(len(allp[0])):
        boxes=[];indices=[]
        for k,p in enumerate(allp):
            a=p[i];sub=np.flatnonzero((a[:,5]>=(.025 if route[k] else .085))&(a[:,3:5].min(1)>.0007))
            boxes.append(a[sub,:5]);indices.append(np.c_[np.full(len(sub),k),np.full(len(sub),i),sub])
        jobs.append((np.vstack(boxes),np.vstack(indices)))
    return jobs
