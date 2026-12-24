"""V2 crop store and DINOv3 spatial feature pass for G44."""
import os,time,sys,math,hashlib,json,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2 as cv
D=Path(__file__).resolve().parent
G43=Path(os.environ['G43'])
sys.path[:0]=[str(G43),'/root/v2_g40_1219_a']
import data43 as a
from prepare import loadboxes
import torch
import g28_model as m
import v2_run as r
cv.setNumThreads(1)
N=192
axis=((np.arange(N,dtype='f')+.5)/N-.5)
def event(name,**kw):a.event(name,**kw)
def patch(args):
    i,n,ann=args
    (rgb,ir,dep,im,dm,lo,hi,jpg),y,dig=a.grab(n)
    if ann is None:
        ids=np.arange(len(y))
        data=y
        rng=np.random.default_rng([44,i,7])
        # Break centering and extent correlation in the larger source crop.
        off=rng.uniform(-.135,.135,size=(len(ids),2))
        span=rng.uniform(1.99,2.42,size=(len(ids),2))
    else:
        ids=np.flatnonzero((ann[:,5]>.018)&(~np.isin(ann[:,0],(7,11))))
        if len(ids)==0: return None
        data=ann[ids,:5]
        off=np.zeros((len(ids),2))
        span=np.full((len(ids),2),2.18)
    wh=np.array(rgb.shape[1::-1])
    dim=data[:,3:]*wh
    center=data[:,1:3]*wh
    origin=center+off*dim
    scale=dim*span
    ax=np.float32(origin[:,:,None]+scale[:,:,None]*axis-.5)
    shape=(len(ids),N,N)
    x=np.broadcast_to(ax[:,0,None],shape).copy().reshape(-1,N)
    y=np.broadcast_to(ax[:,1,:,None],shape).copy().reshape(-1,N)
    def read(v,interp=cv.INTER_NEAREST):
        return cv.remap(v,x,y,interp,borderMode=cv.BORDER_REPLICATE)
    col=read(rgb,cv.INTER_LINEAR)
    mi,md=read(im)==255,read(dm)==255
    u=a.m.ir_values(read(ir),lo,hi)
    v=a.m.depth_values(read(dep),jpg)
    frames=np.dstack([col,np.where(mi,u*255,0).round().astype('uint8'),
       np.where(md,v*255,0).round().astype('uint8'),mi.astype('uint8')*255,md.astype('uint8')*255])
    meta=np.column_stack([np.full(len(ids),i),ids,data,dim,off,span])
    return frames.reshape(-1,N,N,7),meta
def chips(names,proposals=None):
    now=time.time()
    jobs=[(i,n,None if proposals is None else proposals[n]) for i,n in enumerate(names)]
    with ThreadPoolExecutor(9) as pool:
        data=[t for t in pool.map(patch,jobs) if t is not None]
    x=np.concatenate([t[0] for t in data])
    z=np.concatenate([t[1] for t in data])
    event('loaded',images=len(names),boxes=len(z),shape=list(x.shape),meta=hashlib.sha256(z.tobytes()).hexdigest(),sec=round(time.time()-now,1))
    return torch.from_numpy(x).permute(0,3,1,2),torch.from_numpy(z)
def detector(full):
    orig=(a.G29 if full else a.G28)/'B'
    ck=orig/'ema_020.pt'
    rec=json.loads((orig/'epoch_020.json').read_bytes())
    assert a.sha(ck)==(rec['ema']['sha256'] if full else rec['dual']['ema_sha256'])
    model,crit,proof=m.build(a.G28/'deimv2',a.G28/'model.safetensors')
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['ema'],strict=True)
    event('init',full=full,weights=a.sha(ck),coco=proof['sha256'])
    return model.eval().requires_grad_(False).cuda()
@torch.no_grad()
def encode(net,chip):
    mark=time.time()
    raw,meta=chip
    maps=[]
    for j,t in enumerate(raw.split(96)):
        x=t.cuda().float()/255
        with torch.autocast('cuda',dtype=torch.bfloat16):
            rgb=net.detector.backbone(((x[:,:3].float().contiguous()-net.mean)/net.std))
            ir=net.ir(x[:,3:4],x[:,5:6],rgb)
            depth=net.depth(x[:,4:5],x[:,6:7],rgb)
            feats=[u+v+w for u,v,w in zip(rgb,ir,depth)]
        if j==0:
            maps=[torch.empty((len(raw),*t.shape[1:]),dtype=torch.float16) for t in feats]
            assert all(torch.isfinite(t).all() for t in feats)
            event('encoder',layers=[list(t.shape) for t in feats])
        for dst,t in zip(maps,feats):
            dst[j*96:j*96+len(x)].copy_(t.half())
        if j in [9,49,99]:
            event('encoding',count=(j+1)*96,sec=round(time.time()-mark,1))
    event('encoded',count=len(meta),seconds=round(time.time()-mark,2))
    return raw,meta,maps
def main():
    start=time.time()
    lock=(a.W/'stage1/single_gpu.lock').open('rb')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    r.environment(44)
    va,te=loadboxes()
    assert set(va)==set(a.VAL) and set(te)==set(a.TEST)
    for full in (False,True):
        tag='full' if full else 'fold'
        if full:
            while not (D/'allow_full').exists():
                if time.time()-start>2600 or (D/'stop').exists():return
                time.sleep(1)
        names=a.ALL if full else a.TR
        queries=a.TEST if full else a.VAL
        event('prepare',tag=tag,n_train=len(names),n_query=len(queries),code=a.sha(__file__),sensor=a.sha(G43/'data43.py'))
        net=detector(full)
        train=encode(net,chips(names))
        assert len(train[1])==(14498 if full else 9910)
        query=encode(net,chips(queries,te if full else va))
        del net
        torch.cuda.empty_cache()
        event('ready',tag=tag)
        while not (D/'start').exists():
            if time.time()-start>850:raise TimeoutError()
            time.sleep(1)
        from edge44 import train_edge
        train_edge(train,query,queries,tag)
        del train,query
        torch.cuda.empty_cache()
        event('done',tag=tag,seconds=round(time.time()-start,1))
if __name__=='__main__':main()
