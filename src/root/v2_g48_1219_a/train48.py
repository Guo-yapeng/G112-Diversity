"""G48-B targeted crop detector. Only v2 training labels may influence training."""
import sys,os,argparse
from pathlib import Path
sys.path.insert(0,os.environ['G43'])
import data43 as a,learn43 as l
from data43 import np,event,sha,cv
from learn43 import torch,model,p,r,v,old,F
from concurrent.futures import ThreadPoolExecutor
import math,fcntl,time,hashlib,json,shutil,gc
D=Path(__file__).resolve().parent
G43=Path(os.environ['G43'])
PIN=['6f8b5f39faf6a9159958ca2f7991d844b0e7cdd4386e4c9141d6341eac93b417','36fe5e4ad8a292bbe9232a8b4d872891ceb2b67aaca3f2ae3a9a8268ce57ba31']
LR={'dinov3':8e-7,'detector':3e-5,'sensors':6e-5,'presence':.0005}
def start():
    lock=(a.W/'stage1/single_gpu.lock').open('rb')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert sha(l.__file__)=='18a0eda88939d2d99111238c7936160d766df73b314d3afaefc4bd17c5afc6e2'
    assert sha(a.__file__)=='86f693e239f9547bd30d48b3378dae4794a30f0f7374e2a3fad4415262a1d1c1'
    assert shutil.disk_usage(D).free>1.1*2**30
    r.environment(48)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    v.verify_inputs()
    event('checked',code=sha(__file__),v2=v.INPUT_HASH,raw=v.SOURCE_HASH,lr48=LR,device=torch.cuda.get_device_name(),fold=[len(a.TR),len(a.VAL)])
    return lock
def source(full):
    net,ema,loss,opt=l.setup(full)
    path=G43/('full_e5.pt' if full else 'fold_e5.pt')
    assert sha(path)==PIN[int(full)]
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['full']==full and state['epoch']==5
    for m in (net,ema):m.load_state_dict(state['ema'],strict=True)
    event('initial',full=full,source=sha(path),epoch=5)
    return net,ema,loss,opt
def crop(t):
    bank,n,c,seed=t
    rng=np.random.default_rng(seed)
    d,gt,_=bank[n]
    h,w=d[0].shape[:2]
    dim=np.array([w,h])
    p=gt[:,1:3]*dim
    rad=gt[:,3:]*dim*.5
    weak=np.flatnonzero(np.isin(gt[:,0],(4,8,9)))
    pool=np.flatnonzero(gt[:,0]==c) if c>=0 else (weak if len(weak) else np.arange(len(gt)))
    j=rng.choice(pool)
    rect=(0,0,w,h)
    y=gt.copy()
    if c>=0 or rng.random()<.91:
        for k in range(25):
            width=rng.uniform(.30,.55) if k<16 else rng.uniform(.45,.68)
            sz=np.rint(dim*width).astype(int)
            pos=rng.uniform(.22,.78,2) if k<12 else rng.uniform(.08,.92,2)
            tl=np.rint(p[j]-sz*pos).astype(int).clip(0,dim-sz)
            lo=np.maximum(p-rad,tl)
            hi=np.minimum(p+rad,tl+sz)
            frac=(hi-lo).clip(0).prod(1)/(4*rad.prod(1))
            if frac[j]<.95 or ((frac>.03)&(frac<.70)).any():continue
            keep=frac>=.7
            y=gt[keep].copy()
            y[:,1:3]=((lo[keep]+hi[keep])*.5-tl)/sz
            y[:,3:]=(hi[keep]-lo[keep])/sz
            rect=(*tl,*sz)
            break
    flip=rng.random()<.5
    x=a.project(d,rect,flip)
    if flip:y[:,1]=1-y[:,1]
    if rng.random()<.25:np.power(x[:3],rng.uniform(.8,1.25),out=x[:3])
    assert len(y) and np.isfinite(y).all() and (y[:,3:]>0).all()
    return x,y,rect[2]/w
def train(full):
    now=time.time()
    lock=start()
    names=a.ALL if full else a.TR
    assert full or not set(names)&set(a.VAL)
    bank=a.load(names)
    assert sum(len(t[1]) for t in bank.values())==(14498 if full else 9910)
    weak={c:[n for n in names if c in bank[n][1][:,0]] for c in (4,8,9)}
    net,ema,loss,opt=source(full)
    ty='full' if full else 'fold'
    # One pass through each roster plus 1/4 class-balanced extra examples.
    bs=16
    steps=math.ceil(len(names)*1.25/bs)
    event('design',epochs=3,batch=bs,updates=steps,images=len(names),extra=steps*bs-len(names),classes={c:len(t) for c,t in weak.items()},shape=[a.H,a.B],seed=48)
    weights=torch.tensor([1,1,1,1,2,1,1,1,2,2,1,1],device='cuda')
    pos=torch.tensor([1.5,4,1.5,3,3,3,2.5,4,3,4,4,4],device='cuda')
    for ep in (1,2,3):
        mark=time.time();r.seed_all(48+ep)
        rng=np.random.default_rng([48,ep])
        order=[(n,-1) for n in names]
        for j in range(steps*bs-len(names)):
            c=(4,8,9)[(j+ep)%3]
            order.append((str(rng.choice(weak[c])),c))
        rng.shuffle(order)
        assert {n for n,_ in order}==set(names)
        event('sampling',ep=ep,sha=hashlib.sha256(json.dumps(order).encode()).hexdigest())
        p.trainmode(net)
        torch.cuda.reset_peak_memory_stats()
        history=[]
        with ThreadPoolExecutor(6) as pool:
            def submit(i):
                return [pool.submit(crop,(bank,n,c,[48,ep,i,j])) for j,(n,c) in enumerate(order[i*bs:(i+1)*bs])]
            batch=submit(0)
            for i in range(steps):
                rows=[f.result() for f in batch]
                if i<steps-1:batch=submit(i+1)
                x=torch.from_numpy(np.stack([z[0] for z in rows])).cuda()
                if not i:assert torch.isfinite(x).all() and x.shape==(bs,7,512,896)
                count=[len(y) for _,y,_ in rows]
                boxes=torch.from_numpy(np.concatenate([y for _,y,_ in rows]).astype('f')).cuda()
                y=[dict(boxes=t[:,1:].contiguous(),labels=t[:,0].long()) for t in boxes.split(count)]
                targ=np.zeros((bs,12),dtype='f')
                for j,(_,ann,_) in enumerate(rows):targ[j,ann[:,0].astype(int)]=1
                target=torch.from_numpy(targ).cuda()
                step=(ep-1)*steps+i+1
                scale=(.15+.85*min(1,step/24))*(.2+.8*.5*(1+math.cos(math.pi*max(0,(step/steps-1)/2))))
                for g in opt.param_groups:g['lr']=LR[g['label']]*scale
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out,z=l.predict(net,x,y)
                det=model.loss(loss,out,y,25+ep-1)
                aux=F.binary_cross_entropy_with_logits(z.float(),target,weight=weights,pos_weight=pos)
                total=det+.80*aux
                total.backward()
                if step==1:
                    grads=[float(t.weight.grad.norm()) for t in (net.ir.residuals[0],net.depth.residuals[0],net.presence[-1])]
                    assert min(grads)>0 and np.isfinite(grads).all()
                    event('smoke',grads=grads)
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True)
                opt.step();old.update(ema,net,step)
                history.append([float(det.detach()),float(aux.detach()),float(norm),np.mean([s for _,_,s in rows]),float(targ[:,[4,8,9]].sum())])
                if i in [0,9,39,79,119,steps-1]:
                    event('train',tag=ty,ep=ep,step=i+1,steps=steps,seconds=round(time.time()-mark,2),means=np.mean(history,0).round(5).tolist(),peak=round(torch.cuda.max_memory_allocated()/2**30,3))
                del out,z,det,aux,total
        if ep in (1,3):
            file=D/f'{ty}_ep{ep}.pt'
            with file.open('xb') as f:torch.save(dict(full=full,ep=ep,step=step,ema=ema.state_dict(),parent=PIN[int(full)]),f)
            event('checkpoint',sha=sha(file),file=file.name)
    event('done',full=full,sec=round(time.time()-now,2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    train(parser.parse_args().full)
