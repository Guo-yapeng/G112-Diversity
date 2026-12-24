"""G45-A. Two full-frame scales by two orientations, 7 channels, v2 only."""
import sys,os,time,json,hashlib,fcntl,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
G43=Path(os.environ['G43'])
sys.path.insert(0,str(G43))
import data43 as a
from data43 import np,cv,event,sha
import torch
import g28_model as m
import v2_run as r
from v2_validate import decode
HOLD_SHA='82b02dc55f3a7010d541094a585f407df038237c40732bbce3ed42b8e2289079'
TEST_SHA='24e4ef9e743aa9b3d488a43e3f95ec1ab35eed0c2e0181b8cf387f9361ef544a'
def model(full,width):
    path=(a.G29 if full else a.G28)/'B'
    ck=path/'ema_020.pt'
    receipt=json.loads((path/'epoch_020.json').read_bytes())
    assert sha(ck)==(receipt['ema']['sha256'] if full else receipt['dual']['ema_sha256'])
    net,_,proof=m.build(a.G28/'deimv2',a.G28/'model.safetensors',hw=(width*9//16,width))
    state=torch.load(ck,map_location='cpu',weights_only=True)
    assert state['epoch']==20
    w=state['ema']
    for k,t in net.state_dict().items():
        if k in ('detector.decoder.anchors','detector.decoder.valid_mask'):w[k]=t
    net.load_state_dict(w,strict=True)
    event('model',full=full,width=width,ema20=sha(ck),coco=proof['sha256'],anchors=proof['eval_anchors'])
    return net.eval().requires_grad_(False).cuda()
def read_verified(full):
    ns=a.TEST if full else a.ALL
    data=a.load(ns)
    h=hashlib.sha256()
    for n in ns:
        h.update((n+' '+','.join(data[n][2])+'\n').encode())
    assert h.hexdigest()==(TEST_SHA if full else HOLD_SHA)
    if not full:
        assert [sum(len(data[n][1]) for n in names) for names in (a.TR,a.VAL)]==[9910,4588]
    return {n:data[n][0] for n in (a.TEST if full else a.VAL)}
def project(t):
    raw,width=t
    rgb,ir,dep,im,dm,lo,hi,jpg=raw
    size=(width,width*9//16)
    def resize(x,mode=cv.INTER_NEAREST_EXACT):
        return cv.resize(x,size,interpolation=mode)
    x=np.empty((7,size[1],size[0]),np.float32)
    color=resize(rgb,cv.INTER_AREA if width<rgb.shape[1] else cv.INTER_LINEAR)
    x[:3]=color.transpose(2,0,1)
    x[:3]/=255
    x[5]=resize(im)==255
    x[6]=resize(dm)==255
    x[3]=a.m.ir_values(resize(ir),lo,hi)*x[5]
    x[4]=a.m.depth_values(resize(dep),jpg)*x[6]
    return torch.from_numpy(x)
@torch.no_grad()
def predict(bank,full,width,bs=2):
    start=time.time()
    net=model(full,width)
    ns=list(bank)
    batches=[]
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(6) as pool:
        def submit(i):return [pool.submit(project,(bank[n],width)) for n in ns[i:i+bs]]
        work=[submit(j*bs) for j in range(3)]
        for i in range(0,len(ns),bs):
            x=torch.stack([t.result() for t in work.pop(0)]).cuda()
            work.append(submit(i+bs*3))
            if i==0:
                assert x.isfinite().all() and x.shape[1:]==(7,width*9//16,width)
            v=torch.cat([x,x.flip(-1)],0)
            # FP32 output and coordinate decoding on both scales.
            out=net(v)
            pred=np.asarray(decode(out),dtype=np.float64)
            assert pred.shape==(len(v),100,6)
            pred[len(x):,:,1]=1-pred[len(x):,:,1]
            batches.append(np.stack([pred[:len(x)],pred[len(x):]],axis=1))
            if i in (0,10,50) or (i>0 and i%200==0):
                event('views',full=full,width=width,done=i+len(x),sec=round(time.time()-start,2),
                      peak=round(torch.cuda.max_memory_allocated()/2**30,2))
            del out,v,x
    z=np.concatenate(batches)
    assert np.isfinite(z).all() and np.all(z[...,3:5]>0)
    event('scale_done',full=full,width=width,shape=z.shape,sec=round(time.time()-start,2))
    return z
def main():
    start=time.time()
    lock=(a.W/'stage1/single_gpu.lock').open('rb')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert sha(G43/'data43.py')=='86f693e239f9547bd30d48b3378dae4794a30f0f7374e2a3fad4415262a1d1c1'
    r.environment(45)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    event('launch',pid=os.getpid(),device=torch.cuda.get_device_name(),torch=torch.__version__,precision='fp32 tf32',code=sha(__file__),
        sources={k:sha(a.W/k) for k in ('g28_model.py','g21_ir.py','v2_validate.py')})
    for full in (False,True):
        tag='test' if full else 'val'
        path=D/f'{tag}_views.npz'
        if path.exists():
            with np.load(path) as f:
                assert f['names'].tolist()==(a.TEST if full else a.VAL) and f['pred'].shape==(len(f['names']),4,100,6)
            continue
        bank=read_verified(full)
        shots=[]
        for width in (1536,2048):
            torch.cuda.empty_cache()
            try: pred=predict(bank,full,width)
            except torch.cuda.OutOfMemoryError:pred=None
            if pred is None:
                event('smaller_batch',tag=tag,width=width)
                torch.cuda.empty_cache()
                pred=predict(bank,full,width,1)
            shots.append(pred)
        z=np.concatenate(shots,axis=1)
        with path.open('xb') as output:np.savez_compressed(output,names=list(bank),pred=z)
        event('archive',tag=tag,shape=z.shape,sha256=sha(path),sec=round(time.time()-start,2))
        del bank,shots
    event('done',seconds=round(time.time()-start,2))
if __name__=='__main__':main()
