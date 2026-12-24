"""G47 native v2 inputs, fixed loss/optimizer/EMA, checkpoint and GPU checks."""
import os,sys,copy,fcntl,time,hashlib,math,json,shutil,gc
from pathlib import Path
D=Path(__file__).resolve().parent
G45=Path(os.environ['G45'])
sys.path.insert(0,str(G45))
import infer45 as inf
from infer45 import a,m,r,torch,cv,np,sha,event,decode
import g28_train as old
import g28_probe as probe
import v2_entry as v
from concurrent.futures import ThreadPoolExecutor
SEED=47
PEAK=dict(dinov3=1e-6,detector=3e-5,sensors=6e-5)
def begin():
    lock=(a.W/'stage1/single_gpu.lock').open('rb')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    r.environment(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert sha(G45/'infer45.py')=='044b6ae7af448af89a8806f5b7699f27273cd6fd5fef3a7095a355d21032307b'
    assert sha(Path(a.__file__))=='86f693e239f9547bd30d48b3378dae4794a30f0f7374e2a3fad4415262a1d1c1'
    event('start',gpu=torch.cuda.get_device_name(),torch=torch.__version__,fold=[len(a.TR),len(a.VAL)],code=sha(__file__),source=sha(m.__file__),v2=v.INPUT_HASH,free=round(shutil.disk_usage(D).free/2**30,2))
    return lock
def setup(full,w):
    source=(a.G29 if full else a.G28)/'B'
    ck=source/'ema_020.pt'
    d=json.loads((source/'epoch_020.json').read_bytes())
    assert sha(ck)==(d['ema']['sha256'] if full else d['dual']['ema_sha256'])==('9d2726bea20d33dc86adffbb31e58ffb1ac968bf71174a01b8bd3ae646fa112d' if full else 'f91f697538b1f025459d57f4359baa20447e3c6ab1cfb7b97f3ab551d733a696')
    record=torch.load(ck,map_location='cpu',weights_only=True)
    assert record['epoch']==20
    r.seed_all(SEED)
    net,criterion,proof=m.build(a.G28/'deimv2',a.G28/'model.safetensors',hw=(w*9//16,w))
    state=record['ema']
    for key in ('detector.decoder.anchors','detector.decoder.valid_mask'):state[key]=net.state_dict()[key]
    net.load_state_dict(state,strict=True)
    net=net.cuda()
    opt=old.optimizer(net)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    event('init',full=full,ema=sha(ck),width=w,coco=proof['sha256'],anchors=proof['eval_anchors'],lr=PEAK)
    return net,ema,criterion.cuda().train(),opt
def transfer(xs):
    x=torch.stack([j[0] for j in xs]).cuda(non_blocking=True)
    labels=torch.from_numpy(np.concatenate([j[1] for j in xs]).astype('f')).cuda(non_blocking=True)
    y=[dict(labels=u[:,0].long(),boxes=u[:,1:].contiguous()) for u in labels.split([len(j[1]) for j in xs])]
    return x,y
def step(net,ema,loss,opt,rows,w,ep,stepnum,steps,smoke=False):
    count=tot=0;acc=0
    scale=(.2+.8*min(stepnum/24,1.))*(.25+.75*.5*(1+math.cos(math.pi*max(0.,stepnum/steps-1.)/3)))
    for g in opt.param_groups:g['lr']=PEAK[g['label']]*scale
    opt.zero_grad(set_to_none=True)
    for xs in rows:
        x,y=transfer(xs)
        if stepnum==1:assert torch.isfinite(x).all() and x.shape[1:]==(7,w*9//16,w)
        total=probe.forward(net,loss,x,y,20+ep)
        (total*(len(x)/16.)).backward()
        tot+=float(total.detach())*len(x)
        acc+=len(x);count+=sum(len(b['labels']) for b in y)
        del x,y,total
    assert acc==16 and math.isfinite(tot)
    if stepnum==1:
        g=[float(l.weight.grad.norm()) for l in (net.ir.residuals[0],net.depth.residuals[0])]
        assert min(g)>0 and np.isfinite(g).all()
        event('grad',aux=g)
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True)
    opt.step();old.update(ema,net,stepnum)
    return [tot/16,float(norm),count,scale]
def smoke(micro):
    lock=begin()
    t=time.time()
    model=setup(False,2048)
    probe.trainmode(model[0])
    train=[a.grab(n) for n in a.TR[:16]]
    data=[(inf.project((x,2048)),y) for x,y,_ in train]
    torch.cuda.reset_peak_memory_stats()
    for j in range(2):
        start=time.time()
        stats=step(*model,[data[i:i+micro] for i in range(0,16,micro)],2048,1,j+1,84,True)
        torch.cuda.synchronize()
        event('smoke',update=j+1,micro=micro,stats=stats,sec=round(time.time()-start,2),peak=round(torch.cuda.max_memory_allocated()/2**30,2),reserved=round(torch.cuda.max_memory_reserved()/2**30,2))
    event('ok',micro=micro,sec=round(time.time()-t,2))
if __name__=='__main__':smoke(int(sys.argv[1]))
