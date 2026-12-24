"""G43 DEIMv2 zoom specialist plus a region-level multi-label classifier."""
from data43 import *
import copy,torch
from torch import nn
from torch.nn import functional as F
import g28_model as model
import g28_train as old
import g28_probe as p
import v2_run as r
import v2_entry as v
LR={'dinov3':2e-6,'detector':6e-5,'sensors':1.3e-4,'presence':.001}
MICRO=16
EPOCHS=5
def setup(full):
    r.seed_all(43)
    source=(G29 if full else G28)/'B'
    ck=source/'ema_020.pt'
    stats=json.loads((source/'epoch_020.json').read_text())
    assert sha(ck)==(stats['ema']['sha256'] if full else stats['dual']['ema_sha256'])
    rec=torch.load(ck,map_location='cpu',weights_only=True)
    assert rec['epoch']==20
    state=rec['ema']
    net,loss,proof=model.build(G28/'deimv2',G28/'model.safetensors',hw=(H,B))
    for k,t in net.state_dict().items():
        if k in ('detector.decoder.anchors','detector.decoder.valid_mask'):state[k]=t
    net.load_state_dict(state,strict=True)
    net=net.cuda()
    opt=old.optimizer(net)
    net.presence=nn.Sequential(nn.LayerNorm(224*4),nn.Linear(224*4,256),nn.GELU(),
                               nn.Dropout(.18),nn.Linear(256,12)).cuda()
    opt.add_param_group(dict(params=list(net.presence.parameters()),label='presence',lr=LR['presence'],weight_decay=1e-4))
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    event('init',full=full,ema20=sha(ck),official=proof['sha256'],anchors=proof['eval_anchors'],
          sizes=[H,B],lr=LR,micro=MICRO,epochs=EPOCHS,seed=43,code=sha(__file__),v2=v.INPUT_HASH)
    return net,ema,loss.cuda().train(),opt
def predict(net,x,y=None):
    rgb=net.detector.backbone(net._rgb(x))
    ir=net.ir(x[:,3:4],x[:,5:6],rgb)
    depth=net.depth(x[:,4:5],x[:,6:7],rgb)
    feat=net.detector.encoder([a+b+c for a,b,c in zip(rgb,ir,depth)])
    parts=[]
    for z in feat[-2:]:
        parts.extend([z.mean((2,3)),z.amax((2,3))])
    return net.detector.decoder(feat,y),net.presence(torch.cat(parts,1))
def fit(bank,full,start):
    tag='full' if full else 'fold'
    names=ALL if full else TR
    assert not (set(names)&set(VAL)) or full
    net,ema,loss,opt=setup(full)
    # Keep each full roster, supplement the last batch deterministically.
    steps=math.ceil(len(names)/MICRO)
    step=0
    weight=torch.tensor([1,1,1,1,2,1,1,1,2,2,1,1],device='cuda')
    pos=torch.tensor([1.5,4,1.5,3,3,3,2.5,4,3,4,4,4],device='cuda')
    for ep in range(1,EPOCHS+1):
        mark=time.time()
        rng=np.random.default_rng([43,ep])
        ns=list(rng.permutation(names))
        ns+=ns[:steps*MICRO-len(ns)]
        assert set(ns)==set(names)
        p.trainmode(net)
        torch.cuda.reset_peak_memory_stats()
        history=[]
        with ThreadPoolExecutor(6) as pool:
            def submit(i):
                return [pool.submit(train_sample,(bank,n,[43,ep,i,j])) for j,n in enumerate(ns[i*MICRO:(i+1)*MICRO])]
            batch=submit(0)
            for i in range(steps):
                if time.time()>start+6800:raise TimeoutError()
                rows=[item.result() for item in batch]
                if i+1<steps:batch=submit(i+1)
                x=torch.from_numpy(np.stack([a[0] for a in rows])).cuda()
                assert (i>0 or torch.isfinite(x).all()) and len(x)==MICRO
                counts=[len(a) for _,a,_ in rows]
                all_y=torch.from_numpy(np.concatenate([a for _,a,_ in rows]).astype('f')).cuda()
                y=[dict(boxes=a[:,1:].contiguous(),labels=a[:,0].long()) for a in all_y.split(counts)]
                target=np.zeros((MICRO,12),dtype='f')
                for j,(_,a,_) in enumerate(rows):target[j,a[:,0].astype(int)]=1
                target=torch.from_numpy(target).cuda()
                step+=1
                scale=(.15+.85*min(1,step/32))*(.2+.8*.5*(1+math.cos(math.pi*max(0,(step/steps-1)/(EPOCHS-1)))))
                for g in opt.param_groups:g['lr']=LR[g['label']]*scale
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out,z=predict(net,x,y)
                det=model.loss(loss,out,y,20+ep-1)
                aux=F.binary_cross_entropy_with_logits(z.float(),target,weight=weight,pos_weight=pos)
                total=det+.80*aux
                total.backward()
                if step==1:
                    branches=[net.ir.residuals[0],net.depth.residuals[0],net.presence[-1]]
                    grads=[float(a.weight.grad.norm()) for a in branches]
                    assert min(grads)>0 and np.isfinite(grads).all()
                    event('smoke',tag=tag,grads=grads)
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True)
                opt.step()
                old.update(ema,net,step)
                history.append([float(det.detach()),float(aux.detach()),float(norm),sum(r[2] for r in rows),sum(counts)])
                if i in (0,9,39,79,steps-1):
                    event('step',tag=tag,epoch=ep,step=i+1,total=steps,seconds=round(time.time()-mark,2),
                          means=np.mean(history,axis=0).round(4).tolist(),peakGiB=round(torch.cuda.max_memory_allocated()/2**30,3))
                del out,z,det,aux,total
        if ep in (2,EPOCHS):
            assert shutil.disk_usage(D).free>2*2**30
            path=D/f'{tag}_e{ep}.pt'
            with path.open('xb') as f:torch.save(dict(epoch=ep,step=step,ema=ema.state_dict(),full=full),f)
            event('saved',path=path.name,sha=sha(path))
        if ep==EPOCHS:
            from views43 import infer
            if full:
                del net,opt,loss
                torch.cuda.empty_cache()
                bank.update(load(TEST))
            infer(bank,ema,TEST if full else VAL,tag,ep,start)
def train(bank,start):
    r.environment(43)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    fit(bank,False,start)
    event('pilot_done')
    while not (D/'allow_full').is_file():
        if time.time()>start+4200 or (D/'stop').exists():return
        time.sleep(1)
    torch.cuda.empty_cache()
    fit(bank,True,start)
    event('complete',seconds=round(time.time()-start,1))

