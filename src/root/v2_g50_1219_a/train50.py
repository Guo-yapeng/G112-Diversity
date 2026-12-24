"""Frozen-feature training on the 1333 v2 training scenes' images only.
Only the data loader reads labels. No validation selection in this script.
"""
from stem50 import (os,sys,time,math,json,sha,event,torch,np,r,a,F,D,OUT,Path,
                    start,dump,decode,SEED,hashlib)
from model50 import MODES,QueryFusion,corners,sizes
from scipy.optimize import linear_sum_assignment
import copy, argparse

NQ=96
EPOCHS=10
BATCH=32
SEEDS=[SEED,SEED+1,SEED+2]

def cache_read(tag,names,nq):
    meta=json.loads((OUT/(tag+'.json')).read_text())
    assert meta['shape']==[len(names),300] and meta['source']==sha(D/'stem50.py')
    assert meta['ema']==sha(a.G28/'B/ema_020.pt')
    chunks=[];seen=[]
    for file,digest,nb in meta['files']:
        path=OUT/file
        assert path.stat().st_size==nb and sha(path)==digest
        payload=torch.load(path,weights_only=True,map_location='cpu')
        seen.extend(payload['names'])
        d=payload['data']
        if nq<300:
            idx=d['logits'].amax(-1).argsort(1,descending=True)[:,:nq]
            d={k:v[torch.arange(len(v))[:,None],idx] for k,v in d.items()}
        chunks.append(d)
    assert names==seen and len(set(names))==len(names)
    event('read',split=tag,n=len(seen),q=nq,meta=sha(OUT/(tag+'.json')))
    return {k:torch.cat([c[k] for c in chunks]) for k in chunks[0]}

def read_labels(names,flip=False):
    assert set(names)<=set(a.TR)
    gt=[]
    for n in names:
        txt=(a.V/'labels'/Path(n).with_suffix('.txt')).read_text(encoding='utf-8-sig')
        y=np.fromstring(txt,sep=' ').reshape(-1,5)
        if flip:y[:,1]=1-y[:,1]
        gt.append(y)
    return gt

def supervision(d,gt):
    """One-to-one targets are fixed across runs for the frozen reference queries."""
    prob=d['logits'].sigmoid().numpy()
    bounds=corners(d['box']).clamp(0,1).numpy()
    labels=np.zeros_like(prob);boxes=np.zeros_like(bounds);quality=np.zeros(prob.shape[:2],np.float32)
    for j,g in enumerate(gt):
        c=g[:,0].astype(int);p=bounds[j][:,None]
        z=np.c_[g[:,1:3]-g[:,3:]*.5,g[:,1:3]+g[:,3:]*.5][None]
        inter=np.maximum(0,np.minimum(p[...,2:],z[...,2:])-np.maximum(p[...,:2],z[...,:2])).prod(2)
        ov=inter/((p[...,2:]-p[...,:2]).prod(2)+(z[...,2:]-z[...,:2]).prod(2)-inter).clip(1e-12)
        merit=(prob[j][:,c]+.002)**.6*ov**3
        m,n=linear_sum_assignment(-merit)
        keep=ov[m,n]>=.32;m=m[keep];n=n[keep]
        quality[j,m]=ov[m,n]
        labels[j,m,c[n]]=.12+.84*quality[j,m]**2
        boxes[j,m]=z[0,n]
    event('match',gt=sum(map(len,gt)),positives=int((quality>0).sum()),iou=float(quality[quality>0].mean()))
    return {k:torch.from_numpy(v) for k,v in dict(cls=labels,loc=boxes,iou=quality).items()}

def loss(d,y,p):
    q=y['iou'];t=y['cls'];prob=d['logits'].sigmoid()
    w=torch.where(t>0,.5+.5*t,.002+.85*prob.pow(1.5))
    c=F.binary_cross_entropy_with_logits(p['pred_logits'],t,reduction='none')
    cls=((c+.035*p['delta'].square())*w).sum()/w.sum().clamp_min(1)
    # Dimensionless, robust four-side regression, in units of the original predicted size.
    err=(corners(p['pred_boxes']).clamp(0,1)-y['loc'])/sizes(d['box']).repeat(1,1,2)
    box=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.018,reduction='none').mean(-1)
    w=q.square()*(q>=.40)
    loc=((box+.7*p['shift'].square().mean(-1))*w).sum()/w.sum().clamp_min(1)
    return cls+3.*loc,torch.stack((cls,loc)).detach()

def grab(d,k):return {u:t[k] for u,t in d.items()}
def gpu(d):return {k:v.cuda() for k,v in d.items()}
def classifier(full=False):
    path=(a.G29 if full else a.G28)/'B/ema_020.pt'
    source=torch.load(path,map_location='cpu',weights_only=True)
    return source['ema']['detector.decoder.dec_score_head.3.weight'].clone()

@torch.no_grad()
def checks(head,d,init=False):
    head.eval()
    p=head(d)
    for v in p.values():assert torch.isfinite(v).all()
    gate=p['gate'];torch.testing.assert_close(gate.sum(2),torch.ones_like(gate[:,:,0]))
    if head.mode!='split':assert torch.equal(gate[...,0],gate[...,1])
    if init:
        assert torch.equal(p['pred_boxes'],d['box']) and torch.equal(p['pred_logits'],d['logits'])
    empty={k:v.clone() for k,v in d.items()}
    empty['quality'][:,:,1:]=0;empty['profile'][:,:,:,1:]=0;empty['token'][:,:,1:]=0
    rgb=head(empty)
    assert torch.all(rgb['gate'][:,:,0]==1) and torch.all(rgb['gate'][:,:,1:]==0)
    inactive=head(d,cls_gain=0.,loc_gain=0.)
    assert torch.equal(inactive['pred_boxes'],d['box']) and torch.equal(inactive['pred_logits'],d['logits'])
    gap=float((gate[...,0]-gate[...,1]).abs().mean())
    if not init and head.mode=='split':assert gap>0
    event('checks',mode=head.mode,identity=True,at_init=init,missing_sensors=True,gate_gap=gap)

def run(mode,seed,weight,data,targets,folder,epochs):
    r.seed_all(seed)
    net=QueryFusion(weight,mode).cuda();shadow=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    demo=grab(data,slice(0,4));checks(net,demo,True)
    net.train();rng=np.random.default_rng(seed)
    n=len(data['box']);steps=math.ceil(n/BATCH)*epochs
    ordered=hashlib.sha256();tic=time.time();step=0
    for epoch in range(1,epochs+1):
        buf=[];order=rng.permutation(n);ordered.update(order.tobytes())
        for j in range(0,n,BATCH):
            step+=1;lr=.0015*min(step/20,1)*(.10+.90*.5*(1+math.cos(math.pi*step/steps)))
            opt.param_groups[0]['lr']=lr
            ids=torch.from_numpy(order[j:j+BATCH]).cuda()
            x=grab(data,ids);y=grab(targets,ids)
            opt.zero_grad(set_to_none=True)
            p=net(x);total,stat=loss(x,y,p);total.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.7,error_if_nonfinite=True)
            if step==4:
                grad={k:float(getattr(net,k)[-1].weight.grad.norm()) for k in ('router','cls','loc')}
                assert min(grad['cls'],grad['loc'])>0 and (grad['router']>0)==(mode!='fixed')
                event('grad',mode=mode,seed=seed,grad=grad)
            opt.step();buf.append(torch.cat((stat,norm.view(1))))
            with torch.no_grad():
                decay=min(.96,(1+step)/(10+step))
                torch._foreach_lerp_(list(shadow.parameters()),list(net.parameters()),1.-decay)
        stats=torch.stack(buf).mean(0).tolist()
        assert np.isfinite(stats).all()
        event('epoch',seed=seed,mode=mode,epoch=epoch,loss=stats[:2],norm=stats[2],sec=round(time.time()-tic,1))
    checks(shadow,demo)
    info=dict(seed=seed,mode=mode,order=ordered.hexdigest(),steps=step,train=n,epochs=epochs,queries=NQ,
              params=sum(p.numel() for p in net.parameters()),source={k:sha(D/k) for k in ('model50.py','train50.py','stem50.py')})
    file=folder/f'{mode}_{seed}.pt'
    digest=dump(file,dict(info=info,state=shadow.state_dict()))
    event('saved',info=info,artifact=digest)
    return info

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--experiment',default='primary')
    arg.add_argument('--smoke',action='store_true')
    arg.add_argument('--flip',action='store_true')
    args=arg.parse_args();lock=start()
    folder=D/('smoke' if args.smoke else args.experiment);folder.mkdir(exist_ok=False)
    assert not set(a.VAL)&set(a.TR) and len(a.TR)==1333
    ds=[];labels=[]
    for tag in (['train','flip'] if args.flip else ['train']):
        ds.append(cache_read(tag,a.TR,NQ))
        labels.extend(read_labels(a.TR,tag=='flip'))
    data={k:torch.cat([d[k] for d in ds]) for k in ds[0]};del ds
    assert sum(map(len,labels))==9910*(1+int(args.flip))
    if args.smoke:data=grab(data,slice(0,160));labels=labels[:160]
    targets=gpu(supervision(data,labels));data=gpu(data);weight=classifier()
    results=[]
    for seed in (SEEDS[:1] if args.smoke else SEEDS):
        rows=[run(mode,seed,weight,data,targets,folder,1 if args.smoke else EPOCHS) for mode in MODES]
        assert len(set((j['order'],j['steps'],j['params']) for j in rows))==1
        results+=rows
    with (folder/'receipt.json').open('x') as f:json.dump(results,f,indent=2)
    event('done',trials=len(results),GB=round(torch.cuda.max_memory_allocated()/2**30,2))

if __name__=='__main__':main()
