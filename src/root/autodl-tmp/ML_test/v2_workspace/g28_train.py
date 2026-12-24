"""Standalone G28-B. Short stop on a fixed 24-epoch schedule, Fold 0 only."""
import copy
import fcntl
import gzip
import math
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

import dual_validate as dv
import g28_model as m
import g28_probe as p
import s2_fast_io as io
import v2_entry as v
import v2_run as r
from v2_batches import ViewOrder
from v2_entry import require
from v2_validate import decode
from s2_views import TrainingViews

O, SEED, HW, GIB = p.O, p.SEED, p.HW, p.GIB
RUN=O/'B'
RAM='64ef946df6ccb10060e4a0f1465822be5f191d5c00a9f1e59e4a6858f15a6fa2'
MICRO=8
ACC=16//MICRO
PER=84
PEAK={'dinov3':5e-6,'detector':1.5e-4,'sensors':3e-4}
SOURCES=['g28_train.py','g28_probe.py','g28_model.py','s2_views.py','s2_fast_io.py',
         'v2_entry.py','v2_batches.py','v2_run.py','v2_validate.py','dual_validate.py','v2_metrics.py']

def free():
    size=shutil.disk_usage(O).free/GIB
    require(size>3.,'Stop before disk pressure')
    return round(size,3)

def lr_scale(step):
    if step<=PER:
        return .05+.95*step/PER
    t=max(0.,(step-12*PER)/(12*PER))
    return .05+.95*.5*(1+math.cos(math.pi*t))

def optimizer(net):
    bb={id(q) for q in net.backbone_parameters()}
    groups={}
    for name,q in net.named_parameters():
        if not q.requires_grad:
            continue
        label='dinov3' if id(q) in bb else ('detector' if name.startswith('detector.') else 'sensors')
        decay=0. if q.ndim<=1 or name.endswith('bias') or 'norm' in name else 1e-4
        group=groups.setdefault((label,decay),dict(label=label,params=[],names=[],weight_decay=decay,lr=PEAK[label]))
        group['params'].append(q)
        group['names'].append(name)
    require(set(k[0] for k in groups)==set(PEAK),'Missing trainable modules')
    return torch.optim.AdamW(list(groups.values()),betas=(.9,.999),fused=True)

@torch.no_grad()
def update(ema,net,step):
    # All BN statistics are fixed. Registered buffers include infinite sentinel anchors.
    factor=1.-.999*(1.-math.exp(-step/300))
    pairs=[(q,w) for q,w in zip(ema.parameters(),net.parameters(),strict=True) if w.requires_grad]
    torch._foreach_lerp_([q for q,w in pairs],[w for q,w in pairs],factor)

def load_plan(base,held,resume):
    smoke=r.read(O/f'probe{MICRO}'/'smoke.json')
    sources={s:v.sha(v.HERE/s) for s in SOURCES}
    require(smoke['model']==sources['g28_model.py'] and smoke['code']==sources['g28_probe.py']
            and smoke['proof']['sha256']==m.COCO_SHA256 and smoke['input_hash']==v.INPUT_HASH
            and smoke['micro']==MICRO and max(smoke['initial_rgb_max_abs'].values())==0,'Preflight drift')
    roster=r.read(p.S03/'roster.json')
    require(base.names==roster['train'] and held.data.names==roster['val'],'Fold 0 drift')
    groups=lambda ds:{ds.info[n]['scene_group'] for n in ds.names}
    require(not groups(base)&groups(held.data) and not set(base.names)&set(held.data.names),'Overlap')
    require(all(set(pool)<=set(base.names) for pool in base.templates.values()),'Mask crossover')
    order=ViewOrder(base,SEED,True)
    expected={}
    for ep in range(1,25):
        stats=order.reset(ep)
        require(stats==r.read(p.S03/f'epoch_{ep:03d}.json')['sampling'] and stats['samples']==1344,'Sample drift')
        expected[str(ep)]=stats
    cfg=dict(run='G28-B',data=v.INPUT_HASH,raw=v.SOURCE_HASH,fold=0,n_train=1333,n_val=667,
             train_scenes=len(groups(base)),val_scenes=len(groups(held.data)),roster=r.identity(roster),
             channels=list(v.CHANNELS),ram=RAM,code=sources,official_commit=p.CODE,archive=p.TAR,
             init='Intellindust/DEIMv2_DINOv3_L_COCO',revision=p.REV,coco_sha=m.COCO_SHA256,
             hw=list(HW),train='BF16 forward FP32 loss, fixed BN stats',eval='FP32 TF32 off, single view top100',
             seed=SEED,balanced=True,degrade=False,sampling=expected,micro=MICRO,accumulate=ACC,
             effective_batch=16,steps_per_epoch=PER,epochs=24,initial_stop=12,eval_every=4,optimizer='AdamW fused',
             peak_lr=PEAK,clip=.1,weight_decay=1e-4,warmup_steps=84,flat_through=12,cosine_floor=.05,
             ema='0.999*(1-exp(-step/300))',selection='max official map, tie earlier',torch=str(torch.__version__),
             device=torch.cuda.get_device_name(),protocol=dv.PROTOCOL)
    if resume:
        require(r.read(RUN/'plan.json')==cfg,'Config mismatch')
    else:
        r.dump(RUN/'plan.json',cfg)
        r.dump(RUN/'roster.json',roster)
    return cfg,order

def snapshot(cfg,net,ema,opt,ep,step,scores):
    free()
    rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate())
    state=np.random.get_state()
    rng['numpy']=(state[0],state[1].tolist(),*state[2:])
    state=dict(epoch=ep,step=step,plan=r.identity(cfg),net=net.state_dict(),ema=ema.state_dict(),
               optimizer=opt.state_dict(),rng=rng,scores=scores)
    path=RUN/'last.pt'
    r.write_atomic(path,lambda f:torch.save(state,f))
    digest=v.sha(path)
    if ep in (12,24):
        link=RUN/f'full_{ep:03d}.pt'
        if not link.exists():
            os.link(path,link)
        require(v.sha(link)==digest,'Protected checkpoint mismatch')
    r.dump(RUN/'last.json',dict(epoch=ep,step=step,sha256=digest,plan=r.identity(cfg)))
    return digest

def restore(cfg,net,ema,opt):
    receipt=r.read(RUN/'last.json')
    path=RUN/'last.pt'
    require(v.sha(path)==receipt['sha256'] and receipt['plan']==r.identity(cfg),'Unsafe checkpoint')
    state=torch.load(path,map_location='cpu',weights_only=True)
    require(state['plan']==receipt['plan'] and state['epoch']==receipt['epoch']
            and state['step']==receipt['epoch']*PER,'Invalid state')
    require([g['names'] for g in opt.param_groups]==[g['names'] for g in state['optimizer']['param_groups']],
            'Optimizer layout changed')
    net.load_state_dict(state['net'],strict=True)
    ema.load_state_dict(state['ema'],strict=True)
    opt.load_state_dict(state['optimizer'])
    rng=state['rng']
    torch.set_rng_state(rng['cpu'])
    torch.cuda.set_rng_state(rng['cuda'])
    random.setstate(rng['python'])
    alg,arr,*rest=rng['numpy']
    np.random.set_state((alg,np.asarray(arr,dtype=np.uint32),*rest))
    return state['epoch']+1,state['step'],state['scores']

@torch.no_grad()
def evaluate(ema,valid,ep,cfg):
    start=time.monotonic()
    r.event(RUN,'validating',epoch=ep)
    rows=[]
    ema.eval()
    for x,_,meta in valid:
        pred=decode(ema(x.cuda(non_blocking=True)))
        require(len(pred)==len(meta) and all(len(t)==100 for t in pred),'Broken top100')
        rows.extend(dict(name=item['name'],pred=out) for item,out in zip(meta,pred))
    scores=dv.score_predictions(rows,0)
    other=scores['dual']['v2']
    require((scores['images'],scores['gt'],other['gt'],scores['pred'])==(667,4608,4588,66700),'Wrong label counts')
    name=RUN/f'val_{ep:03d}.json.gz'
    r.write_atomic(name,lambda f:f.write(gzip.compress(r.encode(rows).encode(),compresslevel=2,mtime=0)))
    r.dump(RUN/f'dual_{ep:03d}.json',scores)
    ck=RUN/f'ema_{ep:03d}.pt'
    r.write_atomic(ck,lambda f:torch.save(dict(epoch=ep,plan=r.identity(cfg),ema=ema.state_dict()),f))
    report=dict(epoch=ep,official=scores['map'],v2=other['map'],ap75=scores['ap75'],v2_ap75=other['ap75'],
                seconds=round(time.monotonic()-start,2),ema_sha256=v.sha(ck),file=name.name,
                predictions_sha256=v.sha(name),digest=scores['dual']['predictions_sha256'])
    r.event(RUN,'dual',**report)
    return report

def fit(base,held,store,order,cfg,stop,resume):
    held.data=store.apply(held.data)
    train=TrainingViews(store.apply(base),SEED,HW)
    loader=io.load(train,MICRO,6,SEED,order,prefetch=1)
    valid=io.load(held,2,3,SEED,prefetch=2)
    r.seed_all(SEED)
    net,crit,proof=m.build(O/'deimv2',O/'model.safetensors',HW)
    proof['initial_parameters']=r.parameter_digest(net)
    if resume:
        require(r.read(RUN/'transfer.json')==proof,'Transfer mismatch')
    else:
        r.dump(RUN/'transfer.json',proof)
    net.cuda()
    crit.cuda().train()
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=optimizer(net)
    start,step,scores=restore(cfg,net,ema,opt) if resume else (1,0,[])
    require(start<=stop,'No new epochs requested')
    r.event(RUN,'ready',start=start,stop=stop,seed=SEED,plan=r.identity(cfg),init=proof['initial_parameters'],
            layers=proof['loaded_tensors'],micro=MICRO,accumulate=ACC,device=cfg['device'],free_gib=free())
    for ep in range(start,stop+1):
        wall=time.monotonic()
        sampling=order.reset(ep)
        require(sampling==cfg['sampling'][str(ep)],'Order drift')
        p.trainmode(net)
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        losses=[]
        norms=[]
        samples=boxes=0
        for i,batch in enumerate(loader,1):
            x,y,_=p.to_gpu(batch)
            require(len(x)==MICRO,'Short batch')
            loss=p.forward(net,crit,x,y,ep)
            (loss/ACC).backward()
            value=loss.detach().item()
            require(math.isfinite(value),'Invalid loss')
            losses.append(value)
            samples+=len(x)
            boxes+=sum(len(item['labels']) for item in y)
            if i%ACC:
                continue
            step+=1
            factor=lr_scale(step)
            for group in opt.param_groups:
                group['lr']=PEAK[group['label']]*factor
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            update(ema,net,step)
            norms.append(float(norm))
            if len(norms) in (1,5,20,40,60,80,84):
                r.event(RUN,'training',epoch=ep,step=step,epoch_step=len(norms),samples=samples,
                        elapsed=round(time.monotonic()-wall,2),loss=round(sum(losses)/len(losses),5),
                        lr=PEAK['detector']*factor,grad=round(norms[-1],3),
                        peak=round(torch.cuda.max_memory_allocated()/GIB,3))
        require(step==ep*PER and samples==1344 and len(norms)==PER,'Budget drift')
        seconds=time.monotonic()-wall
        record=dict(epoch=ep,step=step,samples=samples,boxes=boxes,seconds=round(seconds,3),
                    images_sec=samples/seconds,loss=sum(losses)/len(losses),grad=sum(norms)/len(norms),
                    lr={k:x*factor for k,x in PEAK.items()},sampling=sampling,peak=torch.cuda.max_memory_allocated()/GIB)
        if ep%4==0:
            result=evaluate(ema,valid,ep,cfg)
            scores.append(result)
            record['dual']=result
        record['last_sha256']=snapshot(cfg,net,ema,opt,ep,step,scores)
        record['finished']=r.now()
        record['wall_seconds']=round(time.monotonic()-wall,3)
        r.dump(RUN/f'epoch_{ep:03d}.json',record)
        r.event(RUN,'saved',epoch=ep,step=step,seconds=record['wall_seconds'],loss=record['loss'],
                free_gib=free(),sha256=record['last_sha256'])
    best=max(scores,key=lambda s:s['official'])
    require(len(scores)==stop//4,'Missing evaluations')
    for result in scores:
        require(v.sha(RUN/result['file'])==result['predictions_sha256']
                and v.sha(RUN/f"ema_{result['epoch']:03d}.pt")==result['ema_sha256'],'Artifact changed')
    summary=dict(finished=r.now(),plan=r.identity(cfg),epoch=stop,step=step,best_epoch=best['epoch'],
                 best_sha256=best['ema_sha256'],scores=scores,full=record['last_sha256'])
    r.dump(RUN/f'summary_{stop:03d}.json',summary)
    r.dump(RUN/'summary.json',summary)
    r.event(RUN,'complete',epoch=stop,best_epoch=best['epoch'],official=best['official'],v2=best['v2'])

def main():
    resume='--resume' in sys.argv
    stop=int(sys.argv[1])
    require(stop in (12,24) and (stop==12 or resume),'Start at 12')
    require(not resume or (RUN/'last.json').is_file(),'No G28 resume checkpoint')
    RUN.mkdir(mode=0o700,exist_ok=resume)
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r.event(RUN,'setup',pid=os.getpid(),stop=stop,resume=resume,free_gib=free())
        try:
            p.initialize()
            base=v.prepared(0,'train')
            held=v.V2Dataset(0,'val',width=HW[1])
            cfg,order=load_plan(base,held,resume)
            r.event(RUN,'verified',fold=0,train=len(base),val=len(held),samples=1344)
            store=io.SessionViews(base,held.data,threads=6)
            try:
                require(store.digest==RAM,'Fresh v2 tensors drifted')
                r.dump(RUN/'memory.json',store.info)
                fit(base,held,store,order,cfg,stop,resume)
            finally:
                store.close()
        except BaseException as exc:
            r.event(RUN,'failed',error=repr(exc))
            traceback.print_exc()
            raise
if __name__=='__main__':
    main()
