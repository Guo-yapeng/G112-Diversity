"""G29 full v2 training. Keep the DEIMv2 recipe and use a fixed epoch, with no holdout selection."""
import copy
import fcntl
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

import full_io as io
import full_sampler as fs
import g28_model as model
import g28_probe as p
import g28_train as recipe
import v2_entry as v
import v2_run as r
from s2_views import train_view
from v2_entry import require

O=Path(os.environ['G29']).resolve(strict=True)
RUN=O/'B'
SEED=42
MICRO=8
ACC=2
N=2000
PER=N//(MICRO*ACC)
EPOCHS=24
STOP=20
KEEP=(12,16,20,24)
RAM='f34dcab25bc2291f4a66715f73a4be7f99f27ffc266ee6afe33384b37c050bd0'
ORDERS='7189c7bdf69f3958c3e0016223d219f7020f7f36ecd366496a0ac849e1a3a727'
INITIAL='dd94887db410d8672356c668f2c0c16b3d8ae7c104029b9e84ba8f9a8eb2a4cf'
SOURCES=recipe.SOURCES+['full_io.py','full_sampler.py','g29_train.py',
                       'train_prep/dataset.py','train_prep/modalities.py']

def free():
    size=shutil.disk_usage(O).free/p.GIB
    require(size>3,'Insufficient space for safe checkpoint')
    return round(size,3)

def lr_scale(step):
    require(1<=step<=PER*EPOCHS,'Step outside original schedule')
    if step<=PER:
        return .05+.95*step/PER
    t=max(0.,(step-12*PER)/(12*PER))
    return .05+.95*.5*(1+math.cos(math.pi*t))

def inputs():
    p.initialize()
    require(O!=p.O and fs.N==N and fs.SEED==SEED and PER==125 and p.HW==(864,1536),'Experiment layout')
    require(v.sha(p.O/'model.safetensors')==model.COCO_SHA256,'Wrong pretraining source')
    require(v.sha(O/'orders.json')==ORDERS,'Unexpected full sampler preflight')
    require(all(abs(lr_scale(i*PER)-recipe.lr_scale(i*recipe.PER))<1e-12 for i in range(1,25)),
            'G28 schedule drift')
    base=v.prepared(0,'full')
    groups=fs.roster(base)
    plan=fs.orders(base)['F01']
    orders={i:plan[i] for i in range(1,EPOCHS+1)}
    stats={str(i):item[1] for i,item in orders.items()}
    require(stats==r.read(O/'orders.json') and stats['20']['covered']==N,'Wrong orders')
    roster=dict(split='full',names=base.names,groups=groups,labels='processed_data/v2/labels')
    cfg=dict(run='G29',seed=SEED,split='full',n_train=N,n_val=0,scenes=len(set(groups)),boxes=14498,
             data=v.INPUT_HASH,raw=v.SOURCE_HASH,ram=RAM,channels=list(v.CHANNELS),roster=r.identity(roster),
             code={name:v.sha(v.HERE/name) for name in SOURCES},sampling=stats,balanced=True,
             init='Intellindust/DEIMv2_DINOv3_L_COCO',revision=p.REV,coco_sha=model.COCO_SHA256,
             official_commit=p.CODE,archive=p.TAR,initial_parameters=INITIAL,hw=list(p.HW),
             train='BF16 forward, FP32 loss, fixed BN stats, no TF32',optimizer='AdamW fused',
             peak_lr=recipe.PEAK,weight_decay=1e-4,clip=.1,warmup_steps=PER,flat_through=12,
             cosine_floor=.05,ema='0.999*(1-exp(-step/300))',micro=MICRO,accumulate=ACC,
             effective_batch=MICRO*ACC,samples_per_epoch=N,steps_per_epoch=PER,epochs=EPOCHS,
             initial_stop=STOP,ema_epochs=list(KEEP),selection='Precommitted EMA 20, no validation or score selection',
             device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    return base,fs.FullOrder(base,orders),roster,cfg

def initialize():
    # No detection weights from a previous competition run enter this path.
    r.seed_all(SEED)
    net,crit,proof=model.build(p.O/'deimv2',p.O/'model.safetensors',p.HW)
    proof['initial_parameters']=r.parameter_digest(net)
    require(proof['initial_parameters']==INITIAL and proof['sha256']==model.COCO_SHA256
            and proof['loaded_tensors']==796 and proof['eval_anchors']==27216,'Official transfer mismatch')
    net.cuda()
    crit.cuda().train()
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=recipe.optimizer(net)
    require(not opt.state,'Unexpected optimizer state')
    return (net,crit,ema,opt),proof

def optimize(net,ema,opt,step):
    f=lr_scale(step)
    for group in opt.param_groups:
        group['lr']=recipe.PEAK[group['label']]*f
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    recipe.update(ema,net,step)
    return float(norm)

def rng():
    alg,state,*tail=np.random.get_state()
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),
                numpy=(alg,state.tolist(),*tail))

def payload(cfg,parts,epoch,step,saved,covered,loader):
    net,crit,ema,opt=parts
    return dict(epoch=epoch,step=step,plan=r.identity(cfg),net=net.state_dict(),ema=ema.state_dict(),
                criterion=crit.state_dict(),optimizer=opt.state_dict(),rng=rng(),saved=saved,
                covered=sorted(covered),loader=loader.get_state(),accumulation_pending=0,
                schedule=dict(epochs=EPOCHS,steps_per_epoch=PER,next_scale=lr_scale(step+1) if step<PER*EPOCHS else None))

def restore(cfg,parts,source,receipt,loader):
    require(v.sha(source)==receipt['sha256'] and receipt['plan']==r.identity(cfg),'Wrong G29 checkpoint')
    state=torch.load(source,map_location='cpu',weights_only=True)
    epoch=state['epoch']
    step=state['step']
    require(state['plan']==receipt['plan'] and epoch==receipt['epoch'] and step==receipt['step']
            and state['accumulation_pending']==0 and state['schedule']['steps_per_epoch']==PER
            and state['schedule']['next_scale']==(lr_scale(step+1) if step<PER*EPOCHS else None),'Restore receipt mismatch')
    net,crit,ema,opt=parts
    require([g['names'] for g in opt.param_groups]==[g['names'] for g in state['optimizer']['param_groups']],
            'Optimizer layout changed')
    net.load_state_dict(state['net'],strict=True)
    crit.load_state_dict(state['criterion'],strict=True)
    ema.load_state_dict(state['ema'],strict=True)
    opt.load_state_dict(state['optimizer'])
    rnd=state['rng']
    torch.set_rng_state(rnd['cpu'])
    torch.cuda.set_rng_state(rnd['cuda'])
    random.setstate(rnd['python'])
    alg,arr,*tail=rnd['numpy']
    np.random.set_state((alg,np.asarray(arr,dtype=np.uint32),*tail))
    loader.set_state(state['loader'])
    return epoch,step,state['saved'],set(state['covered'])

def save(cfg,parts,epoch,step,saved,covered,loader):
    free()
    ema=parts[2]
    if epoch in KEEP:
        ck=RUN/f'ema_{epoch:03d}.pt'
        r.write_atomic(ck,lambda f:torch.save(dict(epoch=epoch,step=step,plan=r.identity(cfg),ema=ema.state_dict()),f))
        saved.append(dict(epoch=epoch,step=step,file=ck.name,sha256=v.sha(ck)))
    state=payload(cfg,parts,epoch,step,saved,covered,loader)
    path=RUN/'last.pt'
    r.write_atomic(path,lambda f:torch.save(state,f))
    receipt=dict(epoch=epoch,step=step,plan=state['plan'],sha256=v.sha(path))
    r.dump(RUN/'last.json',receipt)
    if epoch in (STOP,EPOCHS):
        protected=RUN/f'full_{epoch:03d}.pt'
        if not protected.exists():
            os.link(path,protected)
        require(protected.samefile(path) and v.sha(protected)==receipt['sha256'],'Invalid protected snapshot')
        r.dump(RUN/f'full_{epoch:03d}.json',receipt)
    return receipt

def probe(base,order,cfg):
    parts,proof=initialize()
    net,crit,ema,opt=parts
    order.reset(1)
    losses=[]
    gradients=[]
    hashes=[]
    net.eval()
    for index in range(ACC):
        keys=order.keys[index*MICRO:(index+1)*MICRO]
        x,y,meta=p.to_gpu(v.collate([train_view(base,*key,SEED,p.HW) for key in keys]))
        hashes.extend(it['name'] for it in meta)
        if index==0:
            with torch.no_grad():
                origin=net.rgb_only(x[:2])
                actual=net(x[:2])
                diff={k:float((origin[k]-actual[k]).abs().max()) for k in ('pred_boxes','pred_logits')}
                require(max(diff.values())==0 and all(len(d)==100 for d in p.decode(actual)),'RGB equivalence')
            p.trainmode(net)
            opt.zero_grad(set_to_none=True)
        loss=p.forward(net,crit,x,y,1)
        losses.append(float(loss.detach()))
        (loss/ACC).backward()
    for arm in (net.ir,net.depth):
        gradients.extend(float(layer.weight.grad.norm()) for layer in arm.residuals)
    require(all(math.isfinite(x) and x>0 for x in gradients),'No sensor gradient')
    norm=optimize(net,ema,opt,1)
    def infer():
        with torch.inference_mode():
            return r.identity(p.decode(ema(x[:2])))
    first=infer()
    generator=torch.Generator().manual_seed(SEED)
    with tempfile.TemporaryDirectory(dir=O) as tmp:
        ck=Path(tmp)/'probe.pt'
        state=payload(cfg,parts,0,1,[],set(hashes),generator)
        r.write_atomic(ck,lambda f:torch.save(state,f))
        del state
        receipt=dict(epoch=0,step=1,plan=r.identity(cfg),sha256=v.sha(ck))
        cuda_token=torch.rand(6,device='cuda')
        cpu_token=torch.rand(6)
        loader_token=torch.rand(6,generator=generator)
        opt.state.clear()
        with torch.no_grad():
            next(q for q in net.parameters() if q.requires_grad).zero_()
            next(ema.parameters()).zero_()
        epoch,step,saved,seen=restore(cfg,parts,ck,receipt,generator)
        require((epoch,step,saved,seen)==(0,1,[],set(hashes)) and len(opt.state)>0,'Probe restore')
        require(torch.equal(cuda_token,torch.rand(6,device='cuda')) and torch.equal(cpu_token,torch.rand(6))
                and torch.equal(loader_token,torch.rand(6,generator=generator)) and first==infer(),'RNG / EMA replay')
    result=dict(done=r.now(),probe=True,plan=r.identity(cfg),proof=proof,losses=losses,gradients=gradients,norm=norm,
                initial_rgb_diff=diff,first_batch=r.identity(hashes),ema_predictions=first,optimizer_entries=len(opt.state),
                restore=True,peak=torch.cuda.max_memory_allocated()/p.GIB)
    r.dump(O/'probe.json',result)
    print('G29_PROBE_OK',result['initial_rgb_diff'],result['norm'],result['peak'],flush=True)

def train(base,order,cfg,store,resume,stop):
    dataset=io.FullViews(base,store)
    loader=io.load(dataset,MICRO,6,SEED,order,prefetch=1)
    parts,proof=initialize()
    net,crit,ema,opt=parts
    probe_receipt=r.read(O/'probe.json')
    require(proof==probe_receipt['proof'] and probe_receipt['restore'] and
            probe_receipt['plan']==r.identity(cfg),'Probe drift')
    if not resume:
        r.dump(RUN/'transfer.json',proof)
        epoch,step,saved,covered=0,0,[],set()
    else:
        require(proof==r.read(RUN/'transfer.json'),'Initialization changed')
        epoch,step,saved,covered=restore(cfg,parts,RUN/'last.pt',r.read(RUN/'last.json'),loader.generator)
        require(step==epoch*PER and epoch<stop and len(covered)==cfg['sampling'][str(epoch)]['covered'],'Invalid resume')
        require([item['epoch'] for item in saved]==[ep for ep in KEEP if ep<=epoch],'EMA history')
    r.event(RUN,'ready',start=epoch+1,stop=stop,step=step,plan=r.identity(cfg),init=proof['initial_parameters'],
            official=proof['sha256'],train=len(dataset),micro=MICRO,accumulate=ACC,device=cfg['device'],free_gib=free())
    for ep in range(epoch+1,stop+1):
        wall=time.monotonic()
        sampling=order.reset(ep)
        require(sampling==cfg['sampling'][str(ep)] and len(loader)==PER*ACC,'Order drift')
        p.trainmode(net)
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        losses=[]
        norms=[]
        names=[]
        boxes=0
        expected=[base.names[i] for i,_,_ in order.keys]
        for i,batch in enumerate(loader,1):
            x,y,meta=p.to_gpu(batch)
            actual=[item['name'] for item in meta]
            require(len(actual)==MICRO and actual==expected[(i-1)*MICRO:i*MICRO],'Unexpected image')
            names.extend(actual)
            covered.update(actual)
            boxes+=sum(len(item['labels']) for item in y)
            loss=p.forward(net,crit,x,y,ep)
            (loss/ACC).backward()
            value=loss.detach().item()
            require(math.isfinite(value),'Invalid loss')
            losses.append(value)
            if i%ACC:
                continue
            step+=1
            norms.append(optimize(net,ema,opt,step))
            if step==1:
                require(r.identity(names)==probe_receipt['first_batch'],'Probe roster mismatch')
                r.event(RUN,'first_batch',epoch=ep,losses=losses,probe_losses=probe_receipt['losses'],
                        absolute_loss_difference=max(abs(a-b) for a,b in zip(losses,probe_receipt['losses'],strict=True)))
            if len(norms) in (1,5,25,50,75,100,125):
                r.event(RUN,'training',epoch=ep,step=step,epoch_step=len(norms),samples=len(names),covered=len(covered),
                        elapsed=round(time.monotonic()-wall,2),loss=round(sum(losses)/len(losses),6),
                        lr=recipe.PEAK['detector']*lr_scale(step),grad=round(norms[-1],4),
                        peak=round(torch.cuda.max_memory_allocated()/p.GIB,3))
        require(step==ep*PER and names==expected and len(norms)==PER and len(names)==N,'Budget drift')
        require(len(set(names))==sampling['unique'] and len(covered)==sampling['covered'],'Inconsistent coverage')
        seconds=time.monotonic()-wall
        receipt=save(cfg,parts,ep,step,saved,covered,loader.generator)
        record=dict(epoch=ep,step=step,samples=len(names),boxes=boxes,seconds=round(seconds,3),actual_order=r.identity(names),
                    images_sec=len(names)/seconds,loss=sum(losses)/len(losses),grad=sum(norms)/len(norms),
                    lr={k:x*lr_scale(step) for k,x in recipe.PEAK.items()},sampling=sampling,
                    peak=torch.cuda.max_memory_allocated()/p.GIB,last_sha256=receipt['sha256'],covered=len(covered),
                    finished=r.now(),wall_seconds=round(time.monotonic()-wall,3))
        if ep in KEEP:
            record['ema']=saved[-1]
        r.dump(RUN/f'epoch_{ep:03d}.json',record)
        r.event(RUN,'saved',epoch=ep,step=step,seconds=record['wall_seconds'],loss=record['loss'],covered=len(covered),
                free_gib=free(),sha256=receipt['sha256'])
    require(covered==set(base.names) and step==stop*PER and [s['epoch'] for s in saved]==[i for i in KEEP if i<=stop],
            'Incomplete G29 run')
    for s in saved:
        require(v.sha(RUN/s['file'])==s['sha256'],'EMA digest mismatch')
    chosen=next(s for s in saved if s['epoch']==STOP)
    summary=dict(finished=r.now(),plan=r.identity(cfg),epoch=stop,step=step,covered=len(covered),snapshots=saved,
                 best_epoch=STOP,best_sha256=chosen['sha256'],selection=cfg['selection'],full=receipt['sha256'],
                 validation=False,submitted=False)
    r.dump(RUN/f'summary_{stop:03d}.json',summary)
    r.dump(RUN/'summary.json',summary)
    r.event(RUN,'complete',epoch=stop,step=step,covered=len(covered),preselected=STOP,submitted=False)

def main():
    os.umask(0o077)
    require(__debug__ and sys.argv[1:] in (['probe'],['20'],['20','--resume'],['24','--resume']),'G29 command')
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='probe':
            require(not RUN.exists(),'Do not overwrite the active preflight')
            print('Checking G29 inputs',r.now(),flush=True)
            base,order,roster,cfg=inputs()
            probe(base,order,cfg)
            return
        resume='--resume' in sys.argv
        stop=int(sys.argv[1])
        require((O/'probe.json').is_file() and (not resume or (RUN/'last.json').is_file()),'Missing G29 receipt')
        RUN.mkdir(mode=0o700,exist_ok=resume)
        r.event(RUN,'setup',pid=os.getpid(),stop=stop,resume=resume,free_gib=free())
        try:
            base,order,roster,cfg=inputs()
            require(r.read(O/'probe.json')['plan']==r.identity(cfg),'Unverified plan')
            if resume:
                require(r.read(RUN/'plan.json')==cfg and r.read(RUN/'roster.json')==roster,'Resume drift')
            else:
                r.dump(RUN/'plan.json',cfg)
                r.dump(RUN/'roster.json',roster)
            r.event(RUN,'verified',split='full',train=N,val=0,boxes=14498,scenes=857,orders=ORDERS)
            store=io.FullSession(base)
            try:
                require(store.digest==RAM and store.info['raw_bitwise_equal'],'V2 input tensors drifted')
                r.dump(RUN/'memory.json',store.info)
                train(base,order,cfg,store,resume,stop)
            finally:
                store.close()
        except BaseException as exc:
            r.event(RUN,'failed',error=repr(exc))
            raise

if __name__=='__main__':
    main()
