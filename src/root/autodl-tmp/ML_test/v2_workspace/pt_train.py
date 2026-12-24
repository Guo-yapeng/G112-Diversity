"""One gated D-FINE-L ablation, called by the v2 stage driver."""
import copy
import gc
import math
import os
import time
from collections import Counter

import torch

import v2_entry as v
import pt_run as r
from v2_batches import TrainingViews,ViewOrder,make_loader,prediction
from v2_validate import validate

require=v.require


def fp32(obj):
    if isinstance(obj,dict):
        return {k:fp32(x) for k,x in obj.items()}
    if isinstance(obj,list):
        return [fp32(x) for x in obj]
    if isinstance(obj,tuple):
        return tuple(fp32(x) for x in obj)
    if torch.is_tensor(obj) and obj.is_floating_point():
        return obj.float()
    return obj


def train_epoch(run,cfg,epoch,net,ema,crit,opt,order,loader,step):
    net.train()
    frozen=r.schedule_backbone(net,epoch,cfg)
    backbone=net.gated.detector.backbone
    if cfg['probe']:
        initial_backbone=r.parameter_digest(backbone)
        bn_state={k:v.clone() for k,v in backbone.named_buffers()}
    opt.zero_grad(set_to_none=True)
    sampling=order.reset(epoch,probe=cfg['probe'])
    expected=cfg['samples_per_epoch']
    require(len(order)==expected,'Wrong epoch size')
    chunks=cfg['accumulate']
    r.seed_all(cfg['seed']+epoch*1009)
    r.event(run,'epoch_start',epoch=epoch,step=step,sampling=sampling,free_gib=r.space())
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    totals={}
    seen,truth=0,0
    first=step
    active=cfg['mode']
    for idx,(x,targets,meta) in enumerate(loader,1):
        require(len(meta)==cfg['batch'],'Unexpected incomplete microbatch')
        require(all(m['name']==order.ds.names[key[0]] for m,key in zip(meta,order.keys[seen:seen+len(meta)])),
                'Training order mismatch')
        if (idx-1)%chunks==0:
            lr=r.rate(cfg,step+1)
            family_lr=r.rates(opt,lr,cfg,frozen)
        x=x.cuda(non_blocking=True)
        truth+=sum(len(t['labels']) for t in targets)
        seen+=len(meta)
        targets=[{k:val.cuda(non_blocking=True) for k,val in t.items()} for t in targets]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=prediction(net,x,active,targets)
        require(bool(torch.isfinite(out['pred_logits']).all() & torch.isfinite(out['pred_boxes']).all()),
                'Nonfinite training predictions')
        losses=crit(fp32(out),targets)
        loss=sum(losses.values())
        require(bool(torch.isfinite(loss)),'Nonfinite loss')
        (loss/chunks).backward()
        for k,val in losses.items():
            prefix=k.split('_')[1]
            totals[prefix]=totals.get(prefix,0)+val.detach()
        del out,losses,x,targets
        if idx%chunks:
            continue
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip'],error_if_nonfinite=True)
        if cfg['probe'] and step==first:
            require(float(norm)>0,'Zero gradient')
            for mod,expected_grad in [(backbone,not frozen),
                                      (net.gated.ir,active in ('gated','rgb_ir')),
                                      (net.gated.depth,active in ('gated','rgb_depth'))]:
                any_signal=any(p.grad is not None and p.grad.abs().max().item()>0 for p in mod.parameters())
                require(any_signal==expected_grad,'Unexpected gradient routing')
        opt.step()
        opt.zero_grad(set_to_none=True)
        step+=1
        r.update_ema(ema,net,cfg,step)
        if step==first+1 or (step-first)%10==0 or seen==expected:
            stats={k:float(val)/idx for k,val in totals.items()}
            seconds=round(time.monotonic()-start,3)
            update=dict(epoch=epoch,step=step,epoch_step=step-first,samples=seen,boxes=truth,
                        lr=lr,lr_by_group=family_lr,backbone_frozen=frozen,loss=sum(stats.values()),losses=stats,grad_norm=float(norm),
                        seconds=seconds,images_sec=round(seen/max(seconds,1e-6),2),
                        peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
            r.event(run,'train_step',**update)
    require(seen==expected and step-first==expected//16,'Incomplete epoch')
    if cfg['probe']:
        require((r.parameter_digest(backbone)==initial_backbone)==frozen,'Unexpected backbone change')
        if frozen:
            require(all(torch.equal(t,bn_state[k]) for k,t in backbone.named_buffers()), 'Frozen BN drift')
        require(all(abs(family_lr[g]-lr*peak/cfg['lr'])<1e-12 for g,peak in cfg['peaks'].items()
                    if not (g=='backbone' and frozen)), 'Layer LR mismatch')
    return dict(**update,sampling=sampling)


def fit(run,cfg,resume=False,probe_validation=False):
    r.safe_run(run)
    if resume:
        require(r.verify_run(run)==cfg,'Mismatched resume')
        require(not (run/'complete.json').exists(),'Already complete')
    else:
        run.mkdir(mode=0o700,exist_ok=False)
        r.dump(run/'config.json',cfg)
    r.event(run,'setup',exp=cfg['exp'],pid=os.getpid(),resume=resume,signature=r.identity(cfg))
    base=v.prepared(cfg['fold'],'train')
    held=v.V2Dataset(cfg['fold'],'val')
    groups=lambda ds:{ds.info[n]['scene_group'] for n in ds.names}
    require(not groups(base)&groups(held.data),'Scene overlap')
    require(not set(base.names)&set(held.data.names),'Training/validation crossover')
    require(all(set(pool)<=set(base.names) for pool in base.templates.values()),'Foreign mask')
    require(len(base)+len(held)==2000,'Roster count')
    r.dump(run/'roster.json',dict(train=base.names,val=held.data.names,
            training_groups=len(groups(base)),validation_groups=len(groups(held.data)),
            train_boxes=sum(int(base.info[n]['output_boxes']) for n in base.names),
            val_boxes=sum(int(base.info[n]['raw_boxes']) for n in held.data.names)))
    train=TrainingViews(base,cfg['seed'],cfg['degrade'])
    order=ViewOrder(base,cfg['seed'],cfg['balance'])
    loader=make_loader(train,cfg['batch'],cfg['workers'],cfg['seed'],order)
    valid=make_loader(held,cfg['batch'],min(2,cfg['workers']),cfg['seed'])
    r.seed_all(cfg['seed'])
    net,transfer=r.initialize()
    initial=transfer['parameter_sha256']
    report=run/'transfer.json'
    if resume:
        require(r.read(report)==transfer,'Source transfer changed')
    else:
        r.dump(report,transfer)
    parent=run.parent/'initialization.json'
    if parent.exists():
        require(initial==r.read(parent)['parameter_sha256'],'Unequal initialization')
    else:
        r.dump(parent,dict(parameter_sha256=initial,method='official_obj2coco',weight_sha256=r.DIGEST,seed=cfg['seed']))
    net.cuda()
    crit=r.criterion()
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=r.optimizer(net,cfg)
    layout=[dict(family=g['family'],decay=g['weight_decay'],peak=g['peak'],names=g['param_names'])
            for g in opt.param_groups]
    if resume:
        require(r.read(run/'param_groups.json')==layout,'Different optimizer ordering')
    else:
        r.dump(run/'param_groups.json',layout)
    start,step,best=1,0,-1.
    if resume:
        state=r.read_checkpoint(run,'last',cfg)
        net.load_state_dict(state['net'],strict=True)
        ema.load_state_dict(state['ema'],strict=True)
        require([p['param_names'] for p in state['optimizer']['param_groups']]==[p['names'] for p in layout],
                'Parameter order changed')
        opt.load_state_dict(state['optimizer'])
        start,step,best=state['epoch']+1,state['step'],state['best']
        del state
    r.event(run,'ready',exp=cfg['exp'],mode=cfg['mode'],init_sha256=initial,step=step,
            start_epoch=start,loaded='same-run last' if resume else 'official_obj2coco',weight_sha256=r.DIGEST,
            train=len(base),val=len(held),epochs=cfg['epochs'])
    for ep in range(start,cfg['epochs']+1):
        record=train_epoch(run,cfg,ep,net,ema,crit,opt,order,loader,step)
        step=record['step']
        if cfg['probe']:
            require(r.parameter_digest(net)!=initial, 'No weight update')
        if ep==1 or ep==3 or ep%cfg['val_interval']==0 or ep==cfg['epochs']:
            r.event(run,'validation_start',epoch=ep,step=step)
            def progress(n):
                r.event(run,'validating',epoch=ep,step=step,images=n)
            limit=None if not cfg['probe'] or probe_validation and ep==cfg['epochs'] else 8
            scores=validate(ema,cfg['mode'],valid,progress,limit=limit)
            record['validation']=scores
            r.event(run,'validation',epoch=ep,step=step,**scores)
            if scores['map']>best:
                best=scores['map']
                r.save(run,'best',cfg,ep,step,best,ema)
        r.save(run,'last',cfg,ep,step,best,ema,net,opt)
        record.update(best_map=best,finished=r.now())
        r.dump(run/f'epoch_{ep:03d}.json',record)
        r.event(run,'epoch_saved',epoch=ep,step=step,best_map=best)
        if cfg['probe'] and ep==1 and cfg['epochs']>1:
            return
    r.dump(run/'complete.json',dict(time=r.now(),steps=step,epochs=cfg['epochs'],best_map=best,
          signature=r.identity(cfg),best_epoch=r.read(run/'best.json')['epoch']))
    r.event(run,'completed',step=step,best_map=best)
