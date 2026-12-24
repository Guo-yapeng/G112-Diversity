"""Fit one phase 2 arm, reusing the same per-step optimization as phase 1."""
import copy
import os
import numpy as np
import torch

import v2_entry as v
import s2_core as r
from v2_batches import ViewOrder,make_loader
from s2_views import TrainingViews
from pt_train import train_epoch
from v2_validate import validate
from v2_metrics import IOU,_match

require=v.require


def fit(run,cfg,resume=False):
    r.safe_run(run)
    if resume:
        require(r.verify_run(run)==cfg,'Mismatched resume')
        require(not (run/'complete.json').exists(),'Already complete')
    else:
        run.mkdir(mode=0o700,exist_ok=False)
        r.dump(run/'config.json',cfg)
    r.event(run,'setup',exp=cfg['exp'],pid=os.getpid(),resume=resume,signature=r.identity(cfg))
    base=v.prepared(cfg['fold'],'train')
    held=v.V2Dataset(cfg['fold'],'val',width=cfg['input_hw'][1])
    groups=lambda ds:{ds.info[n]['scene_group'] for n in ds.names}
    require(not groups(base)&groups(held.data),'Scene overlap')
    require(not set(base.names)&set(held.data.names),'Training/validation crossover')
    require(all(set(pool)<=set(base.names) for pool in base.templates.values()),'Foreign mask')
    require(len(base)==1333 and len(held)==667,'Roster count')
    r.dump(run/'roster.json',dict(train=base.names,val=held.data.names,
            training_groups=len(groups(base)),validation_groups=len(groups(held.data)),
            train_boxes=sum(int(base.info[n]['output_boxes']) for n in base.names),
            val_boxes=sum(int(base.info[n]['raw_boxes']) for n in held.data.names)))
    train=TrainingViews(base,cfg['seed'],cfg['input_hw'])
    order=ViewOrder(base,cfg['seed'],cfg['balance'])
    loader=make_loader(train,cfg['batch'],cfg['workers'],cfg['seed'],order)
    valid=make_loader(held,cfg['validation_batch'],min(2,cfg['workers']),cfg['seed'])
    r.seed_all(cfg['seed'])
    net,transfer=r.initialize(cfg)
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
    crit=r.criterion(cfg['input_hw'])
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
            train=len(base),val=len(held),anchors=transfer['anchors'],input_hw=cfg['input_hw'],
            batch=cfg['batch'],accumulate=cfg['accumulate'],balance=cfg['balance'],degrade=cfg['degrade'],epochs=cfg['epochs'])
    for ep in range(start,cfg['epochs']+1):
        record=train_epoch(run,cfg,ep,net,ema,crit,opt,order,loader,step)
        step=record['step']
        if not cfg['probe'] and ep<=36:
            require(record['sampling']['order_sha256']==r.read(run.parent/'sampling.json')[str(ep)],
                    'Sampling sequence has changed')
        if cfg['probe']:
            require(r.parameter_digest(net)!=initial, 'No weight update')
        if ep in (1,3,36,cfg['epochs']) or ep%cfg['val_interval']==0:
            r.event(run,'validation_start',epoch=ep,step=step)
            def progress(n):
                r.event(run,'validating',epoch=ep,step=step,images=n)
            limit=8 if cfg['probe'] else None
            scores=validate(ema,cfg['mode'],valid,progress,limit=limit)
            require(scores['images']==(8 if cfg['probe'] else 667),'Wrong validation count')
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


def size_counts(records):
    """One-to-one per-class recall, fixed reference areas across resolutions."""
    counts=np.zeros((4,4),dtype=int)
    for row in records:
        gt=np.array(row['gt']).reshape(-1,5)
        det=np.array(row['pred']).reshape(-1,6)
        for c in np.unique(gt[:,0]):
            boxes=gt[gt[:,0]==c]
            bins=np.searchsorted([256,1024,9216],boxes[:,3]*1024*boxes[:,4]*576,side='right')
            counts[:,0]+=np.bincount(bins,minlength=4)
            cand=det[det[:,0]==c]
            p,g=cand[:,None,1:5],boxes[None,:,1:5]
            low=np.maximum(p[...,:2]-p[...,2:]/2,g[...,:2]-g[...,2:]/2)
            high=np.minimum(p[...,:2]+p[...,2:]/2,g[...,:2]+g[...,2:]/2)
            overlap=np.maximum(high-low,0).prod(-1)
            iou=overlap/(p[...,2:].prod(-1)+g[...,2:].prod(-1)-overlap)
            hits=_match(cand,boxes)
            for col,j in enumerate((0,5,8),1):
                used=np.zeros(len(boxes),bool)
                for i in np.flatnonzero(hits[:,j]):
                    scores=np.where(used,-1.,iou[i])
                    best=len(boxes)-1-scores[::-1].argmax()
                    require(scores[best]>=IOU[j],'Bad size match')
                    used[best]=True
                counts[:,col]+=np.bincount(bins[used],minlength=4)
    return counts.tolist()


def recheck(run):
    """Evaluate the saved EMA separately from the checkpoint selection pass."""
    cfg=r.verify_run(run)
    r.event(run,'recheck_start',step=r.read(run/'complete.json')['steps'])
    prev=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        r.seed_all(cfg['seed'])
        net,_=r.initialize(cfg)
        ck=r.read_checkpoint(run,'best',cfg)
        net.load_state_dict(ck['ema'],strict=True)
        loader=make_loader(v.V2Dataset(cfg['fold'],'val',width=cfg['input_hw'][1]),
                           cfg['validation_batch'],min(2,cfg['workers']),cfg['seed'])
        scores,records=validate(net.cuda(),cfg['mode'],loader,limit=8 if cfg['probe'] else None,
                                keep_records=True)
        counts=size_counts(records)
        require(sum(c[0] for c in counts)==scores['gt'],'GT missing in size table')
        if not cfg['probe']:
            require([c[0] for c in counts]==[376,1182,2214,836],'Wrong reference size grouping')
        report=dict(time=r.now(),tag='best',epoch=ck['epoch'],tf32=False,
                    checkpoint=r.read(run/'best.json'),validation=scores,reference_hw=cfg['reference_hw'],
                    boundaries=[256,1024,9216],counts_gt_hit50_hit75_hit90=counts)
        r.dump(run/'recheck.json',report)
        r.event(run,'verified',epoch=cfg['epochs'],step=r.read(run/'complete.json')['steps'],
                best_epoch=ck['epoch'],recheck_map=scores['map'],images=scores['images'])
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=prev
