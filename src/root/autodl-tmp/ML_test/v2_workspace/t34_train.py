"""Independent, matched-budget fine-tunes from a verified S03 EMA."""
import copy
import gc
import gzip
import json
import time
import torch

import v2_entry as v
from v2_entry import require
import s2_fast_core as core
import s2_views
from v2_run import (read, dump, event, identity, write_atomic, parameter_digest,
                    seed_all, now, rate, space)
from v2_batches import ViewOrder
from s2_fast_io import load
from pt_train import train_epoch
from t34_views import TrainingViews, audit_epoch
from t12_views import SOURCE, T00, WEIGHT, build, check_scores, save_records
from dual_validate import validate, predictions, PROTOCOL

ARMS = ('T03', 'T04')
PEAKS = dict(backbone=1.e-6,encoder=5.e-6,decoder=1.e-5,head=2.e-5,sensor=2.e-5)


class NewOrder(ViewOrder):
    def reset(self, epoch, probe=False):
        return super().reset(72+epoch, probe=probe)


def config(name, base, codes, ref):
    cfg = dict(base, phase='t34_v2_paired', exp=name, epochs=8, val_interval=2,
               init='S03-best-EMA', weight_sha256=WEIGHT, source_checkpoint=ref['checkpoint'],
               code={**base['code'],**codes}, validation=PROTOCOL,
               val_labels=['official','v2'], selection='official_map', val_tf32=False,
               lr=2.e-5, min_lr=1.e-6, peaks=PEAKS, warmup_epochs=1, freeze_epochs=0,
               order_offset=72, targeted_crop=(name=='T04'),
               crop=dict(ids=[4,7,8,9],area_lt=1024,reference_hw=[576,1024],
                         default_probability=.25, targeted_probability=.5,
                         scale=[.55,.9],min_visible=.8,tries=12))
    require(cfg['batch']==8 and cfg['accumulate']==2 and cfg['samples_per_epoch']==1344
            and cfg['seed']==42 and cfg['balance'] and not cfg['degrade'] and not cfg['probe']
            and cfg['input_hw']==[864,1536] and cfg['mode']=='gated', 'Unexpected base config')
    return cfg


def make_model(base):
    ck = core.read_checkpoint(SOURCE,'best',base)
    require(ck['epoch']==70 and ck['tag']=='best' and v.sha(SOURCE/'best.pt')==WEIGHT, 'Wrong S03')
    net, proof = build(ck['ema'],1536)
    require(proof['rebuilt']==[] and proof['anchors']==27216,'Wrong geometry')
    return net


def save(run,tag,cfg,ep,step,best,ema,net=None,opt=None):
    space()
    path=run/(tag+'.pt')
    meta=dict(run=str(run),tag=tag,signature=identity(cfg),epoch=ep,step=step)
    ck=dict(**meta,best=best,ema=ema.state_dict())
    if tag=='last':
        ck.update(net=net.state_dict(),optimizer=opt.state_dict())
    write_atomic(path,lambda f:torch.save(ck,f))
    dump(run/(tag+'.json'),dict(**meta,sha256=v.sha(path)))


def restore(run,tag,cfg):
    head=read(run/(tag+'.json'))
    path=run/(tag+'.pt')
    require(head['run']==str(run)==str(run.resolve()) and head['signature']==identity(cfg)
            and head['tag']==tag and head['sha256']==v.sha(path),'Checkpoint mismatch')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    require(all(ck[k]==head[k] for k in ('tag','run','signature','epoch','step'))
            and ck['step']==ck['epoch']*84 and 0<ck['epoch']<=8,'Not a valid whole epoch')
    return ck


def release():
    gc.collect()
    torch.cuda.empty_cache()


def strict_eval(net,loader,ref,keep=False):
    prev=torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        scores,records=validate(net,'gated',loader,keep_records=True)
        check_scores(scores,ref['scores'])
        return (scores,predictions(records)) if keep else scores
    finally:
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=prev


def valid_loader(store):
    held=v.V2Dataset(0,'val',width=1536)
    held.data=store.apply(held.data)
    return load(held,8,6,42,prefetch=2)


def pairing(store):
    ds=v.prepared(0,'train')
    base=store.apply(ds)
    order=NewOrder(ds,42,True)
    report={}
    for ep in range(1,9):
        sampling=order.reset(ep)
        item=audit_epoch(base,order.keys)
        require(item['samples']==1344 and item['changed']>0,'Empty crop treatment')
        if ep==1:
            old=s2_views.TrainingViews(base,42,(864,1536))
            new=TrainingViews(base,42,(864,1536),False)
            for key in order.keys[:12]:
                x,y=old[key]
                u,z=new[key]
                require(torch.equal(x,u) and torch.equal(y['labels'],z['labels']) and
                        torch.equal(y['boxes'],z['boxes']), 'T03 differs from S03 control transform')
        report[str(ep)]=dict(order=sampling,stats=item)
    return report


def preflight(root,base,store,ref):
    model=make_model(base)
    initial=parameter_digest(model)
    ds=v.V2Dataset(0,'val',width=1536)
    ds.data=store.apply(ds.data)
    from v2_entry import collate
    from v2_validate import decode
    items=[ds[i] for i in range(8)]
    x,_,meta=collate(items)
    path=T00/ref['prediction_file']
    require(v.sha(path)==ref['file_sha256'],'Different T00 snapshot')
    with gzip.open(path,'rt') as f:
        expected=json.load(f)[:8]
    prev=torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        with torch.inference_mode():
            out=decode(model(x.cuda()))
        for r,m,y in zip(expected,meta,out,strict=True):
            require(r['name']==m['name'] and r['pred']==y,'S03 input preflight differs from T00')
    finally:
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=prev
    return dict(initial=initial,reference_images=8,match_t00=True,source=WEIGHT)


def fit(run,cfg,base,store,ref,plan,resume):
    arm=cfg['exp']
    if not run.exists():
        run.mkdir(mode=0o700)
        dump(run/'config.json',cfg)
    else:
        require(resume and read(run/'config.json')==cfg,'Different run identity')
    event(run,'setup',exp=arm,signature=identity(cfg))
    raw=v.prepared(0,'train')
    order=NewOrder(raw,42,True)
    train=TrainingViews(store.apply(raw),42,cfg['input_hw'],cfg['targeted_crop'])
    loader=load(train,8,8,42,order,prefetch=2)
    valid=valid_loader(store)
    seed_all(42)
    net=make_model(base)
    require(parameter_digest(net)==plan['preflight']['initial'],'Different initial network')
    net.train()
    crit=core.criterion(cfg['input_hw'])
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=core.optimizer(net,cfg)
    require(not opt.state,'Unexpected optimizer state')
    layout=[dict(family=g['family'],peak=g['peak'],decay=g['weight_decay'],names=g['param_names'])
            for g in opt.param_groups]
    require(sum(len(g['names']) for g in layout)==sum(p.requires_grad for p in net.parameters()),'Untrained parameters')
    layout_path=run.parent/'layout.json'
    if layout_path.exists():
        require(read(layout_path)==layout,'Optimizer groups differ')
    else:
        dump(layout_path,layout)
    start,step,best=1,0,-1.
    if resume and (run/'last.json').is_file():
        ck=restore(run,'last',cfg)
        net.load_state_dict(ck['net'],strict=True)
        ema.load_state_dict(ck['ema'],strict=True)
        opt.load_state_dict(ck['optimizer'])
        start,step,best=ck['epoch']+1,ck['step'],ck['best']
        del ck
    event(run,'ready',step=step,epoch=start,loaded='S03-best-EMA' if step==0 else 'same-run-last',
          init_sha256=plan['preflight']['initial'],weight_sha256=WEIGHT,optimizer_states=len(opt.state))
    for ep in range(start,9):
        t0=time.monotonic()
        item=train_epoch(run,cfg,ep,net,ema,crit,opt,order,loader,step)
        step=item['step']
        proof=plan['paired'][str(ep)]
        require(item['sampling']==proof['order'] and item['boxes']==proof['stats'][arm]['boxes'],
                'Sample sequence or actual box count changed')
        require(step==84*ep and not item['backbone_frozen'] and abs(item['lr']-rate(cfg,step))<1e-12,
                'Optimizer budget or LR changed')
        if ep==1:
            require(parameter_digest(net)!=plan['preflight']['initial'],'No update')
        if ep%2==0:
            event(run,'validating',epoch=ep,step=step)
            val=time.monotonic()
            scores=strict_eval(ema,valid,ref)
            item.update(validation=scores,validation_seconds=round(time.monotonic()-val,3))
            event(run,'dual_validated',epoch=ep,step=step,official=scores['map'],v2=scores['dual']['v2']['map'])
            if scores['map']>best:
                best=scores['map']
                save(run,'best',cfg,ep,step,best,ema)
        item.update(best_map=best,finished=now(),wall_seconds=round(time.monotonic()-t0,3))
        dump(run/f'epoch_{ep:03d}.json',item)
        save(run,'last',cfg,ep,step,best,ema,net,opt)
        event(run,'saved',epoch=ep,step=step,best_map=best)
    dump(run/'complete.json',dict(time=now(),steps=step,epochs=8,best_map=best,
         signature=identity(cfg),best_epoch=read(run/'best.json')['epoch']))
    event(run,'trained',epoch=8,step=step)

def recheck(run,cfg,store,ref):
    event(run,'rechecking',epoch=8,step=672)
    model,_=build(restore(run,'best',cfg)['ema'],1536)
    scores,rows=strict_eval(model,valid_loader(store),ref,True)
    ck=read(run/'best.json')
    snap=run/'best_predictions.json.gz'
    if snap.exists():
        with gzip.open(snap,'rt') as f:
            require(json.load(f)==rows,'Previous replay differs')
        receipt=dict(file=snap.name,sha256=v.sha(snap))
    else:
        receipt=save_records(run,'best_predictions',rows)
    logged=read(run/f"epoch_{ck['epoch']:03d}.json")['validation']
    dump(run/'recheck.json',dict(validation=scores,snapshot=receipt,checkpoint=ck,
         time=now(),epoch=ck['epoch'],tf32=False,matches_logged=(scores==logged)))
    event(run,'verified',epoch=8,step=672,best_epoch=ck['epoch'],official=scores['map'],
          v2=scores['dual']['v2']['map'],matches_logged=(scores==logged))


def run_pair(root,store,ref,orig,codes,resuming):
    configs={k:config(k,orig,codes,ref) for k in ARMS}
    require({k for k in configs['T03'] if configs['T03'][k]!=configs['T04'][k]}==
            {'exp','targeted_crop'},'Non-crop change in T04')
    event(root,'preflight')
    init=preflight(root,orig,store,ref)
    release()
    pairs=pairing(store)
    require([p['stats']['changed'] for p in pairs.values()]==[134,122,113,120,114,113,103,113],
            'Local and remote view counts differ')
    plan=dict(job=root.name,configs=configs,preflight=init,paired=pairs,ram=store.digest,
              roster_sha256=v.sha(SOURCE/'roster.json'),seed=42,source=ref['checkpoint'])
    if resuming:
        require(read(root/'plan.json')==plan,'Plan changed before recovery')
    else:
        dump(root/'plan.json',plan)
        dump(root/'roster.json',read(SOURCE/'roster.json'))
    event(root,'paired_verified',changed=sum(x['stats']['changed'] for x in pairs.values()))
    results={}
    for name in ARMS:
        run=root/name
        cfg=configs[name]
        require(core.code_hashes()==orig['code'] and all(v.sha(v.HERE/n)==h for n,h in codes.items()),
                'Code changed during experiment')
        if not (run/'complete.json').is_file():
            event(root,'training',arm=name)
            fit(run,cfg,orig,store,ref,plan,resuming)
            release()
        done=read(run/'complete.json')
        require(done['steps']==672 and done['epochs']==8 and done['signature']==identity(cfg)
                and read(run/'config.json')==cfg and len(list(run.glob('epoch_*.json')))==8,
                'Incomplete fine-tune')
        for tag in ('best','last'):
            header=read(run/(tag+'.json'))
            require(header['sha256']==v.sha(run/(tag+'.pt')) and
                    header['epoch']==(8 if tag=='last' else done['best_epoch']), 'Broken snapshot')
        if not (run/'recheck.json').is_file() or read(run/'status.json')['event']!='verified':
            event(root,'rechecking',arm=name)
            recheck(run,cfg,store,ref)
            release()
        report=read(run/'recheck.json')
        s=report['validation']
        check_scores(s,ref['scores'])
        require(report['checkpoint']==read(run/'best.json') and
                v.sha(run/report['snapshot']['file'])==report['snapshot']['sha256'],'Bad recheck')
        results[name]=dict(official=s['map'],v2=s['dual']['v2']['map'],epoch=report['epoch'])
        event(root,'arm_done',arm=name,**results[name])
    winner=max(ARMS,key=lambda k:results[k]['official'])
    return dict(time=now(),winner=winner,results=results,criterion='highest reloaded official mAP, T03 breaks ties',
                checkpoint=read(root/winner/'best.json'),recheck_sha256=v.sha(root/winner/'recheck.json'))
