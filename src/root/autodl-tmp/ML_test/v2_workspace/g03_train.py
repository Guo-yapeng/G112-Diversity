"""G03 pilot. Independent official initialization. Only v2 Fold 0 training labels."""
import copy
import gc
import math
import time
import numpy as np
import torch
import torchvision
import g03_model as g
import dual_validate as dv
import v2_entry as v
from v2_entry import sha,require
from v2_run import dump,read,now,identity,event,space,write_atomic,parameter_digest,update_ema,seed_all
from s2_fast_io import load
from t34_views import TrainingViews
from t08_train import CappedOrder
from t12_views import save_records,check_scores
from t12_eval import load_predictions

EPOCHS=12
VAL=(4,8,12)
BATCH=8
ACC=2
STEPS=84
PEAKS=dict(body=.001,detector=.006,predictor=.012,aux=.003)
PRIOR=v.HERE/'dual_runs/t08_t10_s03_v2_f0_1217_b'


def schedule(step):
    if step<=STEPS:
        return .02+.98*step/STEPS
    return .1+.9*(1+math.cos(math.pi*(step-STEPS)/((EPOCHS-1)*STEPS)))*.5


def optimizer(net):
    buckets={}
    for name,p in net.named_parameters():
        if '.conv1.aux.' in name:
            group='aux'
        elif '.backbone.body.' in name:
            group='body'
        elif '.box_predictor.' in name:
            group='predictor'
        else:
            group='detector'
        buckets.setdefault((group,p.ndim>1),[]).append(p)
    require({k[0] for k in buckets}==set(PEAKS),'Optimizer groups')
    return torch.optim.SGD([dict(params=params,lr=PEAKS[group],family=group,weight_decay=1e-4 if wd else 0.)
                            for (group,wd),params in buckets.items()],lr=.006,momentum=.9,foreach=True)


@torch.inference_mode()
def validation(ema,loader,ds,reference):
    ema.eval()
    prev=torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows=[]
    try:
        for x,_,meta in loader:
            pred=ema(x.cuda(non_blocking=True))
            rows.extend(dict(name=m['name'],pred=y) for m,y in zip(meta,g.decode(pred),strict=True))
    finally:
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=prev
    require([r['name'] for r in rows]==ds.names,'Unexpected validation sequence')
    score=dv.score_predictions(rows,0)
    check_scores(score,reference)
    return score,rows


def save(root,tag,signature,ep,best,ema,net,opt):
    space()
    meta=dict(tag=tag,epoch=ep,step=ep*STEPS,best=best,signature=signature,job=root.name)
    data=dict(**meta,ema=ema.state_dict())
    if tag=='last':
        data.update(net=net.state_dict(),opt=opt.state_dict())
    p=root/(tag+'.pt')
    write_atomic(p,lambda f:torch.save(data,f))
    dump(root/(tag+'.json'),dict(**meta,sha256=sha(p)))


def restore(root,tag,sig):
    p=root/(tag+'.pt')
    header=read(root/(tag+'.json'))
    require(header['signature']==sig and header['tag']==tag and header['job']==root.name
            and sha(p)==header['sha256'],'Invalid restart point')
    ck=torch.load(p,map_location='cpu',weights_only=True)
    require(all(ck[k]==h for k,h in header.items() if k!='sha256')
            and ck['step']==ck['epoch']*STEPS,'Incomplete epoch')
    return ck


def fit(root,store,code,official,digest,resume):
    train,val=v.prepared(0,'train'),v.prepared(0,'val')
    train_ds=TrainingViews(store.apply(train),42,(g.H,g.W),False)
    valid=v.V2Dataset(0,'val',width=g.W)
    valid.data=store.apply(val)
    order=CappedOrder(train,42,True)
    t08=read(PRIOR/'plan.json')
    require(t08['ram']==store.digest and BATCH*ACC*STEPS==1344,'Input or budget mismatch')
    reference=read(PRIOR/'T08/recheck.json')['validation']
    sampling={}
    coverage=set()
    for ep in range(1,EPOCHS+1):
        info=order.reset(ep)
        if ep<=8:
            require(info==t08['paired'][str(ep)]['order'],'Changed T08 sampling')
        sampling[str(ep)]=info
        coverage.update(k[0] for k in order.keys)
    cfg=dict(job=root.name,model='FasterRCNN-ResNet50-FPN-v2',epochs=EPOCHS,steps=STEPS,
             fold=0,train_labels='v2',validation=['official','v2'],selection='official_map',
             official=official.name,weight_sha256=digest,code=code,hardware=torch.cuda.get_device_name(0),
             torch=str(torch.__version__),torchvision=str(torchvision.__version__),
             data=store.digest,source_hash=v.SOURCE_HASH,v2_hash=v.INPUT_HASH,
             validation_epochs=list(VAL),seed=42,sampling=sampling,coverage=len(coverage),cap=107,
             input_hw=[g.H,g.W],aux='zero initialized IR and depth residual, validity masks',
             coco=[list(k) for k in g.COCO],anchors=[list(x) for x in g.SIZES],precision='bf16 train, fp32 val',
             ema_decay=.995,ema_tau=100.,batch=BATCH,accumulate=ACC,peaks=PEAKS,
             optimizer='SGD',momentum=.9,decay=.0001,clip=10.,schedule='warmup 84 steps then cosine to 10%')
    if not (root/'config.json').exists():
        dump(root/'config.json',cfg)
    require(read(root/'config.json')==cfg,'Changed run configuration')
    sig=identity(cfg)
    seed_all(42)
    net=g.build(official,digest)
    initial=parameter_digest(net)
    require(initial=='14de99a6531f309c1faad22080494a9009a48c24d75391f0c8fd956e9db6cc5d',
            'Initialization differs from independent stress test')
    net=net.cuda().train()
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=optimizer(net)
    require(not opt.state,'Nonempty optimizer')
    start=1
    best=-1.
    if resume and (root/'last.json').exists():
        ck=restore(root,'last',sig)
        net.load_state_dict(ck['net'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        start=ck['epoch']+1
        best=ck['best']
        del ck
    loader=load(train_ds,BATCH,7,42,order,prefetch=2)
    validation_loader=load(valid,4,4,42,prefetch=1)
    event(root,'ready',epoch=start,step=(start-1)*STEPS,optimizer_states=len(opt.state),
          official=digest,initial=initial,coverage=len(coverage),signature=sig)
    for ep in range(start,EPOCHS+1):
        begin=time.monotonic()
        seed_all(42+ep)
        info=order.reset(ep)
        require(info==sampling[str(ep)] and len(loader)==ACC*STEPS,'Order changed')
        event(root,'epoch_start',epoch=ep,step=(ep-1)*STEPS,free_gib=space())
        net.train()
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        seen=boxes=0
        sums={}
        for i,(x,y,meta) in enumerate(loader,1):
            require(len(meta)==BATCH and [m['name'] for m in meta]==
                    [train.names[k[0]] for k in order.keys[seen:seen+BATCH]],'Data order')
            step=(ep-1)*STEPS+(i-1)//ACC+1
            if (i-1)%ACC==0:
                for group in opt.param_groups:
                    group['lr']=PEAKS[group['family']]*schedule(step)
            seen+=BATCH
            boxes+=sum(len(t['labels']) for t in y)
            losses=net(x.cuda(non_blocking=True),g.targets(y))
            loss=sum(losses.values())
            require(bool(torch.isfinite(loss)) and len(losses)==4,'Invalid detector loss')
            (loss/ACC).backward()
            for k,t in losses.items():
                sums[k]=sums.get(k,0)+t.detach()
            del losses,loss,x
            if i%ACC:
                continue
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip'],error_if_nonfinite=True)
            if step==1:
                aux=net.det.backbone.body.conv1.aux.weight
                grads=[float(a.norm()) for a in aux.grad.unbind(dim=1)]
                require(min(grads[:2])>0 and float(net.det.rpn.head.tiny_cls.weight.grad.norm())>0,
                        'Disconnected branch')
                event(root,'gradients',sensor=grads,tiny=float(net.det.rpn.head.tiny_cls.weight.grad.norm()))
            opt.step()
            opt.zero_grad(set_to_none=True)
            update_ema(ema,net,cfg,step)
            if i==ACC or (i//ACC)%10==0 or i==len(loader):
                record=dict(epoch=ep,step=step,epoch_step=i//ACC,samples=seen,boxes=boxes,
                            losses={k:float(t)/i for k,t in sums.items()},lr_factor=schedule(step),
                            grad_norm=float(norm),seconds=round(time.monotonic()-begin,3),
                            peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
                event(root,'train_step',**record)
        require(step==ep*STEPS and seen==1344,'Unexpected steps')
        if ep<=8:
            require(boxes==t08['paired'][str(ep)]['stats']['T08']['boxes'],'Wrong target counts')
        if ep==1:
            require(parameter_digest(net)!=initial,'No optimizer update')
        if ep in VAL:
            event(root,'validating',epoch=ep,step=step)
            score,rows=validation(ema,validation_loader,val,reference)
            stem=f'val_{ep:03d}'
            if (root/(stem+'.json.gz')).exists():
                require(resume,'Unexpected prior predictions')
                stem+=f'_retry_{time.time_ns()}'
            snap=save_records(root,stem,rows)
            record.update(validation=score,snapshot=snap)
            require(load_predictions(root,dict(snapshot=snap,scores=score))==rows,'Prediction replay')
            if score['map']>best:
                best=score['map']
                save(root,'best',sig,ep,best,ema,net,opt)
            save(root,f'ema_{ep:03d}',sig,ep,best,ema,net,opt)
            event(root,'dual_validated',epoch=ep,step=step,official=score['map'],v2=score['dual']['v2']['map'],
                  ap75=score['ap75'])
            del rows
        record.update(best_map=best,sampling=info,finished=now(),wall_seconds=round(time.monotonic()-begin,2))
        dump(root/f'epoch_{ep:03d}.json',record)
        save(root,'last',sig,ep,best,ema,net,opt)
        event(root,'saved',epoch=ep,step=step,best=best)
    del loader,opt,net
    gc.collect()
    torch.cuda.empty_cache()
    epochs=[read(root/f'epoch_{i:03d}.json') for i in range(1,EPOCHS+1)]
    winner=max([e for e in epochs if 'validation' in e],key=lambda e:e['validation']['map'])
    head=read(root/'best.json')
    require(winner['epoch']==head['epoch'] and winner['validation']['map']==best and
            read(root/'last.json')['step']==STEPS*EPOCHS,'Selection mismatch')
    event(root,'rechecking',epoch=head['epoch'])
    ema.load_state_dict(restore(root,'best',sig)['ema'],strict=True)
    score,rows=validation(ema,validation_loader,val,reference)
    if (root/'best_predictions.json.gz').exists():
        snap=dict(file='best_predictions.json.gz',sha256=sha(root/'best_predictions.json.gz'))
    else:
        snap=save_records(root,'best_predictions',rows)
    require(load_predictions(root,dict(snapshot=snap,scores=score))==rows,'Best prediction archive drift')
    result=dict(best=head,snapshot=snap,scores=score,matches_logged=(winner['validation']==score),
                complete=True,epochs=EPOCHS,steps=EPOCHS*STEPS,finished=now(),signature=sig)
    dump(root/'recheck.json',result)
    return result
