"""Full v2 G03 schedule with fixed checkpoints at epochs 8 and 12."""
import copy,math,time
import torch,torchvision
import g03_model as g
from g03_train import optimizer,PEAKS
from full_io import load
from full_sampler import FullOrder
from g07_views import TrainingViews
import v2_entry as v
from v2_entry import require,sha
from v2_run import read,dump,identity,now,space,event,seed_all,write_atomic,parameter_digest,update_ema

EPOCHS=12
BATCH=8
ACC=2
STEPS=125
KEEP=(8,12)


def schedule(step):
    if step<=STEPS:
        return .02+.98*step/STEPS
    return .1+.9*(1+math.cos(math.pi*(step-STEPS)/((EPOCHS-1)*STEPS)))*.5


def save(root,tag,signature,ep,ema,net,opt):
    space()
    meta=dict(tag=tag,epoch=ep,step=ep*STEPS,signature=signature,job=root.name)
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



def train(root,train,store,series,code,official,digest):
    train_ds=TrainingViews(store.apply(train),42,(g.H,g.W),False)
    order=FullOrder(train,series)
    sampling={str(i):v[1] for i,v in series.items()}
    coverage={k[0] for keys,_ in series.values() for k in keys}
    resume=(root/'last.json').exists()
    require(len(coverage)==2000 and STEPS*ACC*BATCH==len(train)==2000 and
            sha(official)==digest and torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT.url.endswith(official.name),
            'Coverage or official transfer')
    cfg=dict(job=root.name,model='FasterRCNN-ResNet50-FPN-v2',epochs=EPOCHS,steps=STEPS,
             fold=None,split='full',train_labels='v2',validation=[],selection='fixed EMA 8 and 12',
             official=official.name,weight_sha256=digest,code=code,hardware=torch.cuda.get_device_name(0),
             torch=str(torch.__version__),torchvision=str(torchvision.__version__),
             data=store.digest,source_hash=v.SOURCE_HASH,v2_hash=v.INPUT_HASH,
             retained_epochs=list(KEEP),seed=42,sampling=sampling,coverage=len(coverage),cap=107,
             input_hw=[g.H,g.W],aux='zero initialized IR and depth residual, validity masks',
             coco=[list(k) for k in g.COCO],anchors=[list(x) for x in g.SIZES],precision='bf16 train, fp32 val',
             ema_decay=.995,ema_tau=100.,batch=BATCH,accumulate=ACC,peaks=PEAKS,
             optimizer='SGD',momentum=.9,decay=.0001,clip=10.,schedule='warmup 125 steps then cosine to 10%')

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
    if resume and (root/'last.json').exists():
        ck=restore(root,'last',sig)
        net.load_state_dict(ck['net'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        start=ck['epoch']+1
        del ck
    loader=load(train_ds,BATCH,7,42,order,prefetch=2)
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
        require(step==ep*STEPS and seen==2000,'Unexpected steps')
        if ep<=8:
            require(boxes==read(v.HERE/f'full_runs/full_v2_f01e20_f02_1217_a/branch70/F02/metrics_{ep:03d}.json')['boxes'],'Wrong target counts')
        if ep==1:
            require(parameter_digest(net)!=initial,'No optimizer update')

        record.update(sampling=info,finished=now(),wall_seconds=round(time.monotonic()-begin,2))
        if ep in KEEP:
            save(root,f'ema_{ep:03d}',sig,ep,ema,net,opt)
            check=restore(root,f'ema_{ep:03d}',sig)
            require(all(torch.equal(x.detach().cpu(),check['ema'][k]) for k,x in ema.state_dict().items()),
                    'G08 EMA reload')
            del check
        dump(root/f'epoch_{ep:03d}.json',record)
        save(root,'last',sig,ep,ema,net,opt)
        event(root,'saved',epoch=ep,step=step,free_gib=space())
    heads={}
    for ep in KEEP:
        tag=f'ema_{ep:03d}'
        heads[str(ep)]=read(root/(tag+'.json'))
        require(restore(root,tag,sig)['step']==ep*STEPS,'G08 checkpoint')
    last=restore(root,'last',sig)
    require(last['step']==1500 and last['epoch']==12 and
            all(torch.equal(x.detach().cpu(),last['ema'][k]) for k,x in ema.state_dict().items()),'End weights')
    dump(root/'complete.json',dict(finished=now(),epochs=12,step=1500,initial=initial,heads=heads,
        source=digest,config=sha(root/'config.json'),signature=sig))
    event(root,'complete',sha256=sha(root/'complete.json'))
