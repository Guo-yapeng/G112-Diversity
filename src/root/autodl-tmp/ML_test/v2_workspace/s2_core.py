"""D-FINE-L phase 2. Only official detector transfer and this run's own checkpoints."""
from collections import Counter
from unittest.mock import patch

import torch
import v2_entry as v
import pt_run as phase1
from v2_run import (CONFIG,seed_all,environment,now,identity,write_atomic,dump,read,event,
                    parameter_digest,space)
from pt_transfer import (WEIGHT,DIGEST,ORIGIN,CLASS,GEOMETRY,group_name,official,optimizer)
from v2_entry import require

ROOT=v.HERE/'pretrained2'
INIT='1d41d344f03816ba2120a6970b58bbb3519be18de5d85504071c439375bf2e60'
EXPERIMENTS={'S01':([576,1024],36),'S02':([864,1536],36),'S03':([864,1536],72)}
SOURCES=['s2_core.py','s2_views.py','s2_train.py','s2_queue.py']
BASE_CODE='b3c6bb532d1d4040bee55796da6c467bf465518188afa2d72be64d1db6c623ed'


def code_hashes():
    src=phase1.code_hashes()
    require(identity(src)==BASE_CODE,'Phase 1 dependencies have changed')
    return {**src,**{p:v.sha(v.HERE/p) for p in SOURCES}}


def config(exp,batch,probe=False):
    require(exp in EXPERIMENTS and batch in (4,8),'Unknown experiment or batch')
    require(exp!='S01' or batch==8,'Control needs batch 8')
    shape,epochs=EXPERIMENTS[exp]
    cfg=phase1.config('P04',fold=0,epochs=4 if probe else epochs,batch=batch,
                      workers=2 if probe else 5,probe=probe)
    cfg.update(phase='dfine_l_v2_pretrained2',exp=exp,code=code_hashes(),balance=True,
               input_hw=shape,validation_batch=8,reference_hw=[576,1024],schedule='cosine',
               recheck='best-fp32-no-tf32',seed=42)
    require(cfg['mode']=='gated' and not cfg['degrade'] and cfg['batch']*cfg['accumulate']==16,
            'Not the specified comparison')
    return cfg


def initialize(cfg):
    height,width=cfg['input_hw']
    with patch.object(torch,'load',side_effect=RuntimeError('Unexpected checkpoint read')), \
         patch.object(torch.hub,'load_state_dict_from_url',side_effect=RuntimeError('Offline only')):
        model=v.make_dfine('l',(height,width))
    before=parameter_digest(model)
    net=model.gated.detector
    raw=official()
    target=net.state_dict()
    require(not raw.keys()-target.keys(),'Extraneous keys in official state')
    counters=sorted(target.keys()-raw.keys())
    require(len(counters)==80 and all(k.startswith('backbone.') and k.endswith('.num_batches_tracked')
            for k in counters),'Unexpected missing tensors')
    exclude=sorted(k for k in target if k.startswith(CLASS) or k in GEOMETRY)
    require(len(exclude)==17 and all(raw[k].shape!=target[k].shape for k in exclude),'Unexpected detector layout')
    fresh={k:target[k].clone() for k in counters+exclude}
    loaded={}
    for k,t in raw.items():
        if k in exclude:
            continue
        require(t.shape==target[k].shape and t.dtype==target[k].dtype and bool(torch.isfinite(t).all()),
                'Incompatible or non-finite tensor: '+k)
        loaded[k]=t
    require(len(loaded)==1156,'Unexpected transfer coverage')
    net.load_state_dict({**fresh,**loaded},strict=True)
    for k,t in net.state_dict().items():
        require(torch.equal(t,loaded[k] if k in loaded else fresh[k]),'Value mismatch: '+k)
    count=sum((height//s)*(width//s) for s in (8,16,32))
    require(net.decoder.anchors.shape==(1,count,4) and net.decoder.valid_mask.shape==(1,count,1),
            'Detector grid differs from input shape')
    require(tuple(net.encoder.eval_spatial_size)==(height,width),'Encoder resolution mismatch')
    by_group=Counter()
    for key,p in model.named_parameters():
        group=group_name(key)
        copied=key.removeprefix('gated.detector.') in loaded
        require(copied == (group in ('backbone','encoder','decoder')),'Bad scope: '+key)
        by_group[group]+=p.numel()
    report=dict(sha256=DIGEST,source=ORIGIN,weight_key='model',file_bytes=WEIGHT.stat().st_size,
                anchors=count,input_hw=cfg['input_hw'],
                source_entries=len(raw),loaded_entries=len(loaded),loaded_keys=sorted(loaded),
                skipped_incompatible=exclude,new_bn_counters=counters,
                transferred_numel=sum(by_group[k] for k in ('backbone','encoder','decoder')),
                parameter_numel=dict(by_group),initial_sha256=before,
                parameter_sha256=parameter_digest(model))
    require(report['parameter_sha256']!=before,'Model was not initialized')
    require(report['parameter_sha256']==INIT,'Unexpected post-transfer parameters')
    return model,report


def criterion(shape):
    from src.core import YAMLConfig
    cfg=YAMLConfig(str(CONFIG),num_classes=12,remap_mscoco_category=False,
                   eval_spatial_size=list(shape),HGNetv2={'pretrained':False,'freeze_at':-1,'freeze_norm':False})
    loss=cfg.criterion
    require(loss.num_classes==12 and set(loss.losses)=={'vfl','boxes','local'}, 'Unexpected criterion')
    return loss.cuda()


def safe_run(run):
    require(run.is_absolute() and run.resolve()==run and run.parent.parent==ROOT
            and run.name in EXPERIMENTS,'Unsafe phase 2 path')


def verify_run(run):
    safe_run(run)
    v.verify_inputs()
    cfg=read(run/'config.json')
    require(cfg==config(run.name,cfg['batch'],cfg['probe']),'Input, code, device or identity changed')
    return cfg


def save(run,tag,cfg,epoch,step,best,ema,net=None,opt=None):
    safe_run(run)
    space()
    require(tag in ('best','last'),'Bad checkpoint name')
    obj=dict(run=str(run),signature=identity(cfg),tag=tag,epoch=epoch,step=step,
             best=best,ema=ema.state_dict())
    if tag=='last':
        obj.update(net=net.state_dict(),optimizer=opt.state_dict())
    path=run/(tag+'.pt')
    write_atomic(path,lambda f:torch.save(obj,f))
    dump(run/(tag+'.json'),dict(tag=tag,epoch=epoch,step=step,sha256=v.sha(path),
                              signature=identity(cfg),run=str(run)))


def read_checkpoint(run,tag,cfg):
    safe_run(run)
    require(tag in ('best','last'),'Only same-run snapshots may be opened')
    header=read(run/(tag+'.json'))
    require(header['run']==str(run) and header['tag']==tag and header['signature']==identity(cfg),
            'Other experiment or configuration')
    path=run/(tag+'.pt')
    require(v.sha(path)==header['sha256'],'Bad checkpoint digest')
    state=torch.load(path,map_location='cpu',weights_only=True)
    require(all(state[k]==header[k] for k in ('run','tag','signature','epoch','step')),
            'Checkpoint provenance mismatch')
    require(state['step']==state['epoch']*(cfg['samples_per_epoch']//16),'Partial epoch checkpoint')
    return state
