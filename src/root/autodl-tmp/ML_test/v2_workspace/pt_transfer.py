"""Verified, offline transfer of the original D-FINE-L Objects365 to COCO detector."""
from collections import Counter
import hashlib
import io
import torch
import v2_entry as v
from v2_run import scratch_model, parameter_digest, identity

WEIGHT=v.PROJECT/'checkpoints/dfine_l_obj2coco.pth'
ORIGIN='https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_l_obj2coco.pth'
DIGEST='2764d951e1340d86797310d9617df0fe9bb4c7b19a46cecf78700e015c09bd09'
CLASS=('decoder.enc_score_head.', 'decoder.dec_score_head.', 'decoder.denoising_class_embed.')
GEOMETRY=('decoder.anchors','decoder.valid_mask')
PEAK={'backbone':1e-5,'encoder':5e-5,'decoder':1e-4,'head':2e-4,'sensor':2e-4}
require=v.require


def official():
    require(WEIGHT.resolve(strict=True)==WEIGHT and WEIGHT.is_file(),'Unsafe initial model location')
    blob=WEIGHT.read_bytes()
    require(len(blob)==126069154 and hashlib.sha256(blob).hexdigest()==DIGEST,'Unexpected initial weights')
    # Verify and deserialize the exact same bytes. No URL fetch and no cache fallback.
    obj=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True)
    require(set(obj)=={'model'} and len(obj['model'])==1173, 'Expected original official D-FINE-L')
    return obj['model']


def group_name(name):
    prefix='gated.detector.'
    if name.startswith(prefix):
        k=name[len(prefix):]
        if k.startswith(CLASS):
            return 'head'
        name=k.partition('.')[0]
        require(name in ('backbone','encoder','decoder'),'Unexpected detector layer')
        return name
    require(name.startswith(('gated.ir.','gated.depth.','gated.fusion.')), 'Unexpected auxiliary branch')
    return 'sensor'


def initialize():
    model=scratch_model()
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
    require(net.decoder.anchors.shape[1]==12096 and net.decoder.valid_mask.shape[1]==12096,
            'Anchor grid must be 576x1024')
    by_group=Counter()
    for key,p in model.named_parameters():
        group=group_name(key)
        copied=key.removeprefix('gated.detector.') in loaded
        require(copied == (group in ('backbone','encoder','decoder')),'Bad scope: '+key)
        by_group[group]+=p.numel()
    report=dict(sha256=DIGEST,source=ORIGIN,weight_key='model',file_bytes=WEIGHT.stat().st_size,
                source_entries=len(raw),loaded_entries=len(loaded),loaded_keys=sorted(loaded),
                skipped_incompatible=exclude,new_bn_counters=counters,
                transferred_numel=sum(by_group[k] for k in ('backbone','encoder','decoder')),
                parameter_numel=dict(by_group),initial_sha256=before,
                parameter_sha256=parameter_digest(model))
    require(report['parameter_sha256']!=before,'Model was not initialized')
    return model,report


def optimizer(net,cfg):
    # Put the backbone in the optimizer before it is temporarily frozen.
    groups={}
    for key,p in net.named_parameters():
        if not p.requires_grad:
            continue
        family=group_name(key)
        decay=cfg['weight_decay'] if p.ndim>=2 and not key.endswith('.bias') else 0.
        peak=cfg['peaks'][family]
        g=groups.setdefault((family,decay),dict(family=family,peak=peak,params=[],param_names=[],
                                                weight_decay=decay,lr=peak))
        g['params'].append(p)
        g['param_names'].append(key)
    require({k for k,d in groups}==set(PEAK),'Missing optimizer family')
    return torch.optim.AdamW(list(groups.values()),lr=cfg['lr'],fused=True)


def schedule_backbone(net,epoch,cfg):
    frozen=epoch<=cfg['freeze_epochs']
    backbone=net.gated.detector.backbone
    backbone.requires_grad_(not frozen)
    backbone.train(not frozen)
    return frozen


def rates(opt,lr,cfg,frozen):
    result={}
    for g in opt.param_groups:
        g['lr']=0. if frozen and g['family']=='backbone' else lr*g['peak']/cfg['lr']
        result[g['family']]=g['lr']
    return result
