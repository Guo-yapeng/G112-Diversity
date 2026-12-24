"""Experiment identity, crash-safe writes, offline construction, and v2-only checkpoints."""
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import uuid

import numpy as np
import cv2
import torch

import v2_entry as v
from v2_batches import BUDGET, EXPERIMENTS, HEIGHT, WIDTH
from v2_validate import METRIC

ROOT = v.HERE/'stage1'
require = v.require
SOURCES = ['v2_entry.py','v2_batches.py','v2_metrics.py','v2_validate.py','v2_run.py',
           'v2_train.py','v2_stage.py','v2_preflight.py']
CONFIG = v.VENDOR/'configs/dfine/objects365/dfine_hgnetv2_l_obj2coco.yml'


def environment(seed):
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled')
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'Need a BF16-capable CUDA device')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    seed_all(seed)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')


def encode(data):
    return json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':'))


def identity(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def write_atomic(path, writer):
    temp=path.with_name(path.name+'.pending-'+uuid.uuid4().hex)
    with temp.open('xb') as file:
        writer(file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp,path)
    fd=os.open(str(path.parent),os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def dump(path,obj):
    write_atomic(path,lambda f:f.write((json.dumps(obj,indent=2,allow_nan=False)+'\n').encode()))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def event(run,kind,**fields):
    row=dict(time=now(),event=kind,**fields)
    with (run/'events.jsonl').open('a',encoding='utf-8') as f:
        f.write(encode(row)+'\n')
        f.flush()
        os.fsync(f.fileno())
    dump(run/'status.json',row)
    show={k:val for k,val in row.items() if k not in ('losses','per_class','sampling')}
    print(encode(show),flush=True)


def code_hashes():
    files={p:v.sha(v.HERE/p) for p in SOURCES}
    files['model_gate']=v.sha(v.GATES)
    require(files['model_gate']==v.GATES_HASH,'Gated model source changed')
    files['dfine']=identity({p.relative_to(v.VENDOR).as_posix():v.sha(p)
               for folder in ('src','configs') for p in sorted((v.VENDOR/folder).rglob('*'))
               if p.suffix in ('.py','.yml','.yaml') and p.is_file()})
    return files


def config(exp,fold=0,epochs=60,batch=4,workers=5,probe=False):
    require(exp in EXPERIMENTS and fold in (0,1,2),'Bad phase or fold')
    require(batch in (2,4,8) and 1<=epochs<=200 and 0<=workers<=8,'Unsupported budget')
    mode,noise,balance=EXPERIMENTS[exp]
    return dict(phase='dfine_l_v2_stage1',exp=exp,mode=mode,degrade=noise,balance=balance,
                fold=fold,epochs=epochs,batch=batch,workers=workers,seed=42,accumulate=16//batch,
                samples_per_epoch=16 if probe else BUDGET, probe=probe, lr=2e-4,min_lr=1e-5,
                weight_decay=1e-4,clip=1.,warmup_epochs=5,ema_decay=.9999,ema_tau=1000.,
                precision='BF16-forward-FP32-loss',optimizer='AdamW',input_hw=[HEIGHT,WIDTH],
                init='random',pretrained=False,train_labels='v2',val_labels='official',
                metric=METRIC,model='D-FINE-L', v2=v.INPUT_HASH,source=v.SOURCE_HASH,
                code=code_hashes(), torch=str(torch.__version__), cuda=str(torch.version.cuda),
                numpy=np.__version__,opencv=cv2.__version__,gpu=torch.cuda.get_device_name(0),
                python=str(sys.version.split()[0]),val_interval=5)


def safe_run(run):
    require(run.is_absolute() and run.resolve()==run and run.parent.parent==ROOT
            and run.name in EXPERIMENTS, 'Expected a v2 stage1 run directory')


def verify_run(run):
    safe_run(run)
    v.verify_inputs()
    cfg=read(run/'config.json')
    require(cfg==config(run.name,**{k:cfg[k] for k in ('fold','epochs','batch','workers','probe')}),
            'Input, implementation, environment or run identity changed')
    return cfg


def parameter_digest(model):
    h=hashlib.sha256()
    for key,param in model.named_parameters():
        h.update(key.encode())
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def scratch_model():
    # Restrict construction itself, including any inherited library hooks.
    with patch.object(torch,'load',side_effect=RuntimeError('No checkpoint initialization')), \
         patch.object(torch.hub,'load_state_dict_from_url',side_effect=RuntimeError('Offline only')):
        net=v.make_dfine('l',(HEIGHT,WIDTH))
    for p in net.gated.detector.backbone.parameters():
        require(p.requires_grad,'A randomly initialized backbone was frozen')
    return net


def criterion():
    from src.core import YAMLConfig
    cfg=YAMLConfig(str(CONFIG),num_classes=12,remap_mscoco_category=False,
                   eval_spatial_size=[HEIGHT,WIDTH],HGNetv2={'pretrained':False,'freeze_at':-1,'freeze_norm':False})
    loss=cfg.criterion
    require(loss.num_classes==12 and set(loss.losses)=={'vfl','boxes','local'}, 'Unexpected criterion')
    return loss.cuda()


def optimizer(net,cfg):
    decay,nodecay=[],[]
    for key,p in net.named_parameters():
        if p.requires_grad:
            (nodecay if p.ndim<2 or key.endswith('.bias') else decay).append(p)
    return torch.optim.AdamW([dict(params=decay),dict(params=nodecay,weight_decay=0.)],
            lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=True)


def rate(cfg,step):
    per=cfg['samples_per_epoch']//16
    end=per*cfg['epochs']
    warm=min(cfg['warmup_epochs']*per,max(1,end//5))
    if step<=warm:
        return cfg['lr']*(.05+.95*step/warm)
    ratio=(1+math.cos(math.pi*(step-warm)/max(1,end-warm)))/2
    return cfg['min_lr']+(cfg['lr']-cfg['min_lr'])*ratio


@torch.no_grad()
def update_ema(ema,net,cfg,step):
    d=cfg['ema_decay']*(1-math.exp(-step/cfg['ema_tau']))
    moving,values=[],[]
    for shadow,p in zip(ema.parameters(),net.parameters()):
        if p.requires_grad:
            moving.append(shadow)
            values.append(p.detach())
    torch._foreach_lerp_(moving,values,1-d)
    # D-FINE includes infinite positional anchors. Never take EMA of those.
    for (key,shadow),buf in zip(ema.named_buffers(),net.buffers()):
        if key.endswith(('running_mean','running_var')):
            shadow.lerp_(buf,1-d)
        else:
            shadow.copy_(buf)


def space():
    free=shutil.disk_usage(v.HERE).free
    require(free>2*1024**3,'Less than 2 GiB free. No old runs will be removed.')
    return round(free/1024**3,2)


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
