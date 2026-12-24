"""Dedicated pretrained stage. Frozen random-control sources are not modified."""
from pathlib import Path
import sys
import platform
import numpy as np
import cv2
import torch
import v2_entry as v
from v2_run import (environment,seed_all,now,identity,write_atomic,dump,read,event,
                    parameter_digest,criterion,rate,update_ema,space)
from v2_batches import BUDGET, HEIGHT, WIDTH, EXPERIMENTS as BASE
from v2_validate import METRIC
from pt_transfer import DIGEST, ORIGIN, PEAK, optimizer, initialize, rates, schedule_backbone

require=v.require
ROOT=v.HERE/'pretrained1'
EXPERIMENTS={'P'+suffix:BASE['E'+suffix] for suffix in ('01','04','02','03','05','06')}
SOURCES=['v2_entry.py','v2_batches.py','v2_metrics.py','v2_validate.py','v2_run.py','v2_preflight.py','v2_stage.py','v2_train.py',
         'pt_transfer.py','pt_run.py','pt_train.py','pt_validate.py','pt_stage.py','pt_preflight.py']


def code_hashes():
    files={p:v.sha(v.HERE/p) for p in SOURCES}
    files['model_gate']=v.sha(v.GATES)
    require(files['model_gate']==v.GATES_HASH,'Gated model source changed')
    files['dfine']=identity({p.relative_to(v.VENDOR).as_posix():v.sha(p)
               for folder in ('src','configs') for p in sorted((v.VENDOR/folder).rglob('*'))
               if p.suffix in ('.py','.yml','.yaml') and p.is_file()})
    return files


def config(exp,fold=0,epochs=36,batch=8,workers=5,probe=False):
    require(exp in EXPERIMENTS and fold in (0,1,2),'Bad phase or fold')
    require(batch in (2,4,8) and 1<=epochs<=200 and 0<=workers<=8,'Unsupported budget')
    mode,noise,balance=EXPERIMENTS[exp]
    return dict(phase='dfine_l_v2_pretrained1',exp=exp,mode=mode,degrade=noise,balance=balance,
                fold=fold,epochs=epochs,batch=batch,workers=workers,seed=42,accumulate=16//batch,
                samples_per_epoch=16 if probe else BUDGET, probe=probe, lr=2e-4,min_lr=1e-5,
                weight_decay=1e-4,clip=1.,warmup_epochs=2,freeze_epochs=2,peaks=PEAK,ema_decay=.9999,ema_tau=1000.,
                precision='BF16-forward-FP32-loss',optimizer='AdamW',input_hw=[HEIGHT,WIDTH],
                init=ORIGIN,weight_sha256=DIGEST,pretrained=True,train_labels='v2',val_labels='official',
                metric=METRIC,model='D-FINE-L', v2=v.INPUT_HASH,source=v.SOURCE_HASH,
                code=code_hashes(), torch=str(torch.__version__), cuda=str(torch.version.cuda),
                numpy=np.__version__,opencv=cv2.__version__,gpu=torch.cuda.get_device_name(0),
                python=str(sys.version.split()[0]),val_interval=5)


def safe_run(run):
    require(run.is_absolute() and run.resolve()==run and run.parent.parent==ROOT
            and run.name in EXPERIMENTS, 'Expected a v2 pretrained run directory')


def verify_run(run):
    safe_run(run)
    v.verify_inputs()
    cfg=read(run/'config.json')
    require(cfg==config(run.name,**{k:cfg[k] for k in ('fold','epochs','batch','workers','probe')}),
            'Input, implementation, environment or run identity changed')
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
