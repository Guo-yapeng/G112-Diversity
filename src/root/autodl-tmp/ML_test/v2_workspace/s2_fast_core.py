"""Extend only the input pipeline signature, preserving the signed phase 2 design."""
import json
from pathlib import Path

import s2_core as base
from s2_core import (require,read,dump,event,now,identity,initialize,criterion,optimizer,environment,
                     save,read_checkpoint,safe_run,seed_all,parameter_digest,space,ROOT,INIT,DIGEST)
import v2_entry as v
from s2_fast_check import loader_hashes
from s2_queue import ORDER,order_digest

EXPS=('S02','S03')
SOURCES=('s2_fast_core.py','s2_fast_train.py','s2_fast_queue.py')
IO_FIELDS={'code','workers','val_workers','prefetch_factor','input_storage'}
PROFILE=dict(workers=8,val_workers=6,prefetch_factor=2,input_storage='v2-fresh-ram-1536-r1')


def code_hashes():
    return {**base.code_hashes(),**loader_hashes(),**{n:v.sha(v.HERE/n) for n in SOURCES}}


def config(exp,probe=False):
    require(exp in EXPS,'Expected a high resolution experiment')
    data=base.config(exp,8,probe=probe)
    return dict({**data,**PROFILE},code=code_hashes())


def compare_to_original(new,original):
    changed={k for k in set(new)|set(original) if new.get(k)!=original.get(k)}
    require(changed==IO_FIELDS,'Non-loader change in experiment: '+str(sorted(changed)))
    require(new['input_hw']==[864,1536] and new['batch']==8 and new['accumulate']==2
            and new['balance'] and not new['degrade'] and new['weight_sha256']==DIGEST
            and new['v2']==v.INPUT_HASH and new['init']==original['init'],'Training contract drift')
    return sorted(changed)


def verify_run(run):
    safe_run(run)
    v.verify_inputs()
    cfg=read(run/'config.json')
    require(cfg==config(run.name,cfg['probe']),'Different code, input, hardware or plan')
    return cfg


def check_reference(folder,proof_dir):
    stage=read(folder/'stage.json')
    passed=read(folder.parent/stage['proof']/'passed.json')
    cpu=read(proof_dir/'passed.json')
    seq=read(proof_dir/'sampling.json')
    require(passed['passed'] and stage['proof_hash']==identity(passed)
            and stage['configs']==passed['configs'] and stage['code']==base.code_hashes(),
            'Base plan or source changed')
    require(cpu['passed'] and cpu['io_code']==loader_hashes() and cpu['code']==stage['code']
            and cpu['init']==INIT==stage['init'] and cpu['official']==DIGEST==stage['weight']
            and cpu['v2']==v.INPUT_HASH==stage['data'] and cpu['source']==v.SOURCE_HASH==stage['source']
            and cpu['order']==ORDER==order_digest(seq) and cpu['all_orders']==identity(seq)
            and len(seq)==72 and cpu['memory']['images']==2000 and cpu['memory']['raw_bitwise_equal'],
            'CPU parity proof invalid')
    for key in ('train','val'):
        trial=cpu['bench'][key]
        require(trial['before']['sha256']==trial['after']['sha256'] and trial['ratio']>1
                and trial['after']['workers']==PROFILE['workers' if key=='train' else 'val_workers'],
                'Throughput check invalid')
    return stage,cpu,seq
