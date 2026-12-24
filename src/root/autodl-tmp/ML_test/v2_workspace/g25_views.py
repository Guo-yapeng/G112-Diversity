"""Only the 2048px view changes. Offline v2 validation and test-only inference."""
import fcntl
import gc
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import g24_export as e
import g24_train as train
import t12_views as tv
import v2_entry as v
from v2_entry import require,sha,HERE
from v2_run import read,dump,event,now,identity,environment

P=Path('/root/v2_g24_1218_b')
ROOT=Path(os.environ['G25'])
IR=e.IR
S03=tv.ROOT/'t12_s03_v2_f0_1217_a'
PAIRED='f9cda4a0399f4896534484c38db71c1aa8081d8d6ea77a104eca17ccf5f4b4cc'
TEST='718d7326968c1721de511b802e1a050c334828c9a42bfce9483ceab58bd9c169'
G24='d577e62c1fd04798da3cf1d8a513013672b0f730f49fcd6129ee8e126cd80984'
OLD='6e89fda32b2ee136040cd2729d6fc1096a53cfca20d33da6b061b112e64a8bd7'
PREV='G24-F0-Large-Curve125'
ARMS={'A':'L70','B':'G24-Off','C':'G01'}
TAGS={k:'G25-'+k+'-'+s+'-Large' for k,s in ARMS.items()}
RULE=dict(width=2048,height=1152,flip=False,batch=8,tf32=False,precision='fp32',
          fixed=['native','flip','small','tiles','auxiliary','Curve125'],arms=ARMS,train=False,
          control=PREV,labels=['official','v2'],v2=v.INPUT_HASH,fold=0,seed=42)

def preflight():
    require(__debug__ and ROOT.parent==Path('/root') and ROOT.name.startswith('v2_g25_'),'Invalid job')
    for d,h in [(P,G24),(P/'paired',PAIRED),(P/'export',TEST)]:
        require(sha(d/'summary.json')==read(d/'status.json')['sha256']==h,'Previous record changed')
    train_meta=read(P/'summary.json')
    old=read(P/'export/summary.json')
    for source in [train_meta,old]:
        require(all(sha(HERE/k)==h for k,h in source['code'].items()),'Model code changed')
    require(old['packages'][PREV]['sha256']==sha(P/'export/exports'/PREV/'results.zip')==OLD,'Reference drift')
    weights=old['weights']
    require(weights['G24']==sha(P/'G24/epoch_008_ema.pt')==train_meta['ema'][-1]['sha256'] and
            weights['L70']==sha(tv.SOURCE/'best.pt')==tv.WEIGHT and
            weights['G01']==sha(e.queue.CONTROL/'G01/epoch_008_ema.pt'),'Wrong weights')
    roster=read(P/'roster.json')
    require(roster==read(tv.SOURCE/'roster.json')==read(e.queue.CONTROL/'roster.json') and
            len(roster['train'])==1333 and len(roster['val'])==667,'Wrong fold')
    return dict(start=now(),rule=RULE,paired=PAIRED,winner=OLD,source=TEST,train=G24,roster=identity(roster),
                code=sha(Path(__file__)),weights={k:weights[k] for k in ['L70','G24','G01']})


def weights(key):
    name='G24' if key=='B' else ARMS[key]
    state=e.get_weights(P,name)
    if key=='B':
        w=state['ema']['gated.detail.project.weight']
        require(float(w.norm())>0,'Empty branch')
        w.zero_()
    return state


def build(state,width):
    require(width==2048,'Only 2048px allowed')
    fn=train.rebuilt if state['name']=='G24' else train.build
    model,proof=fn(state['ema'],width)
    if state['name']=='G24':
        require(float(model.gated.detail.project.weight.detach().norm())==0,'Branch active')
    return model,proof


def validate(dest):
    v.verify_inputs()
    ref=tv.load_reference()
    ds=v.V2Dataset(0,'val',width=2048)
    require(ds.data.names==read(P/'roster.json')['val'],'Split missing')
    model,geometry=build(weights('B'),2048)
    loader=tv.make_loader(ds,8,8,42)
    item=tv.infer(dest,'B',model,loader,False,ref['scores'],geometry)
    return dict(B=item)


def export(dest):
    _,inputs=e.verify()
    with patch.object(e.o.frames,'unpack',e.g21_ir.unpack), patch.object(e.o.frames,'DEST',dest):
        memory,digest=e.o.frames.preload(e.old.NAMES)
        require(digest==inputs['input_digest']==identity(read(IR/'inputs.json')),'Test inputs changed')
        require(read(P/'export/plan.json')['inputs']==digest,'Previous export inputs changed')
        results={}
        with patch.object(e.o.frames.tv,'build',build):
            for arm in ARMS:
                event(dest,'start_2048',arm=arm)
                meta=e.o.frames.execute(memory,e.old.NAMES,{arm:weights(arm)},2048,['large'])
                results[arm]=meta[arm+'_large']
                dump(dest/(arm+'_ready.json'),dict(view=results[arm],input_digest=digest))
                gc.collect()
                torch.cuda.empty_cache()
    return results


def main(mode):
    os.umask(0o077)
    ROOT.mkdir(mode=0o700,exist_ok=True)
    dest=ROOT/mode
    dest.mkdir(mode=0o700)
    try:
        with (HERE/'stage1/single_gpu.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            environment(42)
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            event(dest,'checking',mode=mode,gpu=torch.cuda.get_device_name(0))
            plan=preflight()
            dump(dest/'plan.json',plan)
            results=(validate if mode=='validation' else export)(dest)
            dump(dest/'summary.json',dict(plan=plan,views=results,finished=now(),training=False,submitted=False))
            event(dest,'complete',sha256=sha(dest/'summary.json'))
    except BaseException as ex:
        event(dest,'failed',error=repr(ex))
        raise


if __name__=='__main__':
    mode=sys.argv[1]
    require(mode in ('validation','test'),'Mode')
    main(mode)
