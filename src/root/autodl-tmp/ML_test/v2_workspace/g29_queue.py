"""G29. Infer once from the preselected epoch-20 full-data EMA, export six packages.
Run 'replay' once, then '--check' after the training plan exists, then no arguments.
This queue never starts a trainer, evaluates labels, fits scores or submits files.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
from zipfile import ZipFile

import g28_queue as q
from g28_queue import HERE, check, put, read, sha
import g28_r24_arms as arms
import g28_combine as stage
import g28_test as inference

ROOT=Path(os.environ['G29']).resolve(strict=True)
OLD=Path(os.environ['G28']).resolve(strict=True)
B=ROOT/'B'
Q=ROOT/'queue'
q.Q=Q
EPOCH=20
TAGS={k:'G29-'+k for k in ('Protect','Box','Matched','Support','Joint','Single')}
TEST_MANIFEST='045ad04a638d8683577c7de6f3c318f572f17c08766ab139ce2fd0b8ade941eb'
EXPORT_MANIFEST='e86175088fd212fd93971d15e455a49526d8a2a1a479558a9e0336b21e375f63'
V2='8264aea1475bf026093f2d547251ac26bddaa5f7fd0a083ef755a7e52be2ae9f'
COCO='c0d0f45fa62b785126db5b40f5530866fecaab2d340cea812d2ba5f0f5646163'


def files():
    names=('g29_queue.py','g28_queue.py','g28_test.py','g28_model.py','g28_combine.py',
           'g28_r24_arms.py','g28_extra.py','g28_mix.py','g21_ir.py','final_export70.py',
           'final_views70.py','v2_validate.py','v2_run.py','v2_entry.py','t12_views.py',
           't12_fusion.py','train_prep/modalities.py')
    return {s:sha(HERE/s) for s in names}


def roster():
    check(sha(stage.REFERENCE)==stage.WINNER,'Unexpected G25-A')
    return stage.test_names(HERE.parent/'datasets/test')


def export(dest,source):
    with patch.object(arms,'TAGS',TAGS):
        result=arms.process('test',dest,source)
    check(not result['submitted'] and result['plan']['source']['sha256']==sha(source),'Source changed')
    names=[Path(n).stem+'.txt' for n in roster()]
    check(result['packages']==read(dest/'receipts.json'),'Package receipt mismatch')
    for k,tag in TAGS.items():
        item=result['packages'][tag]
        path=dest/'exports'/tag/'results.zip'
        check(item['arm']==k and item['images']==1000 and path==dest/item['file']
              and sha(path)==item['sha256'] and path.stat().st_size==item['size'],'Invalid package '+tag)
        with ZipFile(path) as z:
            check(z.namelist()==names and z.testzip() is None and
                  all(len(z.read(f).splitlines())==100 for f in names),'Archive contents '+tag)
    return result


def replay():
    # Test predictions only. Compare decompressed bytes so ZIP timestamps are irrelevant.
    ref=OLD/'round24'
    check(sha(ref/'test/summary.json')==TEST_MANIFEST and sha(ref/'export/summary.json')==EXPORT_MANIFEST,
          'Unexpected G28-R24 replay source')
    source=ref/'test/test.json.gz'
    prior=read(ref/'test/summary.json')
    old=read(ref/'export/summary.json')
    code=files()
    check(sha(source)==prior['snapshot']['sha256']==old['plan']['source']['sha256']
          and prior['plan']['checkpoint']['epoch']==20 and prior['inputs']==inference.G25_INPUTS,
          'Unexpected fixture predictions')
    check(all(code[k]==v for k,v in {**prior['plan']['code'],**old['plan']['code']}.items()),'Code drift')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest=Path(tmp)/'export'
        new=export(dest,source)
        check(new['changes']==old['changes'],'Fusion statistics changed')
        for key,tag in TAGS.items():
            anchor=old['packages'][arms.TAGS[key]]
            previous=ref/'export'/anchor['file']
            check(sha(previous)==anchor['sha256'],'Fixture package drift')
            with ZipFile(previous) as a,ZipFile(dest/new['packages'][tag]['file']) as b:
                check(a.namelist()==b.namelist() and all(a.read(f)==b.read(f) for f in a.namelist()),
                      'Different prediction text '+tag)
    check(code==files(),'Replayed code changed')
    put(ROOT/'replay.json',dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),fixture_only=True,
        prior_test=TEST_MANIFEST,prior_export=EXPORT_MANIFEST,source=sha(source),code=code,
        equal_txt=6000,tags=TAGS,submitted=False))
    print('G29_REPLAY_OK',flush=True)


def training_plan():
    cfg=read(B/'plan.json')
    check(cfg['run']=='G29' and cfg['data']==V2 and cfg['n_train']==2000 and cfg['seed']==42
          and cfg['epochs']==24 and cfg['initial_stop']==EPOCH and cfg['steps_per_epoch']>0
          and cfg['coco_sha']==COCO,'Unexpected G29 schedule, training data or initialization')
    check(cfg['code'] and all(sha(HERE/s)==h for s,h in cfg['code'].items()),'Training code changed')
    return cfg


def prepare():
    cfg=training_plan()
    check(sha(OLD/'model.safetensors')==COCO,'Official weights changed')
    dry=read(ROOT/'replay.json')
    check(dry['code']==files() and dry['equal_txt']==6000 and dry['tags']==TAGS
          and dry['prior_test']==TEST_MANIFEST and dry['prior_export']==EXPORT_MANIFEST,'Replay required')
    roster()
    setups=[r for line in (B/'events.jsonl').read_text().splitlines()
            if line and (r:=json.loads(line))['event']=='setup']
    check(setups and setups[-1]['stop']==EPOCH and read(B/'status.json')['event']!='failed','Wrong trainer')
    return dict(run='G29',code=dry['code'],training_plan=sha(B/'plan.json'),train_pid=setups[-1]['pid'],
                steps_per_epoch=cfg['steps_per_epoch'],epoch=EPOCH,selection='Fixed in advance',
                data=V2,n_train=2000,primary='Protect',tags=TAGS,reference=stage.WINNER,
                test_names=stage.TEST_NAMES,expected_inputs=inference.G25_INPUTS,
                rule=dict(base=arms.mix.RULE,protect_keep=list(arms.extra.KEEP)),validation=False,submitted=False)


def await_completion(plan):
    pid=plan['train_pid']
    q.event('waiting_for_epoch_20',train_pid=pid)
    while True:
        state=read(B/'status.json')
        check(state['event']!='failed','Trainer failed '+str(state))
        if state['event']=='complete':
            break
        if not Path('/proc',str(pid)).is_dir():
            check(read(B/'status.json')['event']=='complete','Trainer exited before completion')
            break
        time.sleep(15)
    result=read(B/'summary_020.json')
    check(result==read(B/'summary.json') and result['epoch']==result['best_epoch']==EPOCH
          and result['step']==EPOCH*plan['steps_per_epoch'],'Expected epoch 20')
    check(result['full']==sha(B/'full_020.pt') and result['best_sha256']==sha(B/'ema_020.pt'),
          'Bad full or EMA checkpoint')
    training_plan()
    return result


def run_stage(plan,tag,args,gpu=False):
    check(plan['code']==files() and plan['training_plan']==sha(B/'plan.json'),'Code or plan drift')
    check(shutil.disk_usage(ROOT).free>3*2**30,'Low system disk space')
    q.event('running',stage=tag)
    env=os.environ.copy()
    if not gpu:
        env['CUDA_VISIBLE_DEVICES']=''
    with (ROOT/(tag+'.log')).open('xb') as f:
        subprocess.run([sys.executable,'-B','-u',*args],cwd=HERE,env=env,
                       stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
    dest=ROOT/tag
    status=read(dest/'status.json')
    check(status['event']=='complete' and status['sha256']==sha(dest/'summary.json'),'Stage failed '+tag)
    q.event('done',stage=tag,sha256=status['sha256'])
    return read(dest/'summary.json')


def main():
    plan=prepare()
    put(Q/'plan.json',plan)
    train=await_completion(plan)
    q.event('selected',epoch=EPOCH,sha256=train['best_sha256'])
    test=run_stage(plan,'test',[HERE/'g28_test.py',B,ROOT/'test'],gpu=True)
    meta=test['plan']
    source=ROOT/'test/test.json.gz'
    check(meta['checkpoint']['sha256']==train['best_sha256'] and meta['checkpoint']['epoch']==EPOCH
          and meta['checkpoint']['summary']==sha(B/'summary_020.json') and meta['v2']==V2
          and meta['pretrained']==COCO and meta['view']=='native' and meta['precision']=='FP32'
          and not meta['tf32'] and (meta['width'],meta['height'],meta['batch'])==(1536,864,2),
          'Wrong inference conditions')
    check(test['images']==1000 and test['detections']==100000 and test['inputs']==inference.G25_INPUTS
          and meta['names_sha256']==stage.TEST_NAMES and test['snapshot']['sha256']==sha(source),
          'Test input or snapshot mismatch')
    result=run_stage(plan,'export',[HERE/'g29_queue.py','export'])
    check(result['plan']['source']['sha256']==test['snapshot']['sha256'] and files()==plan['code'],
          'Prediction or source drift')
    put(Q/'summary.json',dict(epoch=EPOCH,train_summary=sha(B/'summary_020.json'),
        ema_sha256=train['best_sha256'],full_sha256=train['full'],predictions=test['snapshot'],
        primary='G29-Protect',packages=result['packages'],validation=False,submitted=False))
    q.event('complete',epoch=EPOCH,packages=list(result['packages']),submitted=False)


if __name__=='__main__':
    check(__debug__ and ROOT!=OLD,'Expected G29 directory and assertions enabled')
    os.umask(0o077)
    if sys.argv[1:]==['replay']:
        replay()
    elif sys.argv[1:]==['--check']:
        cfg=prepare()
        print('G29_QUEUE_CHECK_OK',cfg['train_pid'],cfg['steps_per_epoch'],flush=True)
    elif sys.argv[1:]==['export']:
        export(ROOT/'export',ROOT/'test/test.json.gz')
    else:
        check(len(sys.argv)==1,'Use replay, --check or no arguments')
        Q.mkdir(mode=0o700)
        try:
            main()
        except BaseException as exc:
            q.event('failed',error=repr(exc))
            raise
