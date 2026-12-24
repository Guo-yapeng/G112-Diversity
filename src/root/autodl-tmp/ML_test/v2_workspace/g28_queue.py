"""Gate G28-C on the frozen Fold 0 epoch-12 training receipt. Never submit or extend training."""
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

O=Path(os.environ['G28'])
B=O/'B'
HERE=Path(__file__).resolve().parent
Q=O/'queue'
SCRIPTS=['g28_queue.py','g28_test.py','g28_combine.py','g28_mix.py','g28_model.py',
         'g28_train.py','g28_probe.py','g21_ir.py','final_views70.py','final_export70.py','v2_validate.py',
         't12_views.py','t12_fusion.py','t12_eval.py','v2_metrics.py','dual_validate.py','g02_bootstrap.py']

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):
            h.update(block)
    return h.hexdigest()

def check(flag,reason):
    if not flag:
        raise ValueError(reason)

def put(path,data):
    interim=path.with_suffix('.draft')
    interim.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    os.replace(interim,path)

def event(kind,**kw):
    row=dict(event=kind,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw)
    print(json.dumps(row,allow_nan=False),flush=True)
    with (Q/'events.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    put(Q/'status.json',row)

def files():
    return {s:sha(HERE/s) for s in SCRIPTS}

def prepare():
    cfg=read(B/'plan.json')
    trial=read(O/'integration.json')
    check(cfg['run']=='G28-B' and cfg['initial_stop']==12 and cfg['fold']==0,'Unexpected train plan')
    check(trial['passed'] and trial['train_code']==sha(HERE/'g28_train.py'),'Integration receipt')
    check(all(sha(HERE/s)==value for s,value in cfg['code'].items()),'Training code drift')
    base=Path(os.environ['G25'])/'export/exports/G25-A-L70-Large/results.zip'
    check(sha(base)=='6bc43cc78242aeca543fe28b0758511982138ee293046aae1804cd83882bb619','G25-A changed')
    pid=read_first_pid()
    return dict(code=files(),train_plan=sha(B/'plan.json'),train_pid=pid,
                after='G28-B ep12, best Fold 0 official mAP of 4/8/12',
                reference=sha(base),continue_to_24=False,submit=False)

def read_first_pid():
    records=[json.loads(line) for line in (B/'events.jsonl').read_text().splitlines()]
    return [ev['pid'] for ev in records if ev['event']=='setup'][-1]

def wait(plan):
    event('waiting_for_epoch_12',pid=plan['train_pid'])
    while True:
        state=read(B/'status.json')
        check(state['event']!='failed','Training failed: '+str(state))
        if state['event']=='complete':
            break
        if not Path('/proc',str(plan['train_pid'])).is_dir():
            if read(B/'status.json')['event']=='complete':
                break
            raise RuntimeError('Training process stopped without completion')
        time.sleep(15)
    d=read(B/'summary_012.json')
    check(d==read(B/'summary.json') and d['epoch']==12 and d['step']==1008,'Wrong stop')
    check([s['epoch'] for s in d['scores']]==[4,8,12],'Missing snapshots')
    check(sha(B/'full_012.pt')==d['full'],'Resume snapshot mismatch')
    row=max(d['scores'],key=lambda k:k['official'])
    check(row['epoch']==d['best_epoch'] and row['ema_sha256']==d['best_sha256'],'Selection drift')
    check(sha(B/row['file'])==row['predictions_sha256'],'Validation predictions changed')
    return row

def stage(tag,script,args,plan,cpu):
    check(files()==plan['code'] and plan['train_plan']==sha(B/'plan.json'),'Source drift')
    check(shutil.disk_usage(O).free>3*2**30,'Low space')
    event('starting',stage=tag)
    env=os.environ.copy()
    if cpu:
        env['CUDA_VISIBLE_DEVICES']=''
    with (O/(tag+'.log')).open('xb') as stream:
        subprocess.run([sys.executable,'-B','-u',HERE/script,*args],env=env,cwd=HERE,
                       stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,check=True)
    folder=O/tag
    check(read(folder/'status.json')['event']=='complete','Incomplete '+tag)
    event('finished',stage=tag,sha256=sha(folder/'summary.json'))
    return read(folder/'summary.json')

def main():
    Q.mkdir(mode=0o700)
    try:
        plan=prepare()
        put(Q/'plan.json',plan)
        best=wait(plan)
        event('selected',**best)
        val=stage('paired','g28_combine.py',['val',O/'paired',B/best['file']],plan,True)
        arms=val['arms']
        check(arms['Single']['scores']==read(B/f"dual_{best['epoch']:03d}.json"),'Independent dual replay differs')
        check(set(arms)=={'control','Single','Support','Box','Matched','Joint'},'Ablations incomplete')
        table={}
        for key,arm in arms.items():
            s=arm['scores']
            table[key]=dict(official=s['map'],v2=s['dual']['v2']['map'],ap75=s['ap75'],
                            v2_ap75=s['dual']['v2']['ap75'],delta_pp=arm['delta']['official']['all']['delta_pp'],
                            v2_delta_pp=arm['delta']['v2']['all']['delta_pp'])
        put(Q/'metrics.json',table)
        test=stage('test','g28_test.py',[B,O/'test'],plan,False)
        check(test['plan']['checkpoint']['sha256']==best['ema_sha256'] and test['images']==1000
              and test['detections']==100000 and test['inputs']==test['plan']['inputs'],'Bad test provenance')
        export=stage('export','g28_combine.py',['test',O/'export',O/'test/test.json.gz'],plan,True)
        packages=export['packages']
        check(len(packages)==4 and all(sha(O/'export'/s['file'])==s['sha256'] and s['images']==1000
              for s in packages.values()),'Package integrity')
        put(Q/'summary.json',dict(best=best,table=table,packages=packages,submitted=False))
        event('complete',packages=list(packages),submitted=False)
    except BaseException as exc:
        event('failed',error=repr(exc))
        raise

if __name__=='__main__':
    main()
