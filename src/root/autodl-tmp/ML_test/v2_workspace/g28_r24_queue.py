"""Follow a verified G28-B resume from epoch 12. Never start a trainer or submit.
Keep all new scoring and export outputs separate from the finished 12-epoch run.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time

import g28_queue as q
from g28_queue import B,HERE,O,check,read,put,sha

R=O/'round24'
Q=R/'queue'
EVAL=(16,20,24)
METHODS=('Protect','Box','Matched','Support','Joint','Single')
EXTRA=('g28_extra.py','g28_r24_arms.py','g28_r24_queue.py','t06_hits.py','t12_stats.py')
ALGO='Best original-label mAP, earlier on ties. Report global best and export best new EMA only.'
ORIGIN='08e0107ef0672559c648e29a219398405c93ffeb8a1ade9690b47c990a10119e'
q.Q=Q

def files():
    return {**q.files(),**{s:sha(HERE/s) for s in EXTRA}}

def verify_plan():
    data=q.prepare()
    logged=read(O/'queue/plan.json')
    check(data['code']==logged['code'] and data['train_plan']==logged['train_plan'],'Stage-1 code drift')
    pre=read(R/'preflight.json')
    old=read(B/'summary_012.json')
    check(old==read(R/'before/summary.json') and old['full']==pre['resume']['sha256']==ORIGIN,'Parent mismatch')
    check(old['step']==1008 and sha(B/'full_012.pt')==ORIGIN,'Parent checkpoint changed')
    replay=read(R/'replay.json')
    check(replay['dual_equal'] and replay['equal_txt']==6000 and replay['epoch']==12,'Old outputs did not reproduce')
    check(sha(HERE/'g28_r24_arms.py')==replay['script'] and replay['extra']==sha(HERE/'g28_extra.py')
          and all(sha(HERE/k)==value for k,value in replay['code'].items()),'Replay code drift')
    history=[json.loads(line) for line in (B/'events.jsonl').read_text().splitlines() if line.strip()]
    setup=[e for e in history if e['event']=='setup'][-1]
    check(setup['pid']==data['train_pid'] and setup['resume'] and setup['stop']==24,'Expected resumed trainer')
    check(read(B/'status.json')['event']!='failed','Training process failed')
    return dict(code=files(),train_plan=data['train_plan'],train_pid=setup['pid'],setup_time=setup['time'],
                reference=data['reference'],parent=ORIGIN,checkpoints=list(EVAL),selection=ALGO,
                validation='Fold 0 identical predictions for official and v2, fixed 6 arms per new checkpoint',
                arms=list(METHODS),training=False,submitted=False)

def wait_for(plan,ep,final=False):
    target=B/('summary_024.json' if final else f'epoch_{ep:03d}.json')
    q.event('waiting',epoch=ep,final=final,train_pid=plan['train_pid'])
    while True:
        state=read(B/'status.json')
        check(state['event']!='failed','Failed trainer '+str(state))
        if target.exists() and (not final or state['event']=='complete'):
            break
        if not Path('/proc',str(plan['train_pid'])).is_dir():
            check(target.exists() and read(B/'status.json')['event']=='complete','Trainer lost before '+target.name)
            break
        time.sleep(12)
    record=read(target)
    check(record['epoch']==ep and record['step']==ep*84,'Epoch or step mismatch')
    return record

def stage(plan,name,script,args,cpu):
    dest=R/name
    check(read(B/'status.json')['event']!='failed','Training failure')
    check(files()==plan['code'] and sha(B/'plan.json')==plan['train_plan'],'Protocol drift')
    check(shutil.disk_usage(R).free>3*2**30,'Insufficient storage')
    q.event('running',stage=name)
    env=os.environ.copy()
    if cpu:
        env.update(CUDA_VISIBLE_DEVICES='',NUMBA_NUM_THREADS='2')
    with (R/(name+'.log')).open('xb') as f:
        subprocess.run([sys.executable,'-B','-u',HERE/script,*args],env=env,cwd=HERE,
                       stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
    check(read(dest/'status.json')['event']=='complete','Stage incomplete: '+name)
    q.event('done',stage=name,summary=sha(dest/'summary.json'))
    return read(dest/'summary.json')

def checkpoint(ep):
    record=read(B/f'epoch_{ep:03d}.json')
    result=record['dual']
    check(result['epoch']==ep and record['step']==ep*84,'Snapshot epoch drift')
    check(sha(B/result['file'])==result['predictions_sha256'] and
          sha(B/f'ema_{ep:03d}.pt')==result['ema_sha256'],'Snapshot changed')
    check(record['sampling']==read(B/'plan.json')['sampling'][str(ep)],'Sampling changed')
    return result

def measures(arms):
    check(set(arms)=={'control',*METHODS},'Incomplete arms')
    table={}
    for k,arm in arms.items():
        s=arm['scores']
        d=arm['delta']
        table[k]=dict(official=s['map'],v2=s['dual']['v2']['map'],ap75=s['ap75'],
                      v2_ap75=s['dual']['v2']['ap75'],delta_pp=d['official']['all']['delta_pp'],
                      v2_delta_pp=d['v2']['all']['delta_pp'])
    return table

def select(final,rows):
    check(final['scores']==read(B/'summary_012.json')['scores']+rows,'Wrong training history')
    check(sha(B/'full_024.pt')==final['full']==read(B/'last.json')['sha256'] and
          sha(B/'full_012.pt')==ORIGIN and read(B/'summary.json')==final,'Broken final receipt')
    best=max(final['scores'],key=lambda s:s['official'])
    chosen=max(rows,key=lambda s:s['official'])
    check(best['epoch']==final['best_epoch'] and best['ema_sha256']==final['best_sha256'],'Global selection drift')
    src=B/f"ema_{chosen['epoch']:03d}.pt"
    child=R/'selected'
    child.mkdir()
    os.link(src,child/src.name)
    check(sha(child/src.name)==chosen['ema_sha256'],'EMA selection changed')
    put(child/'summary.json',dict(best_epoch=chosen['epoch'],best_sha256=chosen['ema_sha256'],
            global_best=best['epoch'],eligible=list(EVAL),rule=ALGO,receipt=sha(B/'summary_024.json')))
    q.event('selected',epoch=chosen['epoch'],global_epoch=best['epoch'],official=chosen['official'],v2=chosen['v2'])
    return best,chosen

def main():
    os.umask(0o077)
    if sys.argv[1:]==['--check']:
        plan=verify_plan()
        check(checkpoint(12)['epoch']==12,'Bad reference')
        previous=read(O/'paired/summary.json')['arms']
        previous.update(read(O/'extra/val/summary.json')['arms'])
        print('QUEUE_CHECK_OK',plan['train_pid'],measures(previous)['Protect'])
        return
    Q.mkdir(mode=0o700)
    try:
        plan=verify_plan()
        put(Q/'plan.json',plan)
        previous=read(O/'paired/summary.json')['arms']
        previous.update(read(O/'extra/val/summary.json')['arms'])
        tables={'12':measures(previous)}
        put(Q/'metrics.json',tables)
        rows=[]
        for ep in EVAL:
            wait_for(plan,ep)
            row=checkpoint(ep)
            rows.append(row)
            name=f'paired_{ep:03d}'
            val=stage(plan,name,'g28_r24_arms.py',['val',R/name,B/row['file']],True)
            arms=val['arms']
            check(arms['control']['scores']==previous['control']['scores'],'G25-A changed')
            check(arms['Single']['scores']==read(B/f'dual_{ep:03d}.json'),'EMA dual replay mismatch')
            tables[str(ep)]=measures(arms)
            put(Q/'metrics.json',tables)
        final=wait_for(plan,24,True)
        best,chosen=select(final,rows)
        inference=stage(plan,'test','g28_test.py',[R/'selected',R/'test'],False)
        source=R/'test/test.json.gz'
        check(inference['plan']['checkpoint']['sha256']==chosen['ema_sha256'] and
              inference['images']==1000 and inference['detections']==100000 and
              inference['inputs']==read(O/'test/summary.json')['inputs'] and
              sha(source)==inference['snapshot']['sha256'],'Test provenance')
        export=stage(plan,'export','g28_r24_arms.py',['test',R/'export',source],True)
        packages=export['packages']
        check(len(packages)==6 and {item['arm'] for item in packages.values()}==set(METHODS),'Missing packages')
        for tag,item in packages.items():
            path=R/'export'/item['file']
            check(item['images']==1000 and sha(path)==item['sha256'] and path.stat().st_size==item['size'],
                  'Package integrity: '+tag)
        put(Q/'summary.json',dict(global_best=best,exported=chosen,table=tables,packages=packages,
                                  training_summary=sha(B/'summary_024.json'),submitted=False))
        q.event('complete',exported=chosen['epoch'],packages=list(packages),submitted=False)
    except BaseException as exc:
        q.event('failed',error=repr(exc))
        raise

if __name__=='__main__':
    main()
