"""Hand off after a verified S01, then run S02 and S03 under the same single-GPU lock."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import time
import sys
import torch
import v2_entry as v
from v2_entry import require
import s2_fast_core as r
from s2_fast_io import SessionViews
from s2_fast_train import fit,recheck
from s2_queue import directory,release
from v2_metrics import self_test


def fingerprint(source,pid):
    proc=Path('/proc')/str(pid)
    record=r.read(source/'pid.json')
    spec=r.read(source/'stage.json')
    require(pid>1 and record['pid']==pid and pid!=os.getpid(),'Wrong process')
    command=(proc/'cmdline').read_bytes().split(b'\0')
    expected=[sys.executable,'-B','-u','s2_queue.py','--id',source.name,'--proof',spec['proof']]
    if record['resuming']:
        expected.append('--resume')
    require(command==[os.fsencode(x) for x in expected]+[b''] and (proc/'cwd').resolve()==v.HERE,
            'Not the expected phase 2 supervisor')
    return dict(pid=pid,start_ticks=(proc/'stat').read_text().split()[21],started=record['started'])


def attest_s01(source,base):
    a=source/'S01'
    complete=r.read(a/'complete.json')
    cfg=r.read(a/'config.json')
    require(cfg==base['configs']['S01'] and complete['signature']==r.identity(cfg) and
            complete['epochs']==36 and complete['steps']==3024,'Incomplete S01')
    for tag,ep in [('best',complete['best_epoch']),('last',36)]:
        head=r.read(a/(tag+'.json'))
        require(head['run']==str(a) and head['tag']==tag and head['signature']==complete['signature']
                and head['epoch']==ep and head['step']==84*ep
                and head['sha256']==v.sha(a/(tag+'.pt')),'S01 checkpoint mismatch')
    require(len(list(a.glob('epoch_*.json')))==36 and r.read(a/'epoch_036.json')['step']==3024,
            'S01 history missing')
    return complete


def attest_eval(source,complete):
    a=source/'S01'
    proof=r.read(a/'recheck.json')
    val=proof['validation']
    require(proof['checkpoint']==r.read(a/'best.json') and proof['epoch']==complete['best_epoch']
            and proof['tag']=='best' and not proof['tf32'] and val['complete_fold']
            and val['images']==667 and val['gt']==4608 and val['invalid_pred']==0 and val['truncated_pred']==0
            and r.read(a/'status.json')['event']=='verified','S01 evaluation missing')
    done=[e for e in (json.loads(line) for line in (source/'events.jsonl').read_text().splitlines())
          if e['event']=='experiment_done' and e.get('experiment')=='S01']
    require(len(done)==1 and done[0]['summary']==complete and done[0]['recheck_map']==val['map'],
            'S01 not acknowledged by supervisor')
    return dict(complete=complete,recheck_map=val['map'],recheck_sha256=v.sha(a/'recheck.json'),
                images=val['images'],gt=val['gt'],completed=done[0]['time'])


def unused_next(source):
    second=source/'S02'
    require(not (source/'S03').exists(),'S03 already exists')
    if second.exists():
        allowed={'config.json','events.jsonl','status.json'}
        require(all(f.name in allowed for f in second.iterdir()),'Original S02 is beyond setup')
        if (second/'events.jsonl').exists():
            require(all(json.loads(line)['event']=='setup'
                        for line in (second/'events.jsonl').read_text().splitlines()),
                    'S02 has already begun')


def wait_and_release(folder,source,who,base,plan):
    """Only signal the exact old scheduler once it has acknowledged S01.
    Its next setup spends several seconds verifying inputs before creating a model.
    Never signal after that window. A stale or late watcher leaves it alone.
    """
    pid=who['pid']
    r.event(folder,'waiting_s01',original=who)
    while not (source/'S01/complete.json').exists():
        require(fingerprint(source,pid)==who,'Source has restarted')
        require(r.read(source/'status.json')['event']!='failed','Source failed')
        time.sleep(2)
    complete=attest_s01(source,base)
    require(plan['code']==r.code_hashes() and r.read(source/'stage.json')==base,'Source drift')
    require(r.space()>4,'Insufficient disk')
    r.event(folder,'waiting_s01_recheck',original=who)
    while True:
        state=r.read(source/'status.json')
        if (state['event']=='experiment_done' and state.get('experiment')=='S01') or (
                state['event']=='training' and state.get('experiment')=='S02'):
            break
        require(state['event'] not in ('failed','completed'),'Unexpected supervisor status')
        os.kill(pid,0)
        time.sleep(.04)
    # Allow status writes for the next setup to finish. Never interrupt a trained step.
    time.sleep(.18)
    info=attest_eval(source,complete)
    unused_next(source)
    require(fingerprint(source,pid)==who,'Source PID changed at handoff')
    r.dump(folder/'handoff_request.json',dict(time=r.now(),original=who,verified=info,
           source=str(source),target=str(folder),reason='S01 verified; replace only queued high-resolution jobs'))
    unused_next(source)
    require(fingerprint(source,pid)==who,'Source PID changed before signal')
    os.kill(pid,signal.SIGINT)
    r.event(folder,'released_after_s01',original=who)
    return info


def gpu_gate(folder,store):
    # Test the actual accelerated loaders, optimizer, dense train batch, restore and EMA recheck.
    dest=directory(folder.name+'_probe_'+str(os.getpid()))
    dest.mkdir(mode=0o700,exist_ok=False)
    run=dest/'S02'
    cfg=r.config('S02',probe=True)
    r.event(folder,'gpu_preflight',probe=dest.name)
    fit(run,cfg,store)
    release()
    fit(run,cfg,store,resume=True)
    release()
    report=recheck(run,store)
    release()
    rows=[r.read(run/f'epoch_{j:03d}.json') for j in range(1,5)]
    require([e['backbone_frozen'] for e in rows]==[True,True,False,False]
            and report['validation']['images']==8 and r.read(run/'complete.json')['steps']==4,
            'GPU preflight incomplete')
    try:
        r.read_checkpoint(run,'last',dict(cfg,exp='S03'))
    except ValueError:
        pass
    else:
        raise ValueError('Cross-experiment weights accepted')
    peak=max(e['peak_gib'] for e in rows)
    require(peak<torch.cuda.get_device_properties(0).total_memory/2**30*.92,'Insufficient GPU headroom')
    verdict=dict(passed=True,time=r.now(),probe=dest.name,steps=4,peak_gib=peak,
                 eval_images=8,anchors=r.read(run/'transfer.json')['anchors'],ram=store.digest,
                 code=r.code_hashes(),input_hw=cfg['input_hw'],resume=True,cross_rejected=True)
    r.dump(dest/'passed.json',verdict)
    r.dump(folder/'gpu_passed.json',verdict)
    r.event(folder,'gpu_passed',peak_gib=peak,probe=dest.name)


def plan_for(source,base,proof,cpu):
    code=r.code_hashes()
    configs={}
    for exp in r.EXPS:
        cfg=base['configs'][exp]
        configs[exp]=dict({**cfg,**r.PROFILE},code=code)
        r.compare_to_original(configs[exp],cfg)
    return dict(source=source.name,original_plan_sha256=r.identity(base),proof=proof.name,
                cpu_proof_sha256=r.identity(cpu),configs=configs,experiments=list(r.EXPS),
                code=code,io_fields=sorted(r.IO_FIELDS),ram=cpu['memory']['sha256'],
                order=cpu['all_orders'],data=cpu['v2'],weight=cpu['official'])


def train(folder,plan,store,resume):
    for exp in r.EXPS:
        run=folder/exp
        cfg=plan['configs'][exp]
        v.verify_inputs.cache_clear()
        require(r.config(exp)==cfg and r.code_hashes()==plan['code'],'Training plan changed')
        if run.exists():
            require(resume and r.verify_run(run)==cfg,'Existing experiment mismatch')
        if not (run/'complete.json').exists():
            r.event(folder,'training',experiment=exp,free_gib=r.space(),pid=os.getpid())
            fit(run,cfg,store,resume=run.exists())
            release()
        result=r.read(run/'complete.json')
        require(result['signature']==r.identity(cfg) and result['steps']==84*cfg['epochs'] and
                len(list(run.glob('epoch_*.json')))==cfg['epochs'],'Missing epoch or incomplete experiment')
        if not (run/'recheck.json').exists():
            r.event(folder,'rechecking',experiment=exp)
            recheck(run,store)
            release()
        strict=r.read(run/'recheck.json')
        require(strict['checkpoint']==r.read(run/'best.json') and strict['validation']['images']==667
                and strict['validation']['complete_fold'] and not strict['tf32'],'Failed full validation')
        r.event(folder,'experiment_done',experiment=exp,summary=result,recheck_map=strict['validation']['map'])
    r.event(folder,'completed',count=2,source=plan['source'])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--id',required=True)
    ap.add_argument('--source',required=True)
    ap.add_argument('--cpu-check',required=True)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--follow',type=int)
    mode.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    source=directory(args.source)
    folder=directory(args.id)
    proof=directory(args.cpu_check)
    require(len({folder,source,proof})==3,'Run IDs must differ')
    who=None
    if args.follow:
        who=fingerprint(source,args.follow)
        require(r.read(source/'status.json').get('experiment')=='S01','Not running S01')
        unused_next(source)
        folder.mkdir(mode=0o700,exist_ok=False)
    else:
        require(args.resume and (folder/'handoff.json').is_file(),'Missing authenticated handoff')
        require(r.read(folder/'status.json')['event']!='completed','Already completed')
    exclusive=(folder/'controller.lock').open('ab')
    fcntl.flock(exclusive,fcntl.LOCK_EX|fcntl.LOCK_NB)
    guard=(v.HERE/'stage1/single_gpu.lock').open('ab')
    store=None
    r.dump(folder/'pid.json',dict(started=r.now(),pid=os.getpid(),resuming=args.resume))
    try:
        r.event(folder,'checking',source=source.name,pid=os.getpid())
        torch.set_num_threads(2)
        self_test()
        base,cpu,orders=r.check_reference(source,proof)
        plan=plan_for(source,base,proof,cpu)
        if args.resume:
            require(plan==r.read(folder/'stage.json') and orders==r.read(folder/'sampling.json'),
                    'Mismatched resume')
        else:
            r.dump(folder/'stage.json',plan)
            r.dump(folder/'sampling.json',orders)
        require(r.space()>4,'Insufficient disk for high resolution arms')
        require(v.sha(v.PROJECT/'checkpoints/dfine_l_obj2coco.pth')==r.DIGEST,'Weight mismatch')
        trainset=v.prepared(0,'train')
        valset=v.prepared(0,'val')
        r.event(folder,'building_ram')
        store=SessionViews(trainset,valset,progress=lambda *x:print(*x,flush=True))
        require(store.digest==plan['ram'] and r.code_hashes()==plan['code'],'Unverified RAM or code')
        r.dump(folder/'memory.json',store.info)
        r.event(folder,'ram_ready',**store.info)
        if args.follow:
            verified=wait_and_release(folder,source,who,base,plan)
        else:
            verified=attest_eval(source,attest_s01(source,base))
            require(verified==r.read(folder/'handoff.json')['verified'],'Changed S01')
        fcntl.flock(guard,fcntl.LOCK_EX)
        unused_next(source)
        if args.follow:
            require(not (source/'S02/transfer.json').exists(),'Old S02 has a model')
            transfer=dict(time=r.now(),source=source.name,source_process=who,verified=verified,
                          target=folder.name,remaining=list(r.EXPS),original_end=r.read(source/'status.json'),
                          reason='Controlled queue switch after full S01 training and recheck')
            r.dump(folder/'handoff.json',transfer)
            r.dump(source/'handoff.json',transfer)
            r.event(source,'handed_off',target=folder.name,finished=['S01'],remaining=list(r.EXPS))
        r.event(folder,'gpu_acquired',s01=verified)
        r.environment(42)
        for exp in r.EXPS:
            require(r.config(exp)==plan['configs'][exp],'Unverified device, software or config')
        if not (folder/'gpu_passed.json').exists():
            gpu_gate(folder,store)
        passed=r.read(folder/'gpu_passed.json')
        require(passed['passed'] and passed['code']==r.code_hashes()==plan['code']
                and passed['ram']==store.digest and passed['anchors']==27216,'GPU check invalid')
        train(folder,plan,store,args.resume)
    except BaseException as exc:
        r.event(folder,'failed',error=repr(exc))
        raise
    finally:
        if store is not None:
            store.close()


if __name__=='__main__':
    main()
