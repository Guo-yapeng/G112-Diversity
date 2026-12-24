"""Bounded continuation to F01 36 and a separate F02 branch, sharing one freshly verified full-data session."""
import argparse,fcntl,os,re,shutil,sys,time
from pathlib import Path
from types import SimpleNamespace
import v2_entry as v
from v2_entry import sha,require
import full_boot as boot
import full_train as ft
from v2_run import read,dump,event,now,identity,environment
from full_sampler import orders,roster
from full_io import FullSession

JOB='full_v2_f01e20_f02_1217_a'
ROOT=v.HERE/'full_runs'/JOB
RUN=ROOT/'branch36'
SOURCE=ROOT/'F01'
CHILD=RUN/'F02'
OLD='2d407c63edea7ce9db0aaef8de30fa20f93627af043962a4846eb13bf01cfad0'
PARENT='19ad1581b8b0bcb3762ff844e064767a1b69d4807358b884314685db32ca8dfa'
GIB=2**30

def protect():
    def guard(action,args):
        if action!='open' or not args or not isinstance(args[0],(str,bytes)):return
        f=Path(os.fsdecode(args[0]))
        if f.suffix not in ('.pt','.pth','.ckpt','.safetensors'):return
        p=f.resolve()
        if p==v.PROJECT/'checkpoints/dfine_l_obj2coco.pth':return
        if p.parent in (SOURCE,CHILD) and re.fullmatch(r'(last|epoch_[0-9]{3}(_ema)?)\.pt',p.name):return
        if p.parent==ROOT/'F02' and re.fullmatch(r'(last|epoch_00[2468]_ema)\.pt',p.name) and not (args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC)):return
        if p.suffix=='.pth' and p.parent.name=='site-packages':return
        raise RuntimeError('Unrelated weights blocked')
    sys.addaudithook(guard)

def verify_old():
    require(sha(ROOT/'complete.json')==OLD,'Old completion record')
    reference=read(ROOT/'complete.json')
    require(ft.intact(ROOT)==reference['F01'] and reference['F01']['full']['sha256']==PARENT,'F01 source changed')
    old=reference['F02']
    for h in [old['last']]+old['checkpoints']:
        p=ROOT/'F02'/h['file']
        require(h==read(p.with_suffix('.json')) and h['sha256']==sha(p),'Earlier F02 changed')
    require(read(ROOT/'F01/config.json')==ft.config(ROOT,'F01'),'F01 environment or settings changed')
    ft.check_sources(ROOT,reference['source'])
    return reference

def run(resume):
    os.umask(0o077)
    require(ROOT.resolve()==ROOT and RUN.resolve()==RUN and SOURCE.resolve()==SOURCE and CHILD.resolve()==CHILD,'Unexpected path')
    protect()
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not resume: RUN.mkdir(mode=0o700,exist_ok=False)
        require(RUN.is_dir() and not (RUN/'complete.json').exists(),'Not a resumable queue')
        mem=None
        try:
            event(RUN,'checking',pid=os.getpid(),resume=resume,F01_stop=36,F02_epochs=8)
            environment(42)
            before=verify_old()
            free=shutil.disk_usage(ROOT).free/GIB
            # last.pt is atomically replaced. Pin F01 last at 36 by hard link, keep four child EMAs.
            pending=[(SOURCE/'epoch_036_ema.pt',128000000),(CHILD/'last.pt',510000000)]
            pending.extend((CHILD/f'epoch_{ep:03d}_ema.pt',128000000) for ep in (2,4,6,8))
            need=sum(n for p,n in pending if not p.exists())/GIB
            require(free>2.10+need,'Insufficient permanent disk space')
            initial=read(SOURCE/'last.json')
            require((resume or initial['epoch']==20) and 20<=initial['epoch']<=36 and
                    sha(SOURCE/'last.pt')==initial['sha256'],'Bad F01 resume point')
            if initial['epoch']==20:require(initial['sha256']==PARENT,'Original full checkpoint required')
            ds=v.prepared(0,'full')
            plan=orders(ds)
            seq={arm:{str(i):s for i,(_,s) in vals.items()} for arm,vals in plan.items()}
            inputs=read(ROOT/'inputs.json')
            require(inputs==before['source'] and inputs['order']==identity(seq)==boot.SEQUENCE
                and read(ROOT/'sampling.json')==seq and read(ROOT/'roster.json')==
                dict(split='full',names=ds.names,groups=roster(ds),label_root='processed_data/v2/labels'),'Full roster or sampling')
            spec=dict(job=JOB,fold=None,split='full',F01_start=21,F01_stop=36,F01_parent=PARENT,F01_step=4500,
                F02_source='epoch_036_ema.pt',F02_cap=107,F02_epochs=8,F02_save=[2,4,6,8],optimizer_inherited=False,
                before=OLD,full_signature=before['F01']['config_sha256'],queue_sha256=sha(v.HERE/'full36_queue.py'),
                sampling=identity(seq),memory=before['memory']['sha256'],v2=v.INPUT_HASH,raw=v.SOURCE_HASH)
            ft.fixed(RUN/'plan.json',spec)
            event(RUN,'packing',resume_epoch=initial['epoch'],next_step=initial['step']+1,disk_gib=round(free,3),projected_gib=round(free-need,3))
            mem=FullSession(ds)
            require(spec['memory']==mem.digest and mem.info['boxes']==14498 and mem.info['images']==2000,'Changed training tensors')
            if not (RUN/'memory.json').exists():dump(RUN/'memory.json',mem.info)
            event(RUN,'memory_checked',**mem.info)
            if initial['epoch']<36:
                event(RUN,'training',arm='F01',start=initial['epoch']+1,stop=36,source=initial['sha256'])
                ft.drive(ROOT,ds,mem,plan,inputs,SimpleNamespace(mode='continue-f01',to=36))
                ft.release()
            h=read(SOURCE/'last.json')
            require(h['epoch']==36 and h['step']==4500 and h['sha256']==sha(SOURCE/'last.pt'),'F01 did not stop at 36')
            require(read(SOURCE/'through_036.json')['checkpoint']==h and not (SOURCE/'metrics_037.json').exists(),'F01 completion')
            require(verify_old()==before,'Changed historic record')
            event(RUN,'parent_ready',epoch=36,step=4500,sha256=h['sha256'])
            code=read(RUN/'follow.json')
            for n,expected in [('full36_queue.py',spec['queue_sha256']),('full36_child.py',code['sha256'])]:
                p=v.HERE/n
                require(sha(p)==expected,'Queue source changed')
                if not (RUN/n).exists():shutil.copyfile(p,RUN/n)
                require(sha(RUN/n)==expected,'Queue archive changed')
            from full36_child import follow
            follow(ROOT,RUN,ds,mem,plan,h)
            ft.release()
            require(verify_old()==before and read(SOURCE/'last.json')==h and sha(SOURCE/'last.pt')==h['sha256'],'F01 or old F02 overwritten')
            require(read(RUN/'result.json')['parent']==h and sha(v.HERE/'full36_child.py')==code['sha256'],'Receipt mismatch')
            dump(RUN/'complete.json',dict(finished=now(),job=JOB,plan=spec,sha256=sha(RUN/'result.json'),child_code=code['sha256'],
                F01=36,F02=8,old_preserved=True,free_gib=round(shutil.disk_usage(ROOT).free/GIB,3)))
            event(RUN,'completed',F01=36,F02=8,sha256=sha(RUN/'complete.json'))
            event(ROOT,'branch36_completed',F01=36,F02=8,receipt=sha(RUN/'complete.json'))
        except BaseException as exc:
            event(RUN,'failed',error=repr(exc))
            raise
        finally:
            if mem is not None:mem.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    run(parser.parse_args().resume)
