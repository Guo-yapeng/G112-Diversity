"""Single-GPU, fresh full-v2 G07/G08 training. Isolated G09 inference after both stages close."""
import fcntl,os,sys,subprocess,time
from pathlib import Path
import torch
import v2_entry as v
import full_train as ft
import full70_f02 as fork
import full_sampler as samp
from full_io import FullSession
from v2_entry import require,sha
from v2_run import event,dump,read,now,environment,space,identity
from v2_metrics import self_test

WS=v.HERE
ROOT=WS/'full_runs/g06_g09_v2_1218_a'
OLD=fork.ROOT
F01=fork.PARENT
F02='96dcc4b90d2b1609f367e3fa563f50e42f2ac45c6f34f84f6a173daabc339848'
COCO='dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf'
OFFICIAL=v.PROJECT/'checkpoints/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth'
RAM='f34dcab25bc2291f4a66715f73a4be7f99f27ffc266ee6afe33384b37c050bd0'
TRAIN_FILES='g07_train.py g07_data.py g07_views.py g08_train.py g03_model.py g03_train.py g07_queue.py full70_f02.py full_io.py full_sampler.py full_train.py pt_train.py s2_fast_io.py v2_run.py v2_entry.py'.split()


def guard(name,args):
    if name!='open' or not args or not isinstance(args[0],(str,bytes)):return
    p=Path(os.fsdecode(args[0]))
    if p.suffix not in ('.pt','.pth','.ckpt','.safetensors'):return
    p=p.resolve()
    if ROOT in p.parents:return
    allowed=(OFFICIAL,v.PROJECT/'checkpoints/dfine_l_obj2coco.pth',
             OLD/'F01/epoch_070_ema.pt',OLD/'branch70/F02/epoch_006_ema.pt')
    require((p in allowed or (p.suffix=='.pth' and p.parent.name=='site-packages'))
            and not (args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC)), 'Unexpected checkpoint '+p.name)


def seal(name,names):
    path=ROOT/(name+'_sources.json')
    for _ in range(1800):
        if path.is_file():break
        time.sleep(1)
    files=read(path)
    require(set(files)==set(names) and all(sha(WS/k)==h for k,h in files.items()),'Changed '+name+' scripts')
    return files


def verify():
    meta,prior=fork.verify_source()
    ft.check_sources(OLD,read(OLD/'inputs.json'))
    require(meta['sha256']==F01 and prior['v2']==v.INPUT_HASH and prior['memory']==RAM and
            prior['official']==ft.core.DIGEST and sha(OFFICIAL)==COCO,'Original full recipe changed')
    require(sha(OLD/'branch70/F02/epoch_006_ema.pt')==F02,'F02 mismatch')
    return meta


def full_order(ds):
    from functools import lru_cache
    from unittest.mock import patch
    from train_prep import dataset
    groups=samp.roster(ds)
    covered=set()
    with patch.object(dataset,'_boxes',lru_cache(maxsize=2000)(dataset._boxes)):
        series={ep:samp.one(ds,groups,ep+72,covered) for ep in range(1,13)}
    for ep,(keys,r) in series.items():
        require(r['target']==107 and len(keys)==2000 and r['offset_epoch']==ep+72,'Wrong sample plan')
        if ep<=8:
            require(r==read(OLD/f'branch70/F02/metrics_{ep:03d}.json')['sampling'],'F02 mismatch')
    require(series[8][1]['covered']==len(covered)==2000,'Incomplete coverage')
    return series


def run():
    environment(42)
    self_test()
    meta=verify()
    ds=v.prepared(0,'full')
    order=full_order(ds)
    old=read(OLD/'roster.json')
    require(old['names']==ds.names and old['groups']==samp.roster(ds) and
            len(ds)==2000 and len(set(old['groups']))==857,'Roster')
    ft.fixed(ROOT/'roster.json',old)
    ft.fixed(ROOT/'sampling.json',{str(ep):o[1] for ep,o in order.items()})
    require(space()>2.6 and torch.cuda.device_count()==1,'Insufficient resources')
    if not (ROOT/'G08/complete.json').exists():
        event(ROOT,'packing',images=len(ds),device=torch.cuda.get_device_name(0),free=space())
        mem=FullSession(ds)
        try:
            require(mem.digest==RAM and mem.info['boxes']==14498 and mem.info['raw_bitwise_equal'],'Memory mismatch')
            dump(ROOT/'memory.json',mem.info)
            event(ROOT,'ram_verified',seconds=mem.info['seconds'])
            hashes=seal('training',TRAIN_FILES)
            import g07_train,g08_train
            require(read(ROOT/'G06/status.json')['event']=='complete' and
                    read(ROOT/'G06/status.json')['sha256']==sha(ROOT/'G06/summary.json'),'G06 incomplete')
            ft.fixed(ROOT/'plan.json',dict(job=ROOT.name,train='full v2',validation='G06 dual on separate folds, no held-out full score',
                 input=v.INPUT_HASH,raw=v.SOURCE_HASH,ram=mem.digest,roster=sha(ROOT/'roster.json'),
                 sampling=sha(ROOT/'sampling.json'),G06=sha(ROOT/'G06/summary.json'),G07=F01,G08=COCO,
                 tiles=F02,steps=[1000,1500],epochs=[8,12],batch=8,accumulate=2,seed=42,
                 candidates=['H8','H12'],primary='H8',code=hashes))
            if not (ROOT/'G07/complete.json').exists():
                event(ROOT,'G07')
                g07_train.train(ROOT/'G07',ds,mem,order,meta,hashes)
                ft.release()
            require(read(ROOT/'G07/complete.json')['step']==1000 and sha(ROOT/'G07/epoch_008_ema.pt')==
                    read(ROOT/'G07/epoch_008_ema.json')['sha256'],'G07 incomplete')
            require(hashes==seal('training',TRAIN_FILES),'Sources')
            event(ROOT,'G08',free=space())
            environment(42)
            g08_train.train(ROOT/'G08',ds,mem,order,hashes,OFFICIAL,COCO)
            ft.release()
        finally:
            mem.close()
    require(read(ROOT/'G08/complete.json')['step']==1500,'G08 incomplete')
    event(ROOT,'trained',free=space())
    verify()
    infer=seal('inference',['g09_infer.py','g06_transfer.py','final_views70.py','final_export70.py','g03_model.py',
                            'g03_train.py','g04_features.py','g04_protected.py','g04_tables.py','g04_fit.py',
                            'g04_run.py','t05.py','t09.py','t09_tiles.py','t12_views.py','g02_cpu.py'])
    event(ROOT,'G09')
    subprocess.run([sys.executable,'-B','-u',str(WS/'g09_infer.py')],cwd=WS,check=True)
    final=read(ROOT/'G09/complete.json')
    require(final['verified'] and all(sha(WS/n)==h for n,h in infer.items()),'G09 incomplete')
    dump(ROOT/'complete.json',dict(finished=now(),plan=sha(ROOT/'plan.json'),inference=infer,
         phases={k:sha(ROOT/k/'complete.json') for k in ('G07','G08','G09')},packages=final['packages']))
    event(ROOT,'complete',sha256=sha(ROOT/'complete.json'))


if __name__=='__main__':
    os.umask(0o077)
    sys.addaudithook(guard)
    with (WS/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(ROOT.exists() and not (ROOT/'complete.json').exists(),'Invalid root')
        for key in ('G07','G08','G09'):
            (ROOT/key).mkdir(exist_ok=True)
        try:
            event(ROOT,'checking',pid=os.getpid())
            run()
        except BaseException as exc:
            event(ROOT,'failed',error=repr(exc))
            raise
