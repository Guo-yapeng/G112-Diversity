"""G24. Fresh v2 session, pinned G01 control, one process per GPU."""
import argparse
import fcntl
import os
import time
import shutil
from pathlib import Path

import torch
import v2_entry as v
import s2_fast_core as core
from v2_entry import require, sha, HERE
from s2_fast_io import SessionViews
from t12_views import SOURCE, ROOT, load_reference
from v2_run import event, read, dump, environment, identity, now
from v2_metrics import self_test

CONTROL=ROOT/'g01_v2_f0_1218_a'
RESULT=Path('/root/v2_g24_1218_a')
PLAN='ad240c7f54bb614c688f422f8cf722253747d32eab5b284ca1ec89286ac3f1b6'
SUMMARY='5cbc6b4bed7b9769c74933984e74eacd88091fc94521fdf94be86214a80d9630'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true')
    p.add_argument('--out',type=Path,default=RESULT)
    args=p.parse_args()
    root=args.out
    os.umask(0o077)
    require(root.parent==Path('/root') and root.name.startswith('v2_g24_') and root.resolve()==root,'Bad output')
    with (HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            root.mkdir(mode=0o700,exist_ok=False)
        else:
            require((root/'plan.json').is_file() and not (root/'summary.json').exists(),'Nonresumable')
        store=None
        try:
            environment(42)
            event(root,'checking',pid=os.getpid(),resume=args.resume)
            self_test()
            require(sha(CONTROL/'plan.json')==PLAN and sha(CONTROL/'summary.json')==SUMMARY,'Different G01')
            prior=read(CONTROL/'plan.json')
            require(all(sha(HERE/k)==h for k,h in read(CONTROL/'sources.json').items()),'G01 source drift')
            ref=load_reference()
            orig=core.verify_run(SOURCE)
            require(identity(orig)==ref['config_sha256'] and orig['input_hw']==[864,1536] and
                    sha(SOURCE/'best.pt')==ref['checkpoint']['sha256']==prior['source']['sha256']
                    and ref['checkpoint']['epoch']==70,'Wrong S03')
            require(shutil.disk_usage(root).free>5*2**30,'System disk full')
            train,val=v.prepared(0,'train'),v.prepared(0,'val')
            roster=read(SOURCE/'roster.json')
            groups=lambda ds:{ds.info[n]['scene_group'] for n in ds.names}
            require(roster['train']==train.names and roster['val']==val.names and not groups(train)&groups(val)
                    and len(train.names)==1333 and len(val.names)==667 and sha(SOURCE/'roster.json')==prior['roster_sha256']
                    and all(set(pool)<=set(train.names) for pool in train.templates.values()),'Wrong split')
            event(root,'building_ram',train=len(train.names),val=len(val.names),train_groups=len(groups(train)),
                  val_groups=len(groups(val)),origin=ref['checkpoint']['sha256'],gpu=torch.cuda.get_device_name(0))
            store=SessionViews(train,val)
            require(store.digest==read(SOURCE.parent/'memory.json')['sha256']==prior['ram'],'v2 inputs differ')
            dump(root/'memory.json',store.info)
            event(root,'ram_ready',seconds=store.info['seconds'],sha256=store.digest)
            for _ in range(1800):
                if (root/'sources.json').is_file():
                    break
                time.sleep(1)
            codes=read(root/'sources.json')
            require(set(codes)=={'g24_queue.py','g24_detail.py','g24_train.py'} and
                    all(sha(HERE/n)==h for n,h in codes.items()),'G24 integrity')
            from g24_train import fit
            summary=fit(root,CONTROL,prior,store,ref,orig,codes,args.resume)
            dump(root/'summary.json',summary)
            event(root,'completed',sha256=sha(root/'summary.json'),time_finished=now())
        except BaseException as e:
            event(root,'failed',error=repr(e))
            raise
        finally:
            if store is not None:
                store.close()


if __name__=='__main__':
    main()
