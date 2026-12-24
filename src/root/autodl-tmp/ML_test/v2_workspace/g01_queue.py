"""G01 paired native tile experiment on a fresh verified v2 data session."""
import argparse
import fcntl
import os
import gc
import time

import torch
import v2_entry as v
from v2_entry import require
import s2_fast_core as core
from s2_fast_io import SessionViews
from t12_views import SOURCE, ROOT, load_reference
from v2_run import event, read, dump, now, environment, identity, space
from v2_metrics import self_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    root = ROOT/'g01_v2_f0_1218_a'
    prior = ROOT/'t08_t10_s03_v2_f0_1217_b'
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            require(root.resolve()==root and (root/'sources.json').is_file()
                    and not (root/'summary.json').exists(),'Cannot resume this run')
        else:
            root.mkdir(mode=0o700,exist_ok=False)
        store = None
        try:
            event(root,'checking',pid=os.getpid(),resume=args.resume)
            environment(42)
            self_test()
            ref = load_reference()
            prev=ROOT/'t34_s03_v2_f0_1217_a'
            require(v.sha(prev/'plan.json')=='20ee55891f1a45527e04555ca5dbca714dcdad9c4caadc922839de65aa51f51d' and
                    v.sha(prev/'T03/recheck.json')=='9a491dd656907941deabb67c91b3b605a23540b9934c0844d51d8d178f2afe68' and
                    read(prev/'status.json')['sha256']==v.sha(prev/'selection.json'),'Bad T03 control')
            past=read(prev/'plan.json')['configs']['T03']
            deps=read(prev/'sources.json')
            require(read(prev/'T03/config.json')==past and past['code']=={**core.code_hashes(),**deps} and
                    all(v.sha(v.HERE/n)==h for n,h in deps.items()),'T03 code drift')
            orig = core.verify_run(SOURCE)
            require(identity(orig)==ref['config_sha256'] and orig['input_hw']==[864,1536],
                    'S03 config mismatch')
            require(space()>4.,'Insufficient disk space')
            train, val = v.prepared(0,'train'), v.prepared(0,'val')
            roster = read(SOURCE/'roster.json')
            groups = lambda ds:{ds.info[n]['scene_group'] for n in ds.names}
            require(roster['train']==train.names and roster['val']==val.names and
                    not groups(train)&groups(val),'Unexpected scene split')
            require(all(set(pool)<=set(train.names) for pool in train.templates.values()),'Foreign mask')
            require(v.sha(SOURCE/'best.pt')==ref['checkpoint']['sha256'],'Different S03 best')
            require(len(train.names)==1333 and len(val.names)==667,'Wrong Fold 0 split')
            require(v.sha(prior/'plan.json')=='787826b8262e8932154a46f56557d235746d2afe0bfe8e80266265e89401b2a0' and
                    v.sha(prior/'summary.json')=='b493515793675d21a262097b61f3b28fc39ede99f6d6d78988f1782be8015c87','T08 changed')
            event(root,'building_ram',train=len(train.names),val=len(val.names),
                  train_groups=len(groups(train)),val_groups=len(groups(val)),origin=ref['checkpoint']['sha256'])
            store = SessionViews(train,val)
            require(store.digest==read(SOURCE.parent/'memory.json')['sha256'],'Input digest differs from S03')
            dump(root/'memory.json',store.info)
            event(root,'ram_ready',seconds=store.info['seconds'],sha256=store.digest)
            require(store.digest==read(prior/'plan.json')['ram'],'Different T08 v2 inputs')
            seal=root/'sources.json'
            for _ in range(1200):
                if seal.exists():
                    break
                time.sleep(1)
            digests=read(seal)
            required={'g01_queue.py','g01_train.py','g01_data.py','t08_train.py','t34_train.py',
                      't34_views.py','dual_validate.py','t12_views.py','t09_tiles.py','t12_fusion.py'}
            require(set(digests)==required and all(v.sha(v.HERE/n)==h for n,h in digests.items()),
                    'Unsigned change in training sources')
            from g01_train import run_arm
            selection=run_arm(root,store,ref,orig,digests,args.resume and (root/'plan.json').is_file())
            dump(root/'summary.json',selection)
            event(root,'trained',epoch=selection['recheck']['epoch'],sha256=v.sha(root/'summary.json'))
        except BaseException as e:
            event(root,'failed',error=repr(e))
            raise
        finally:
            if store is not None:
                store.close()
        del store,train,val
        gc.collect()
        torch.cuda.empty_cache()
        try:
            for _ in range(600):
                if (root/'evaluation.json').exists():
                    break
                time.sleep(1)
            deps=read(root/'evaluation.json')
            require('g01_eval.py' in deps and all('/' not in n and v.sha(v.HERE/n)==h for n,h in deps.items()),
                    'Evaluation code mismatch')
            from g01_eval import evaluate
            event(root,'comparing')
            evaluate(root,ref)
            event(root,'completed',epoch=selection['recheck']['epoch'],sha256=v.sha(root/'summary.json'),
                  comparison_sha256=v.sha(root/'comparison/summary.json'))
        except BaseException as e:
            event(root,'evaluation_failed',error=repr(e))
            raise


if __name__ == '__main__':
    main()
