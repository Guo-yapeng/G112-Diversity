"""Isolated tests. No preflight weights are passed to the actual stage."""
import argparse
import gc
import torch
import v2_entry as v
import pt_run as r
from v2_batches import TrainingViews,ViewOrder
from pt_run import EXPERIMENTS
from v2_preflight import synthetic
from pt_stage import directory,lock
from pt_train import fit
def batch_checks():
    data=v.prepared(0,'train')
    baseline=ViewOrder(data,42,False)
    balanced=ViewOrder(data,42,True)
    a=baseline.reset(1)
    b=balanced.reset(1)
    v.require(a['samples']==b['samples']==1344 and a['unique']==1333 and
              a['order_sha256']!=b['order_sha256'],'Sample budget')
    clean=TrainingViews(data,42,False)
    noisy=TrainingViews(data,42,True)
    changed=0
    for key in baseline.keys[:36]:
        x,t=clean[key]
        y,u=noisy[key]
        v.require(torch.equal(x[:3],y[:3]) and torch.equal(t['boxes'],u['boxes'])
                  and torch.equal(t['labels'],u['labels']),'Auxiliary noise changed base view')
        v.require(not torch.any(y[3][y[5]==0]) and not torch.any(y[4][y[6]==0]),'Invalid sensor values')
        changed+=int(not torch.equal(x,y))
    v.require(changed>0,'Missing noise coverage')
    return dict(uniform=a,balanced=b,degraded=changed)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--id',required=True)
    args=ap.parse_args()
    gpu_lock=lock()
    folder=directory(args.id)
    folder.mkdir(mode=0o700,exist_ok=False)
    r.environment(42)
    r.event(folder,'checking_inputs')
    code=r.code_hashes()
    data=v.data_checks()
    err=synthetic()
    checks=batch_checks()
    r.event(folder,'checked',data=data,coco_delta=err,batches=checks)
    for exp in EXPERIMENTS:
        # Exercise the exact batch size, accumulation, augmentation and optimizer.
        # Only P04 needs three probe epochs to exercise resume and full validation.
        cfg=r.config(exp,epochs=3 if exp=='P04' else 1,batch=8,workers=2 if exp=='P01' else 0,probe=True)
        run=folder/exp
        r.event(folder,'probe',experiment=exp)
        fit(run,cfg)
        gc.collect()
        if exp=='P04':
            fit(run,cfg,resume=True,probe_validation=True)
            score=r.read(run/'epoch_003.json')['validation']
            v.require(score['complete_fold'] and score['images']==667 and score['gt']>0,
                      'Incomplete preflight validation')
            for i in (1,2,3):
                rec=r.read(run/('epoch_%03d.json'%i))
                v.require(rec['backbone_frozen']==(i<=2) and (rec['lr_by_group']['backbone']>0)==(i==3),
                          'Invalid unfreeze sequence')
            try:
                r.read_checkpoint(run,'last',dict(cfg,exp='P03'))
            except ValueError:
                pass
            else:
                raise ValueError('Foreign checkpoint accepted')
        v.require(r.verify_run(run)==cfg and r.read(run/'complete.json')['steps']==cfg['epochs'],
                  'Incomplete probe')
        best=r.read_checkpoint(run,'best',cfg)
        v.require(best['epoch']>=1,'Bad EMA snapshot')
        del best
        gc.collect()
        torch.cuda.empty_cache()
    v.require(code==r.code_hashes(),'Changed source during probe')
    proof=dict(passed=True,weight_sha256=r.DIGEST,unfreeze_verified=True,time=r.now(),code=code,data=data,batch_checks=checks,
               checkpoint_roundtrip=True,foreign_checkpoint_rejected=True,
               coco_delta=err,full_fold=dict(images=score['images'],gt=score['gt'],pred=score['pred']),
               experiments=list(EXPERIMENTS))
    r.dump(folder/'passed.json',proof)
    r.event(folder,'passed',full_fold=proof['full_fold'],coco_delta=err)


if __name__=='__main__':
    main()
