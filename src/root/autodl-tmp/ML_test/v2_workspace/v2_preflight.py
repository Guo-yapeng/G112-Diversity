"""Isolated tests. No preflight weights are passed to the actual stage."""
import argparse
import gc
import torch
import v2_entry as v
import v2_run as r
from v2_batches import EXPERIMENTS,TrainingViews,ViewOrder
from v2_stage import directory,lock
from v2_train import fit
import sys,contextlib,io

from v2_metrics import evaluate,self_test
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import numpy as np
def coco_check(records):
 ref=evaluate(records)
 gt=COCO()
 anns=[];det=[]
 for i,rec in enumerate(records,1):
  for c,x,y,w,h in rec['gt']:
   anns.append(dict(id=len(anns)+1,image_id=i,category_id=int(c),iscrowd=0,bbox=[(x-w/2)*1024,(y-h/2)*576,w*1024,h*576],area=w*h*1024*576))
  for c,x,y,w,h,p in rec['pred']:
   det.append(dict(image_id=i,category_id=int(c),score=p,bbox=[(x-w/2)*1024,(y-h/2)*576,w*1024,h*576]))
 gt.dataset=dict(info={},images=[dict(id=i+1,width=1024,height=576) for i in range(len(records))],categories=[dict(id=c,name=str(c)) for c in range(12)],annotations=anns)
 with contextlib.redirect_stdout(io.StringIO()):
  gt.createIndex()
  ev=COCOeval(gt,gt.loadRes(det),'bbox')
  ev.evaluate();ev.accumulate();ev.summarize()
 err=max(abs(ref[k]-ev.stats[j]) for j,k in enumerate(('map','ap50','ap75')))
 assert err<1e-10,err
 return float(err)

def synthetic():
 self_test()
 rng=np.random.default_rng(41)
 cases=[]
 for i in range(96):
  gt=[];pred=[]
  for j in range(7):
   c=int(rng.integers(0,12))
   x,y=rng.uniform(.08,.92,2); w,h=rng.uniform(.015,.16,2)
   gt.append([c,x,y,w,h])
   for _ in range(2):pred.append([c,x+rng.normal()*.013,y+rng.normal()*.014,w,h,rng.random()])
  cases.append(dict(name=str(i),gt=gt,pred=pred))
 return coco_check(cases)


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
        # Only E04 needs two probe epochs to exercise resume and full validation.
        cfg=r.config(exp,epochs=2 if exp=='E04' else 1,batch=8,workers=2 if exp=='E01' else 0,probe=True)
        run=folder/exp
        r.event(folder,'probe',experiment=exp)
        fit(run,cfg)
        gc.collect()
        if exp=='E04':
            fit(run,cfg,resume=True,probe_validation=True)
            score=r.read(run/'epoch_002.json')['validation']
            v.require(score['complete_fold'] and score['images']==667 and score['gt']>0,
                      'Incomplete preflight validation')
            try:
                r.read_checkpoint(run,'last',dict(cfg,exp='E03'))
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
    proof=dict(passed=True,time=r.now(),code=code,data=data,batch_checks=checks,
               checkpoint_roundtrip=True,foreign_checkpoint_rejected=True,
               coco_delta=err,full_fold=dict(images=score['images'],gt=score['gt'],pred=score['pred']),
               experiments=list(EXPERIMENTS))
    r.dump(folder/'passed.json',proof)
    r.event(folder,'passed',full_fold=proof['full_fold'],coco_delta=err)


if __name__=='__main__':
    main()
