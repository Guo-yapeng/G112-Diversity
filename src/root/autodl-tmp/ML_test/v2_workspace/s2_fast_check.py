"""CPU-only fresh v2 packing, paired data equivalence and throughput test."""
import argparse
import gc
import hashlib
import json
import os
import time

import numpy as np
import torch
import s2_core as r
import v2_entry as v
import s2_fast_io as io
from s2_queue import directory,ORDER,order_digest
from v2_batches import ViewOrder
from s2_views import TrainingViews
from v2_metrics import self_test

FILES=('s2_fast_io.py','s2_fast_check.py')


def loader_hashes():
    return {name:v.sha(v.HERE/name) for name in FILES}


def measure(ds,keys,workers):
    start=time.monotonic()
    loader=io.load(ds,8,workers,42,sampler=keys,pin=False)
    # Hash every float, label and name on the first pass. Time a separate warm pass.
    h=hashlib.sha256()
    count=0
    for x,targets,meta in loader:
        h.update(x.numpy())
        for t,m in zip(targets,meta):
            h.update(t['labels'].numpy())
            h.update(t['boxes'].numpy())
            h.update(json.dumps(m,sort_keys=True).encode())
        count+=len(x)
    warm=time.monotonic()
    second=sum(len(x) for x,_,_ in loader)
    elapsed=time.monotonic()-warm
    v.require(count==second==len(keys),'Incomplete benchmark')
    del loader
    gc.collect()
    return dict(workers=workers,images=count,images_sec=round(count/elapsed,3),
                first_seconds=round(warm-start,3),seconds=round(elapsed,3),sha256=h.hexdigest())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--id',required=True)
    args=ap.parse_args()
    folder=directory(args.id)
    folder.mkdir(mode=0o700,exist_ok=False)
    try:
        os.nice(10)
        torch.set_num_threads(1)
        v.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU check requires hidden CUDA')
        src=r.code_hashes()
        files=loader_hashes()
        r.event(folder,'checking_inputs')
        self_test()
        train=v.prepared(0,'train')
        held=v.V2Dataset(0,'val',width=1536)
        r.seed_all(42)
        net,transfer=r.initialize({'input_hw':[864,1536]})
        v.require(transfer['anchors']==27216 and transfer['sha256']==r.DIGEST,'Official transfer failed')
        del net
        order=ViewOrder(train,42,True)
        seq={}
        for ep in range(1,73):
            info=order.reset(ep)
            seq[str(ep)]=info['order_sha256']
        v.require(order_digest(seq)==ORDER,'Invalid sampling')
        r.dump(folder/'sampling.json',seq)
        r.event(folder,'packing',images=2000)
        store=io.SessionViews(train,held.data,progress=lambda *x:print(*x,flush=True))
        r.event(folder,'memory_verified',**store.info)
        fast_val=v.V2Dataset(0,'val',width=1536)
        fast_val.data=store.apply(fast_val.data)
        plain=TrainingViews(train,42,[864,1536])
        quick=TrainingViews(store.apply(train),42,[864,1536])
        order.reset(1)
        trainkeys=order.keys[:112]+[k for k in order.keys if k[2]>0][:16]
        v.require(len(trainkeys)==128,'Insufficient repeated views')
        results={}
        for label,reference,fast,keys,before,after in (
                ('val',held,fast_val,np.linspace(0,666,128,dtype=int).tolist(),2,6),
                ('train',plain,quick,trainkeys,5,8)):
            regular=measure(reference,keys,before)
            r.event(folder,'benchmark',partition=label,mode='original',**regular)
            sped=measure(fast,keys,after)
            r.event(folder,'benchmark',partition=label,mode='ram',**sped)
            v.require(regular['sha256']==sped['sha256'],'Batches differ')
            results[label]=dict(before=regular,after=sped,ratio=sped['images_sec']/regular['images_sec'])
        store.close()
        v.require(results['val']['ratio']>1.0 and results['train']['ratio']>1.0,'No measured speedup')
        v.require(src==r.code_hashes() and files==loader_hashes(),'Source changed')
        r.dump(folder/'passed.json',dict(time=r.now(),passed=True,bench=results,
               memory=store.info,init=r.INIT,official=r.DIGEST,order=ORDER,all_orders=r.identity(seq),
               code=src,io_code=files,source=v.SOURCE_HASH,v2=v.INPUT_HASH))
        r.event(folder,'passed',train_ratio=results['train']['ratio'],val_ratio=results['val']['ratio'])
    except BaseException as e:
        r.event(folder,'failed',error=repr(e))
        raise


if __name__=='__main__':
    main()
