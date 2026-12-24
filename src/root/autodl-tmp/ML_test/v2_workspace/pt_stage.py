"""Run the six fold-0 controls in sequence. No automatic checkpoint discovery."""
import argparse
import fcntl
import gc
import os
import re
import sys
import traceback
from pathlib import Path

import torch

import v2_entry as v
import pt_run as r
from pt_run import EXPERIMENTS
from pt_train import fit


def directory(name):
    r.require(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{1,70}',name),'Unsafe ID')
    dest=r.ROOT/name
    r.require(dest.resolve()==dest,'Unsafe path')
    return dest


def lock():
    r.ROOT.mkdir(mode=0o700,exist_ok=True)
    f=(v.HERE/'stage1'/'single_gpu.lock').open('ab')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id',required=True)
    parser.add_argument('--proof',required=True,help='Passing pt_preflight.py ID')
    parser.add_argument('--resume',action='store_true',help='Only same ID and its verified last checkpoint')
    args=parser.parse_args()
    gpu_lock=lock()
    folder=directory(args.id)
    proof=directory(args.proof)
    checks=r.read(proof/'passed.json')
    r.require(checks['passed'] and checks['code']==r.code_hashes()
              and checks['weight_sha256']==r.DIGEST and checks['experiments']==list(EXPERIMENTS)
              and checks['full_fold']['images']==667 and checks['unfreeze_verified']
              and checks['data']['v2_sha256']==v.INPUT_HASH
              and checks['data']['source_sha256']==v.SOURCE_HASH,'Missing/mismatched preflight')
    r.environment(42)
    spec=dict(proof=args.proof,code=r.code_hashes(),experiments=list(EXPERIMENTS),fold=0,epochs=36,weight_sha256=r.DIGEST,
              workers=5,batch=8,probe=False,seed=42,source=v.SOURCE_HASH,v2=v.INPUT_HASH)
    if args.resume:
        r.require(r.read(folder/'stage.json')==spec,'Different stage')
    else:
        folder.mkdir(mode=0o700,exist_ok=False)
        r.dump(folder/'stage.json',spec)
        r.dump(folder/'initialization.json',r.read(proof/'initialization.json'))
    r.dump(folder/'pid.json',dict(pid=os.getpid(),started=r.now(),resuming=args.resume))
    r.event(folder,'started',pid=os.getpid(),experiments=spec['experiments'])
    current='setup'
    try:
        # Re-read and verify the original detector separately for every arm.
        for current in spec['experiments']:
            cfg=r.config(current,fold=spec['fold'],epochs=spec['epochs'],batch=spec['batch'],workers=spec['workers'])
            run=folder/current
            if args.resume and (run/'complete.json').exists():
                r.require(r.verify_run(run)==cfg and r.read(run/'complete.json')['signature']==r.identity(cfg),
                          'Completed run differs')
                continue
            v.verify_inputs.cache_clear()
            r.event(folder,'training',experiment=current,pid=os.getpid(),free_gib=r.space())
            fit(run,cfg,resume=args.resume and run.exists())
            r.require(r.read(folder/'initialization.json')==r.read(proof/'initialization.json'),
                      'Transferred initialization does not reproduce preflight')
            gc.collect()
            torch.cuda.empty_cache()
            r.event(folder,'experiment_done',experiment=current,summary=r.read(run/'complete.json'))
        r.event(folder,'completed',count=len(EXPERIMENTS))
    except BaseException as exc:
        r.event(folder,'failed',experiment=current,error=repr(exc))
        raise


if __name__=='__main__':
    main()
