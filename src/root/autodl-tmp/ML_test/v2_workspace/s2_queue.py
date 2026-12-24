"""Isolated phase 2 checks and sequential jobs. No automatic checkpoint discovery."""
import argparse
import fcntl
import gc
import hashlib
import os
import re

import torch
import s2_core as r
from s2_train import fit,recheck
import v2_entry as v
from v2_batches import ViewOrder,TrainingViews as Original
from s2_views import TrainingViews
from v2_metrics import self_test
from v2_entry import require

ORDER='7913a854fc6b1d5cb60c7af12f2cc14bac81420a63050b18ef8be2fec1bcba53'


def directory(name):
    require(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{1,72}',name),'Bad run ID')
    folder=r.ROOT/name
    require(folder.resolve()==folder,'Unsafe path')
    return folder


def release():
    gc.collect()
    torch.cuda.empty_cache()


def setup(folder,resuming):
    if not resuming:
        folder.mkdir(mode=0o700,exist_ok=False)
    r.dump(folder/'pid.json',dict(pid=os.getpid(),started=r.now(),resuming=resuming))
    r.event(folder,'started',pid=os.getpid(),resuming=resuming)


def order_digest(orders):
    return hashlib.sha256(''.join(orders[str(i)] for i in range(1,37)).encode()).hexdigest()


def test_views(folder):
    base=v.prepared(0,'train')
    order=ViewOrder(base,42,True)
    seq={}
    for epoch in range(1,37):
        info=order.reset(epoch)
        require(info['samples']==1344 and info['unique']<1333,'Incorrect sampling policy')
        seq[str(epoch)]=info['order_sha256']
    require(order_digest(seq)==ORDER,'Different sampling sequence')
    r.dump(folder/'sampling.json',seq)
    old=Original(base,42,False)
    new=TrainingViews(base,42,[576,1024])
    for key in order.keys[:16]:
        x,t=old[key]
        y,u=new[key]
        require(torch.equal(x,y) and all(torch.equal(t[n],u[n]) for n in ('boxes','labels')),
                'Mismatch at 1024x576')
    return seq


def probe(folder,exp,batch):
    run=folder/exp
    cfg=r.config(exp,batch,probe=True)
    r.event(folder,'probing',experiment=exp,batch=batch)
    fit(run,cfg)
    release()
    fit(run,cfg,resume=True)
    release()
    require(r.verify_run(run)==cfg,'Different probe')
    result=recheck(run)
    require(result['validation']['images']==8,'Probe eval failed')
    all_epochs=[r.read(run/f'epoch_{i:03d}.json') for i in range(1,5)]
    require([rec['backbone_frozen'] for rec in all_epochs]==[True,True,False,False],
            'Freeze schedule drift')
    require(r.read(run/'complete.json')['steps']==4,'Incomplete probe')
    try:
        r.read_checkpoint(run,'last',dict(cfg,exp='S03'))
    except ValueError:
        pass
    else:
        raise ValueError('Accepted foreign checkpoint')
    peak=max(e['peak_gib'] for e in all_epochs)
    info=dict(batch=batch,peak_gib=peak,anchors=r.read(run/'transfer.json')['anchors'],
              input_hw=cfg['input_hw'],actual_steps=4,resume=True,foreign_rejected=True,eval_images=8)
    r.event(folder,'probe_passed',experiment=exp,**info)
    return info


def preflight(folder):
    setup(folder,False)
    code=r.code_hashes()
    require(r.space()>6,'Not enough room for probes and all three jobs')
    self_test()
    v.verify_inputs()
    test_views(folder)
    r.event(folder,'inputs_verified',v2=v.INPUT_HASH,order=ORDER)
    low=probe(folder,'S01',8)
    release()
    # Test the dense, unfrozen case and leave memory headroom for variable targets.
    limit=torch.cuda.get_device_properties(0).total_memory/(2**30)*.90
    try:
        high=probe(folder,'S02',8)
    except torch.cuda.OutOfMemoryError:
        r.event(folder,'probe_oom',experiment='S02',batch=8)
        high=None
    release()
    if high is None or high['peak_gib']>limit:
        fallback=directory(folder.name+'_b4')
        setup(fallback,False)
        r.event(folder,'test_smaller_batch',probe=fallback.name)
        high=probe(fallback,'S02',4)
        release()
    require(high['peak_gib']<=limit,'Not enough VRAM headroom')
    require(low['anchors']==12096 and high['anchors']==27216,'Unexpected anchors')
    configs={k:r.config(k,8 if k=='S01' else high['batch']) for k in r.EXPERIMENTS}
    def diff(a,b):
        return {f for f in configs[a] if configs[a][f]!=configs[b][f]}
    require(diff('S01','S02')<={'exp','input_hw','batch','accumulate'} and
            diff('S02','S03')=={'exp','epochs'},'More than one experimental change')
    require(r.code_hashes()==code,'Changed code')
    proof=dict(passed=True,time=r.now(),code=code,data=v.INPUT_HASH,source=v.SOURCE_HASH,weight=r.DIGEST,
               init=r.INIT,order=ORDER,control=low,high=high,configs=configs)
    r.dump(folder/'passed.json',proof)
    r.event(folder,'passed',control=low,high=high)


def train(folder,proof,resume):
    checks=r.read(proof/'passed.json')
    require(checks['passed'] and checks['code']==r.code_hashes() and checks['weight']==r.DIGEST
            and checks['data']==v.INPUT_HASH and checks['source']==v.SOURCE_HASH
            and checks['init']==r.INIT and checks['order']==ORDER,'Invalid preflight')
    seq=r.read(proof/'sampling.json')
    require(order_digest(seq)==ORDER,'Sampling reference changed')
    spec=dict(proof=proof.name,experiments=list(r.EXPERIMENTS),proof_hash=r.identity(checks),
              data=v.INPUT_HASH,source=v.SOURCE_HASH,init=r.INIT,weight=r.DIGEST,order=ORDER,
              code=r.code_hashes(),configs=checks['configs'])
    for exp in spec['experiments']:
        cfg=spec['configs'][exp]
        require(cfg==r.config(exp,cfg['batch']),'Mismatched plan or environment')
    if resume:
        require(r.read(folder/'stage.json')==spec and r.read(folder/'sampling.json')==seq,
                'Different stage')
        require(r.read(folder/'status.json')['event']!='completed','Already finished')
    setup(folder,resume)
    if not resume:
        r.dump(folder/'stage.json',spec)
        r.dump(folder/'sampling.json',seq)
    for exp in spec['experiments']:
        run=folder/exp
        cfg=spec['configs'][exp]
        v.verify_inputs.cache_clear()
        require(r.code_hashes()==checks['code'],'Code changed during stage')
        if run.exists():
            require(resume and r.verify_run(run)==cfg,'Mismatched resume')
        if not (run/'complete.json').exists():
            r.event(folder,'training',experiment=exp,free_gib=r.space(),pid=os.getpid())
            fit(run,cfg,resume=run.exists())
            release()
        result=r.read(run/'complete.json')
        require(result['signature']==r.identity(cfg) and result['steps']==84*cfg['epochs'],
                'Invalid completed run')
        if not (run/'recheck.json').exists():
            r.event(folder,'rechecking',experiment=exp)
            recheck(run)
            release()
        strict=r.read(run/'recheck.json')
        require(strict['checkpoint']==r.read(run/'best.json') and strict['validation']['images']==667
                and strict['validation']['complete_fold'] and not strict['tf32'],'Bad recheck')
        r.event(folder,'experiment_done',experiment=exp,summary=result,recheck_map=strict['validation']['map'])
    r.event(folder,'completed',count=3)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id',required=True)
    parser.add_argument('--proof',help='ID of a passed preflight')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    require(args.check!=bool(args.proof) and not (args.check and args.resume),'Use --check or --proof ID')
    r.ROOT.mkdir(mode=0o700,exist_ok=True)
    lock=(v.HERE/'stage1/single_gpu.lock').open('ab')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    folder=directory(args.id)
    r.environment(42)
    try:
        if args.check:
            preflight(folder)
        else:
            train(folder,directory(args.proof),args.resume)
    except BaseException as e:
        if (folder/'pid.json').exists() and r.read(folder/'pid.json')['pid']==os.getpid():
            r.event(folder,'failed',error=repr(e))
        raise


if __name__=='__main__':
    main()
