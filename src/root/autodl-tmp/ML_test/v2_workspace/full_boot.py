"""Authenticated full training input session and single-GPU controller."""
import argparse,fcntl,os,sys,re,time,hashlib
from pathlib import Path
import torch
import v2_entry as v
from v2_entry import sha,require
from v2_run import read,dump,event,now,identity,space,environment
import s2_fast_core as core
import full_sampler as fs
from full_io import FullSession

SEQUENCE='5da57eb0cf9ccf3b53d71015da0d265f8618660c3a445203991fb579491e989d'

def fixed(path,data):
    if path.exists(): require(read(path)==data,'Mismatch: '+path.name)
    else: dump(path,data)

def protect(root):
    def audit(action,args):
        if action!='open' or not args or not isinstance(args[0],(str,bytes)): return
        path=Path(os.fsdecode(args[0]))
        if path.suffix not in ('.pt','.pth','.ckpt','.safetensors'): return
        p=path.resolve()
        if p==v.PROJECT/'checkpoints/dfine_l_obj2coco.pth':return
        if p.parent in [root/x for x in ('F01','F02','probe')] and re.fullmatch(r'(last|epoch_[0-9]{3}(_ema)?|roundtrip)\.pt',p.name):return
        if p.suffix=='.pth' and p.parent.name=='site-packages':return
        raise ValueError('Blocked unscoped weights')
    sys.addaudithook(audit)

def run(args):
    os.umask(0o077)
    require(re.fullmatch('full_v2_[a-z0-9_]{1,52}',args.id),'Unsafe job')
    root=v.HERE/'full_runs'/args.id
    require(root.resolve()==root,'Unsafe path')
    protect(root)
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=='start': root.mkdir(mode=0o700,parents=True,exist_ok=False)
        else: require(root.is_dir() and (root/'inputs.json').exists(),'Missing original plan')
        mem=None
        try:
            event(root,'checking',mode=args.mode,pid=os.getpid(),target=args.to)
            environment(42)
            require(space()>3.05,'Insufficient disk headroom')
            require(sha(v.PROJECT/'checkpoints/dfine_l_obj2coco.pth')==core.DIGEST,'Wrong official initial file')
            code=core.code_hashes()
            require(code['dfine']=='34d63b69a9c176119f9df1ef3669fdf47381dca294e00ba373876a68a345c76f','Architecture')
            code.update({n:sha(v.HERE/n) for n in ['full_boot.py','full_io.py','full_sampler.py']})
            ds=v.prepared(0,'full')
            order=fs.orders(ds)
            seq={arm:{str(i):s for i,(_,s) in values.items()} for arm,values in order.items()}
            require(identity(seq)==SEQUENCE,'Remote vs local sampling drift')
            fixed(root/'sampling.json',seq)
            fixed(root/'roster.json',dict(split='full',names=ds.names,groups=fs.roster(ds),label_root='processed_data/v2/labels'))
            inputs=dict(job=root.name,official=core.DIGEST,raw=v.SOURCE_HASH,v2=v.INPUT_HASH,source_files=8000,v2_files=6009,
                    code=code,order=SEQUENCE,roster=fs.ROSTER,images=2000,boxes=14498,groups=857,seed=42,
                    split='full',views=2000,batch=8,accumulate=2,steps=125,cosine_epochs=72,
                    stop=20,child_epochs=8,child_source='F01 epoch 20 EMA',child_cap=107)
            fixed(root/'inputs.json',inputs)
            event(root,'verified',images=len(ds),boxes=14498,groups=857,sampling=SEQUENCE,official=core.DIGEST)
            mem=FullSession(ds)
            if (root/'memory.json').exists():require(read(root/'memory.json')['sha256']==mem.digest,'New RAM differs')
            else:dump(root/'memory.json',mem.info)
            event(root,'ram_ready',**mem.info)
            launch=root/'runner.json'
            if args.wait:
                event(root,'awaiting_runner')
                for _ in range(1200):
                    if launch.exists():break
                    time.sleep(1)
            if args.mode=='start' and not args.wait:
                fixed(launch,dict(sha256=sha(v.HERE/'full_train.py')))
            require(read(launch)['sha256']==sha(v.HERE/'full_train.py'),'Trainer signature mismatch')
            from full_train import drive
            drive(root,ds,mem,order,inputs,args)
        except BaseException as e:
            event(root,'failed',error=repr(e))
            raise
        finally:
            if mem is not None:mem.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--id',required=True)
    ap.add_argument('--mode',choices=['start','recover','continue-f01'],default='start')
    ap.add_argument('--wait',action='store_true')
    ap.add_argument('--to',type=int,default=20)
    args=ap.parse_args()
    require((args.mode=='continue-f01' and 21<=args.to<=72) or (args.mode!='continue-f01' and args.to==20),'Bad target')
    run(args)
