"""Final scene-balanced F02 from the audited F01 epoch 70 EMA. F01 stays read-only."""
import argparse, copy, fcntl, os, shutil, sys, time
from pathlib import Path
import torch

import full_boot as boot
import full_train as ft
import v2_entry as v
from full_io import FullSession, FullViews, load
from full_sampler import FullOrder, orders, roster
from v2_entry import require, sha
from v2_run import dump, environment, event, identity, now, parameter_digest, rate, read, seed_all, space


ROOT = v.HERE / 'full_runs/full_v2_f01e20_f02_1217_a'
SOURCE = ROOT / 'F01'
REFERENCE = ROOT / 'branch36/F02'
RUN = ROOT / 'branch70'
CHILD = RUN / 'F02'
RECEIPT = '4b4199b85fa50d0a6e6ed0696eae1574d56bc8862850e3c756e272f3645d664f'
PARENT = 'ad3fe10494bc66c1741edc6a726de8f6f694b533336e3d1c769596c0bfb1d308'
PRIOR_CONFIG = '6d5b70e01472da3573f27dc25c7ae55d2b5a93b918e3efd38a4abf9ac35f5883'
SAVE = [2, 4, 6, 8]
CODE = Path(__file__).resolve()


def protect():
    allowed = {SOURCE/'epoch_070_ema.pt', v.PROJECT/'checkpoints/dfine_l_obj2coco.pth'}
    outputs = {CHILD/'last.pt'} | {CHILD/f'epoch_{ep:03d}_ema.pt' for ep in SAVE}
    def audit(action, args):
        if action != 'open' or not isinstance(args[0], (str,bytes)):
            return
        p = Path(os.fsdecode(args[0]))
        if p.suffix not in ('.pt', '.pth', '.ckpt', '.safetensors'):
            return
        p = p.resolve()
        if p in outputs:
            return
        if (p in allowed or (p.suffix=='.pth' and p.parent.name=='site-packages')) and not (
                args[2] & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC)):
            return
        raise RuntimeError('Unexpected checkpoint path or write')
    sys.addaudithook(audit)


def verify_source():
    receipt = ROOT/'continue72/complete.json'
    require(sha(receipt) == RECEIPT == read(ROOT/'continue72/status.json')['receipt'], 'Completion hash')
    final = read(receipt)
    require(final['last'] == read(SOURCE/'last.json') == read(SOURCE/'through_072.json')['checkpoint']
            and final['last']['step'] == 9000, 'Unexpected final F01 state')
    meta = read(SOURCE/'epoch_070_ema.json')
    require(meta in final['checkpoints'] and meta['epoch'] == 70 and meta['step'] == 8750
            and meta['run'] == str(SOURCE) and meta['kind'] == 'ema' and meta['arm'] == 'F01'
            and meta['file'] == 'epoch_070_ema.pt' and meta['sha256'] == PARENT == sha(SOURCE/meta['file']),
            'Wrong F01 EMA')
    return meta, final['plan']


def make_config(base, meta):
    require(identity(base) == meta['signature'] and base == read(SOURCE/'config.json'), 'Base config')
    ref = read(REFERENCE/'config.json')
    require(identity(ref) == PRIOR_CONFIG, 'Previous F02 config')
    cf = dict(base, exp='F02', phase='full_v2_72_fork70', init='F01-epoch070-EMA',
              weight_sha256=PARENT, source_checkpoint=meta, epochs=8, freeze_epochs=0, warmup_epochs=1,
              order_offset=72, sampling_cap=107, lr=2e-5, min_lr=1e-6,
              peaks=dict(backbone=1e-6,encoder=5e-6,decoder=1e-5,head=2e-5,sensor=2e-5),
              code={**base['code'], CODE.name:sha(CODE)})
    require(cf.keys() == ref.keys() and {k for k in cf if cf[k] != ref[k]}
            == {'phase','init','source_checkpoint','weight_sha256','code'}, 'F02 hyperparameter drift')
    return cf


def build(run,cf,parent):
    h=cf['source_checkpoint']
    require(all(parent[k]==h[k] for k in ('epoch','arm','kind','step','run','signature')) and parent['epoch']==70
            and parent['kind']=='ema' and not set(parent)&{'net','optimizer','rng'},'Incorrect initialization')
    seed_all(42)
    net=v.make_dfine('l',(864,1536))
    net.load_state_dict(parent['ema'],strict=True)
    require(ft.same(net.state_dict(),parent['ema']),'EMA transfer failed')
    transfer=dict(source=h,parameter_sha256=parameter_digest(net),exact=True)
    ft.fixed(run/'transfer.json',transfer)
    net.cuda()
    crit=ft.core.criterion(cf['input_hw'])
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=ft.core.optimizer(net,cf)
    require(not opt.state,'Inherited optimizer')
    layout=[dict(family=g['family'],peak=g['peak'],decay=g['weight_decay'],names=g['param_names']) for g in opt.param_groups]
    require(layout==read(REFERENCE/'layout.json'),'Optimizer family or parameter ordering changed')
    ft.fixed(run/'layout.json',layout)
    return net,ema,crit,opt

def train(run,cf,ds,mem,plan,model):
    order=FullOrder(ds,plan['F02'])
    loader=load(FullViews(ds,mem),8,8,42,order,prefetch=2)
    start=step=0
    if (run/'last.json').exists():
        ck=ft.checkpoint(run,'last',cf)
        start,step=ft.restore(ck,run,cf,model,loader)
        require(1<=start<=8,'Invalid F02 resume')
        ft.fixed(run/f'metrics_{start:03d}.json',ck['record'])
        ft.snapshot(run,cf,ck)
        del ck
    else:
        require(not (run/'last.pt').exists() and not model[-1].state,'Not a fresh F02 optimizer')
    event(run,'ready',epoch=start+1,step=step,loaded='same-branch-last' if start else cf['init'],
          source_sha256=cf['weight_sha256'],optimizer_states=len(model[-1].state),signature=identity(cf),target=8,
          init_sha256=parameter_digest(model[0]),frames=2000,ram=mem.digest)
    for ep in range(start+1,9):
        wall=time.monotonic()
        rec=ft.train_epoch(run,cf,ep,*model,order,loader,step)
        step=rec['step']
        previous=read(REFERENCE/f'metrics_{ep:03d}.json')
        require(step==ep*125 and rec['sampling']==plan['F02'][ep][1] and rec['sampling']['target']==107 and
                rec['samples']==2000 and not rec['backbone_frozen'] and rec['lr']==rate(cf,step),'Child schedule')
        require(all(rec[k]==previous[k] for k in ('boxes','sampling','step','samples','lr','lr_by_group','backbone_frozen')),
                'Sampling, geometry or learning rates differ from F02 from epoch 36')
        rec.update(finished=now(),wall_to_save=round(time.monotonic()-wall,3))
        state=ft.payload(run,cf,ep,model,loader,rec)
        ft.write_last(run,state)
        ft.fixed(run/f'metrics_{ep:03d}.json',rec)
        ft.snapshot(run,cf,state)
        del state
        event(run,'epoch_saved',epoch=ep,step=step,seconds=round(time.monotonic()-wall,3),loss=rec['loss'],
              lr=rec['lr'],covered=rec['sampling']['covered'],target=8)
    last=ft.checkpoint(run,'last',cf)
    require(last['step']==1000 and last['epoch']==8 and ft.same(last['net'],model[0].state_dict())
            and ft.same(last['ema'],model[1].state_dict()) and ft.same(last['optimizer'],model[-1].state_dict()),'Final reload')
    ft.fixed(run/'through_008.json',dict(steps=1000,epochs=8,checkpoint=read(run/'last.json')))
    event(run,'finished',epoch=8,step=1000)

def run(resume):
    os.umask(0o077)
    require(all(p.resolve()==p for p in (ROOT,SOURCE,REFERENCE,RUN,CHILD)), 'Invalid run paths')
    protect()
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not resume:
            RUN.mkdir(mode=0o700,exist_ok=False)
        require(RUN.is_dir() and not (RUN/'complete.json').exists(), 'Not a pending run')
        CHILD.mkdir(exist_ok=resume)
        mem = None
        try:
            event(RUN,'checking',pid=os.getpid(),resume=resume,target=8,source_epoch=70)
            environment(42)
            require(space()>3.6, 'Insufficient disk headroom')
            meta, prior = verify_source()
            inputs = read(ROOT/'inputs.json')
            ft.check_sources(ROOT,inputs)
            base = ft.config(ROOT,'F01')
            cf = make_config(base,meta)
            require(base['weight_sha256']==prior['official']==ft.core.DIGEST and prior['trainer']==sha(v.HERE/'full_train.py')
                    and read(ROOT/'memory.json')['sha256']==prior['memory']==cf['ram_sha256'], 'F01 provenance')
            if not (RUN/CODE.name).exists():
                shutil.copyfile(CODE,RUN/CODE.name)
            require(sha(CODE)==sha(RUN/CODE.name), 'Controller changed')
            ft.fixed(CHILD/'config.json',cf)
            ds = v.prepared(0,'full')
            plan = orders(ds)
            seq = {arm:{str(i):s for i,(_,s) in sub.items()} for arm,sub in plan.items()}
            require(identity(seq)==prior['sampling']==boot.SEQUENCE and read(ROOT/'sampling.json')==seq
                    and inputs['raw']==v.SOURCE_HASH and prior['v2']==inputs['v2']==v.INPUT_HASH
                    and read(ROOT/'roster.json')==dict(split='full',names=ds.names,groups=roster(ds),
                                                       label_root='processed_data/v2/labels'), 'Input or order drift')
            coverage = set()
            for ep,(keys,s) in plan['F02'].items():
                require(s['offset_epoch']==ep+72 and s['target']==107 and s['samples']==2000 and
                        s==read(REFERENCE/f'metrics_{ep:03d}.json')['sampling'], 'Sampling mismatch')
                coverage.update(k[0] for k in keys)
            require(len(coverage)==2000, 'Incomplete image coverage')
            spec = dict(job=ROOT.name, arm='F02', source_checkpoint=meta, signature=identity(cf), epochs=8,
                        optimizer_inherited=False, steps=1000, save=SAVE, held_out=False, seed=42,
                        source_receipt=RECEIPT, reference=PRIOR_CONFIG, code=sha(CODE), v2=v.INPUT_HASH,
                        memory=prior['memory'], sampling=identity(seq), cap=107, order_offset=72)
            ft.fixed(RUN/'plan.json',spec)
            parent = ft.checkpoint(SOURCE,'epoch_070_ema',base)
            model = build(CHILD,cf,parent)
            del parent
            require(ft.same(model[0].state_dict(),model[1].state_dict()) and not model[-1].state, 'Initial state')
            event(RUN,'packing',images=len(ds),coverage=len(coverage),disk_gib=space(),parent=meta['sha256'],
                  transfer=read(CHILD/'transfer.json')['parameter_sha256'],optimizer_states=0)
            mem = FullSession(ds)
            require(mem.digest==spec['memory'] and mem.info['images']==2000 and mem.info['boxes']==14498 and
                    mem.info['raw_bitwise_equal'], 'Fresh v2 RAM verification failed')
            dump(RUN/'memory.json',mem.info)
            event(RUN,'training',source_epoch=70,arm='F02',target=8,memory=mem.digest)
            train(CHILD,cf,ds,mem,plan,model)
            del model
            ft.release()
            last = ft.checkpoint(CHILD,'last',cf)
            require(last['schedule']==ft.schedule(cf,1000) and last['step']==1000 and
                    len(last['optimizer']['state'])==776 and all(int(s['step'])==1000 for s in
                    last['optimizer']['state'].values()), 'Optimizer or schedule')
            saved = []
            for ep in SAVE:
                tag = f'epoch_{ep:03d}_ema'
                obj = ft.checkpoint(CHILD,tag,cf)
                require(obj['epoch']==ep and obj['step']==ep*125 and obj['kind']=='ema' and
                        (ep!=8 or ft.same(last['ema'],obj['ema'])), 'EMA reload failure')
                saved.append(read(CHILD/(tag+'.json')))
            for ep in range(1,9):
                record = read(CHILD/f'metrics_{ep:03d}.json')
                other = read(REFERENCE/f'metrics_{ep:03d}.json')
                require(all(record[k]==other[k] for k in ('boxes','sampling','step','samples','lr','lr_by_group',
                                                           'backbone_frozen')), 'Prior F02 mismatch')
            require(verify_source()==(meta,prior) and sha(CODE)==spec['code'], 'Source changed')
            ft.check_sources(ROOT,inputs)
            dump(RUN/'complete.json',dict(finished=now(),plan=spec,last=read(CHILD/'last.json'),checkpoints=saved,
                 coverage=len(coverage),matched_sampling=True,matched_lr=True,held_out=False,free_gib=space()))
            event(RUN,'completed',epoch=8,step=1000,receipt=sha(RUN/'complete.json'))
            event(ROOT,'branch70_completed',F01=72,F02=8,source_epoch=70,receipt=sha(RUN/'complete.json'))
        except BaseException as exc:
            event(RUN,'failed',error=repr(exc))
            raise
        finally:
            if mem is not None:
                mem.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    run(parser.parse_args().resume)
