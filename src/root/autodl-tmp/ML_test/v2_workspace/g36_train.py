"""Matched fine-tuning at the P3 input and FPN, with or without P2 injection."""
import fcntl
import os
from pathlib import Path
import sys
import time

import torch
import v2_entry as v
import v2_run as r
import v2_batches as vb
import v2_validate as val
from v2_entry import require
import s2_views as views
import dual_validate as dv
import g31_view as a
import g36_branch as h
from s2_core import criterion
from g36_check import trial
from g33_queries import CONTROL
from g31_pair import guard

FILES = ['g36_train.py','g36_branch.py','g36_check.py','s2_core.py','pt_train.py','g33_queries.py','g31_heads.py','g31_view.py','g31_pair.py','s2_views.py',
         'v2_entry.py','v2_run.py','v2_batches.py','v2_validate.py','dual_validate.py',
         'v2_metrics.py','t12_views.py']
LR, EXTRA_LR, WD = 5e-6, 3e-4, 1e-4


def optimizer(m):
    groups=[dict(params=m.shared(),lr=LR)]
    if m.extra is not None:
        groups.append(dict(params=list(m.extra.parameters()),lr=EXTRA_LR))
    return torch.optim.AdamW(groups,lr=LR,weight_decay=WD)


def train_epoch(out,ep,loader,order,heads,ex,criteria,opt):
    start=time.monotonic()
    audit=order.reset(ep)
    prior=r.read(Path(os.environ['G31'])/'BC/summary.json')['epochs'][ep-1]
    require(len(loader)==168 and all(prior[k]==z for k,z in audit.items()),'Sample order drift')
    names=[order.ds.names[key[0]] for key in order.keys]
    r.event(out,'epoch_start',epoch=ep,**audit)
    total={'B':0.,'C':0.}
    heads.eval().zero_grad(set_to_none=True)
    ex.mode(True)
    for i,(x,targets,meta) in enumerate(loader,1):
        require([m['name'] for m in meta]==names[8*i-8:8*i], 'Train order drift')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            d=ex(x.cuda(non_blocking=True))
        targets=[{k:v.cuda(non_blocking=True) for k,v in t.items()} for t in targets]
        for tag,arm in heads.items():
            total[tag]+=h.update(arm,ex,d,criteria[tag],targets,42000+1000*ep+i)
        del d,x,targets
        if i%2==0:
            norms=[]
            for o in opt.values():
                for group in o.param_groups:
                    norms.append(float(torch.nn.utils.clip_grad_norm_(group['params'],1.,error_if_nonfinite=True)))
                o.step()
                o.zero_grad(set_to_none=True)
            if i in (2,8,42,84,126,168):
                require(norms[2]>0,'Disconnected branch')
                r.event(out,'step',epoch=ep,step=i//2,B=total['B']/i,C=total['C']/i,norms=norms,
                        elapsed_s=round(time.monotonic()-start,2))
    ex.mode(False)
    require(i==168 and not ex.model.training,'Incomplete training')
    return dict(epoch=ep,steps=i//2,**audit,B=total['B']/i,C=total['C']/i,
                train_s=round(time.monotonic()-start,2),peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3))


@torch.no_grad()
def evaluate(out,ep,ex,heads,loader,ref):
    start = time.monotonic()
    r.event(out, 'validating',epoch=ep)
    dest = out/f'e{ep:02d}'
    dest.mkdir()
    heads.eval()
    frames = {tag:[] for tag in ('control','B','C')}
    ex.mode(False)
    for x,_,meta in loader:
        d=ex(x.cuda(non_blocking=True))
        batch={'control':val.decode(ex.original(d))}
        for tag,arm in heads.items():
            batch[tag]=val.decode(arm(d,ex.decoder))
        for tag,rows in batch.items():
            assert all(len(row)==100 for row in rows)
            frames[tag].extend(dict(name=item['name'],pred=p) for item,p in zip(meta,rows))
        del d,x
    arms = {}
    for tag,rows in frames.items():
        require([t['name'] for t in rows]==loader.dataset.data.names, 'Missing frames')
        scores = dv.score_predictions(rows,0)
        a.tv.check_scores(scores,ref)
        require(scores['pred']==66700,'Missing predictions')
        if tag=='control':
            guard(scores, ref)
        snap = a.tv.save_records(dest,tag,rows)
        info = arms[tag] = dict(scores=scores,snapshot=snap,width=1536,height=864,batch=8,flip=False)
        r.dump(dest/(tag+'.json'),info)
        r.event(out,'dual',epoch=ep,arm=tag,official=scores['map'],v2=scores['dual']['v2']['map'],
                prediction_sha=snap['sha256'])
    require(len({x['snapshot']['sha256'] for x in arms.values()})==3,'No change')
    r.dump(dest/'summary.json',dict(arms=arms,epoch=ep, seconds=round(time.monotonic()-start,2)))
    return arms['control']['snapshot']['sha256']


def run(out):
    a.initialize()
    path,weights = a.checkpoint()
    require(v.sha(a.REFERENCE)==a.COMPARISON, 'Reference digest')
    ref = r.read(a.REFERENCE)['views']['native']['scores']
    train = v.prepared(0,'train')
    valid = a.loader()
    require(train.names==r.read(a.G01/'roster.json')['train'], 'Wrong train fold')
    groups = lambda ds: {ds.info[n]['scene_group'] for n in ds.names}
    tr,va = groups(train),groups(valid.dataset.data)
    require(tr.isdisjoint(va) and len(va)==291,'Overlapping scenes or wrong fold')
    order = vb.ViewOrder(train,42,True)
    order.reset(1)
    ds = views.TrainingViews(train,42,a.HW)
    loader = vb.make_loader(ds,8,8,42,order)
    net = a.build()
    a.position(net)
    require(not any(p.requires_grad for p in net.parameters()),'Detector not frozen')
    frozen = r.parameter_digest(net)
    ex=h.Trunk(net)
    try:
        r.seed_all(42)
        heads=h.setup(net)
        criteria={k:criterion(a.HW) for k in heads}
        require(set(heads['B'].parameters()).isdisjoint(heads['C'].parameters()),'Shared updates')
        init=trial(ex,heads,ds,order,criteria)
        r.event(out,'smoke_pass',**init)
        r.seed_all(42)
        criteria={k:criterion(a.HW) for k in heads}
        opt={k:optimizer(m) for k,m in heads.items()}
        plan = dict(start=r.now(),fold=0,seed=42,train=len(train.names),val=667,scenes=[len(tr),len(va)],
                    train_order='balanced',views_per_epoch=1344,batch=8,accumulate=2,epochs=4,dual=[2,4],
                    model=str(path),weights=weights,frozen=frozen,position='stock',shape=a.HW,precision='BF16 train / FP32 validate',
                    tf32=False,optimizer='AdamW',lr=LR,branch_lr=EXTRA_LR,weight_decay=WD,grad_clip=1.,protected=[7,11],
                    B='P3 input projection and final FPN block',C='same plus stride-four residual',
                    settings=dict(stride=4,bn_stats='fixed',native_protected=False,decoder_denoising=True),
                    params=[sum(p.numel() for p in m.parameters() if p.requires_grad) for m in heads.values()],gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), v2=v.INPUT_HASH,raw=v.SOURCE_HASH,test=False,submitted=False,
                    code={k:v.sha(v.HERE/k) for k in FILES})
        r.dump(out/'plan.json',plan)
        control = None
        epochs = []
        for ep in range(1,5):
            info = train_epoch(out,ep,loader,order,heads,ex,criteria,opt)
            require(frozen==r.parameter_digest(net) and all(p.grad is None for p in net.parameters()),'Frozen drift')
            state=dict(epoch=ep,plan=plan,heads={k:m.pack() for k,m in heads.items()},
                       optimizers={k:o.state_dict() for k,o in opt.items()})
            ck=out/f'ep_{ep:03d}.pt'
            r.write_atomic(ck,lambda f:torch.save(state,f))
            replay=torch.load(ck,map_location='cpu',weights_only=True)['heads']
            for tag,arm in heads.items():
                require(all(torch.equal(v,replay[tag][k]) for k,v in arm.pack().items()),'Checkpoint drift')
            del replay,state
            info['checkpoint']=v.sha(ck)
            epochs.append(info)
            r.event(out,'epoch_end',**info)
            if ep in plan['dual']:
                digest = evaluate(out,ep,ex,heads,valid,ref)
                require(digest==CONTROL and control in (None,digest),'Paired control changed across epochs')
                control = digest
        require(v.sha(path)==weights and all(v.sha(v.HERE/k)==z for k,z in plan['code'].items()),'Source drift')
        r.dump(out/'summary.json', dict(plan=plan,epochs=epochs,control=control,end=r.now()))
        r.event(out,'complete',sha256=v.sha(out/'summary.json'))
    finally:
        ex.close()


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    out = Path(sys.argv[1]).resolve()
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir(mode=0o700)
        try:
            r.event(out,'setup',pid=os.getpid())
            run(out)
        except BaseException as error:
            r.event(out,'failed',error=repr(error))
            raise
