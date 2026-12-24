"""G31 B/C. Two independent adapters trained on identical frozen D-FINE queries."""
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
import g31_heads as h
from g31_pair import guard

FILES = ['g31_train.py','g31_heads.py','g31_view.py','g31_pair.py','s2_views.py',
         'v2_entry.py','v2_run.py','v2_batches.py','v2_validate.py','dual_validate.py',
         'v2_metrics.py','t12_views.py']
LR, WD = .001, .0001


def gradients(modules):
    return [float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True))
            for m in modules]


def trial(out, ex, ds, order):
    start = time.monotonic()
    x, targets, _ = v.collate([ds[k] for k in order.keys[:8]])
    torch.cuda.reset_peak_memory_stats()
    r.seed_all(42)
    heads = h.Heads().cuda()
    d = ex(x.cuda())
    pred = heads(d)
    native = val.decode(d['raw'])
    require(all(z == native for z in h.decode(d,pred).values()), 'Initial predictions changed')
    lb,lc,counts = h.losses(d,pred,targets)
    lb.backward()
    require(all(p.grad is None for p in heads.quality.parameters()), 'B updates C')
    norms = gradients([heads.boundary])
    heads.zero_grad(set_to_none=True)
    lc.backward()
    require(all(p.grad is None for p in heads.boundary.parameters()), 'C updates B')
    norms += gradients([heads.quality])
    require(min(norms)>0 and all(p.grad is None for p in ex.model.parameters()), 'Gradient check')
    r.event(out,'smoke_pass',initial_exact=True, isolated=True, norm=norms, **counts,
            peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),wall_s=round(time.monotonic()-start,2))


def train_epoch(out, ep, loader, order, heads, ex, modules, opt):
    start = time.monotonic()
    audit = order.reset(ep)
    require(len(loader)==168 and audit['samples']==1344, 'Unexpected sampling budget')
    names = [order.ds.names[key[0]] for key in order.keys]
    r.event(out,'epoch_start',epoch=ep,**audit)
    sums = dict(positive=0,supervised_edges=0,candidates=0)
    heads.train().zero_grad(set_to_none=True)
    total = [0.,0.]
    for i,(x,targets,meta) in enumerate(loader,1):
        require([m['name'] for m in meta]==names[8*i-8:8*i], 'Train order drift')
        d = ex(x.cuda(non_blocking=True))
        lb, lc, counts = h.losses(d,heads(d),targets)
        ((lb+lc)/2).backward()
        for k,n in counts.items():
            sums[k] += n
        total[0] += float(lb.detach())
        total[1] += float(lc.detach())
        del lb,lc,d,x
        if i%2==0:
            norms = gradients(modules)
            for o in opt:
                o.step()
                o.zero_grad(set_to_none=True)
            if i in (2,8,42,84,126,168):
                r.event(out,'step',epoch=ep,step=i//2,B=total[0]/i,C=total[1]/i,norm=norms,
                        elapsed_s=round(time.monotonic()-start,2), **sums)
    require(i==168 and not ex.model.training, 'Incomplete epoch')
    return dict(epoch=ep, steps=i//2, **audit,**sums,B=total[0]/i,C=total[1]/i,
                train_s=round(time.monotonic()-start,2),peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3))


@torch.no_grad()
def evaluate(out,ep,ex,heads,loader,ref):
    start = time.monotonic()
    r.event(out, 'validating',epoch=ep)
    dest = out/f'e{ep:02d}'
    dest.mkdir()
    heads.eval()
    frames = {tag:[] for tag in ('control','B','C')}
    for x,_,meta in loader:
        d = ex(x.cuda(non_blocking=True))
        batch = h.decode(d,heads(d))
        require(batch['control']==val.decode(d['raw']), 'Control decode mismatch')
        for p,b,c in zip(batch['control'],batch['B'],batch['C']):
            require([(t[0],t[5]) for t in b]==[(t[0],t[5]) for t in p], 'B changed ranking')
            require(sorted(t[:5] for t in c)==sorted(t[:5] for t in p), 'C changed boxes')
            keep = lambda u: [t for t in u if t[0] in (7,11)]
            require(keep(b)==keep(c)==keep(p),'Protected detections changed')
        for tag,rows in batch.items():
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
    require(len({z['snapshot']['sha256'] for z in arms.values()})==3,'Inactive head')
    r.dump(dest/'summary.json',dict(arms=arms, epoch=ep, seconds=round(time.monotonic()-start,2)))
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
    ex = h.Extractor(net)
    try:
        trial(out,ex,ds,order)
        r.seed_all(42)
        heads = h.Heads().cuda()
        modules = [heads.boundary,heads.quality]
        require(set(modules[0].parameters()).isdisjoint(modules[1].parameters()),'Shared parameters')
        opt = [torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD) for m in modules]
        plan = dict(start=r.now(),fold=0,seed=42,train=len(train.names),val=667,scenes=[len(tr),len(va)],
                    train_order='balanced',views_per_epoch=1344,batch=8,accumulate=2,epochs=4,dual=[2,4],
                    model=str(path),weights=weights,frozen=frozen,position='stock',shape=a.HW,precision='FP32',
                    tf32=False,optimizer='AdamW',lr=LR,weight_decay=WD,grad_clip=1.,protected=[7,11],
                    B='boundary only, max 10% per side',C='quality only, 35% blend, original candidates',
                    params=[sum(p.numel() for p in m.parameters()) for m in modules],
                    initial=[r.parameter_digest(m) for m in modules],gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), v2=v.INPUT_HASH,raw=v.SOURCE_HASH,test=False,submitted=False,
                    code={k:v.sha(v.HERE/k) for k in FILES})
        r.dump(out/'plan.json',plan)
        control = None
        epochs = []
        for ep in range(1,5):
            info = train_epoch(out,ep,loader,order,heads,ex,modules,opt)
            require(frozen==r.parameter_digest(net) and all(p.grad is None for p in net.parameters()),'Frozen drift')
            state = dict(plan=plan,epoch=ep,heads=heads.state_dict(),optimizers=[o.state_dict() for o in opt])
            ck = out/f'ep_{ep:03d}.pt'
            r.write_atomic(ck,lambda f: torch.save(state,f))
            replay = h.Heads()
            replay.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['heads'],strict=True)
            require(r.parameter_digest(replay)==r.parameter_digest(heads),'Checkpoint mismatch')
            info['checkpoint'] = v.sha(ck)
            epochs.append(info)
            r.event(out,'epoch_end',**info)
            if ep in plan['dual']:
                digest = evaluate(out,ep,ex,heads,valid,ref)
                require(control in (None,digest),'Paired control changed across epochs')
                control = digest
        require(v.sha(path)==weights and all(v.sha(v.HERE/k)==z for k,z in plan['code'].items()),'Source drift')
        r.dump(out/'summary.json', dict(plan=plan,epochs=epochs,control=control,end=r.now()))
        r.event(out,'complete',sha256=v.sha(out/'summary.json'))
    finally:
        ex.close()


if __name__=='__main__':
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
