"""A short, disposable preflight on eight real v2 training examples."""
import os, fcntl, time, torch
from pathlib import Path
import g31_view as a
import g36_branch as h
import v2_run as r
import v2_entry as v
import v2_batches as vb
import v2_validate as val
import s2_views as views
from s2_core import criterion


def trial(ex,heads,ds,order,criteria):
    x,targets,_=v.collate([ds[k] for k in order.keys[:8]])
    x=x.cuda()
    targets=[{k:t.cuda() for k,t in y.items()} for y in targets]
    ex.mode(False)
    with torch.no_grad():
        ref=ex.model(x)
        d=ex(x)
        for output in [ex.original(d),*(m(d,ex.decoder) for m in heads.values())]:
            assert all(torch.equal(ref[k],output[k]) for k in ('pred_boxes','pred_logits'))
            assert val.decode(ref)==val.decode(output)
        assert heads['C'].extra(d).count_nonzero()==0
    del d
    ex.mode(True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        d=ex(x)
    z={}
    for tag,m in heads.items():
        loss=h.update(m,ex,d,criteria[tag],targets,42000)
        value=float(torch.nn.utils.clip_grad_norm_(m.shared(),1.,error_if_nonfinite=True))
        assert value>0 and all(p.grad is None for p in ex.model.parameters())
        if tag=='B':
            assert all(p.grad is None for p in heads['C'].parameters())
        z[tag]=dict(loss=loss,norm=value)
    grad=float(heads['C'].extra.out.weight.grad.norm())
    assert grad>0 and abs(z['B']['loss']-z['C']['loss'])<.0002
    z.update(branch_grad=grad,initial_exact=True,locked=True,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
    heads.zero_grad(set_to_none=True)
    ex.mode(False)
    return z


if __name__=='__main__':
    out=Path(os.environ['G36'])
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        a.initialize()
        train=v.prepared(0,'train')
        order=vb.ViewOrder(train,42,True)
        order.reset(1)
        ds=views.TrainingViews(train,42,a.HW)
        model=a.build()
        a.position(model)
        ex=h.Trunk(model)
        heads=h.setup(model)
        print('dimensions', [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in heads.values()])
        criteria={k:criterion(a.HW) for k in heads}
        result=trial(ex,heads,ds,order,criteria)
        print(result)
        r.dump(out/'preflight.json',result)
        ex.close()
