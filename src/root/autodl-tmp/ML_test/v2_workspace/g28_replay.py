"""Standalone integration test on a train batch. No reusable training artifacts."""
import copy
import fcntl
import tempfile
import torch

import g28_train as t
from g28_train import p, O, m, v, r, require, SEED, HW
from pathlib import Path
from unittest.mock import patch


def replay(folder):
    p.initialize()
    data=v.prepared(0,'train')
    order=t.ViewOrder(data,SEED,True)
    order.reset(1)
    train=t.TrainingViews(data,SEED,HW)
    r.seed_all(SEED)
    net,crit,proof=m.build(O/'deimv2',O/'model.safetensors',HW)
    expected=r.read(O/'B_setup_2/transfer.json')['initial_parameters']
    require(r.parameter_digest(net)==expected,'Init drift')
    net.cuda()
    crit.cuda().train()
    p.trainmode(net)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=t.optimizer(net)
    for start in (0,8):
        x,y,_=p.to_gpu(v.collate([train[k] for k in order.keys[start:start+8]]))
        (p.forward(net,crit,x,y,1)/t.ACC).backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True)
    for group in opt.param_groups:
        group['lr']=t.PEAK[group['label']]*t.lr_scale(1)
    opt.step()
    opt.zero_grad(set_to_none=True)
    t.update(ema,net,1)
    def infer():
        with torch.inference_mode():
            o=ema(x[:2])
            rows=p.decode(o)
            require(len(rows)==2 and all(len(q)==100 for q in rows),'Decode')
            return r.identity(rows)
    initial=infer()
    cfg=dict(probe=True)
    with patch.object(t,'PER',1),patch.object(t,'RUN',folder):
        receipt=t.snapshot(cfg,net,ema,opt,1,1,[])
        marker=torch.rand(8,device='cuda')
        with torch.no_grad():
            next(q for q in net.parameters() if q.requires_grad).zero_()
        opt.state.clear()
        require(t.restore(cfg,net,ema,opt)==(2,1,[]),'Restore')
        require(torch.equal(torch.rand(8,device='cuda'),marker) and initial==infer() and opt.state,'Resume accuracy')
    r.dump(O/'integration.json',dict(test_only=True,passed=True,initial=expected,train_code=v.sha(v.HERE/'g28_train.py'),
                 grad_norm=float(norm),ema_forward=initial,step=1,restore=True,temporary_checkpoint=receipt,
                 optimizer_entries=len(opt.state),fixed_integer_parameters=sum(not w.is_floating_point() for w in net.parameters())))
    print('G28_REPLAY_OK')
if __name__=='__main__':
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(dir=O) as folder:
            replay(Path(folder))
