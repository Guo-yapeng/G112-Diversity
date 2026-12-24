"""Preflight on real v2 training inputs. Never saves weights or optimizer state."""
import os, sys, fcntl, time, copy
from pathlib import Path

import torch
import v2_entry as v
import v2_run as r
from s2_views import TrainingViews
from v2_batches import ViewOrder
from v2_validate import decode
import g28_model as m

O = Path(os.environ['G28'])
S03 = v.HERE/'pretrained2/dfinel_v2_s2_fast_f0_1217_a/S03'
HW = (864,1536)
GIB = 2**30
SEED = 42
TAR = 'd89c17252fa199d55dfd21e73228627c203fc22a60cb690c9ed146aea762b711'
CODE = '50b1f3e0db2a748d9bf3bd7a75a471abbbac9083'
REV = '6ce90ce18c14271c8ce145c35626d9a6544f881b'

def initialize():
    r.environment(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    v.require(v.sha(O/'deimv2.tar.gz') == TAR, 'DEIMv2 archive differs')

def to_gpu(batch):
    x,y,meta = batch
    return x.cuda(non_blocking=True), [{k:z.cuda(non_blocking=True) for k,z in it.items()} for it in y], meta

def trainmode(net):
    net.train()
    for layer in net.modules():
        if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()

def forward(net,criterion,x,y,epoch):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out = net(x,y)
    return m.loss(criterion,out,y,epoch-1)

def probe(micro,dest):
    initialize()
    r.event(dest,'input_checks',micro=micro)
    data = v.prepared(0,'train')
    train = TrainingViews(data,SEED,HW)
    order = ViewOrder(data,SEED,True)
    sampling = order.reset(1)
    v.require(sampling == r.read(S03/'epoch_001.json')['sampling'],'sampling drift')
    keys = sorted(order.keys,key=lambda key:-int(data.info[data.names[key[0]]]['output_boxes']))
    net,criterion,proof = m.build(O/'deimv2',O/'model.safetensors',HW)
    net.cuda().eval()
    criterion.cuda().train()
    ema=copy.deepcopy(net).requires_grad_(False)
    r.event(dest,'built',params=proof['trainable_params'],anchors=proof['eval_anchors'])
    opt = torch.optim.AdamW(net.parameters(),lr=1e-5,fused=True)
    x,y,meta = to_gpu(v.collate([train[k] for k in keys[:micro]]))
    v.require(x.shape==(micro,7,*HW) and bool(torch.isfinite(x).all()),'bad input')
    with torch.no_grad():
        a = net.rgb_only(x)
        b = net(x)
        diffs = {k:(a[k]-b[k]).abs().max().item() for k in ('pred_logits','pred_boxes')}
        v.require(max(diffs.values())==0 and all(len(p)==100 for p in decode(b)), 'RGB equivalence or decode failed')
        del a,b
    trainmode(net)
    losses, gradients, elapsed = [],[],[]
    for i in range(4):
        if i:
            x,y,_ = to_gpu(v.collate([train[k] for k in order.keys[i*micro:(i+1)*micro]]))
        torch.cuda.synchronize()
        start=time.monotonic()
        loss = forward(net,criterion,x,y,1)
        loss.backward()
        losses.append(loss.item())
        g=[float(proj.weight.grad.norm()) for branch in (net.ir,net.depth) for proj in branch.residuals]
        gradients.append(g)
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        elapsed.append(time.monotonic()-start)
        r.event(dest,'backward',i=i,loss=losses[-1],norm=float(norm),g=g,peak=round(torch.cuda.max_memory_allocated()/GIB,3))
    v.require(all(max(col)>0 for col in zip(*gradients)), 'missing sensor gradient')
    with torch.no_grad():
        sample=net.eval()(x)
        v.require(all(len(p)==100 for p in decode(sample)), 'post-update predictions failed')
    stats=dict(micro=micro,model=v.sha(v.HERE/'g28_model.py'),code=v.sha(v.HERE/'g28_probe.py'),
               proof=proof,sampling=sampling,input_hash=v.INPUT_HASH,source_hash=v.SOURCE_HASH,seconds=elapsed,
               losses=losses,gradients=gradients,initial_rgb_max_abs=diffs,peak_gib=torch.cuda.max_memory_allocated()/GIB,
               reserved_gib=torch.cuda.max_memory_reserved()/GIB,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
               views=meta)
    r.dump(dest/'smoke.json',stats)
    r.event(dest,'complete',peak=stats['peak_gib'],diffs=diffs)
if __name__=='__main__':
    dest=O/sys.argv[2]
    dest.mkdir()
    with (v.HERE/'stage1/single_gpu.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        probe(int(sys.argv[1]),dest)
