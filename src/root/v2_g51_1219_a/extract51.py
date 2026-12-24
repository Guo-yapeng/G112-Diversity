"""Image-only official DEIMv2-L COCO proposals. NO prior contest model weights or labels."""
from curve51 import start,a,m,torch,np,event,sha,D,W,time,hashlib,ThreadPoolExecutor,write
from stem50 import I,F
from safetensors.torch import load_file
import g21_ir
HW=(864,1536);BS=4
CACHE=W/'analysis_g51_1219'/'coco.npz'
def original():
    src=a.G28/'model.safetensors'
    assert m.NUM_CLASSES==12 and sha(src)==m.COCO_SHA256
    try:
        m.NUM_CLASSES=80
        net,_,proof=m.build(a.G28/'deimv2',src,hw=HW)
    finally:m.NUM_CLASSES=12
    # Restore skipped heads too. Check all shared aliases after loading.
    state=load_file(str(src),device='cpu');target=net.detector.state_dict()
    for alias,key in proof['shared_aliases'].items():state[alias]=state[key]
    avoid={'decoder.anchors','decoder.valid_mask'}
    assert not ((target.keys()^state.keys())-avoid)
    net.detector.load_state_dict({k:v if k in avoid else state[k] for k,v in target.items()},strict=True)
    assert all(torch.equal(state[k],v) for k,v in net.detector.state_dict().items() if k not in avoid)
    event('official',sha=proof['sha256'],all_detector_tensors=True,heads=len(proof['new_class_tensors']))
    return net.eval().requires_grad_(False).cuda()
def features(net,x,check):
    det=net.detector;dec=det.decoder;bag={}
    def record(layer,args,y):bag['query']=y
    h=dec.decoder.layers[dec.eval_idx].register_forward_hook(record)
    try:
        mult=det.backbone(net._rgb(x));o=dec(det.encoder(mult))
    finally:h.remove()
    if check:
        native=net.rgb_only(x)
        for k in ('pred_boxes','pred_logits'):torch.testing.assert_close(o[k],native[k],atol=0,rtol=0)
    b=o['pred_boxes'];s=o['pred_logits'];q=bag['query']
    assert s.shape==(len(x),300,80) and q.shape==(len(x),300,224)
    t=x.new_tensor([-.35,0,.35]);offset=torch.cartesian_prod(t,t)
    grid=(b[...,None,:2]+offset*b[...,None,2:]).mul(2).sub(1)
    def roi(y):return F.grid_sample(y,grid,align_corners=False,mode='bilinear').permute(0,2,3,1)
    size=(b[...,2:].clamp_min(1e-5)*b.new_tensor(HW[::-1])).prod(-1).sqrt().log2()-5.5
    p=(-1.4*(size[...,None]-size.new_tensor([0.,1.,2.])).square()).softmax(-1)
    pooled=(torch.stack([roi(u).mean(2) for u in mult],2)*p[...,None]).sum(2)
    sensor=roi(x[:,3:]).flatten(2)
    z=torch.cat([q,pooled,s,sensor],2).half()
    assert torch.isfinite(z).all() and torch.isfinite(b).all()
    return z.cpu().numpy(),b.cpu().numpy()
def read(n):
    data,dig=g21_ir.unpack(a.DATA/'train',n)
    return I.project((data,HW[1])),dig
@torch.inference_mode()
def main():
    lock=start();t=time.time();net=original();ns=sorted(a.ALL);h=hashlib.sha256()
    CACHE.parent.mkdir(exist_ok=True);assert not CACHE.exists()
    z=[];b=[]
    with ThreadPoolExecutor(7) as pool:
        def submit(i):return [pool.submit(read,n) for n in ns[i:i+BS]]
        jobs=[submit(i*BS) for i in range(5)]
        for i in range(0,len(ns),BS):
            chunk=[u.result() for u in jobs.pop(0)];jobs.append(submit(i+5*BS))
            for n,(_,ds) in zip(ns[i:i+BS],chunk):h.update((n+' '+','.join(ds)+'\n').encode())
            x=torch.stack([u for u,_ in chunk]).cuda()
            f,y=features(net,x,i==0);z.append(f);b.append(y)
            if i==0 or (i+BS)%200==0:event('cache',images=i+BS,shape=list(f.shape),sec=round(time.time()-t,2))
    with CACHE.open('xb') as f:np.savez(f,names=ns,z=np.concatenate(z),b=np.concatenate(b),official=m.COCO_SHA256,images=h.hexdigest())
    write(D/'coco.json',dict(sha=sha(CACHE),source=m.COCO_SHA256,hw=HW,images=h.hexdigest(),code=sha(__file__)))
    event('done',elapsed=round(time.time()-t,1))
if __name__=='__main__':main()
