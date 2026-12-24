"""Same frozen DEIMv2-L G28-B, four modality conditions in one pass per batch."""
from train48 import *
sys.path.insert(0,os.environ['G45'])
import infer45 as inf
@torch.inference_mode()
def main():
    tick=time.time()
    lock=start()
    assert sha(inf.__file__)=='044b6ae7af448af89a8806f5b7699f27273cd6fd5fef3a7095a355d21032307b'
    assert sha(a.G28/'B/ema_020.pt')=='f91f697538b1f025459d57f4359baa20447e3c6ab1cfb7b97f3ab551d733a696'
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    net=inf.model(False,1536)
    val=a.load(a.VAL)
    assert len(val)==667 and sum(len(t[1]) for t in val.values())==4588
    def proj(name):return inf.project((val[name][0],1536))
    batch=4
    all_out=[];energy=[]
    event('begin',ablation=sha(__file__),conditions=['all','noir','nodepth','rgb'],n=len(a.VAL))
    with ThreadPoolExecutor(6) as pool:
        def read(i):return [pool.submit(proj,n) for n in a.VAL[i:i+batch]]
        pending=read(0)
        for i in range(0,len(a.VAL),batch):
            x=torch.stack([t.result() for t in pending]).cuda()
            pending=read(i+batch)
            rgb=net.detector.backbone(net._rgb(x))
            ir=net.ir(x[:,3:4],x[:,5:6],rgb)
            dep=net.depth(x[:,4:5],x[:,6:7],rgb)
            rel=torch.stack([torch.stack([b.flatten(1).norm(dim=1)/u.flatten(1).norm(dim=1) for u,b in zip(rgb,t)],1) for t in (ir,dep)],1)
            energy.append(rel.cpu().numpy())
            views=[]
            for cond in range(4):
                feat=[u+(0 if cond&1 else b)+(0 if cond&2 else d) for u,b,d in zip(rgb,ir,dep)]
                out=net.detector.decoder(net.detector.encoder(feat))
                if i==0:
                    # Prove feature removal equals setting each sensor mask and value to zero.
                    xx=x.clone()
                    if cond&1:xx[:,[3,5]]=0
                    if cond&2:xx[:,[4,6]]=0
                    check=net(xx)
                    for k in ['pred_boxes','pred_logits']:torch.testing.assert_close(out[k],check[k],atol=1e-5,rtol=1e-5)
                views.append(np.asarray(inf.decode(out),dtype=float))
            all_out.append(np.stack(views,1))
            if i%100==0:event('ablate',done=i+len(x),sec=round(time.time()-tick,1))
    z=np.concatenate(all_out);ratio=np.concatenate(energy)
    assert z.shape==(667,4,100,6) and np.isfinite(z).all() and np.isfinite(ratio).all()
    path=D/'ablate48.npz'
    with path.open('xb') as f:np.savez_compressed(f,names=a.VAL,pred=z,ratio=ratio)
    event('done',file=path.name,sha=sha(path),sec=round(time.time()-tick,1))
if __name__=='__main__':main()
